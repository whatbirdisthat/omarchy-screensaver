//! The half-resolution scenery buffer and its 2x nearest-neighbour upscale into the
//! ARGB8888 canvas a wl_shm buffer holds, split into horizontal bands across threads.

use super::camera::Roll;

use std::thread;

/// Opaque `0xAARRGGBB` pixels at half the output resolution, rounded up.
pub struct Fb {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u32>,
}

impl Fb {
    /// The buffer for a `dst_width` x `dst_height` canvas.
    pub fn for_canvas(dst_width: usize, dst_height: usize) -> Self {
        let width = dst_width.div_ceil(2).max(1);
        let height = dst_height.div_ceil(2).max(1);
        Self {
            width,
            height,
            pixels: vec![0xff00_0000; width * height],
        }
    }

    /// The buffer for a `dst_width` x `dst_height` canvas turned by up to the roll's limit:
    /// `margin` more canvas pixels each side (even), half that in this buffer.
    pub fn with_margin(dst_width: usize, dst_height: usize, margin: (usize, usize)) -> Self {
        let mut fb = Self::for_canvas(dst_width, dst_height);
        fb.width += margin.0;
        fb.height += margin.1;
        fb.pixels = vec![0xff00_0000; fb.width * fb.height];
        fb
    }

    /// Writes this buffer, doubled in both directions, into `canvas`: `dst_width` x
    /// `dst_height` little-endian ARGB8888 pixels with no row padding. A canvas with an odd
    /// size drops the last half of the buffer's last column or row.
    pub fn upscale_into(
        &self,
        canvas: &mut [u8],
        dst_width: usize,
        dst_height: usize,
        threads: usize,
    ) {
        let row_bytes = dst_width * 4;
        let canvas = &mut canvas[..row_bytes * dst_height];
        bands(canvas, row_bytes, dst_height, threads, |band, first_row| {
            upscale_rows(&self.pixels, self.width, band, dst_width, first_row);
        });
    }
}

/// Doubles `src`, rows of `src_width` pixels, into `dst`, whole canvas rows of `dst_width`
/// starting at canvas row `first_row`: canvas row y shows `src` row y / 2.
pub fn upscale_rows(
    src: &[u32],
    src_width: usize,
    dst: &mut [u8],
    dst_width: usize,
    first_row: usize,
) {
    let row_bytes = dst_width * 4;
    let rows = dst.len() / row_bytes;
    for offset in 0..rows {
        let dst_y = first_row + offset;
        let start = offset * row_bytes;
        if offset > 0 && dst_y % 2 == 1 {
            // The odd row repeats the even row above it, which this call just wrote.
            dst.copy_within(start - row_bytes..start, start);
        } else {
            let y = dst_y / 2;
            upscale_row(
                &src[y * src_width..(y + 1) * src_width],
                &mut dst[start..start + row_bytes],
            );
        }
    }
}

/// The turned frame: canvas rows `first_row..` of `dst`, `dst_width` wide, each pixel
/// showing the half-resolution frame (rows `src`, `src_width` wide, drawn with the roll's
/// margin) through `roll`, nearest. Along a canvas row the frame column steps one canvas pixel
/// per pixel, so a row is runs, each from one frame row, of pixels doubled across; the shift
/// across is rounded to a whole canvas pixel per row. Everything comes from the row's own
/// position, so any band of rows draws the same bytes.
pub fn gather_rows(
    src: &[&[u32]],
    src_width: usize,
    dst: &mut [u8],
    dst_width: usize,
    first_row: usize,
    roll: &Roll,
) {
    let rows = dst.len() / (dst_width * 4).max(1);
    let (last_col, last_row) = (src_width as i64 - 1, src.len() as i64 - 1);
    // SAFETY: every bit pattern is a valid u32 and a valid u8; align_to_mut only hands back
    // the aligned middle as u32s.
    let (prefix, words, suffix) = unsafe { dst.align_to_mut::<u32>() };
    assert!(
        prefix.is_empty() && suffix.is_empty(),
        "canvas rows are whole u32 pixels"
    );
    for (offset, out) in words.chunks_exact_mut(dst_width).take(rows).enumerate() {
        let y = (first_row + offset) as f32 + 0.5;
        let dy = y - roll.cy;
        // Frame column of canvas pixel x: x + shift, the shift rounded for the whole row.
        let shift = (roll.mx + roll.s * dy + 0.5).floor() as i64;
        // Frame row: falls (or rises) by s per pixel across.
        let row_at = |x: i64| {
            let fy = roll.cy + roll.my + dy - roll.s * (x as f32 + 0.5 - roll.cx);
            ((fy * 0.5).floor() as i64).clamp(0, last_row)
        };
        let mut x = 0i64;
        let width = dst_width as i64;
        while x < width {
            let v = row_at(x);
            // The run ends where the frame row changes: solve for it, then step to be sure.
            let mut end = if roll.s.abs() < 1e-9 {
                width
            } else {
                let edge = if roll.s > 0.0 {
                    2.0 * v as f32
                } else {
                    2.0 * (v + 1) as f32
                };
                let at = (roll.cy + roll.my + dy - edge) / roll.s + roll.cx - 0.5;
                (at.floor() as i64).clamp(x + 1, width)
            };
            while end < width && row_at(end) == v {
                end += 1;
            }
            while end > x + 1 && row_at(end - 1) != v {
                end -= 1;
            }
            let line = src[v as usize];
            let run = &mut out[x as usize..end as usize];
            // Columns past either edge, which the margin keeps away, repeat the edge pixel.
            let first = (x + shift) >> 1;
            if first >= 0 && (end - 1 + shift) >> 1 <= last_col {
                // An odd start leaves the run's first pixel on its own; then whole pairs.
                let lead = usize::from((x + shift) & 1 == 1);
                if lead == 1 {
                    run[0] = line[first as usize].to_le();
                }
                let start = (first + lead as i64) as usize;
                let mut pairs = run[lead..].chunks_exact_mut(2);
                for (pair, &pixel) in (&mut pairs).zip(&line[start..]) {
                    let pixel = pixel.to_le();
                    pair[0] = pixel;
                    pair[1] = pixel;
                }
                if let [last] = pairs.into_remainder() {
                    *last = line[((end - 1 + shift) >> 1) as usize].to_le();
                }
            } else {
                for (px, word) in (x..end).zip(run) {
                    let u = ((px + shift) >> 1).clamp(0, last_col);
                    *word = line[u as usize].to_le();
                }
            }
            x = end;
        }
    }
}

fn upscale_row(src: &[u32], dst: &mut [u8]) {
    // One 8-byte store per source pixel, holding it twice: half the stores of two 4-byte ones,
    // which counts where store bandwidth is the limit.
    // SAFETY: every bit pattern is a valid u64 and a valid u8, and align_to_mut only hands back
    // the aligned middle as u64s.
    let (prefix, quads, suffix) = unsafe { dst.align_to_mut::<u64>() };
    if prefix.is_empty() && (suffix.is_empty() || suffix.len() == 4) {
        for (quad, &pixel) in quads.iter_mut().zip(src) {
            let pixel = u64::from(pixel);
            *quad = (pixel | pixel << 32).to_le();
        }
        // An odd width ends on half a pair.
        if suffix.len() == 4 {
            suffix.copy_from_slice(&src[quads.len()].to_le_bytes());
        }
        return;
    }
    // SAFETY: as above, for u32s.
    let (prefix, words, suffix) = unsafe { dst.align_to_mut::<u32>() };
    if prefix.is_empty() && suffix.is_empty() {
        for (pair, &pixel) in words.chunks_mut(2).zip(src) {
            pair.fill(pixel.to_le());
        }
    } else {
        // wl_shm and Vec storage is word-aligned; this keeps the generic slice contract.
        for (x, bytes) in dst.chunks_exact_mut(4).enumerate() {
            bytes.copy_from_slice(&src[x / 2].to_le_bytes());
        }
    }
}

/// Runs `work(band, first_row)` over `rows` rows of `row_len` items each, split into up to
/// `threads` contiguous bands of whole rows. With one thread, or one row, it runs in place.
pub fn bands<T: Send>(
    buffer: &mut [T],
    row_len: usize,
    rows: usize,
    threads: usize,
    work: impl Fn(&mut [T], usize) + Sync,
) {
    weighted_bands(buffer, row_len, rows, rows, threads, work);
}

/// Runs `work(fb_band, canvas_band, first_row)` over a half-resolution buffer and the canvas
/// it doubles into, split into bands at matching rows: half-resolution rows `first_row..` and
/// canvas rows `2 * first_row..`. As [`weighted_bands`], the first `heavy` half-resolution rows
/// are shared evenly.
#[allow(clippy::too_many_arguments)]
pub fn paired_bands<A: Send, B: Send>(
    half: &mut [A],
    half_row: usize,
    canvas: &mut [B],
    canvas_row: usize,
    canvas_rows: usize,
    heavy: usize,
    threads: usize,
    work: impl Fn(&mut [A], &mut [B], usize) + Sync,
) {
    let rows = canvas_rows.div_ceil(2);
    let half = &mut half[..half_row * rows];
    let canvas = &mut canvas[..canvas_row * canvas_rows];
    let heavy = heavy.min(rows);
    let threads = threads.clamp(1, heavy.max(1));
    if threads == 1 || half_row == 0 || canvas_row == 0 {
        work(half, canvas, 0);
        return;
    }
    let boundary = |band: usize| {
        if band >= threads {
            rows
        } else {
            band * heavy / threads
        }
    };
    let canvas_boundary = |band: usize| (boundary(band) * 2).min(canvas_rows);
    thread::scope(|scope| {
        let work = &work;
        let (first_half, mut rest_half) = half.split_at_mut(boundary(1) * half_row);
        let (first_canvas, mut rest_canvas) = canvas.split_at_mut(canvas_boundary(1) * canvas_row);
        for band in 1..threads {
            let start = boundary(band);
            let half_rows = boundary(band + 1) - start;
            let canvas_rows = canvas_boundary(band + 1) - canvas_boundary(band);
            let (this_half, after) =
                std::mem::take(&mut rest_half).split_at_mut(half_rows * half_row);
            rest_half = after;
            let (this_canvas, after) =
                std::mem::take(&mut rest_canvas).split_at_mut(canvas_rows * canvas_row);
            rest_canvas = after;
            scope.spawn(move || work(this_half, this_canvas, start));
        }
        work(first_half, first_canvas, 0);
    });
}

/// The most bands [`costed_bands`] splits into.
pub const MAX_BANDS: usize = 8;

/// Where bands start: band b covers rows `starts[b]..starts[b + 1]`; unused bands are empty at
/// the end.
pub type Starts = [usize; MAX_BANDS + 1];

/// `bands` bands over `rows` rows, cut where the running total of `cost(row)` crosses each
/// equal share. With no cost at all, everything goes to the first band.
pub fn costed_starts(rows: usize, bands: usize, cost: impl Fn(usize) -> f32) -> Starts {
    let bands = bands.clamp(1, MAX_BANDS);
    let mut starts = [rows; MAX_BANDS + 1];
    starts[0] = 0;
    let total: f32 = (0..rows).map(&cost).sum();
    if total <= 0.0 {
        return starts;
    }
    // Band b starts at the first row whose running total reaches b / bands of the whole.
    let (mut band, mut running) = (1, 0.0f32);
    for row in 0..rows {
        while band < bands && running >= total * band as f32 / bands as f32 {
            starts[band] = row;
            band += 1;
        }
        running += cost(row);
    }
    starts
}

/// `bands` bands over `rows` rows sharing the first `heavy` evenly; the rest go to the last.
pub fn weighted_starts(rows: usize, heavy: usize, bands: usize) -> Starts {
    let bands = bands.clamp(1, MAX_BANDS);
    let heavy = heavy.min(rows);
    let mut starts = [rows; MAX_BANDS + 1];
    for (band, start) in starts.iter_mut().enumerate().take(bands) {
        *start = band * heavy / bands;
    }
    starts
}

/// `buffer`, rows of `row_len`, cut into the bands `starts` describes.
pub fn split_bands<'a, T>(
    buffer: &'a mut [T],
    row_len: usize,
    starts: &Starts,
) -> [&'a mut [T]; MAX_BANDS] {
    let mut rest = &mut buffer[..row_len * starts[MAX_BANDS]];
    std::array::from_fn(|band| {
        let len = (starts[band + 1] - starts[band]) * row_len;
        let (this, after) = std::mem::take(&mut rest).split_at_mut(len);
        rest = after;
        this
    })
}

/// As [`bands`], with rows of uneven cost: bands are cut where the running total of
/// `cost(row)` crosses each equal share, so each thread gets about the same work.
pub fn costed_bands<T: Send>(
    buffer: &mut [T],
    row_len: usize,
    rows: usize,
    threads: usize,
    cost: impl Fn(usize) -> f32,
    work: impl Fn(&mut [T], usize) + Sync,
) {
    let buffer = &mut buffer[..row_len * rows];
    let threads = threads.clamp(1, rows.clamp(1, MAX_BANDS));
    if threads == 1 || row_len == 0 {
        work(buffer, 0);
        return;
    }
    let starts = costed_starts(rows, threads, cost);
    if starts[1] == rows {
        work(buffer, 0);
        return;
    }
    thread::scope(|scope| {
        let work = &work;
        let (first, mut rest) = buffer.split_at_mut(starts[1] * row_len);
        for band in 1..threads {
            let (start, end) = (starts[band], starts[band + 1]);
            let (this, after) = std::mem::take(&mut rest).split_at_mut((end - start) * row_len);
            rest = after;
            scope.spawn(move || work(this, start));
        }
        work(first, 0);
    });
}

/// As [`bands`], when only the first `heavy` rows cost much: those are shared evenly, and the
/// light rows after them go to the last band.
pub fn weighted_bands<T: Send>(
    buffer: &mut [T],
    row_len: usize,
    rows: usize,
    heavy: usize,
    threads: usize,
    work: impl Fn(&mut [T], usize) + Sync,
) {
    let buffer = &mut buffer[..row_len * rows];
    let heavy = heavy.min(rows);
    let threads = threads.clamp(1, heavy.max(1));
    if threads == 1 || row_len == 0 {
        work(buffer, 0);
        return;
    }
    let boundary = |band: usize| {
        if band >= threads {
            rows
        } else {
            band * heavy / threads
        }
    };
    thread::scope(|scope| {
        let work = &work;
        // The calling thread takes the first band rather than waiting idle.
        let (first, mut rest) = buffer.split_at_mut(boundary(1) * row_len);
        for band in 1..threads {
            let (start, end) = (boundary(band), boundary(band + 1));
            let (this, after) = std::mem::take(&mut rest).split_at_mut((end - start) * row_len);
            rest = after;
            scope.spawn(move || work(this, start));
        }
        work(first, 0);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unturned_gather_is_the_doubling_upscale_and_any_band_split_matches() {
        let (w, h) = (37usize, 21usize);
        let src: Vec<u32> = (0..w * h).map(|i| 0x0100_0000 + i as u32 * 7919).collect();
        let rows: Vec<&[u32]> = src.chunks_exact(w).collect();
        let (dw, dh) = (w * 2, h * 2);
        let mut plain = vec![0u8; dw * dh * 4];
        upscale_rows(&src, w, &mut plain, dw, 0);
        let flat = Roll::new(0.0, dw, dh, (0, 0));
        let mut gathered = vec![0u8; dw * dh * 4];
        gather_rows(&rows, w, &mut gathered, dw, 0, &flat);
        assert!(
            plain == gathered,
            "unturned gather differs from the upscale"
        );
        // Turned: one band, or several, draw the same bytes.
        let turned = Roll::new(0.04, dw, dh, (0, 0));
        let mut whole = vec![0u8; dw * dh * 4];
        gather_rows(&rows, w, &mut whole, dw, 0, &turned);
        let mut split = vec![0u8; dw * dh * 4];
        let (top, bottom) = split.split_at_mut(dw * 4 * 13);
        gather_rows(&rows, w, top, dw, 0, &turned);
        gather_rows(&rows, w, bottom, dw, 13, &turned);
        assert!(whole == split, "a band split changed the turned gather");
        assert!(whole != plain, "the turn did nothing");
    }

    fn pixel_at(canvas: &[u8], width: usize, x: usize, y: usize) -> u32 {
        let i = (y * width + x) * 4;
        u32::from_le_bytes(canvas[i..i + 4].try_into().unwrap())
    }

    fn numbered(width: usize, height: usize) -> Fb {
        let mut fb = Fb::for_canvas(width, height);
        for (i, pixel) in fb.pixels.iter_mut().enumerate() {
            *pixel = 0xff00_0000 | (i as u32 * 7919);
        }
        fb
    }

    #[test]
    fn upscale_doubles_every_pixel_for_even_and_odd_sizes() {
        for (width, height) in [(8, 6), (7, 5), (1, 1), (2, 3), (33, 17)] {
            for threads in [1, 2, 3, 4] {
                let fb = numbered(width, height);
                assert_eq!(
                    (fb.width, fb.height),
                    (width.div_ceil(2), height.div_ceil(2))
                );
                let mut canvas = vec![0u8; width * height * 4 + 12];
                canvas[width * height * 4..].fill(0xab);
                fb.upscale_into(&mut canvas, width, height, threads);
                for y in 0..height {
                    for x in 0..width {
                        assert_eq!(
                            pixel_at(&canvas, width, x, y),
                            fb.pixels[(y / 2) * fb.width + x / 2],
                            "{width}x{height} threads={threads} at ({x},{y})"
                        );
                    }
                }
                assert!(canvas[width * height * 4..].iter().all(|&b| b == 0xab));
            }
        }
    }

    #[test]
    fn upscale_writes_argb8888_byte_order() {
        let mut fb = Fb::for_canvas(2, 2);
        fb.pixels[0] = 0xff11_2233;
        let mut canvas = vec![0u8; 16];
        fb.upscale_into(&mut canvas, 2, 2, 1);
        assert_eq!(canvas[..4], [0x33, 0x22, 0x11, 0xff]);
        assert!(canvas.chunks(4).all(|px| px == [0x33, 0x22, 0x11, 0xff]));
    }

    #[test]
    fn upscale_handles_an_unaligned_canvas() {
        let fb = numbered(5, 3);
        // A heap buffer is word-aligned, so one byte in is not.
        #[allow(clippy::useless_vec)]
        let mut storage = vec![0u8; 5 * 3 * 4 + 1];
        let canvas = &mut storage[1..];
        fb.upscale_into(canvas, 5, 3, 2);
        for y in 0..3 {
            for x in 0..5 {
                assert_eq!(
                    pixel_at(canvas, 5, x, y),
                    fb.pixels[(y / 2) * fb.width + x / 2]
                );
            }
        }
    }

    #[test]
    fn weighted_bands_cover_every_row_once_and_share_the_heavy_rows() {
        for rows in [1, 7, 540] {
            for heavy in [0, 1, rows / 2, rows, rows + 3] {
                for threads in 1..=4 {
                    let mut buffer = vec![0u32; rows * 2];
                    let starts = std::sync::Mutex::new(Vec::new());
                    weighted_bands(&mut buffer, 2, rows, heavy, threads, |band, first_row| {
                        starts.lock().unwrap().push((first_row, band.len() / 2));
                        for (offset, row) in band.chunks_exact_mut(2).enumerate() {
                            row.iter_mut()
                                .for_each(|v| *v += (first_row + offset) as u32 + 1);
                        }
                    });
                    for (y, row) in buffer.chunks(2).enumerate() {
                        assert!(
                            row.iter().all(|&v| v == y as u32 + 1),
                            "{rows} {heavy} {threads}"
                        );
                    }
                    // No band holds more than its share of the heavy rows, plus one.
                    let heavy = heavy.min(rows);
                    let bands = starts.into_inner().unwrap();
                    let used = threads.min(heavy.max(1));
                    assert_eq!(bands.len(), used);
                    for (start, len) in bands {
                        let heavy_in_band = heavy.saturating_sub(start).min(len);
                        assert!(
                            heavy_in_band <= heavy.div_ceil(used),
                            "{rows} {heavy} {threads}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn paired_bands_compose_and_upscale_like_the_separate_passes() {
        for (width, height) in [(8, 6), (7, 5), (1, 1), (33, 17), (64, 37)] {
            for heavy in [0, 1, height / 3, height] {
                for threads in 1..=4 {
                    let reference = numbered(width, height);
                    let mut expected = vec![0u8; width * height * 4];
                    reference.upscale_into(&mut expected, width, height, 1);

                    // Compose the same pixels band by band, then upscale each band.
                    let mut fb = Fb::for_canvas(width, height);
                    let mut canvas = vec![0u8; width * height * 4 + 8];
                    canvas[width * height * 4..].fill(0xab);
                    let fb_width = fb.width;
                    paired_bands(
                        &mut fb.pixels,
                        fb_width,
                        &mut canvas,
                        width * 4,
                        height,
                        heavy,
                        threads,
                        |band, canvas_band, first_row| {
                            for (i, pixel) in band.iter_mut().enumerate() {
                                *pixel = reference.pixels[first_row * fb_width + i];
                            }
                            upscale_rows(band, fb_width, canvas_band, width, 0);
                        },
                    );
                    assert_eq!(
                        fb.pixels, reference.pixels,
                        "{width}x{height} {heavy} {threads}"
                    );
                    assert_eq!(
                        &canvas[..width * height * 4],
                        &expected[..],
                        "{width}x{height} heavy={heavy} threads={threads}"
                    );
                    assert!(canvas[width * height * 4..].iter().all(|&b| b == 0xab));
                }
            }
        }
    }

    #[test]
    fn costed_bands_cover_every_row_once_and_balance_the_cost() {
        type Cost = fn(usize) -> f32;
        let costs: [(&str, Cost); 4] = [
            ("flat", |_| 1.0),
            ("ramp", |y| y as f32),
            ("top heavy", |y| if y < 30 { 5.0 } else { 0.1 }),
            ("free", |_| 0.0),
        ];
        for (name, cost) in costs {
            for rows in [1, 5, 270] {
                for threads in 1..=4 {
                    let mut buffer = vec![0u32; rows];
                    let shares = std::sync::Mutex::new(Vec::new());
                    costed_bands(&mut buffer, 1, rows, threads, cost, |band, first_row| {
                        let share: f32 = (first_row..first_row + band.len()).map(cost).sum();
                        shares.lock().unwrap().push(share);
                        for (offset, v) in band.iter_mut().enumerate() {
                            *v += (first_row + offset) as u32 + 1;
                        }
                    });
                    for (y, &v) in buffer.iter().enumerate() {
                        assert_eq!(v, y as u32 + 1, "{name} rows={rows} threads={threads}");
                    }
                    let total: f32 = (0..rows).map(cost).sum();
                    let most = (0..rows).map(cost).fold(0.0f32, f32::max);
                    let used = shares.into_inner().unwrap();
                    if rows >= 270 && total > 0.0 {
                        assert_eq!(used.len(), threads, "{name}");
                        // No band carries more than its share plus one row.
                        for share in used {
                            assert!(
                                share <= total / threads as f32 + most + 1e-3,
                                "{name} threads={threads}: {share} of {total}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn split_bands_cut_where_the_starts_say() {
        let mut buffer: Vec<u32> = (0..30).collect();
        let starts = weighted_starts(10, 6, 3);
        assert_eq!(&starts[..4], &[0, 2, 4, 10]);
        assert!(starts[4..].iter().all(|&s| s == 10));
        let bands = split_bands(&mut buffer, 3, &starts);
        assert_eq!(bands[0], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(bands[1], &[6, 7, 8, 9, 10, 11]);
        assert_eq!(bands[2].len(), 18);
        assert!(bands[3..].iter().all(|b| b.is_empty()));
        let costed = costed_starts(10, 2, |row| if row < 5 { 3.0 } else { 1.0 });
        assert_eq!(&costed[..3], &[0, 4, 10]);
        assert_eq!(costed_starts(10, 4, |_| 0.0)[1], 10);
    }

    #[test]
    fn bands_cover_every_row_once() {
        for rows in [1, 2, 5, 540] {
            for threads in 1..=4 {
                let mut buffer = vec![0u32; rows * 3];
                bands(&mut buffer, 3, rows, threads, |band, first_row| {
                    for (offset, row) in band.chunks_exact_mut(3).enumerate() {
                        row.iter_mut()
                            .for_each(|v| *v += (first_row + offset) as u32 + 1);
                    }
                });
                for (y, row) in buffer.chunks(3).enumerate() {
                    assert!(
                        row.iter().all(|&v| v == y as u32 + 1),
                        "rows={rows} threads={threads}"
                    );
                }
            }
        }
    }
}
