//! The half-resolution scenery buffer and its 2x nearest-neighbour upscale into the
//! ARGB8888 canvas a wl_shm buffer holds, split into horizontal bands across threads.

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
            let rows = band.len() / row_bytes;
            for offset in 0..rows {
                let dst_y = first_row + offset;
                let start = offset * row_bytes;
                if offset > 0 && dst_y % 2 == 1 {
                    // The odd row repeats the even row above it, which this band just wrote.
                    band.copy_within(start - row_bytes..start, start);
                } else {
                    let y = dst_y / 2;
                    let src = &self.pixels[y * self.width..(y + 1) * self.width];
                    upscale_row(src, &mut band[start..start + row_bytes]);
                }
            }
        });
    }
}

fn upscale_row(src: &[u32], dst: &mut [u8]) {
    // SAFETY: every bit pattern is a valid u32 and a valid u8, and align_to_mut only hands back
    // the aligned middle as u32s.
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
    let buffer = &mut buffer[..row_len * rows];
    let threads = threads.clamp(1, rows.max(1));
    if threads == 1 || row_len == 0 {
        work(buffer, 0);
        return;
    }
    let band_rows = rows.div_ceil(threads);
    thread::scope(|scope| {
        let work = &work;
        let mut chunks = buffer.chunks_mut(band_rows * row_len).enumerate();
        // The calling thread takes the first band rather than waiting idle.
        let first = chunks.next();
        for (index, band) in chunks {
            scope.spawn(move || work(band, index * band_rows));
        }
        if let Some((_, band)) = first {
            work(band, 0);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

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
