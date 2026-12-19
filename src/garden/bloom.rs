//! Bloom: what glows in the frame (glass rims, sap and hearts, the cracks' inner glow, the
//! floating lights, the Cross and the planets in the sky) gathered from the half-resolution
//! buffer into a quarter-resolution emissive buffer by a soft bright pass, then blurred
//! separably, for `fog::compose` to add back as a soft halo under the luma cap.
//!
//! The same pass notes how much of each quarter-resolution pixel is open sky: the occluder
//! mask the light shafts are cast over. Nothing allocates per frame once the buffers fit.

use super::{
    lights,
    pool::Pool,
    render::{Buffers, MAX_THREADS},
    sky::Light,
};

/// Each quarter-resolution pixel covers DIV x DIV half-resolution ones.
pub const DIV: usize = 4;
/// What may glow: above this luma, coming in fully over KNEE more. The sky must clear its own
/// brightness by SKY_MARGIN, so a bright dusk sky does not bloom.
const THRESHOLD: f32 = 0.1;
const KNEE: f32 = 0.12;
const SKY_MARGIN: f32 = 0.06;
/// The least strength worth a bloom: below it the halo is under a level.
const LEAST: f32 = 0.12;
/// The blur's taps either side, and its spread in quarter-resolution pixels.
const TAPS: usize = 5;
const SIGMA: f32 = 2.2;

pub struct Bloom {
    pub width: usize,
    pub height: usize,
    /// The blurred glow, sRGB 0..255 a pixel, at quarter resolution.
    pub glow: Vec<[f32; 3]>,
    /// The glow gathered, before the blur: kept, as each frame gathers only half its rows.
    raw: Vec<[f32; 3]>,
    /// How much of each quarter-resolution pixel is open sky, 0..1.
    pub open: Vec<f32>,
    scratch: Vec<[f32; 3]>,
    weights: [f32; TAPS + 1],
}

impl Default for Bloom {
    fn default() -> Self {
        Self::new()
    }
}

impl Bloom {
    pub fn new() -> Self {
        let mut weights = [0.0; TAPS + 1];
        for (k, w) in weights.iter_mut().enumerate() {
            *w = (-(k as f32 * k as f32) / (2.0 * SIGMA * SIGMA)).exp();
        }
        let sum = weights[0] + 2.0 * weights[1..].iter().sum::<f32>();
        weights.iter_mut().for_each(|w| *w /= sum);
        Self {
            width: 0,
            height: 0,
            glow: Vec::new(),
            raw: Vec::new(),
            open: Vec::new(),
            scratch: Vec::new(),
            weights,
        }
    }

    /// Sizes the buffers to a half-resolution frame of `half`: allocates only on a change.
    pub fn fit(&mut self, half: (usize, usize)) {
        let (w, h) = (half.0.div_ceil(DIV), half.1.div_ceil(DIV));
        if (w, h) != (self.width, self.height) {
            (self.width, self.height) = (w, h);
            self.glow = vec![[0.0; 3]; w * h];
            self.raw = vec![[0.0; 3]; w * h];
            self.scratch = vec![[0.0; 3]; w * h];
            self.open = vec![0.0; w * h];
        }
    }

    /// Gathers the glow and the open sky from the frame, and blurs the glow. By day nothing
    /// glows: the glow is cleared, the open sky still noted. With `parity`, only the rows of
    /// that parity are gathered this frame; the others keep the last frame's.
    /// The open sky is noted only when `shafts` will be cast over it.
    pub fn gather(
        &mut self,
        buffers: &Buffers,
        (light, shafts): (&Light, bool),
        parity: Option<usize>,
        pool: &Pool,
    ) {
        self.fit((buffers.fb.width, buffers.fb.height));
        // Halos come in as the dusk deepens, and are worth gathering only once they show.
        let share = lights::share(light.altitude);
        let strength = if share * share < LEAST {
            0.0
        } else {
            share * share
        };
        if strength <= 0.0 && !shafts {
            self.glow.fill([0.0; 3]);
            return;
        }
        let sky = luma(light.horizon).max(luma(light.zenith));
        let (w, hw, hh) = (self.width, buffers.fb.width, buffers.fb.height);
        let (pixels, depth) = (&buffers.fb.pixels, &buffers.depth);
        // The least luma that can glow, as the integer test reads it.
        let floor_quick = (THRESHOLD * 255.0 * 256.0) as u32;
        let sky_quick = ((sky + SKY_MARGIN).max(THRESHOLD) * 255.0 * 256.0) as u32;
        let gather_rows = |first: usize, glow: &mut [[f32; 3]], open: &mut [f32]| {
            for (r, (glow_row, open_row)) in glow.chunks_mut(w).zip(open.chunks_mut(w)).enumerate()
            {
                if parity.is_some_and(|p| (first + r) & 1 != p) {
                    continue;
                }
                let y0 = (first + r) * DIV;
                for (x, (g, o)) in glow_row.iter_mut().zip(open_row.iter_mut()).enumerate() {
                    let x0 = x * DIV;
                    let (mut sum, mut sky_count, mut n) = ([0.0f32; 3], 0.0f32, 0.0f32);
                    for y in y0..(y0 + DIV).min(hh) {
                        for xx in x0..(x0 + DIV).min(hw) {
                            let i = y * hw + xx;
                            let p = pixels[i];
                            let is_sky = depth[i] == f32::INFINITY;
                            sky_count += f32::from(u8::from(is_sky));
                            n += 1.0;
                            // Most of a night frame is far below the threshold: an integer
                            // luma (in 256ths of 255) says so without the float work.
                            let quick =
                                77 * ((p >> 16) & 0xff) + 150 * ((p >> 8) & 0xff) + 29 * (p & 0xff);
                            let least = if is_sky { sky_quick } else { floor_quick };
                            if strength > 0.0 && quick >= least {
                                let c =
                                    [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff].map(|v| v as f32);
                                let floor = if is_sky {
                                    (sky + SKY_MARGIN).max(THRESHOLD)
                                } else {
                                    THRESHOLD
                                };
                                let k = smoothstep(floor, floor + KNEE, luma(c));
                                for ch in 0..3 {
                                    sum[ch] += c[ch] * k;
                                }
                            }
                        }
                    }
                    let n = n.max(1.0);
                    *g = sum.map(|v| v * strength / n);
                    *o = sky_count / n;
                }
            }
        };
        rows_dealt((&mut self.raw, &mut self.open), w, 2, pool, &|first,
                                                                  (
            glow,
            open,
        )| {
            gather_rows(first, glow, open)
        });
        if strength > 0.0 {
            self.blur(pool);
        } else {
            self.glow.fill([0.0; 3]);
        }
    }

    /// The glow blurred across, into the scratch, then down, back into the glow.
    fn blur(&mut self, pool: &Pool) {
        let (w, h, weights) = (self.width, self.height, self.weights);
        let source = &self.raw;
        rows_threaded1(&mut self.scratch, w, pool, &|first, rows| {
            for (r, row) in rows.chunks_mut(w).enumerate() {
                let line = &source[(first + r) * w..(first + r + 1) * w];
                for (x, out) in row.iter_mut().enumerate() {
                    let mut acc = line[x].map(|v| v * weights[0]);
                    for (k, &wk) in weights.iter().enumerate().skip(1) {
                        let (a, b) = (x.saturating_sub(k), (x + k).min(w - 1));
                        for c in 0..3 {
                            acc[c] += (line[a][c] + line[b][c]) * wk;
                        }
                    }
                    *out = acc;
                }
            }
        });
        let source = &self.scratch;
        rows_threaded1(&mut self.glow, w, pool, &|first, rows| {
            for (r, row) in rows.chunks_mut(w).enumerate() {
                let y = first + r;
                for (x, out) in row.iter_mut().enumerate() {
                    let mut acc = source[y * w + x].map(|v| v * weights[0]);
                    for (k, &wk) in weights.iter().enumerate().skip(1) {
                        let (a, b) = (y.saturating_sub(k), (y + k).min(h - 1));
                        for c in 0..3 {
                            acc[c] += (source[a * w + x][c] + source[b * w + x][c]) * wk;
                        }
                    }
                    *out = acc;
                }
            }
        });
    }
}

/// What [`rows_dealt`] runs on each chunk: its first row, and its rows of each buffer.
pub(super) type RowsWork<'a, A, B> = dyn Fn(usize, (&mut [A], &mut [B])) + Sync + 'a;

/// The most chunks a round-robin pass hands out.
const MOST_CHUNKS: usize = 128;

/// Runs `work` over chunks of `rows` whole rows of two parallel buffers `width` wide, dealt
/// round-robin to the shares so that work crowded in one part of the frame is shared out:
/// `work(first row, (rows of a, rows of b))`.
pub(super) fn rows_dealt<A: Send, B: Send>(
    (a, b): (&mut [A], &mut [B]),
    width: usize,
    rows: usize,
    pool: &Pool,
    work: &RowsWork<'_, A, B>,
) {
    let total = a.len() / width.max(1);
    if total == 0 {
        return;
    }
    let rows = rows.max(total.div_ceil(MOST_CHUNKS)).max(1);
    let mut ia = a.chunks_mut(rows * width);
    let mut ib = b.chunks_mut(rows * width);
    let slots: [_; MOST_CHUNKS] =
        std::array::from_fn(|_| std::sync::Mutex::new(ia.next().zip(ib.next())));
    let shares = pool.shares().clamp(1, MAX_THREADS);
    pool.run(&|k| {
        for c in (k..MOST_CHUNKS).step_by(shares) {
            if let Some(pair) = super::render::take(&slots, c) {
                work(c * rows, pair);
            }
        }
    });
}

/// As [`rows_dealt`], for one buffer.
pub(super) fn rows_dealt1<A: Send>(
    a: &mut [A],
    width: usize,
    rows: usize,
    pool: &Pool,
    work: &(dyn Fn(usize, &mut [A]) + Sync),
) {
    let total = a.len() / width.max(1);
    if total == 0 {
        return;
    }
    let rows = rows.max(total.div_ceil(MOST_CHUNKS)).max(1);
    let mut it = a.chunks_mut(rows * width);
    let slots: [_; MOST_CHUNKS] = std::array::from_fn(|_| std::sync::Mutex::new(it.next()));
    let shares = pool.shares().clamp(1, MAX_THREADS);
    pool.run(&|k| {
        for c in (k..MOST_CHUNKS).step_by(shares) {
            if let Some(chunk) = super::render::take(&slots, c) {
                work(c * rows, chunk);
            }
        }
    });
}

/// As [`rows_threaded`], for one buffer.
pub(super) fn rows_threaded1<A: Send>(
    a: &mut [A],
    width: usize,
    pool: &Pool,
    work: &(dyn Fn(usize, &mut [A]) + Sync),
) {
    let rows = a.len() / width.max(1);
    if rows == 0 {
        return;
    }
    let shares = pool.shares().clamp(1, MAX_THREADS);
    let band = rows.div_ceil(shares);
    let mut it = a.chunks_mut(band * width);
    let slots: [_; MAX_THREADS] = std::array::from_fn(|_| std::sync::Mutex::new(it.next()));
    pool.run(&|k| {
        if let Some(rows) = super::render::take(&slots, k) {
            work(k * band, rows);
        }
    });
}

/// Luma (0..1) of an sRGB colour in 0..255.
pub(super) fn luma(rgb: [f32; 3]) -> f32 {
    (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0
}

pub(super) fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::sky;

    /// A dark ground frame with one bright block, its glow strength `pixel`, over the sky above.
    fn gathered(light: &Light, pixel: u32) -> Bloom {
        let mut buffers = Buffers::new();
        buffers.fit(480, 270);
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let block = (100..108).contains(&x) && (100..108).contains(&y);
                buffers.fb.pixels[i] = if block { pixel } else { 0xff08_0a08 };
                buffers.depth[i] = if y < 40 { f32::INFINITY } else { 5.0 };
            }
        }
        let mut bloom = Bloom::new();
        bloom.gather(&buffers, (light, true), None, &Pool::new(2));
        bloom
    }

    fn at(bloom: &Bloom, x: usize, y: usize) -> f32 {
        let g = bloom.glow[y * bloom.width + x];
        g[0] + g[1] + g[2]
    }

    #[test]
    fn what_glows_at_night_spreads_a_soft_halo() {
        let bloom = gathered(&sky::light(-25.0, 30.0), 0xff40_a090);
        // The block is quarter-resolution 25..27: brightest there, fading out, gone far off.
        let (centre, near, out) = (at(&bloom, 26, 26), at(&bloom, 30, 26), at(&bloom, 40, 26));
        assert!(
            centre > near && near > 0.1 * centre && near > out,
            "{centre} {near} {out}"
        );
        assert!(out < 0.01 * centre);
        // A halo, not a lamp: well under the block's own light.
        assert!(centre < 0.6 * (0x40 + 0xa0 + 0x90) as f32, "{centre}");
        // The open sky noted, for the shafts.
        assert_eq!(bloom.open[0], 1.0);
        assert_eq!(bloom.open[20 * bloom.width], 0.0);
    }

    #[test]
    fn nothing_blooms_by_day_or_below_the_threshold() {
        let day = gathered(&sky::light(40.0, 30.0), 0xff40_a090);
        assert!(day.glow.iter().all(|g| *g == [0.0; 3]));
        let dim = gathered(&sky::light(-25.0, 30.0), 0xff10_1810);
        assert!(dim.glow.iter().all(|g| g[0] + g[1] + g[2] == 0.0));
    }

    #[test]
    fn the_blur_keeps_the_light_it_spreads() {
        let bloom = gathered(&sky::light(-25.0, 30.0), 0xff40_a090);
        let total: f32 = bloom.raw.iter().map(|g| g[0] + g[1] + g[2]).sum();
        let spread: f32 = bloom.glow.iter().map(|g| g[0] + g[1] + g[2]).sum();
        assert!((spread - total).abs() < 0.02 * total, "{spread} vs {total}");
    }
}
