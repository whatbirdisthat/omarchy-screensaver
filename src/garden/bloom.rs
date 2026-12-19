//! Bloom: what glows in the frame (glass rims, sap and hearts, the cracks' inner glow, the
//! floating lights, the Cross and the planets in the sky) gathered from the half-resolution
//! buffer into a quarter-resolution emissive buffer by a soft bright pass, then blurred
//! separably, for `fog::compose` to add back as a soft halo under the luma cap.
//!
//! The same pass notes how much of each quarter-resolution pixel is open sky: the occluder
//! mask the light shafts are cast over. Nothing allocates per frame once the buffers fit.

use super::{lights, pool::Pool, render::MAX_THREADS, sky::Light};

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
    /// The strength of the glow last gathered.
    gathered: f32,
    /// Per quarter-resolution row, whether any glow was gathered in it: the blur passes
    /// over the dark.
    lit: Vec<bool>,
}

/// One frame's gather, copied out so that a pass over the frame's rows can run it while it
/// holds the buffers.
#[derive(Clone, Copy)]
pub struct Gather {
    strength: f32,
    /// The least luma that glows in the sky, which must clear its own brightness.
    sky_floor: f32,
    floor_quick: u32,
    sky_quick: u32,
    /// The half-resolution frame's size.
    half: (usize, usize),
    parity: Option<usize>,
    /// Whether the open sky is wanted: only for the shafts.
    open: bool,
}

impl Gather {
    /// Adds half-resolution row `y` (its pixels and depths) into the quarter-resolution row
    /// it falls in (`glow` and `open`): started afresh at a block's first row, and averaged
    /// over the block at its last. Rows are taken in order within a block, so the sums are
    /// the same however the rows are shared out.
    pub fn row(
        &self,
        y: usize,
        (pixels, depth): (&[u32], &[f32]),
        (glow, open): (&mut [[f32; 3]], &mut [f32]),
    ) {
        if self.parity.is_some_and(|p| (y / DIV) & 1 != p) {
            return;
        }
        let (hw, hh) = self.half;
        let first = y.is_multiple_of(DIV);
        let last = y % DIV == DIV - 1 || y + 1 == hh;
        let rows = (hh - (y - y % DIV)).min(DIV);
        for (x, (g, o)) in glow.iter_mut().zip(open.iter_mut()).enumerate() {
            if first {
                *g = [0.0; 3];
                *o = 0.0;
            }
            let x0 = x * DIV;
            let x1 = (x0 + DIV).min(hw);
            for xx in x0..x1 {
                let p = pixels[xx];
                // Most of a night frame is far below the threshold: an integer luma (in
                // 256ths of 255) says so without the float work, or the depth's. (The sky's
                // threshold is never the lower.)
                let quick = 77 * ((p >> 16) & 0xff) + 150 * ((p >> 8) & 0xff) + 29 * (p & 0xff);
                if quick < self.floor_quick && !self.open {
                    continue;
                }
                let is_sky = depth[xx] == f32::INFINITY;
                if self.open {
                    *o += f32::from(u8::from(is_sky));
                }
                let least = if is_sky {
                    self.sky_quick
                } else {
                    self.floor_quick
                };
                if self.strength > 0.0 && quick >= least {
                    let c = [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff].map(|v| v as f32);
                    let floor = if is_sky { self.sky_floor } else { THRESHOLD };
                    let k = smoothstep(floor, floor + KNEE, luma(c));
                    for ch in 0..3 {
                        g[ch] += c[ch] * k;
                    }
                }
            }
            if last {
                let n = (rows * (x1 - x0)).max(1) as f32;
                *g = g.map(|v| v * self.strength / n);
                *o /= n;
            }
        }
    }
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
            gathered: 0.0,
            lit: Vec::new(),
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
            self.lit = vec![false; h];
        }
    }

    /// The glow for this frame: the last gather blurred, or none if it gathered none.
    /// The frame's own glow is gathered as it is doubled onto the canvas, after the fog and
    /// the shafts have used this one: a frame late, which nothing so soft shows.
    pub fn settle(&mut self, pool: &Pool) {
        if self.gathered > 0.0 {
            self.blur(pool);
        } else {
            self.glow.fill([0.0; 3]);
        }
    }

    /// How this frame's glow and open sky are to be gathered from a half-resolution frame of
    /// `half`, if at all: by day nothing glows, and the open sky is noted only when `shafts`
    /// will be cast over it. With `parity`, only the quarter-resolution rows of that parity
    /// are gathered; the others keep the last frame's.
    pub fn plan(
        &mut self,
        half: (usize, usize),
        (light, shafts): (&Light, bool),
        parity: Option<usize>,
    ) -> Option<Gather> {
        self.fit(half);
        // Halos come in as the dusk deepens, and are worth gathering only once they show.
        let share = lights::share(light.altitude);
        let strength = if share * share < LEAST {
            0.0
        } else {
            share * share
        };
        self.gathered = strength;
        if strength <= 0.0 && !shafts {
            return None;
        }
        let sky = luma(light.horizon).max(luma(light.zenith));
        Some(Gather {
            strength,
            sky_floor: (sky + SKY_MARGIN).max(THRESHOLD),
            // The least luma that can glow, as the integer test reads it.
            floor_quick: (THRESHOLD * 255.0 * 256.0) as u32,
            sky_quick: ((sky + SKY_MARGIN).max(THRESHOLD) * 255.0 * 256.0) as u32,
            half,
            parity,
            open: shafts,
        })
    }

    /// The buffers a gather fills, a quarter-resolution row at a time: the glow, the open sky.
    pub fn sums(&mut self) -> (&mut [[f32; 3]], &mut [f32]) {
        (&mut self.raw, &mut self.open)
    }

    /// Gathers the glow and the open sky from the whole frame at once, and blurs the glow:
    /// what the frame does across its upscale and the next frame's start. For tests.
    #[cfg(test)]
    pub fn gather(
        &mut self,
        buffers: &super::render::Buffers,
        (light, shafts): (&Light, bool),
        parity: Option<usize>,
        pool: &Pool,
    ) {
        let half = (buffers.fb.width, buffers.fb.height);
        if let Some(gather) = self.plan(half, (light, shafts), parity) {
            let w = self.width;
            let (pixels, depth) = (&buffers.fb.pixels, &buffers.depth);
            rows_dealt(
                (&mut self.raw, &mut self.open),
                w,
                2,
                pool,
                &|first, (glow, open)| {
                    for (r, (g, o)) in glow.chunks_mut(w).zip(open.chunks_mut(w)).enumerate() {
                        let y0 = (first + r) * DIV;
                        for y in y0..(y0 + DIV).min(half.1) {
                            let row = y * half.0..(y + 1) * half.0;
                            gather.row(y, (&pixels[row.clone()], &depth[row]), (g, o));
                        }
                    }
                },
            );
        }
        self.settle(pool);
    }

    /// The glow blurred across, into the scratch, then down, back into the glow.
    fn blur(&mut self, pool: &Pool) {
        let (w, h, weights) = (self.width, self.height, self.weights);
        for (lit, row) in self.lit.iter_mut().zip(self.raw.chunks(w.max(1))) {
            *lit = row.iter().any(|g| *g != [0.0; 3]);
        }
        // Nothing gathered at all: nothing to share out.
        if !self.lit.iter().any(|&l| l) {
            self.glow.fill([0.0; 3]);
            return;
        }
        let lit = &self.lit;
        let source = &self.raw;
        rows_threaded1(&mut self.scratch, w, pool, &|first, rows| {
            for (r, row) in rows.chunks_mut(w).enumerate() {
                // A dark row blurs to dark.
                if !lit[first + r] {
                    row.fill([0.0; 3]);
                    continue;
                }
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
                // Dark for its whole reach down and up, it stays dark.
                if !lit[y.saturating_sub(TAPS)..(y + TAPS + 1).min(h)]
                    .iter()
                    .any(|&l| l)
                {
                    row.fill([0.0; 3]);
                    continue;
                }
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

#[cfg(test)]
/// What [`rows_dealt`] runs on each chunk: its first row, and its rows of each buffer.
pub(super) type RowsWork<'a, A, B> = dyn Fn(usize, (&mut [A], &mut [B])) + Sync + 'a;

/// The most chunks a round-robin pass hands out.
const MOST_CHUNKS: usize = 128;

/// Runs `work` over chunks of `rows` whole rows of two parallel buffers `width` wide, dealt
/// round-robin to the shares so that work crowded in one part of the frame is shared out:
/// `work(first row, (rows of a, rows of b))`.
#[cfg(test)]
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
    use crate::garden::{render::Buffers, sky};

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

    #[test]
    fn rows_gathered_in_any_order_of_blocks_sum_alike() {
        let light = sky::light(-25.0, 30.0);
        let mut buffers = Buffers::new();
        buffers.fit(482, 271);
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        for (i, p) in buffers.fb.pixels.iter_mut().enumerate() {
            *p = 0xff00_0000 | (i as u32).wrapping_mul(2_654_435_761) >> 8;
            buffers.depth[i] = if i / w < 20 { f32::INFINITY } else { 4.0 };
        }
        let mut whole = Bloom::new();
        whole.gather(&buffers, (&light, true), None, &Pool::new(2));
        let mut rows = Bloom::new();
        let gather = rows.plan((w, h), (&light, true), None).unwrap();
        let qw = rows.width;
        let (glow, open) = rows.sums();
        // The blocks last first; each block's rows in order, as a chunk of the upscale has
        // them.
        for q in (0..h.div_ceil(DIV)).rev() {
            for y in q * DIV..((q + 1) * DIV).min(h) {
                let span = q * qw..(q + 1) * qw;
                gather.row(
                    y,
                    (
                        &buffers.fb.pixels[y * w..(y + 1) * w],
                        &buffers.depth[y * w..(y + 1) * w],
                    ),
                    (&mut glow[span.clone()], &mut open[span]),
                );
            }
        }
        assert!(rows.raw == whole.raw && rows.open == whole.open);
        assert!(whole.raw.iter().any(|g| g[1] > 0.0));
        rows.settle(&Pool::new(3));
        assert!(rows.glow == whole.glow);
    }
}
