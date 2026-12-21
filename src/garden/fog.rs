//! Faerie fog: a low veil that drifts with the real wind, pooled in the hollows (and round any
//! spots it is given), picking up the colour of the glows near it, with the weather's own fog added
//! in. Marched at quarter resolution, a few samples a pixel with the height falloff between
//! them integrated exactly, then laid over the half-resolution buffer together with the bloom
//! and the light shafts in one threaded pass, under the luma cap so nothing washes out.
//!
//! The density comes from a tileable FFT noise field scrolled by the wind, and from a grid of
//! the ground built once: its surface, how far each place lies in a hollow, how many plants
//! stand near, and the moss light on it. Nothing allocates per frame once the buffers fit.

use super::{
    bloom::{Bloom, DIV, rows_dealt1},
    finish, lights,
    pool::Pool,
    render::{Buffers, View},
    scene::Ground,
    shafts::Shafts,
    sky::Light,
    wind::Wind,
};
use crate::skyfall::{
    fft::{Fft2, spectral_pair},
    noise::Rng,
    palette::cap_luma,
};

/// The ground grid: CELL metres a cell, GRID cells a side, centred on the clearing.
const CELL: f32 = 1.5;
const GRID: usize = 97;
const HALF: f32 = CELL * (GRID - 1) as f32 * 0.5;
/// The noise field: N texels a side, tiling every TILE metres.
const N: usize = 64;
const TILE: f32 = 26.0;
/// How quickly the fog thins with height above the ground, metres for a factor of e; and the
/// height above the eye's ground beyond which there is none worth marching.
const SCALE_HEIGHT: f32 = 0.9;
const TOP: f32 = 4.5;
/// Fog is marched out to FAR metres, SAMPLES pieces a ray.
const FAR: f32 = 40.0;
const SAMPLES: usize = 3;
/// Where each sample's piece of the ray ends, as a share of the way.
const SPACING: [f32; SAMPLES] = [0.2, 0.5, 1.0];
/// Density per metre at the ground, in a hollow or among plants; and how many times over the
/// weather's fog (at its thickest) thickens it.
const POOLED: f32 = 0.07;
const WEATHER_POOLS: f32 = 1.5;
/// How deep a hollow is for its fog to be full, metres below its surroundings; and the plants'
/// share of a pool, at its fullest.
const HOLLOW_DEPTH: f32 = 0.5;
const PLANTS: f32 = 0.6;
/// What the compose pass leaves alone: a veil under 1 % (in 65536ths) with under a level of
/// light added in all (in 256ths): no visible change after the dither.
const SKIP_VEIL: i32 = 655;
const SKIP_ADD: i32 = 256;
/// The light the fog scatters: the sky's ambient, a part of the direct light, the moss light
/// on the ground below, and the glows near it (from the bloom), sRGB.
const DIRECT: f32 = 0.25;
const MOSS: [f32; 3] = [14.0, 46.0, 24.0];
const GARDEN_GLOW: [f32; 3] = [3.0, 5.5, 6.0];
const GLOWS: f32 = 1.4;
/// The bloom's share in the frame, and the shafts', at full strength.
const BLOOM: f32 = 0.5;
const SHAFT: f32 = 0.55;
/// Fog's colour is never brighter than this luma, by night; by day, the sky's ceiling.
const NIGHT_CEILING: f32 = 0.06;

/// One cell of the ground grid: its surface height, its share of pooled fog, its moss light.
#[derive(Clone, Copy, Default)]
struct Cell {
    surface: f32,
    pool: f32,
    moss: f32,
}

/// The fog's fixed tables, and how far the wind has carried it, metres.
struct Field {
    /// Surface, pool and moss a cell, packed for one bilinear lookup.
    grid: Vec<[f32; 3]>,
    noise: Vec<f32>,
    offset: [f32; 2],
}

pub struct Fog {
    field: Field,
    /// When the wind's carrying was last worked out.
    last: Option<f64>,
    width: usize,
    height: usize,
    /// At quarter resolution, in fixed point for the compose pass: the light added (the fog's,
    /// premultiplied, with the bloom's and the shafts') in 256ths of a level, then the veil in
    /// 65536ths.
    fixed: Vec<[i32; 4]>,
    /// Per quarter-resolution row, whether anything in it changes the frame.
    busy: Vec<bool>,
    /// The frame's peak, as the blend's integer luma reads it.
    cap: i32,
}

impl Fog {
    /// The fog over `ground`, pooling round the `plants` (where each stands, x and z).
    pub fn new(seed: u64, ground: &Ground, plants: impl Iterator<Item = [f32; 2]>) -> Self {
        let mut rng = Rng::new(seed ^ 0x6a09_e667);
        let mut fft = Fft2::new(N);
        let (noise, _) = spectral_pair(&mut fft, 2.6, &mut rng);
        let mut grid = vec![Cell::default(); GRID * GRID];
        for j in 0..GRID {
            for i in 0..GRID {
                let (x, z) = (i as f32 * CELL - HALF, j as f32 * CELL - HALF);
                let surface = ground.surface(x, z);
                // A hollow: lower than the ring round it, four metres out.
                let ring = (0..8)
                    .map(|k| {
                        let a = k as f32 * std::f32::consts::TAU / 8.0;
                        ground.surface(x + 4.0 * a.cos(), z + 4.0 * a.sin())
                    })
                    .sum::<f32>()
                    / 8.0;
                let hollow = ((ring - surface) / HOLLOW_DEPTH).clamp(0.0, 1.0);
                grid[j * GRID + i] = Cell {
                    surface,
                    pool: hollow,
                    moss: ground.glow_at(x, z),
                };
            }
        }
        // Among the plants: each adds to the pools round it.
        for p in plants {
            let (ci, cj) = ((p[0] + HALF) / CELL, (p[1] + HALF) / CELL);
            for j in (cj - 3.0).max(0.0) as usize..((cj + 4.0) as usize).min(GRID) {
                for i in (ci - 3.0).max(0.0) as usize..((ci + 4.0) as usize).min(GRID) {
                    let (dx, dz) = (i as f32 - ci, j as f32 - cj);
                    let near = (-(dx * dx + dz * dz) * CELL * CELL / 4.0).exp();
                    let cell = &mut grid[j * GRID + i];
                    cell.pool = (cell.pool + PLANTS * near).min(1.5);
                }
            }
        }
        // The noise as the density's factor: about 1, from 0.1 to 2.
        let noise = noise
            .iter()
            .map(|n| (1.0 + 0.55 * n).clamp(0.1, 2.0))
            .collect();
        let grid = grid.iter().map(|c| [c.surface, c.pool, c.moss]).collect();
        Self {
            field: Field {
                grid,
                noise,
                offset: [0.0; 2],
            },
            last: None,
            width: 0,
            height: 0,
            fixed: Vec::new(),
            busy: Vec::new(),
            cap: 0,
        }
    }

    /// Carries the fog on the wind to `time`.
    pub fn advance(&mut self, time: f64, wind: &Wind) {
        let dt = self.last.map_or(0.0, |t| (time - t).clamp(0.0, 0.25)) as f32;
        self.last = Some(time);
        let v = wind.drift(0.0, 0.0);
        // Fog drifts slower than the motes: it is low, among the stems.
        let o = &mut self.field.offset;
        o[0] = (o[0] + 0.5 * v[0] * dt).rem_euclid(TILE);
        o[1] = (o[1] + 0.5 * v[1] * dt).rem_euclid(TILE);
    }

    fn fit(&mut self, w: usize, h: usize) {
        if (w, h) != (self.width, self.height) {
            (self.width, self.height) = (w, h);
            self.fixed = vec![[0; 4]; w * h];
            self.busy = vec![false; h];
        }
    }

    /// The fog's veil and light, and the bloom and shafts to add, at quarter resolution. With
    /// `parity`, only the rows of that parity are marched this frame; the others keep the last
    /// frame's, which a slow, soft fog does not show.
    pub fn render(
        &mut self,
        (buffers, view, light): (&Buffers, &View, &Light),
        (bloom, shafts): (&Bloom, &Shafts),
        ground: &Ground,
        parity: Option<usize>,
        pool: &Pool,
    ) {
        let (w, h) = (bloom.width, bloom.height);
        self.fit(w, h);
        let emit = lights::share(light.altitude);
        // By day the faerie fog keeps to the hollows, thinly; the weather's fog is always in.
        // The pools gather as the dark comes on, and by day only in the weather's fog, which
        // thickens them too; the haze already veils the distance.
        let pooled = POOLED * (emit + light.fog).min(1.0) * (1.0 + WEATHER_POOLS * light.fog);
        // The fog's own faint light by night, from all the glows of the garden round it, under
        // the moon's and the sky's.
        let ambient: [f32; 3] = std::array::from_fn(|c| {
            light.ambient[c] + DIRECT * light.direct[c] + GARDEN_GLOW[c] * emit
        });
        let ceiling = NIGHT_CEILING + (light.peak.min(0.3) - NIGHT_CEILING) * (1.0 - emit);
        let eye = view.eye;
        let eye_ground = ground.surface(eye[0], eye[2]);
        let far_ground = eye_ground;
        let (hw, hh) = (buffers.fb.width, buffers.fb.height);
        let depth = &buffers.depth;
        let shaft_on = shafts.strength > 0.0;
        let field = &self.field;
        // By day in clear air there is no faerie fog to march, only any glow to carry.
        let marching = pooled > 0.0;
        rows_dealt1(&mut self.fixed, w, 2, pool, &|first, fixed| {
            for (r, frow) in fixed.chunks_mut(w).enumerate() {
                let y = first + r;
                if parity.is_some_and(|p| y & 1 != p) {
                    continue;
                }
                let fy = (y * DIV + DIV / 2).min(hh - 1);
                let rise = view.rise(fy as f32 + 0.5);
                for (x, f) in frow.iter_mut().enumerate() {
                    let fx = (x * DIV + DIV / 2).min(hw - 1);
                    let across = view.across(fx as f32 + 0.5);
                    let d = depth[fy * hw + fx];
                    let i = y * w + x;
                    let glow = bloom.glow[i];
                    // March out to what the ray meets, and not above the fog's top.
                    let mut far = d.min(FAR);
                    if rise > 1e-4 {
                        far = far.min((eye_ground + TOP - eye[1]) / rise);
                    }
                    let fogged = marching && far > 0.05;
                    // Nothing to march, nothing glowing, no shafts: nothing here.
                    if !fogged && !shaft_on && glow == [0.0; 3] {
                        *f = [0; 4];
                        continue;
                    }
                    let mut extra = glow.map(|c| c * BLOOM);
                    let (mut light_in, mut through) = ([0.0f32; 3], 1.0f32);
                    if fogged {
                        let dir = [
                            view.forward[0] + view.right[0] * across,
                            rise,
                            view.forward[2] + view.right[2] * across,
                        ];
                        let metres = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
                        // Closer together near the eye, where the fog's shape shows; fixed, so
                        // nothing crawls.
                        let mut before = 0.0f32;
                        for share in SPACING {
                            let edge = far * share;
                            let piece = edge - before;
                            let t = before + 0.5 * piece;
                            before = edge;
                            let p = [eye[0] + dir[0] * t, eye[1] + rise * t, eye[2] + dir[2] * t];
                            let cell = field.cell(far_ground, p[0], p[2]);
                            let above = (p[1] - cell[0]).max(0.0);
                            let rho = pooled
                                * cell[1]
                                * field.density(p[0], p[2])
                                * exp_neg(-above * (1.0 / SCALE_HEIGHT));
                            let tau = rho * piece * metres;
                            // 1 - e^-tau, near enough: thin fog is all this ever is.
                            let taken = tau / (1.0 + tau);
                            let moss = cell[2] * emit;
                            for c in 0..3 {
                                light_in[c] += through * taken * (ambient[c] + MOSS[c] * moss);
                            }
                            through *= 1.0 - taken;
                        }
                    }
                    let veil = 1.0 - through;
                    // The glows near light the fog round them.
                    let lit: [f32; 3] =
                        std::array::from_fn(|c| light_in[c] + veil * GLOWS * glow[c]);
                    let lit = cap_luma(lit, ceiling * veil.max(1e-3));
                    if shaft_on {
                        let s = shafts.at(x, y) * SHAFT * (veil + 0.5 * light.fog).min(1.0);
                        for (e, colour) in extra.iter_mut().zip(shafts.colour) {
                            *e += colour * s;
                        }
                    }
                    *f = [
                        ((lit[0] + extra[0]) * 256.0) as i32,
                        ((lit[1] + extra[1]) * 256.0) as i32,
                        ((lit[2] + extra[2]) * 256.0) as i32,
                        (veil * 65_536.0) as i32,
                    ];
                }
            }
        });
    }

    /// Readies the blend for this frame: notes the frame's peak, and which quarter-resolution
    /// rows change anything.
    pub fn settle(&mut self, light: &Light) {
        self.cap = (light.peak.min(0.33) * 65_280.0) as i32;
        let w = self.width.max(1);
        for (busy, row) in self.busy.iter_mut().zip(self.fixed.chunks(w)) {
            *busy = row.iter().any(active);
        }
    }

    /// Lays the fog over half-resolution row `y` of the frame and adds the bloom and shafts,
    /// under the frame's peak, in fixed point: each pixel between its four nearest
    /// quarter-resolution points. The row is deep (8.8 fixed point, whole 8-bit steps as it
    /// comes from the frame) and stays deep: nothing is rounded or dithered here, the finish
    /// does that once. [`Fog::settle`] first.
    pub fn blend(&self, y: usize, row: &mut [[u16; 4]]) {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 {
            return;
        }
        // The two quarter-resolution rows either side, mixed: an eighth-step weight of 1, 3,
        // 5 or 7 between them.
        let half = DIV / 2;
        let (y0, wy) = if y < half {
            (0, 0)
        } else {
            let q = y - half;
            ((q / DIV).min(h - 1), (2 * (q % DIV) + 1) as i32)
        };
        let y1 = (y0 + 1).min(h - 1);
        if !self.busy[y0] && !self.busy[y1] {
            return;
        }
        let (a, b) = (
            &self.fixed[y0 * w..(y0 + 1) * w],
            &self.fixed[y1 * w..(y1 + 1) * w],
        );
        blend_row(row, (a, b, wy), self.cap);
    }

    /// How much of what lies at half-resolution pixel `(x, y)` shows through the fog: 1 where
    /// there is none. For what is drawn over the frame after the fog is laid on.
    #[inline]
    pub fn keep(&self, x: usize, y: usize) -> f32 {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 {
            return 1.0;
        }
        let i = (y / DIV).min(h - 1) * w + (x / DIV).min(w - 1);
        1.0 - self.fixed[i][3].clamp(0, 65_536) as f32 / 65_536.0
    }

    /// The fog laid over the whole half-resolution buffer, as the frame's finish lays it row
    /// by row, rounded back to eight bits: for tests.
    #[cfg(test)]
    pub fn compose(&mut self, buffers: &mut Buffers, light: &Light, pool: &Pool) {
        self.settle(light);
        let hw = buffers.fb.width;
        let this = &*self;
        rows_dealt1(&mut buffers.fb.pixels, hw, DIV, pool, &|first, pixels| {
            let mut deep = vec![[0u16; 4]; hw];
            for (r, row) in pixels.chunks_mut(hw).enumerate() {
                super::finish::deepen(row, &mut deep);
                this.blend(first + r, &mut deep);
                // Rounded back to eight bits, for the tests to read.
                for (p, d) in row.iter_mut().zip(&deep) {
                    let c = |v: u16| (u32::from(v) + 128) >> 8;
                    *p = 0xff00_0000
                        | c(d[finish::RED]).min(255) << 16
                        | c(d[finish::GREEN]).min(255) << 8
                        | c(d[finish::BLUE]).min(255);
                }
            }
        });
    }

    /// The fog's veil over the frame, on average: for tests and the report.
    pub fn mean_veil(&self) -> f32 {
        let total: f32 = self.fixed.iter().map(|f| f[3] as f32 / 65_536.0).sum();
        total / self.fixed.len().max(1) as f32
    }
}

impl Field {
    /// The ground grid at (x, z), bilinear: surface, pool, moss. Outside it, the eye's
    /// ground with no pools.
    #[inline]
    fn cell(&self, ground_far: f32, x: f32, z: f32) -> [f32; 3] {
        let (gx, gz) = ((x + HALF) * (1.0 / CELL), (z + HALF) * (1.0 / CELL));
        if !(gx >= 0.0 && gz >= 0.0 && gx < (GRID - 1) as f32 && gz < (GRID - 1) as f32) {
            return [ground_far, 0.0, 0.0];
        }
        let (i, j) = (gx as usize, gz as usize);
        let (tx, tz) = (gx - i as f32, gz - j as f32);
        let k = j * GRID + i;
        let (a, b, c, d) = (
            self.grid[k],
            self.grid[k + 1],
            self.grid[k + GRID],
            self.grid[k + GRID + 1],
        );
        std::array::from_fn(|n| {
            let top = a[n] + (b[n] - a[n]) * tx;
            let bottom = c[n] + (d[n] - c[n]) * tx;
            top + (bottom - top) * tz
        })
    }

    /// The noise field at (x, z), carried by the wind: about 1 on average, 0.1 to 2.
    #[inline]
    fn density(&self, x: f32, z: f32) -> f32 {
        // Kept positive by a whole number of tiles, so truncation floors and a mask wraps.
        let lift = (N * 4096) as f32;
        let u = (x - self.offset[0]) * (N as f32 / TILE) + lift;
        let v = (z - self.offset[1]) * (N as f32 / TILE) + lift;
        let (iu, iv) = (u as u32, v as u32);
        let (tx, tz) = (u - iu as f32, v - iv as f32);
        let mask = N as u32 - 1;
        let (i0, i1) = ((iu & mask) as usize, ((iu + 1) & mask) as usize);
        let (j0, j1) = ((iv & mask) as usize * N, ((iv + 1) & mask) as usize * N);
        let n = &self.noise;
        let top = n[j0 + i0] + (n[j0 + i1] - n[j0 + i0]) * tx;
        let bottom = n[j1 + i0] + (n[j1 + i1] - n[j1 + i0]) * tx;
        top + (bottom - top) * tz
    }
}

/// e^x for x <= 0, to a part in a few thousand: no libm call in the march.
#[inline]
fn exp_neg(x: f32) -> f32 {
    let t = x.max(-80.0) * std::f32::consts::LOG2_E;
    let i = t.floor();
    let f = t - i;
    let p = 1.0 + f * (std::f32::consts::LN_2 + f * (0.240_226_5 + f * 0.055_504_1));
    f32::from_bits(((i as i32 + 127) as u32) << 23) * p
}

/// What the blend leaves alone: no visible change after the dither.
#[inline]
fn active(l: &[i32; 4]) -> bool {
    l[3] > SKIP_VEIL || l[0] + l[1] + l[2] > SKIP_ADD
}

/// Lays one deep half-resolution row under the fog and glow between two quarter-resolution
/// rows `a` and `b` (light added and veil, fixed point), `wy` eighths of the way to `b`: each
/// pixel between its two nearest points along, under the peak `cap` (integer luma). Spans of
/// DIV pixels between two points that change nothing visible are skipped whole.
fn blend_row(row: &mut [[u16; 4]], (a, b, wy): (&[[i32; 4]], &[[i32; 4]], i32), cap: i32) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        // SAFETY: the processor has SSE4.1.
        unsafe { blend_row_sse(row, (a, b, wy), cap) };
        return;
    }
    blend_cells(row, (a, b, wy), cap, span_scalar);
}

/// [`blend_row`] compiled for SSE4.1, its spans inlined.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn blend_row_sse(
    row: &mut [[u16; 4]],
    (a, b, wy): (&[[i32; 4]], &[[i32; 4]], i32),
    cap: i32,
) {
    blend_cells(row, (a, b, wy), cap, |pixels, l, cap| {
        // SAFETY: as the caller's.
        unsafe { span_sse(pixels, l, cap) }
    });
}

/// [`blend_row`]'s walk over the quarter-resolution points, each span of pixels laid by `span`.
#[inline(always)]
fn blend_cells(
    row: &mut [[u16; 4]],
    (a, b, wy): (&[[i32; 4]], &[[i32; 4]], i32),
    cap: i32,
    span: impl Fn(&mut [[u16; 4]], ([i32; 4], [i32; 4]), Option<i32>),
) {
    let hw = row.len();
    let last = a.len() - 1;
    let half = DIV / 2;
    let down = |x: usize| -> [i32; 4] {
        std::array::from_fn(|c| (a[x][c] * (8 - wy) + b[x][c] * wy) >> 3)
    };
    let mut left = down(0);
    if active(&left) {
        for p in &mut row[..half.min(hw)] {
            blend_pixel(p, left, cap);
        }
    }
    for x0 in 0..=last {
        let right = if x0 == last { left } else { down(x0 + 1) };
        let (l0, l1) = (left, right);
        left = right;
        if !active(&l0) && !active(&l1) {
            continue;
        }
        let first = x0 * DIV + half;
        let capped = !under_cap(&l0, cap) || !under_cap(&l1, cap);
        if first < hw {
            let end = (first + DIV).min(hw);
            let l1 = if x0 == last { l0 } else { l1 };
            span(&mut row[first..end], (l0, l1), capped.then_some(cap));
        }
    }
}

/// Whether light added and veil `l` can never lift a pixel past `cap`, nor past its own luma
/// where that is higher, whatever the pixel: the light added is under the veil's share of the
/// cap by more than the roundings and a step's dither can make up, here or anywhere between
/// two such points.
#[inline]
fn under_cap(l: &[i32; 4], cap: i32) -> bool {
    // In the blend's integer luma: the light added, a step's most and the mix's floors.
    let added = i64::from(77 * l[0] + 150 * l[1] + 29 * l[2]) + 255 * 256 + 128;
    added * 256 <= i64::from(l[3].clamp(0, 65_536)) * i64::from(cap)
}

/// A span of up to DIV pixels under the light and veil eased from `l0` to `l1` along it,
/// under `cap` if the cap may bite ([`blend_pixel`]), else as [`blend_free`]. The SSE4.1
/// spans lay the same values.
fn span_scalar(pixels: &mut [[u16; 4]], (l0, l1): ([i32; 4], [i32; 4]), cap: Option<i32>) {
    for (q, p) in pixels.iter_mut().enumerate() {
        let wq = (2 * q + 1) as i32;
        let l = std::array::from_fn(|c| (l0[c] * (8 - wq) + l1[c] * wq) >> 3);
        match cap {
            Some(cap) => blend_pixel(p, l, cap),
            None => blend_free(p, l),
        }
    }
}

/// [`span_scalar`] in SSE4.1, four pixels at once, a lane each, a register a channel: a span
/// short of four is left to the plain one, as is any pixel the cap does bite on. The ease
/// `(l0 (8 - w) + l1 w) >> 3` is `l0 + ((l1 - l0) w >> 3)` exactly, as 8 l0 is whole eighths.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn span_sse(pixels: &mut [[u16; 4]], (l0, l1): ([i32; 4], [i32; 4]), cap: Option<i32>) {
    use std::arch::x86_64::*;
    if pixels.len() < 4 {
        span_scalar(pixels, (l0, l1), cap);
        return;
    }
    let w = _mm_setr_epi32(1, 3, 5, 7);
    let ease = |c: usize| {
        _mm_add_epi32(
            _mm_set1_epi32(l0[c]),
            _mm_srai_epi32::<3>(_mm_mullo_epi32(_mm_set1_epi32(l1[c] - l0[c]), w)),
        )
    };
    let veil = _mm_min_epi32(
        _mm_max_epi32(ease(3), _mm_setzero_si128()),
        _mm_set1_epi32(65_536),
    );
    let keep = _mm_sub_epi32(_mm_set1_epi32(65_536), veil);
    // What was there, whole 8-bit steps: a lane a pixel, a register a channel.
    let was = |c: usize| {
        _mm_setr_epi32(
            i32::from(pixels[0][c] >> 8),
            i32::from(pixels[1][c] >> 8),
            i32::from(pixels[2][c] >> 8),
            i32::from(pixels[3][c] >> 8),
        )
    };
    let (wr, wg, wb) = (was(finish::RED), was(finish::GREEN), was(finish::BLUE));
    let zero = _mm_setzero_si128();
    let channel = |was: __m128i, c: usize| {
        let kept = _mm_srai_epi32::<8>(_mm_mullo_epi32(was, keep));
        _mm_max_epi32(_mm_add_epi32(kept, ease(c)), zero)
    };
    let (r, g, b) = (channel(wr, 0), channel(wg, 1), channel(wb, 2));
    let mut bitten = 0;
    if let Some(cap) = cap {
        let luma = |r, g, b| {
            _mm_add_epi32(
                _mm_add_epi32(
                    _mm_mullo_epi32(r, _mm_set1_epi32(77)),
                    _mm_mullo_epi32(g, _mm_set1_epi32(150)),
                ),
                _mm_mullo_epi32(b, _mm_set1_epi32(29)),
            )
        };
        let limit = _mm_slli_epi32::<8>(_mm_max_epi32(_mm_set1_epi32(cap), luma(wr, wg, wb)));
        bitten = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(luma(r, g, b), limit)));
    }
    let top = _mm_set1_epi32(finish::TOP);
    let mut lit = [[0i32; 4]; 3];
    // SAFETY: four lanes into four values, a channel each.
    unsafe {
        _mm_storeu_si128(lit[0].as_mut_ptr().cast(), _mm_min_epi32(r, top));
        _mm_storeu_si128(lit[1].as_mut_ptr().cast(), _mm_min_epi32(g, top));
        _mm_storeu_si128(lit[2].as_mut_ptr().cast(), _mm_min_epi32(b, top));
    }
    for (q, p) in pixels.iter_mut().enumerate().take(4) {
        if bitten & (1 << q) != 0 {
            let wq = (2 * q + 1) as i32;
            let l = std::array::from_fn(|c| (l0[c] * (8 - wq) + l1[c] * wq) >> 3);
            blend_pixel(p, l, cap.unwrap_or(0));
        } else {
            p[finish::RED] = lit[0][q] as u16;
            p[finish::GREEN] = lit[1][q] as u16;
            p[finish::BLUE] = lit[2][q] as u16;
        }
    }
}

/// [`blend_pixel`] where [`under_cap`] says the cap cannot bite.
#[inline(always)]
fn blend_free(p: &mut [u16; 4], l: [i32; 4]) {
    let keep = 65_536 - l[3].clamp(0, 65_536);
    for (c, at) in [finish::RED, finish::GREEN, finish::BLUE]
        .into_iter()
        .enumerate()
    {
        let was = i32::from(p[at] >> 8);
        p[at] = (((was * keep) >> 8) + l[c]).clamp(0, finish::TOP) as u16;
    }
}

/// One deep pixel under light added and veil `l` (fixed point), under `cap`: its luma no
/// higher than the cap, or its own if that was higher.
#[inline(always)]
fn blend_pixel(p: &mut [u16; 4], l: [i32; 4], cap: i32) {
    let (wr, wg, wb) = (
        i32::from(p[finish::RED] >> 8),
        i32::from(p[finish::GREEN] >> 8),
        i32::from(p[finish::BLUE] >> 8),
    );
    let keep = 65_536 - l[3].clamp(0, 65_536);
    let mut out: [i64; 3] =
        std::array::from_fn(|c| i64::from((([wr, wg, wb][c] * keep) >> 8) + l[c]).max(0));
    let lum = 77 * out[0] + 150 * out[1] + 29 * out[2];
    let limit = 256 * i64::from(cap.max(77 * wr + 150 * wg + 29 * wb));
    if lum > limit {
        out = out.map(|v| v * limit / lum);
    }
    let top = i64::from(finish::TOP);
    p[finish::RED] = out[0].min(top) as u16;
    p[finish::GREEN] = out[1].min(top) as u16;
    p[finish::BLUE] = out[2].min(top) as u16;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{camera::Drift, sky, weather::Reading};

    /// A night frame at ground level: dark ground below the middle at `depth` metres, the sky
    /// above, and a glow (teal) on the ground left of the middle.
    fn frame(light: &Light, plants: &[[f32; 2]]) -> (Buffers, Fog, Bloom, f32) {
        lit_frame(light, plants, (0xff08_0a08, 0xff10_8070))
    }

    /// As [`frame`], with the ground and the glow on it of the colours given.
    fn lit_frame(
        light: &Light,
        plants: &[[f32; 2]],
        (earth, lamp): (u32, u32),
    ) -> (Buffers, Fog, Bloom, f32) {
        let ground = Ground::new(5);
        let drift = Drift::along(5, f64::from(ground.contour_bearing()));
        let pose = drift.pose(41.0, |x, z| ground.land(x, z));
        let mut buffers = Buffers::new();
        buffers.fit(480, 270);
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if y < h / 2 {
                    buffers.fb.pixels[i] = 0xff06_0810;
                    buffers.depth[i] = f32::INFINITY;
                } else {
                    let glow = (28..40).contains(&x) && (88..100).contains(&y);
                    buffers.fb.pixels[i] = if glow { lamp } else { earth };
                    buffers.depth[i] = 3.0 + 400.0 / (y - h / 2 + 4) as f32;
                }
            }
        }
        let before = mean_luma(&buffers);
        let view = View::new(&pose, w, h);
        let pool = Pool::new(2);
        let mut bloom = Bloom::new();
        bloom.gather(&buffers, (light, false), None, &pool);
        let mut shafts = Shafts::new();
        shafts.render((&view, light), 0.0, &bloom, None, &pool);
        let mut fog = Fog::new(5, &ground, plants.iter().copied());
        fog.render(
            (&buffers, &view, light),
            (&bloom, &shafts),
            &ground,
            None,
            &pool,
        );
        fog.compose(&mut buffers, light, &pool);
        (buffers, fog, bloom, before)
    }

    /// As [`lit_frame`], but the fog only marched, not yet laid on.
    fn marched(light: &Light) -> (Buffers, Fog) {
        let (mut buffers, _, _, _) = lit_frame(light, &[], (0xff08_0a08, 0xff10_8070));
        // The same frame again, before the fog: march it, and leave the laying on to the test.
        let ground = Ground::new(5);
        let drift = Drift::along(5, f64::from(ground.contour_bearing()));
        let pose = drift.pose(41.0, |x, z| ground.land(x, z));
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        let view = View::new(&pose, w, h);
        let pool = Pool::new(2);
        let mut bloom = Bloom::new();
        bloom.gather(&buffers, (light, false), None, &pool);
        let mut shafts = Shafts::new();
        shafts.render((&view, light), 0.0, &bloom, None, &pool);
        let mut fog = Fog::new(5, &ground, std::iter::empty());
        fog.render(
            (&buffers, &view, light),
            (&bloom, &shafts),
            &ground,
            None,
            &pool,
        );
        buffers.fb.pixels.iter_mut().enumerate().for_each(|(i, p)| {
            *p ^= (i as u32).wrapping_mul(2_654_435_761) & 0x001f_1f1f;
        });
        (buffers, fog)
    }

    fn mean_luma(buffers: &Buffers) -> f32 {
        let px = &buffers.fb.pixels;
        px.iter().map(|&p| pixel_luma(p)).sum::<f32>() / px.len() as f32
    }

    fn pixel_luma(p: u32) -> f32 {
        let c = [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff].map(|v| v as f32);
        super::super::bloom::luma(c)
    }

    #[test]
    fn the_fog_pools_in_the_hollows() {
        let ground = Ground::new(5);
        let fog = Fog::new(5, &ground, std::iter::empty());
        // Cells by how far below the ring round them they lie.
        let mut cells: Vec<(f32, f32)> = (0..GRID * GRID)
            .map(|k| {
                let (x, z) = (
                    (k % GRID) as f32 * CELL - HALF,
                    (k / GRID) as f32 * CELL - HALF,
                );
                let ring = (0..8)
                    .map(|a| {
                        let a = a as f32 * std::f32::consts::FRAC_PI_4;
                        ground.surface(x + 4.0 * a.cos(), z + 4.0 * a.sin())
                    })
                    .sum::<f32>()
                    / 8.0;
                (ring - ground.surface(x, z), fog.field.grid[k][1])
            })
            .collect();
        cells.sort_by(|a, b| b.0.total_cmp(&a.0));
        let tenth = cells.len() / 10;
        let mean = |c: &[(f32, f32)]| c.iter().map(|c| c.1).sum::<f32>() / c.len() as f32;
        let (deep, high) = (mean(&cells[..tenth]), mean(&cells[cells.len() - tenth..]));
        assert!(deep > 0.3 && high < 0.05, "hollows {deep}, crests {high}");
        // And among the plants.
        let crowded = Fog::new(5, &ground, std::iter::once([0.0, 0.0]));
        let at = |f: &Fog| f.field.grid[(GRID / 2) * GRID + GRID / 2][1];
        assert!(at(&crowded) > at(&fog) + 0.4);
    }

    #[test]
    fn the_fog_drifts_with_the_wind_and_rests_in_a_calm() {
        let ground = Ground::new(5);
        let mut fog = Fog::new(5, &ground, std::iter::empty());
        let reading = Reading {
            wind_kmh: 20.0,
            gust_kmh: 20.0,
            wind_from: [1.0, 0.0],
            ..Reading::default()
        };
        let wind = Wind::new(&reading, 0.0);
        let v = wind.drift(0.0, 0.0);
        for k in 0..=40 {
            fog.advance(k as f64 * 0.1, &wind);
        }
        let o = fog.field.offset;
        let moved = [
            o[0] - if o[0] > TILE / 2.0 { TILE } else { 0.0 },
            o[1] - if o[1] > TILE / 2.0 { TILE } else { 0.0 },
        ];
        // Half the wind's drift, for four seconds, its way.
        let want = [2.0 * v[0], 2.0 * v[1]];
        assert!(want[0].hypot(want[1]) > 0.5);
        assert!(
            (moved[0] - want[0]).abs() < 0.01 && (moved[1] - want[1]).abs() < 0.01,
            "{moved:?} {want:?}"
        );
        let mut calm = Fog::new(5, &ground, std::iter::empty());
        for k in 0..=40 {
            calm.advance(k as f64 * 0.1, &Wind::still());
        }
        assert_eq!(calm.field.offset, [0.0, 0.0]);
    }

    #[test]
    fn by_night_the_fog_lifts_the_ground_softly_and_never_past_the_cap() {
        let light = sky::light(-25.0, 30.0);
        let (buffers, fog, _, before) = frame(&light, &[]);
        assert!(fog.mean_veil() > 0.01, "veil {}", fog.mean_veil());
        let after = mean_luma(&buffers);
        assert!(after > before, "{after} <= {before}");
        // Soft: the night stays night.
        assert!(after < before + 0.004, "{after} vs {before}");
        // Nothing but the glow itself past the night's peak.
        let w = buffers.fb.width;
        let cap = light.peak.min(0.33);
        let most = buffers
            .fb
            .pixels
            .iter()
            .enumerate()
            .filter(|(i, _)| !((28..40).contains(&(i % w)) && (88..100).contains(&(i / w))))
            .map(|(_, &p)| pixel_luma(p))
            .fold(0.0, f32::max);
        assert!(most <= cap + 1.5 / 255.0, "{most} over {cap}");
        // No grey sheet: away from the glow the fogged ground stays dark.
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        let ground = (h / 2..h).flat_map(|y| (w / 2..w).map(move |x| y * w + x));
        let brightest = ground
            .map(|i| pixel_luma(buffers.fb.pixels[i]))
            .fold(0.0, f32::max);
        assert!(brightest < 0.058, "{brightest}");
    }

    #[test]
    fn the_glow_and_fog_never_lift_a_pixel_past_the_cap() {
        // Ground just under the night's peak, round a lamp far past it: the bloom spreads onto
        // the ground, which the cap holds; the lamp keeps its own light.
        let light = sky::light(-25.0, 30.0);
        let cap = light.peak.min(0.33);
        let grey = ((cap - 0.008) * 255.0) as u32;
        let earth = 0xff00_0000 | (grey << 16) | (grey << 8) | grey;
        let (buffers, _, bloom, _) = lit_frame(&light, &[], (earth, 0xff60_f0e0));
        assert!(bloom.glow.iter().any(|g| g[1] > 10.0));
        let w = buffers.fb.width;
        let mut lifted = false;
        for (i, &p) in buffers.fb.pixels.iter().enumerate() {
            let (x, y) = (i % w, i / w);
            if y >= buffers.fb.height / 2 && !((28..40).contains(&x) && (88..100).contains(&y)) {
                let l = pixel_luma(p);
                assert!(l <= cap + 1.5 / 255.0, "{l} over {cap} at {x},{y}");
                lifted |= l > cap - 0.002;
            }
        }
        assert!(lifted, "the bloom never reached the cap");
    }

    #[test]
    fn the_weather_s_fog_thickens_it() {
        let clear = sky::light(-25.0, 30.0);
        let misty = Light { fog: 0.3, ..clear };
        let (_, a, _, _) = frame(&clear, &[]);
        let (_, b, _, _) = frame(&misty, &[]);
        assert!(
            b.mean_veil() > 1.2 * a.mean_veil(),
            "{} vs {}",
            b.mean_veil(),
            a.mean_veil()
        );
    }

    #[test]
    fn the_fog_takes_the_colour_of_the_glows_near_it() {
        let light = sky::light(-25.0, 30.0);
        let (_, fog, bloom, _) = frame(&light, &[]);
        assert!(bloom.glow.iter().any(|g| g[1] > 1.0));
        // Next to the glow (quarter-resolution 7..10, 22..25), the fog's light leans to its
        // teal, more than out in the dark.
        // The fog's own light: what is added less the bloom's share.
        let tint = |x: usize, y: usize| {
            let i = y * fog.width + x;
            let (f, g) = (fog.fixed[i], bloom.glow[i]);
            let own = |c: usize| f[c] as f32 - BLOOM * g[c] * 256.0;
            (own(1) + own(2)) / (2.0 * own(0)).max(1.0)
        };
        let near = tint(11, 23);
        let far = tint(50, 23);
        assert!(near > far + 0.3, "near {near}, far {far}");
    }

    #[test]
    fn by_day_in_clear_air_there_is_no_fog() {
        let light = sky::light(40.0, 30.0);
        let (buffers, fog, _, before) = frame(&light, &[]);
        assert_eq!(fog.mean_veil(), 0.0);
        assert!((mean_luma(&buffers) - before).abs() < 0.002);
    }

    #[test]
    fn the_fog_laid_on_in_the_finish_is_the_fog_laid_over_the_frame() {
        let light = sky::light(-25.0, 30.0);
        let (buffers, mut fog) = marched(&light);
        assert!(fog.mean_veil() > 0.01);
        fog.settle(&light);
        let (hw, hh) = (buffers.fb.width, buffers.fb.height);
        let (width, height) = (hw * 2, hh * 2 - 1);
        let noise = finish::blue_noise();
        // Laid over the frame row by row, deep, then each canvas row packed from it.
        let mut want = vec![0u8; width * height * 4];
        let mut deep = vec![[0u16; 4]; hw];
        for y in 0..hh {
            finish::deepen(&buffers.fb.pixels[y * hw..(y + 1) * hw], &mut deep);
            fog.blend(y, &mut deep);
            for k in 0..2 {
                let at = (2 * y + k) * width * 4;
                if let Some(out) = want.get_mut(at..at + width * 4) {
                    finish::pack_row(&deep, noise, 2 * y + k, out);
                }
            }
        }
        // Laid on in the finish, on three threads.
        let mut got = vec![0u8; width * height * 4];
        let mut scratch = vec![[0u16; 4]; crate::garden::render::MOST_FINISH * hw];
        let this = &fog;
        crate::garden::render::finish_frame::<u8, u8>(
            (&buffers.fb, &mut got),
            (width, height),
            &Pool::new(3),
            (&mut [], &mut [], 0),
            (&finish::Grade::identity(), noise, &mut scratch),
            &|y, _, row, deep, _| {
                finish::deepen(row, deep);
                this.blend(y, deep);
            },
        );
        assert!(got == want);
        let mut bare = vec![0u8; width * height * 4];
        crate::garden::render::upscale(&buffers.fb, &mut bare, width, height, &Pool::new(1));
        assert!(got != bare);
    }

    #[test]
    fn the_free_blend_agrees_wherever_the_cap_cannot_bite() {
        let mut rng = crate::skyfall::noise::Rng::new(7);
        let mut free = 0;
        for _ in 0..200_000 {
            let veil = rng.below(65_537) as i32;
            let most = 1 + rng.below(80 * 256);
            let l = [
                rng.below(most) as i32,
                rng.below(most) as i32,
                rng.below(most) as i32,
                veil,
            ];
            let cap = (rng.range(0.1, 0.33) * 65_280.0) as i32;
            let pixel = [0; 4].map(|_: u16| (rng.below(256) << 8) as u16);
            if under_cap(&l, cap) {
                free += 1;
                let (mut a, mut b) = (pixel, pixel);
                blend_pixel(&mut a, l, cap);
                blend_free(&mut b, l);
                assert_eq!(a, b, "{l:?} cap {cap} pixel {pixel:?}");
            }
        }
        assert!(free > 20_000, "only {free} cases free of the cap");
    }

    #[test]
    fn the_cap_holds_a_lifted_pixel_to_the_peak_and_leaves_a_brighter_one_its_own() {
        let cap = (0.2 * 65_280.0) as i32;
        let luma = |p: [u16; 4]| {
            (77 * i64::from(p[finish::RED])
                + 150 * i64::from(p[finish::GREEN])
                + 29 * i64::from(p[finish::BLUE])) as f32
                / (256.0 * 65_280.0)
        };
        // Dark ground under a lot of light: lifted to the cap and no further, deep.
        let mut p = [10 << 8, 12 << 8, 14 << 8, 0];
        blend_pixel(&mut p, [40_000, 40_000, 40_000, 0], cap);
        assert!((luma(p) - 0.2).abs() < 0.001, "{}", luma(p));
        // A pixel already past the cap keeps its own light, however much is added.
        let mut q = [120 << 8, 120 << 8, 120 << 8, 0];
        blend_pixel(&mut q, [40_000, 40_000, 40_000, 0], cap);
        assert!((luma(q) - 120.0 / 255.0).abs() < 0.002, "{}", luma(q));
    }

    #[test]
    fn the_blend_runs_smoothly_between_the_quarter_resolution_points() {
        // A ramp of light along the quarter-resolution rows, four levels a point, no veil:
        // a black row comes out on the ramp, each pixel between its two nearest points.
        let ground = Ground::new(5);
        let mut fog = Fog::new(5, &ground, std::iter::empty());
        let (w, h) = (40, 6);
        fog.fit(w, h);
        for (i, f) in fog.fixed.iter_mut().enumerate() {
            *f = [((i % w) * 4 * 256) as i32, 0, 0, 0];
        }
        fog.settle(&sky::light(-25.0, 30.0));
        let mut row = vec![[0u16; 4]; w * DIV];
        fog.blend(9, &mut row);
        for (x, p) in row.iter().enumerate().take((w - 2) * DIV).skip(DIV) {
            let want = 4.0 * ((x as f32 + 0.5) / DIV as f32 - 0.5);
            let red = f32::from(p[finish::RED]) / 256.0;
            assert!((red - want).abs() <= 0.5, "{x}: {red} against {want}");
        }
    }

    #[test]
    fn what_shows_through_the_fog_is_what_its_veil_leaves() {
        let ground = Ground::new(5);
        let mut fog = Fog::new(5, &ground, std::iter::empty());
        assert_eq!(fog.keep(3, 3), 1.0);
        let (w, h) = (20, 10);
        fog.fit(w, h);
        // A half veil over one quarter-resolution cell: the half-resolution pixels in it.
        fog.fixed[3 * w + 5] = [0, 0, 0, 32_768];
        assert_eq!(fog.keep(5 * DIV, 3 * DIV), 0.5);
        assert_eq!(fog.keep(5 * DIV + DIV - 1, 3 * DIV + DIV - 1), 0.5);
        assert_eq!(fog.keep(6 * DIV, 3 * DIV), 1.0);
        assert_eq!(fog.keep(5 * DIV, 2 * DIV), 1.0);
        // Off the edge, the nearest cell.
        assert_eq!(fog.keep(10_000, 10_000), 1.0);
    }

    #[test]
    fn the_fast_blend_lays_the_same_values_as_the_plain_one() {
        let mut rng = Rng::new(9);
        let qw = 13;
        for k in 0..600 {
            // Light added and veil, some cells clear, some past the cap, some faint.
            let light = |rng: &mut Rng| -> [i32; 4] {
                let scale = [0.0, 3_000.0, 70_000.0][rng.below(3)];
                let add = |rng: &mut Rng| (rng.unit() * scale) as i32 - 200;
                [
                    add(rng),
                    add(rng),
                    add(rng),
                    (rng.unit() * 72_000.0) as i32 - 3_000,
                ]
            };
            let a: Vec<[i32; 4]> = (0..qw).map(|_| light(&mut rng)).collect();
            let b: Vec<[i32; 4]> = (0..qw).map(|_| light(&mut rng)).collect();
            let wy = (2 * (k % 4) + 1) as i32;
            // Rows ending part-way through a span, and caps low and high.
            let width = qw * DIV - k % 3;
            let pixels: Vec<[u16; 4]> = (0..width)
                .map(|_| [0; 4].map(|_: u16| (rng.below(256) << 8) as u16))
                .collect();
            let cap = [20_000, 50_000, 200_000][k % 3];
            let (mut fast, mut plain) = (pixels.clone(), pixels.clone());
            blend_row(&mut fast, (&a, &b, wy), cap);
            blend_cells(&mut plain, (&a, &b, wy), cap, span_scalar);
            assert_eq!(fast, plain, "row {k}");
        }
    }
}
#[cfg(test)]
mod probe {
    use super::*;
    #[test]
    #[ignore = "a probe: prints what laying the fog on a frame costs on one thread"]
    fn probe_blend_cost() {
        let (qw, qh) = (240, 135);
        let fixed: Vec<[i32; 4]> = (0..qw * qh)
            .map(|i| {
                [
                    3000 + (i % 7) as i32 * 300,
                    3500,
                    4200,
                    30_000 + (i % 13) as i32 * 900,
                ]
            })
            .collect();
        let mut row: Vec<[u16; 4]> = (0..960u16)
            .map(|x| [0x2000, 0x3000, 0x4000 + (x << 4), 0])
            .collect();
        for (cap, plain) in [
            (i32::MAX / 2, false),
            (60_000, false),
            (i32::MAX / 2, true),
            (60_000, true),
        ] {
            let t = std::time::Instant::now();
            for _ in 0..50 {
                for y in 0..540 {
                    let y0 = (y / 4).min(qh - 1);
                    let y1 = (y0 + 1).min(qh - 1);
                    let ab = (
                        &fixed[y0 * qw..(y0 + 1) * qw],
                        &fixed[y1 * qw..(y1 + 1) * qw],
                        3,
                    );
                    if plain {
                        blend_cells(&mut row, ab, cap, span_scalar);
                    } else {
                        blend_row(&mut row, ab, cap);
                    }
                }
            }
            eprintln!(
                "cap {cap} plain {plain}: {:.3} ms a frame",
                t.elapsed().as_secs_f64() * 1e3 / 50.0
            );
        }
    }
}
