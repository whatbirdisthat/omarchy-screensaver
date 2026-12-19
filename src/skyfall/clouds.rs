//! Three cloud layers, each a perspective plane overhead at its own altitude (a mode-7
//! ceiling): a high thin cirrus band, mid storm clouds, and a low dark rolling band near the
//! horizon. Some runs also have a fourth, a cirrocumulus deck: a mackerel sky of small cells in
//! rows, in patches, between the mid clouds and the cirrus. Their density comes from tileable FFT fields made once, morphed over time by a
//! slowly drifting domain warp, and shaded with meteor-background's dark and lit ramps.
//!
//! Layers are drawn at quarter resolution into premultiplied colour plus transmittance, and
//! the scene samples that bilinearly, so clouds stay soft.

use super::{
    camera::Projector,
    fb::costed_bands,
    fft::{Fft2, ring_pair, spectral_pair, stretched_pair},
    mood::Mood,
    noise::Rng,
    profile::BandClock,
    sky::{gradient, smoothstep},
};

const FIELD: usize = 256;
const WARP: usize = 64;
const RAMP_LUT: usize = 256;
/// Virga: rain shafts hanging from the low layer's base that evaporate before the sea. The
/// streak field is a square of `STREAK_W` texels, fine across and smooth down.
const STREAK_W: usize = FIELD;
const STREAK_H: usize = FIELD;
const STREAK_STRETCH: f32 = 10.0;
/// The tangent of elevation of the cloud base the shafts hang from.
const VIRGA_BASE: f32 = 0.09;
/// The most a shaft covers the sky behind it.
const VIRGA_OPACITY: f32 = 0.55;
/// It is faint: no more than this.
const VIRGA_MOST: f32 = 0.18;
/// Low-layer cover from which cloud starts to rain.
const VIRGA_RAINS: f32 = 0.2;
/// Streak texels down a shaft, from its base to the horizon.
const VIRGA_DOWN: f32 = 40.0;
/// How far a shaft's foot trails downwind of its top, in tangent of azimuth, at the horizon.
const VIRGA_SHEAR: f32 = 0.06;
/// Which places rain: cells of the low layer's field, this many texels across and along,
/// drifting with it; this share of them rain.
const VIRGA_CELL: (f32, f32) = (16.0, 16.0);
const VIRGA_RAINING: f32 = 0.4;
/// The forward-scattering asymmetry of the rain's light towards the sun.
const VIRGA_FORWARD: f32 = 0.55;
/// Virga is a volume: this many slices through each shaft, spread over this share of the cloud
/// base's distance either side, their densities summed and turned to cover by
/// 1 - exp(-VIRGA_DENSITY * sum); streak texels per plane unit at a slice's world position.
const VIRGA_SLICES: usize = 4;
const VIRGA_SPREAD: f32 = 0.35;
const VIRGA_DENSITY: f32 = 0.6;
const VIRGA_WORLD: f32 = 9.0;
/// Where on the mood's dark cloud ramp the rain's shadow sits.
const VIRGA_SLATE: f32 = 0.3;

/// One cloud layer's look and motion.
pub struct Layer {
    /// Height of the plane above the camera, in world units.
    pub altitude: f32,
    /// Field texels per world unit.
    pub scale: f32,
    /// Drift of the density field, in texels a second.
    pub wind: [f32; 2],
    /// Warp texels per world unit, the warp's drift in warp texels a second, and how far the
    /// warp pushes the density lookup, in field texels.
    pub warp_scale: f32,
    pub warp_drift: [f32; 2],
    pub warp_push: f32,
    /// Density maps to coverage through a smoothstep from `threshold - softness` to
    /// `threshold + softness`.
    pub threshold: f32,
    pub softness: f32,
    pub opacity: f32,
    /// How strongly the horizon glow lights the undersides, and the sun the facing edges.
    pub underlight: f32,
    pub edgelight: f32,
    /// The plane fades out toward the horizon between these tangents of elevation.
    pub fade: (f32, f32),
    /// And fades out upward between these, for a layer that is only a band.
    pub top: (f32, f32),
    /// Which field: each layer has its own spectrum.
    pub field: usize,
}

/// A top edge far above any view, for layers that are not bands. Finite, so the fade
/// arithmetic never meets infinity times zero.
const NO_TOP: (f32, f32) = (1.0e3, 2.0e3);

/// Low, mid and high, then the deck, which only some runs have. They are drawn front to back,
/// in `DRAW_ORDER` (the deck below the cirrus), so a dense near layer hides the rest.
pub const LAYERS: [Layer; 4] = [
    // Low, darker rolling band near the horizon.
    Layer {
        altitude: 0.6,
        scale: 9.0,
        wind: [0.24, 0.065],
        warp_scale: 0.9,
        warp_drift: [0.00065, -0.00045],
        warp_push: 6.3,
        threshold: 0.5,
        softness: 0.45,
        opacity: 0.85,
        underlight: 0.6,
        edgelight: 0.35,
        fade: (0.004, 0.018),
        top: (0.10, 0.17),
        field: 2,
    },
    // Mid storm clouds.
    Layer {
        altitude: 2.0,
        scale: 5.0,
        wind: [0.165, 0.0525],
        warp_scale: 0.35,
        warp_drift: [-0.0006, 0.000825],
        warp_push: 8.1,
        threshold: 0.55,
        softness: 0.45,
        opacity: 0.94,
        underlight: 1.0,
        edgelight: 0.8,
        fade: (0.012, 0.05),
        top: NO_TOP,
        field: 1,
    },
    // High thin cirrus.
    Layer {
        altitude: 6.0,
        scale: 2.6,
        wind: [0.09, -0.0225],
        warp_scale: 0.12,
        warp_drift: [0.00045, 0.0003],
        warp_push: 4.5,
        threshold: 0.7,
        softness: 0.4,
        opacity: 0.32,
        underlight: 0.5,
        edgelight: 0.5,
        fade: (0.04, 0.12),
        top: NO_TOP,
        field: 0,
    },
    // A cirrocumulus or altocumulus deck: small cells in rows along the shear, in patches.
    Layer {
        altitude: 4.0,
        scale: 24.0,
        wind: [0.5, 0.12],
        warp_scale: 0.25,
        warp_drift: [0.0003, -0.0002],
        warp_push: 3.0,
        threshold: 0.62,
        softness: 0.2,
        opacity: 0.6,
        underlight: 0.8,
        edgelight: 0.6,
        fade: (0.03, 0.1),
        top: NO_TOP,
        field: 3,
    },
];
/// The order layers are drawn in, nearest first.
const DRAW_ORDER: [usize; 4] = [0, 1, 3, 2];
/// Which layer is the deck, and the share of runs that have one (`SKYFALL_DECK=0` or `1`
/// decides it instead). Its cells come from a ring spectrum `DECK_CELL` texels across, rows
/// stretched `DECK_ROWS` along the field's y, in patches from a smooth field of slope
/// `DECK_PATCH_BETA`, cells showing from `DECK_PATCHES.0` of it to full at `DECK_PATCHES.1`.
pub const DECK: usize = 3;
const DECK_CHANCE: f32 = 0.4;
const DECK_SEED: u64 = 0x4445_434b;
const DECK_CELL: f32 = 6.0;
const DECK_ROWS: f32 = 1.6;
const DECK_PATCH_BETA: f32 = 3.6;
const DECK_PATCHES: (f32, f32) = (-0.2, 0.9);
/// The deck's empty-block table: blocks of this many texels, each holding the largest value
/// within this many blocks of it (a bilinear lookup at mip level 3 reaches 12 texels from
/// its point, under two blocks), used up to this mip level.
const DECK_BLOCK: usize = 8;
const DECK_DILATE: i64 = 2;
const DECK_SKIP_LOD: f32 = 3.0;
const DECK_BLOCKS: usize = FIELD / DECK_BLOCK;
/// The deck is looked up at every other quarter column (up to mip level `DECK_SKIP_LOD`,
/// and rows up to `DECK_HALF_MOST` lookups wide, a 5K frame's quarter width): its cells span
/// several quarter pixels, and odd columns take their neighbours' mean. With the empty-block
/// table it took the deck from 2.3 to 1.3 ms a frame on one thread (development box).
const DECK_HALF_MOST: usize = 720;
/// The spectral slope of each field, by `Layer::field`: the cirrus has the most fine detail.
const BETA: [f32; 3] = [2.4, 2.8, 3.0];

/// A field and its mip chain, each texel holding the value and its gradient (in level-0 texels).
struct Texture {
    levels: Vec<Level>,
}

struct Level {
    size: usize,
    /// This level's texels per level-0 texel.
    density: f32,
    /// Value and gradient, each times [`TEXEL_SCALE`].
    texels: Vec<[i16; 3]>,
}

/// Texel fixed point: steps of 1/4096 over ±8, enough for unit-variance fields and their
/// gradients, at half the bytes of f32.
const TEXEL_SCALE: f32 = 4096.0;

fn quantise(value: f32) -> i16 {
    (value * TEXEL_SCALE)
        .round()
        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
}

impl Texture {
    fn new(field: &[f32], size: usize) -> Self {
        let mut values = field.to_vec();
        let mut levels = Vec::new();
        let mut level_size = size;
        loop {
            levels.push(Level::new(&values, level_size, size / level_size));
            if level_size <= 4 {
                break;
            }
            let half = level_size / 2;
            values = (0..half * half)
                .map(|i| {
                    let (x, y) = (i % half * 2, i / half * 2);
                    let at = |dx: usize, dy: usize| values[(y + dy) * level_size + x + dx];
                    (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0
                })
                .collect();
            level_size = half;
        }
        Self { levels }
    }

    /// The two mip levels around `lod` and the blend between them. The blend only runs over
    /// the middle half of each octave, so most rows take one level, but it stays continuous.
    fn mip(&self, lod: f32) -> Mip<'_> {
        let lod = lod.clamp(0.0, (self.levels.len() - 1) as f32);
        let level = (lod as usize).min(self.levels.len() - 1);
        let next = (level + 1).min(self.levels.len() - 1);
        Mip {
            near: &self.levels[level],
            far: &self.levels[next],
            blend: smoothstep(0.25, 0.75, lod - level as f32),
        }
    }

    #[cfg(test)]
    fn sample_lod(&self, lod: f32, u: f32, v: f32) -> [f32; 3] {
        self.mip(lod).sample(u, v)
    }
}

/// Two adjacent mip levels and how far to blend from the near one to the far one.
struct Mip<'a> {
    near: &'a Level,
    far: &'a Level,
    blend: f32,
}

impl Mip<'_> {
    /// Trilinear at (u, v) in level-0 texels, wrapping.
    fn sample(&self, u: f32, v: f32) -> [f32; 3] {
        let a = self.near.sample(u, v);
        if self.blend <= 0.0 {
            return a;
        }
        let b = self.far.sample(u, v);
        if self.blend >= 1.0 {
            return b;
        }
        std::array::from_fn(|i| a[i] + (b[i] - a[i]) * self.blend)
    }
}

impl Level {
    fn new(values: &[f32], size: usize, texel: usize) -> Self {
        let mask = size - 1;
        let at = |x: usize, y: usize| values[(y & mask) * size + (x & mask)];
        let texels = (0..size * size)
            .map(|i| {
                let (x, y) = (i % size, i / size);
                // Central differences, per level-0 texel.
                let gx = (at(x + 1, y) - at(x + size - 1, y)) / (2.0 * texel as f32);
                let gy = (at(x, y + 1) - at(x, y + size - 1)) / (2.0 * texel as f32);
                [quantise(at(x, y)), quantise(gx), quantise(gy)]
            })
            .collect();
        Self {
            size,
            density: 1.0 / texel as f32,
            texels,
        }
    }

    /// Bilinear at (u, v) in level-0 texels, wrapping.
    fn sample(&self, u: f32, v: f32) -> [f32; 3] {
        let size = self.size;
        let (x, y) = (u * self.density - 0.5, v * self.density - 0.5);
        let mask = size as i32 - 1;
        let (ix, iy) = (fast_floor(x), fast_floor(y));
        let (tx, ty) = (x - ix as f32, y - iy as f32);
        let (x0, y0) = (ix & mask, iy & mask);
        let (x1, y1) = ((x0 + 1) & mask, (y0 + 1) & mask);
        let row0 = y0 as usize * size;
        let row1 = y1 as usize * size;
        let (a, b) = (
            self.texels[row0 + x0 as usize],
            self.texels[row0 + x1 as usize],
        );
        let (c, d) = (
            self.texels[row1 + x0 as usize],
            self.texels[row1 + x1 as usize],
        );
        std::array::from_fn(|i| {
            let (a, b, c, d) = (
                f32::from(a[i]),
                f32::from(b[i]),
                f32::from(c[i]),
                f32::from(d[i]),
            );
            let top = a + (b - a) * tx;
            let bottom = c + (d - c) * tx;
            (top + (bottom - top) * ty) * (1.0 / TEXEL_SCALE)
        })
    }
}

/// `x.floor() as i32` without a libm call on CPUs lacking SSE4.1. An exact negative integer
/// comes out one low, with a fraction of 1, which interpolates to the same value.
/// A well-mixed 32-bit hash of a cell.
fn cell_hash(i: i32, j: i32) -> u32 {
    let mut h = (i as u32).wrapping_mul(0x9e37_79b1) ^ (j as u32).wrapping_mul(0x85eb_ca77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

fn fast_floor(x: f32) -> i32 {
    let truncated = x as i32;
    truncated - i32::from(x < truncated as f32)
}

fn bilinear<const N: usize>(texels: &[[f32; N]], size: usize, x: f32, y: f32) -> [f32; N] {
    let mask = size as i32 - 1;
    let (ix, iy) = (fast_floor(x), fast_floor(y));
    let (tx, ty) = (x - ix as f32, y - iy as f32);
    let (x0, y0) = (ix & mask, iy & mask);
    let (x1, y1) = ((x0 + 1) & mask, (y0 + 1) & mask);
    let row0 = y0 as usize * size;
    let row1 = y1 as usize * size;
    let (a, b) = (texels[row0 + x0 as usize], texels[row0 + x1 as usize]);
    let (c, d) = (texels[row1 + x0 as usize], texels[row1 + x1 as usize]);
    std::array::from_fn(|i| {
        let top = a[i] + (b[i] - a[i]) * tx;
        let bottom = c[i] + (d[i] - c[i]) * tx;
        top + (bottom - top) * ty
    })
}

pub struct Clouds {
    textures: Vec<Texture>,
    warp: Vec<[f32; 2]>,
    /// The virga's streaks, `STREAK_W` x `STREAK_H`, as one-channel texels.
    streaks: Vec<[f32; 1]>,
    dark: Vec<[f32; 3]>,
    lit: Vec<[f32; 3]>,
    /// Whether this run has the cirrocumulus deck.
    pub deck: bool,
    /// The deck field's largest value round each `DECK_BLOCK`-texel block, over every block
    /// within `DECK_DILATE` of it: where it is under the deck's cover threshold, a lookup at mip
    /// level `DECK_SKIP_LOD` or finer can find no cloud, and the deck is skipped there.
    deck_max: Vec<f32>,
}

/// A meteor lighting the clouds as it passes through them: where it is, in kilometres from the
/// eye along the world's axes (east, up, north), how bright (0 to 1) and its colour (sRGB
/// values).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CloudLight {
    pub at: [f32; 3],
    pub power: f32,
    pub colour: [f32; 3],
}

/// Lights a frame's clouds can carry.
pub const MAX_LIGHTS: usize = 4;
/// A light reaches a layer this far (km) above or below it, and falls off along it as
/// exp(-d^2 / reach^2), `LIGHT_REACH` km (a power law's long tail lit 38% of a view), and not
/// at all past `LIGHT_SPAN` km, where it adds under a level. Lights draw with the interlace:
/// drawing every row while one was lit cost 1.2 ms a frame on the development box through an
/// ocean meteor's approach, against a soft glow a frame behind on alternate rows.
const LIGHT_BAND: f32 = 1.5;
const LIGHT_REACH: f32 = 1.3;
const LIGHT_SPAN: f32 = 3.5;

/// What a frame's cloud pass needs besides the clouds: the view on the quarter buffer, the
/// time, the sun's position there and its radius in quarter pixels, and the direction toward
/// the sun across the cloud planes.
pub struct CloudFrame {
    pub projector: Projector,
    /// Each layer's drift at this time, from [`Clouds::drift`].
    pub drift: [Drift; 4],
    pub sun: (f32, f32),
    pub sun_radius: f32,
    pub sun_heading: [f32; 2],
    /// Which sky rows to redraw; the rest keep what an earlier frame drew.
    pub rows: Rows,
    /// Which layers to draw, bit i for `LAYERS[i]`: all of them but when profiling one.
    pub layers: u8,
    /// How strongly virga shows (the mood's strength, or 0 for none), and how far its streaks
    /// have fallen, in streak texels, wrapped to the field.
    pub virga: f32,
    pub virga_fall: f32,
    /// Meteors lighting the clouds.
    pub lights: [Option<CloudLight>; MAX_LIGHTS],
    /// Each layer's cover threshold lowered by this much (more cloud), or raised for a
    /// negative value, clamped to `MAX_COVER_SHIFT` either way: for a sky with more or
    /// less cloud than skyfall's. Skyfall passes zeros.
    pub cover: [f32; 4],
}

/// The mip level [`Clouds::clear_toward`] looks up.
const CLEAR_LOD: f32 = 1.0;

/// The most a layer's cover threshold moves either way.
/// At the most negative, a clear sky.
pub const MAX_COVER_SHIFT: f32 = 2.0;

/// Quarter rows just above the horizon that every frame redraws, interlace or not: they read
/// the same float horizon as the sky, sun and terrain drawn with them, so the pitch can't leave
/// the horizon's clouds a few frames behind.
pub const HORIZON_REDRAW: usize = 8;

impl CloudFrame {
    /// Quarter rows above the horizon, out of `height`.
    pub fn sky_rows(&self, height: usize) -> usize {
        (self.projector.horizon.max(0.0).ceil() as usize).min(height)
    }

    /// Whether this frame redraws quarter row `y`: rows below the horizon, a constant fill,
    /// always; sky rows when their turn comes.
    pub fn redraws(&self, y: usize, height: usize) -> bool {
        y + HORIZON_REDRAW >= self.sky_rows(height) || !self.rows.skips(y)
    }

    /// About what drawing quarter row `y` costs: one unit per layer it shows, little for
    /// skipped and ground rows. Threads share rows by it.
    pub fn row_cost(&self, y: usize, height: usize) -> f32 {
        if y >= self.sky_rows(height) || !self.redraws(y, height) {
            return 0.02;
        }
        let p = &self.projector;
        let tan_el = (p.horizon - (y as f32 + 0.5)) / p.focal;
        let layers = LAYERS
            .iter()
            .enumerate()
            .filter(|&(i, layer)| {
                self.layers & (1 << i) != 0 && tan_el > layer.fade.0 && tan_el < layer.top.1
            })
            .count();
        0.2 + layers as f32
    }
}

/// Clouds change by a fraction of a quarter pixel per frame, so each frame may redraw only
/// every Nth row and leave the others up to N - 1 frames old.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rows {
    All,
    /// Only rows `y` with `y % of == phase`.
    Phase {
        phase: usize,
        of: usize,
    },
}

impl Rows {
    fn skips(self, y: usize) -> bool {
        match self {
            Rows::All => false,
            Rows::Phase { phase, of } => y % of.max(1) != phase % of.max(1),
        }
    }
}

/// How far a layer's density field and its warp have drifted, in field and warp texels,
/// wrapped to one tile.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Drift {
    pub wind: [f32; 2],
    pub warp: [f32; 2],
}

impl Clouds {
    /// Each layer's drift at `time`. The fields tile, so the offsets are wrapped to a tile in
    /// f64 and keep full precision however long the scene runs.
    pub fn drift(time: f64) -> [Drift; 4] {
        let wrap = |rate: f32, tile: usize| (f64::from(rate) * time).rem_euclid(tile as f64) as f32;
        LAYERS.map(|layer| Drift {
            wind: layer.wind.map(|w| wrap(w, FIELD)),
            warp: layer.warp_drift.map(|w| wrap(w * WARP as f32, WARP)),
        })
    }

    /// Synthesises the fields. This is the startup cost: three 256x256 spectra and their mips.
    pub fn new(seed: u64, mood: &Mood) -> Self {
        let mut rng = Rng::new(seed ^ 0x434c_4f55);
        let mut fft = Fft2::new(FIELD);
        let mut textures = Vec::with_capacity(BETA.len());
        let mut spare = Vec::new();
        for beta in BETA {
            let (density, other) = spectral_pair(&mut fft, beta, &mut rng);
            textures.push(Texture::new(&density, FIELD));
            spare.push(other);
        }
        // The warp: two of the spare fields, box-filtered down to 64x64.
        let step = FIELD / WARP;
        let downsample = |field: &[f32], x: usize, y: usize| {
            let mut sum = 0.0;
            for dy in 0..step {
                for dx in 0..step {
                    sum += field[(y * step + dy) * FIELD + x * step + dx];
                }
            }
            sum / (step * step) as f32
        };
        let warp = (0..WARP * WARP)
            .map(|i| {
                let (x, y) = (i % WARP, i / WARP);
                [downsample(&spare[0], x, y), downsample(&spare[1], x, y)]
            })
            .collect();
        // The virga's streaks, from their own generator so the clouds keep their fields.
        let mut streak_rng = Rng::new(seed ^ 0x5649_5247);
        let (streak, _) = stretched_pair(&mut fft, 1.6, STREAK_STRETCH, &mut streak_rng);
        let streaks = (0..STREAK_W * STREAK_H)
            .map(|i| [streak[(i / STREAK_W) * (FIELD / STREAK_H) * FIELD + i % STREAK_W]])
            .collect();
        // The deck, from its own generator too: a ring spectrum's cells in rows, shown where
        // a smooth field makes patches. Made whether or not the run shows it.
        let mut deck_rng = Rng::new(seed ^ DECK_SEED);
        deck_rng.unit();
        let deck = match std::env::var("SKYFALL_DECK").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => Self::has_deck(seed),
        };
        let (cells, _) = ring_pair(
            &mut fft,
            FIELD as f32 / DECK_CELL,
            1.5,
            DECK_ROWS,
            &mut deck_rng,
        );
        let (patches, _) = spectral_pair(&mut fft, DECK_PATCH_BETA, &mut deck_rng);
        let field: Vec<f32> = cells
            .iter()
            .zip(&patches)
            .map(|(&c, &p)| smoothstep(DECK_PATCHES.0, DECK_PATCHES.1, p) * (0.55 + 0.45 * c))
            .collect();
        textures.push(Texture::new(&field, FIELD));
        let deck_max = deck_blocks(&textures[LAYERS[DECK].field].levels[0]);
        let ramp = |stops: &[(f32, u32)]| {
            (0..RAMP_LUT)
                .map(|i| gradient(stops, i as f32 / (RAMP_LUT - 1) as f32))
                .collect()
        };
        Self {
            textures,
            warp,
            streaks,
            dark: ramp(mood.cloud_dark),
            lit: ramp(mood.cloud_lit),
            deck,
            deck_max,
        }
    }

    /// The cloud colour ramps between two moods' (`a` at `t` = 0, `b` at 1), for a sky between
    /// them. Skyfall's moods keep the ramps they were made with. Allocates nothing.
    pub fn blend_ramps(&mut self, a: &Mood, b: &Mood, t: f32) {
        let t = t.clamp(0.0, 1.0);
        let fill = |lut: &mut [[f32; 3]], from: &[(f32, u32)], to: &[(f32, u32)]| {
            let last = (lut.len() - 1) as f32;
            for (i, c) in lut.iter_mut().enumerate() {
                let at = i as f32 / last;
                let (p, q) = (gradient(from, at), gradient(to, at));
                *c = std::array::from_fn(|k| p[k] + (q[k] - p[k]) * t);
            }
        };
        fill(&mut self.dark, a.cloud_dark, b.cloud_dark);
        fill(&mut self.lit, a.cloud_lit, b.cloud_lit);
    }

    /// Whether the run with `seed` has the cirrocumulus deck: two in five do.
    pub fn has_deck(seed: u64) -> bool {
        Rng::new(seed ^ DECK_SEED).unit() < DECK_CHANCE
    }

    /// Whether the deck's field can reach no cover round field point (u, v), from the
    /// empty-block table: for lookups at mip level `DECK_SKIP_LOD` or finer.
    fn deck_empty(&self, u: f32, v: f32, cover_low: f32) -> bool {
        let block = |t: f32| (fast_floor(t) >> 3).rem_euclid(DECK_BLOCKS as i32) as usize;
        self.deck_max[block(v) * DECK_BLOCKS + block(u)] < cover_low - 1e-4
    }

    /// The layers this run draws, bit i for `LAYERS[i]`.
    pub fn layers(&self) -> u8 {
        0b111 | if self.deck { 1 << DECK } else { 0 }
    }

    /// How much of the light from world direction (`azimuth`, `tan_el`) comes through the
    /// clouds, 0 to 1, as [`Clouds::render_rows`] covers it: each drawn layer's cover where
    /// the ray crosses its plane, with the layers' drift and cover offsets of a frame. One
    /// lookup per layer, slightly blurred (a mip level up), for something the size of the
    /// moon. Below the horizon, nothing is in the way.
    pub fn clear_toward(
        &self,
        azimuth: f32,
        tan_el: f32,
        drift: &[Drift; 4],
        cover: [f32; 4],
        layers: u8,
    ) -> f32 {
        if tan_el <= 0.0 {
            return 1.0;
        }
        let (s, c) = azimuth.sin_cos();
        let mut transmit = 1.0f32;
        for index in DRAW_ORDER {
            let layer = &LAYERS[index];
            if layers & (1 << index) == 0 || tan_el >= layer.top.1 {
                continue;
            }
            let fade = unit_smooth((tan_el - layer.fade.0) / (layer.fade.1 - layer.fade.0))
                * (1.0 - unit_smooth((tan_el - layer.top.0) / (layer.top.1 - layer.top.0)));
            if fade <= 0.0 {
                continue;
            }
            let reach = layer.altitude / tan_el;
            let [u, v] = field_point(&self.warp, layer, &drift[index], s * reach, c * reach);
            let cover_low = layer.threshold
                - layer.softness
                - cover[index].clamp(-MAX_COVER_SHIFT, MAX_COVER_SHIFT);
            let [value, ..] = self.textures[layer.field].mip(CLEAR_LOD).sample(u, v);
            let covered = unit_smooth((value - cover_low) * (0.5 / layer.softness));
            transmit *= 1.0 - covered * layer.opacity * fade;
        }
        transmit
    }

    /// Draws every layer into `out`, a `width` x `height` row-major quarter-resolution buffer
    /// of premultiplied colour (sRGB values) and transmittance.
    pub fn render(
        &self,
        out: &mut [[f32; 4]],
        width: usize,
        height: usize,
        frame: &CloudFrame,
        threads: usize,
        clock: &BandClock,
    ) {
        let cost = |y: usize| frame.row_cost(y, height);
        costed_bands(out, width, height, threads, cost, |band, first_row| {
            clock.band(|| self.render_rows(band, width, first_row, height, frame));
        });
    }

    /// Draws `band`, whole rows of `width` from quarter row `first_row` of `height`, skipping
    /// the rows this frame leaves for later.
    pub fn render_rows(
        &self,
        band: &mut [[f32; 4]],
        width: usize,
        first_row: usize,
        height: usize,
        frame: &CloudFrame,
    ) {
        // Virga's shafts, column by column, if this band reaches the rows they hang in.
        let mut shafts = [[Shaft::default(); VIRGA_COLUMNS]; VIRGA_SLICES];
        let p = &frame.projector;
        let rows = band.len() / width.max(1);
        let virga_top = p.horizon - VIRGA_BASE * p.focal;
        let reaches = (first_row as f32) < p.horizon && ((first_row + rows) as f32) > virga_top;
        let mut table = None;
        if reaches {
            for (slice, out) in shafts.iter_mut().enumerate() {
                table = self.virga_columns(frame, width, out, slice);
            }
        }
        for (offset, row) in band.chunks_exact_mut(width).enumerate() {
            let y = first_row + offset;
            if frame.redraws(y, height) {
                self.render_row(row, y, frame, table.map(|t| (&shafts, t)));
            }
        }
    }

    fn render_row(
        &self,
        row: &mut [[f32; 4]],
        y: usize,
        frame: &CloudFrame,
        virga: Option<(&Shafts, (usize, f32))>,
    ) {
        let p = &frame.projector;
        let yc = y as f32 + 0.5;
        let above = p.horizon - yc;
        if above <= 0.5 {
            row.fill([0.0, 0.0, 0.0, 1.0]);
            return;
        }
        let (sin_yaw, cos_yaw) = p.yaw.sin_cos();
        let ramp_max = (RAMP_LUT - 1) as f32;
        let inv_sun_r2 = 1.0 / (frame.sun_radius * frame.sun_radius * 36.0);
        let sun_dy2 = (yc - frame.sun.1) * (yc - frame.sun.1);
        let inv_focal = 1.0 / p.focal;
        // Clouds high in the sky are dark silhouettes; toward the horizon they warm.
        let sky_pos = (yc / p.horizon).clamp(0.0, 1.0);
        // The row's ray: (dx, up, forward) before the yaw, up and forward the same all along.
        let (up, forward) = p.row_ray(yc);
        // Everything about a layer that holds along the whole row.
        let rows = std::array::from_fn::<_, 4, _>(|i| {
            let layer = &LAYERS[i];
            let k = layer.altitude / up;
            // A step down the screen covers the most ground: it picks the mip level.
            let footprint = k * p.cos_pitch * inv_focal / up * layer.scale;
            let drift = frame.drift[i];
            RowLayer {
                layer,
                k,
                mip: self.textures[layer.field].mip(footprint.max(1.0).log2()),
                lod: footprint.max(1.0).log2(),
                drift,
                cover_low: layer.threshold
                    - layer.softness
                    - frame.cover[i].clamp(-MAX_COVER_SHIFT, MAX_COVER_SHIFT),
                cover_inv: 0.5 / layer.softness,
                fade_inv: 1.0 / (layer.fade.1 - layer.fade.0),
                top_inv: 1.0 / (layer.top.1 - layer.top.0),
            }
        });
        // The lights near each layer's height: where over the plane, the height between
        // squared, and their colour times power.
        let (reach2, span2) = (LIGHT_REACH * LIGHT_REACH, LIGHT_SPAN * LIGHT_SPAN);
        let mut near = [[(0.0f32, 0.0f32, 0.0f32, [0.0f32; 3]); MAX_LIGHTS]; 4];
        let mut nearby = [0usize; 4];
        for (i, layer) in LAYERS.iter().enumerate() {
            for light in frame.lights.iter().flatten() {
                let dy = light.at[1] - layer.altitude;
                if dy.abs() < LIGHT_BAND && light.power > 0.0 {
                    near[i][nearby[i]] = (
                        light.at[0],
                        light.at[2],
                        dy * dy,
                        light.colour.map(|c| c * light.power),
                    );
                    nearby[i] += 1;
                }
            }
        }
        // The deck's lookups at even columns: odd columns take their neighbours' mean.
        let deck = &rows[DECK];
        let deck_half = frame.layers & (1 << DECK) != 0
            && deck.lod <= DECK_SKIP_LOD
            && row.len() / 2 + 2 <= DECK_HALF_MOST;
        let mut deck_looks = [[0.0f32; 3]; DECK_HALF_MOST];
        if deck_half {
            let none = [deck.cover_low - 1.0, 0.0, 0.0];
            for (k, look) in deck_looks.iter_mut().take(row.len() / 2 + 2).enumerate() {
                let dx = ((2 * k) as f32 + 0.5 - p.cx) * inv_focal;
                let (cx, cz) = (deck.k * dx, deck.k * forward);
                let wx = cx * cos_yaw + cz * sin_yaw;
                let wz = cz * cos_yaw - cx * sin_yaw;
                let [u, v] = field_point(&self.warp, deck.layer, &deck.drift, wx, wz);
                *look = if self.deck_empty(u, v, deck.cover_low) {
                    none
                } else {
                    deck.mip.sample(u, v)
                };
            }
        }
        for (x, out) in row.iter_mut().enumerate() {
            let xc = x as f32 + 0.5;
            let dx = (xc - p.cx) * inv_focal;
            let tan_el = up / (dx * dx + forward * forward).sqrt();
            let sun_dx = xc - frame.sun.0;
            let sun_near = 1.0 / (1.0 + (sun_dx * sun_dx + sun_dy2) * inv_sun_r2);
            let glow = 1.0 / (1.0 + tan_el * 9.0);
            let (mut colour, mut transmit) = ([0.0f32; 3], 1.0f32);
            for index in DRAW_ORDER {
                let row_layer = &rows[index];
                if frame.layers & (1 << index) == 0 {
                    continue;
                }
                let layer = row_layer.layer;
                if tan_el >= layer.top.1 {
                    continue;
                }
                let fade = unit_smooth((tan_el - layer.fade.0) * row_layer.fade_inv)
                    * (1.0 - unit_smooth((tan_el - layer.top.0) * row_layer.top_inv));
                if fade <= 0.0 {
                    continue;
                }
                // The point on this plane under the ray, turned by the yaw.
                let (cx, cz) = (row_layer.k * dx, row_layer.k * forward);
                let wx = cx * cos_yaw + cz * sin_yaw;
                let wz = cz * cos_yaw - cx * sin_yaw;
                let [value, gx, gy] = if index == DECK && deck_half {
                    let (a, b) = (deck_looks[x >> 1], deck_looks[(x >> 1) + 1]);
                    if x & 1 == 0 {
                        a
                    } else {
                        std::array::from_fn(|i| 0.5 * (a[i] + b[i]))
                    }
                } else {
                    let [u, v] = field_point(&self.warp, layer, &row_layer.drift, wx, wz);
                    // Where the deck's field can reach no cover, there is nothing to look up.
                    if index == DECK
                        && row_layer.lod <= DECK_SKIP_LOD
                        && self.deck_empty(u, v, row_layer.cover_low)
                    {
                        continue;
                    }
                    row_layer.mip.sample(u, v)
                };
                let cover = unit_smooth((value - row_layer.cover_low) * row_layer.cover_inv);
                if cover <= 0.0 {
                    continue;
                }
                // Edges where density falls toward the sun catch its light.
                let toward = -(gx * frame.sun_heading[0] + gy * frame.sun_heading[1]);
                let edge = (toward * 6.0).clamp(0.0, 1.0) * (1.0 - cover * 0.5);
                let lit = (layer.underlight * glow * (1.0 - 0.55 * cover)
                    + layer.edgelight * edge * (0.3 + 0.7 * sun_near)
                    + 0.35 * sun_near * (1.0 - cover))
                    .clamp(0.0, 1.0);
                let dark = self.dark[((0.75 * sky_pos + 0.25 * cover) * ramp_max) as usize];
                let bright = self.lit[(lit * ramp_max) as usize];
                let alpha = cover * layer.opacity * fade;
                let weight = transmit * alpha;
                for ((c, d), b) in colour.iter_mut().zip(dark).zip(bright) {
                    *c += weight * (d + (b - d) * lit);
                }
                // A meteor passing through lights the cloud round it: thin edges glow, dense
                // cores take less, so the light flickers through the cells as it goes.
                for &(lx, lz, dy2, shine) in &near[index][..nearby[index]] {
                    let d2 = (wx - lx) * (wx - lx) + (wz - lz) * (wz - lz) + dy2;
                    if d2 >= span2 {
                        continue;
                    }
                    let g = (-d2 / reach2).exp() * (1.2 - cover);
                    for (c, s) in colour.iter_mut().zip(shine) {
                        *c += weight * g * s;
                    }
                }
                transmit *= 1.0 - alpha;
                if transmit < 1.0 / 512.0 {
                    break;
                }
            }
            // Virga hangs nearer than the cloud seen through it, low over the horizon.
            if let Some((shafts, (margin, trail))) = virga
                && tan_el < VIRGA_BASE
            {
                // How far down the shaft, 0 at the base to 1 at the horizon; its top is back
                // up and upwind, as the drops slow.
                let depth = (1.0 - tan_el / VIRGA_BASE).clamp(0.0, 1.0);
                let column =
                    ((xc + margin as f32 - trail * depth * depth) as usize).min(VIRGA_COLUMNS - 1);
                // March the slices: each its own footprint and streaks, summed as density.
                let (mut density, mut shade) = (0.0f32, [0.0f32; 3]);
                for (slice, table) in shafts.iter().enumerate() {
                    let shaft = table[column];
                    if shaft.alpha <= 0.0 {
                        continue;
                    }
                    // Each shaft evaporates over its own length (exp(-t), to a few percent).
                    let t = depth / shaft.length;
                    let fade = 1.0 / (1.0 + t * (1.0 + t * (0.5 + t * (1.0 / 6.0))));
                    let [streak] = bilinear(
                        &self.streaks,
                        STREAK_W,
                        shaft.u,
                        depth * VIRGA_DOWN - frame.virga_fall + shaft.v + slice as f32 * 23.0,
                    );
                    let rho = shaft.alpha * unit_smooth(0.5 + 0.4 * streak) * fade;
                    density += rho;
                    for (s, c) in shade.iter_mut().zip(shaft.colour) {
                        *s += c * rho;
                    }
                }
                if density > 0.0 {
                    let alpha =
                        (1.0 - (-VIRGA_DENSITY * density).exp()).min(VIRGA_MOST) * frame.virga;
                    let inv = 1.0 / density;
                    for (c, s) in colour.iter_mut().zip(shade) {
                        *c = *c * (1.0 - alpha) + s * inv * alpha;
                    }
                    transmit *= 1.0 - alpha;
                }
            }
            *out = [colour[0], colour[1], colour[2], transmit];
        }
    }

    /// Works out virga's shafts for each quarter column of `width`, plus a margin either side
    /// for the trail, into `out`: how much each covers before its fade and streaks, its length,
    /// its streaks' column and its colour. Returns the margin and the trail at the horizon, in
    /// quarter pixels, or none when virga is off or the frame is too wide for the table.
    fn virga_columns(
        &self,
        frame: &CloudFrame,
        width: usize,
        out: &mut [Shaft],
        slice: usize,
    ) -> Option<(usize, f32)> {
        if frame.virga <= 0.0 || frame.layers & 1 == 0 {
            return None;
        }
        let p = &frame.projector;
        let margin = (VIRGA_SHEAR * p.focal) as usize + 2;
        let columns = width + 2 * margin;
        if columns > out.len() {
            return None;
        }
        // The cloud base: where a ray at the base's elevation meets the low layer.
        let low = &LAYERS[0];
        let (up, forward) = p.row_ray(p.horizon - VIRGA_BASE * p.focal);
        let up = up.max(1e-3);
        // This slice's distance: spread either side of the cloud base along the rays.
        let spread = VIRGA_SPREAD * (slice as f32 / (VIRGA_SLICES - 1) as f32 * 2.0 - 1.0);
        let k = low.altitude / up * (1.0 + spread);
        let footprint = k * p.cos_pitch / p.focal / up * low.scale;
        let mip = self.textures[low.field].mip(footprint.max(1.0).log2());
        let (cover_low, cover_inv) = (low.threshold - low.softness, 0.5 / low.softness);
        let (sin_yaw, cos_yaw) = p.yaw.sin_cos();
        // Shafts trail downwind: the low layer's wind across the view.
        let across = low.wind[0] * cos_yaw - low.wind[1] * sin_yaw;
        let trail = -VIRGA_SHEAR * across.signum();
        let ramp_max = (RAMP_LUT - 1) as f32;
        let dark = self.dark[(VIRGA_SLATE * ramp_max) as usize];
        let cells = (FIELD as f32 / VIRGA_CELL.0) as i32;
        let g = VIRGA_FORWARD;
        let peak = (1.0 - g) * (1.0 - g) * (1.0 - g);
        for (i, shaft) in out.iter_mut().take(columns).enumerate() {
            *shaft = Shaft::default();
            let top = (i as f32 + 0.5 - margin as f32 - p.cx) / p.focal;
            let (cx, cz) = (k * top, k * forward);
            let wx = cx * cos_yaw + cz * sin_yaw;
            let wz = cz * cos_yaw - cx * sin_yaw;
            let [u, w] = field_point(&self.warp, low, &frame.drift[0], wx, wz);
            let [value, _, _] = mip.sample(u, w);
            // Only thick cloud rains,
            let cover = unit_smooth((value - cover_low) * cover_inv);
            let source = unit_smooth((cover - VIRGA_RAINS) * 2.5);
            if source <= 0.0 {
                continue;
            }
            // and only in some cells of the low layer's own field, drifting with it, soft at
            // their sides.
            let (cu, cw) = (u / VIRGA_CELL.0, w / VIRGA_CELL.1);
            let (iu, iw) = (fast_floor(cu), fast_floor(cw));
            let hash = cell_hash(iu.rem_euclid(cells), iw.rem_euclid(cells));
            if hash & 0xffff >= (VIRGA_RAINING * 65536.0) as u32 {
                continue;
            }
            let side = (cu - iu as f32).min(1.0 - (cu - iu as f32));
            let gate = unit_smooth(side * 5.0);
            // Forward scattering: rain glows towards the sun (Henyey-Greenstein, scaled to 1
            // looking straight at it).
            let norm = (top * top + forward * forward).sqrt().max(1e-3);
            let (ex, ez) = (
                (top * cos_yaw + forward * sin_yaw) / norm,
                (forward * cos_yaw - top * sin_yaw) / norm,
            );
            let cos = ex * frame.sun_heading[0] + ez * frame.sun_heading[1];
            let base = 1.0 + g * g - 2.0 * g * cos;
            let toward = (peak / (base * base.sqrt()).max(1e-6)).min(1.0);
            // Slate away from the sun, where the rain shows as shadow against the bright
            // horizon; glowing in the mood's light towards it.
            let lit = self.lit[((0.45 + 0.55 * toward) * ramp_max) as usize];
            let shade = toward * toward.sqrt();
            // Streaks at the slice's world position: they stay put as the eye turns, and the
            // nearer slices move more as the ship sails, so the shaft reads as deep.
            *shaft = Shaft {
                alpha: VIRGA_OPACITY * source * gate * (0.55 + 0.45 * toward),
                length: 0.25 + 0.45 * ((hash >> 16) & 0xff) as f32 / 255.0,
                u: (wx * 0.8 + wz * 0.6) * VIRGA_WORLD,
                v: (wz * 0.8 - wx * 0.6) * VIRGA_WORLD * 0.2,
                colour: std::array::from_fn(|c| dark[c] + (lit[c] - dark[c]) * shade),
            };
        }
        Some((margin, trail * p.focal))
    }
}

/// Quarter columns a band's virga table holds, margins included: a 5K frame's quarter width
/// and more.
const VIRGA_COLUMNS: usize = 1536;

/// A band's virga: each slice's shafts, column by column.
type Shafts = [[Shaft; VIRGA_COLUMNS]; VIRGA_SLICES];

/// One column's virga shaft, before its fade and streaks.
#[derive(Clone, Copy, Debug, Default)]
struct Shaft {
    alpha: f32,
    length: f32,
    /// The streak field's coordinates under the slice's top.
    u: f32,
    v: f32,
    colour: [f32; 3],
}

/// How far virga streaks have fallen at `time`, in streak texels, wrapped to the field.
pub fn virga_fall(time: f64) -> f32 {
    (time * 6.0).rem_euclid(STREAK_H as f64) as f32
}

/// One layer's state for one row.
struct RowLayer<'a> {
    layer: &'a Layer,
    /// Plane distance per unit of ray: the point under a ray is `k * (dx, forward)`.
    k: f32,
    mip: Mip<'a>,
    /// The mip level the row samples at, before clamping.
    lod: f32,
    drift: Drift,
    cover_low: f32,
    cover_inv: f32,
    fade_inv: f32,
    top_inv: f32,
}

/// Where a point on a layer's plane (kilometres from the eye, world axes) falls in its field,
/// warped, in texels.
#[inline(always)]
fn field_point(warp: &[[f32; 2]], layer: &Layer, drift: &Drift, wx: f32, wz: f32) -> [f32; 2] {
    let push = bilinear(
        warp,
        WARP,
        wx * layer.warp_scale + drift.warp[0],
        wz * layer.warp_scale + drift.warp[1],
    );
    [
        wx * layer.scale + drift.wind[0] + push[0] * layer.warp_push,
        wz * layer.scale + drift.wind[1] + push[1] * layer.warp_push,
    ]
}

/// The deck's empty-block table from its level-0 field: see `Clouds::deck_max`.
fn deck_blocks(level: &Level) -> Vec<f32> {
    let n = DECK_BLOCKS as i64;
    let block_max: Vec<f32> = (0..DECK_BLOCKS * DECK_BLOCKS)
        .map(|b| {
            let (bx, by) = (b % DECK_BLOCKS, b / DECK_BLOCKS);
            let mut most = f32::MIN;
            for y in by * DECK_BLOCK..(by + 1) * DECK_BLOCK {
                for x in bx * DECK_BLOCK..(bx + 1) * DECK_BLOCK {
                    most = most.max(f32::from(level.texels[y * FIELD + x][0]) / TEXEL_SCALE);
                }
            }
            most
        })
        .collect();
    (0..n * n)
        .map(|b| {
            let (bx, by) = (b % n, b / n);
            let mut most = f32::MIN;
            for dy in -DECK_DILATE..=DECK_DILATE {
                for dx in -DECK_DILATE..=DECK_DILATE {
                    let (x, y) = ((bx + dx).rem_euclid(n), (by + dy).rem_euclid(n));
                    most = most.max(block_max[(y * n + x) as usize]);
                }
            }
            most
        })
        .collect()
}

/// A smoothstep whose argument is already scaled so the ramp runs over 0..1.
fn unit_smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The quarter buffer along one half-resolution row, sampled bilinearly with edges clamped.
/// Half-resolution pixel centres fall a quarter of the way between quarter pixel centres, so
/// the horizontal weights only alternate between 0.75 and 0.25.
pub struct QuarterRow<'a> {
    upper: &'a [[f32; 4]],
    lower: &'a [[f32; 4]],
    down: f32,
}

impl<'a> QuarterRow<'a> {
    /// The samples for half-resolution row `y`, with `row(q)` giving quarter row `q` of
    /// `height`.
    pub fn new(row: impl Fn(usize) -> &'a [[f32; 4]], height: usize, y: usize) -> Self {
        let qy = (y as f32 + 0.5) / 2.0 - 0.5;
        // Casts saturate negatives to 0, which is the clamp at the top edge.
        let y0 = (qy as usize).min(height - 1);
        let y1 = (y0 + 1).min(height - 1);
        Self {
            upper: row(y0),
            lower: row(y1),
            down: (qy - y0 as f32).clamp(0.0, 1.0),
        }
    }

    /// The samples for half-resolution columns `start..start + out.len()`, as [`QuarterRow::at`]
    /// gives them, interpolating each quarter column down the row once.
    pub fn fill(&self, start: usize, out: &mut [[f32; 4]]) {
        let last = self.upper.len() - 1;
        let column = |q: usize| -> [f32; 4] {
            let q = q.min(last);
            let (a, b) = (self.upper[q], self.lower[q]);
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * self.down)
        };
        let mix = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 4] {
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
        };
        // Columns 2i and 2i + 1 both lie around quarter column i.
        let mut i = start / 2;
        let mut left = column(i.saturating_sub(1));
        let mut here = column(i);
        let mut x = start;
        let end = start + out.len();
        while x < end {
            let right = column(i + 1);
            if x.is_multiple_of(2) {
                out[x - start] = mix(left, here, 0.75);
                x += 1;
            }
            if x < end {
                out[x - start] = mix(here, right, 0.25);
                x += 1;
            }
            (left, here, i) = (here, right, i + 1);
        }
    }

    /// Premultiplied colour and transmittance at half-resolution column `x`.
    pub fn at(&self, x: usize) -> [f32; 4] {
        let last = self.upper.len() - 1;
        let i = x / 2;
        let (left, right, across) = if x.is_multiple_of(2) {
            (i.saturating_sub(1).min(last), i.min(last), 0.75)
        } else {
            (i.min(last), (i + 1).min(last), 0.25)
        };
        let column = |q: usize| -> [f32; 4] {
            let (a, b) = (self.upper[q], self.lower[q]);
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * self.down)
        };
        let (a, b) = (column(left), column(right));
        std::array::from_fn(|c| a[c] + (b[c] - a[c]) * across)
    }
}

/// The quarter buffer sampled at a half-resolution pixel: premultiplied colour and
/// transmittance, bilinear, clamped at the edges. The reference [`QuarterRow`] is tested on.
#[cfg(test)]
fn sample_quarter(
    quarter: &[[f32; 4]],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
) -> [f32; 4] {
    let qx = (x as f32 + 0.5) / 2.0 - 0.5;
    let qy = (y as f32 + 0.5) / 2.0 - 0.5;
    // Casts saturate negatives to 0, which is the clamp at the top and left edges.
    let x0 = (qx as usize).min(width - 1);
    let y0 = (qy as usize).min(height - 1);
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = (qx - x0 as f32).clamp(0.0, 1.0);
    let ty = (qy - y0 as f32).clamp(0.0, 1.0);
    let (a, b) = (quarter[y0 * width + x0], quarter[y0 * width + x1]);
    let (c, d) = (quarter[y1 * width + x0], quarter[y1 * width + x1]);
    std::array::from_fn(|i| {
        let top = a[i] + (b[i] - a[i]) * tx;
        let bottom = c[i] + (d[i] - c[i]) * tx;
        top + (bottom - top) * ty
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The focal length of a 1080p frame, in pixels: a radian looked at is this many pixels.
    const FOCAL_1080: f32 = 960.0 / 0.700_207_5;

    /// How fast a layer's pattern moves where the eye looks, `elevation` radians up towards
    /// `azimuth`, at scene `time`: in 1080p pixels a second, the whole and the warp's part.
    /// From the renderer's own mapping: the field's rate of change against its angular
    /// Jacobian, by finite differences.
    fn screen_motion(
        clouds: &Clouds,
        index: usize,
        azimuth: f32,
        elevation: f32,
        time: f64,
    ) -> [f32; 2] {
        let layer = &LAYERS[index];
        // A direction (pixels across and up, about the look) to the field, with `drift`.
        let at = |across: f32, up: f32, drift: &Drift| {
            let e = elevation + up / FOCAL_1080;
            let a = azimuth + across / (FOCAL_1080 * elevation.cos());
            let reach = layer.altitude / e.tan();
            field_point(&clouds.warp, layer, drift, reach * a.sin(), reach * a.cos())
        };
        let dt = 0.05;
        let [before, now, after] = [time - dt, time, time + dt].map(|t| Clouds::drift(t)[index]);
        let h = 0.5;
        let (r, l, u, d) = (
            at(h, 0.0, &now),
            at(-h, 0.0, &now),
            at(0.0, h, &now),
            at(0.0, -h, &now),
        );
        let j = [
            [(r[0] - l[0]) / (2.0 * h), (u[0] - d[0]) / (2.0 * h)],
            [(r[1] - l[1]) / (2.0 * h), (u[1] - d[1]) / (2.0 * h)],
        ];
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        let speed = |a: [f32; 2], b: [f32; 2]| {
            let rate = [0, 1].map(|i| (b[i] - a[i]) / (2.0 * dt as f32));
            let vx = (j[1][1] * rate[0] - j[0][1] * rate[1]) / det;
            let vy = (j[0][0] * rate[1] - j[1][0] * rate[0]) / det;
            vx.hypot(vy)
        };
        let warp_only = |w: Drift| Drift {
            warp: w.warp,
            ..now
        };
        [
            speed(at(0.0, 0.0, &before), at(0.0, 0.0, &after)),
            speed(
                at(0.0, 0.0, &warp_only(before)),
                at(0.0, 0.0, &warp_only(after)),
            ),
        ]
    }

    /// How much of a layer shows at a tangent of elevation.
    fn shown(layer: &Layer, tan_el: f32) -> f32 {
        unit_smooth((tan_el - layer.fade.0) / (layer.fade.1 - layer.fade.0))
            * (1.0 - unit_smooth((tan_el - layer.top.0) / (layer.top.1 - layer.top.0)))
    }

    /// A layer's fastest speed at an elevation in degrees over looks round the sky and times.
    fn fastest(clouds: &Clouds, index: usize, degrees: f32) -> [f32; 2] {
        let mut most = [0.0f32; 2];
        for look in 0..12 {
            for time in [40.0, 233.0, 610.0] {
                let [s, w] = screen_motion(
                    clouds,
                    index,
                    look as f32 * std::f32::consts::FRAC_PI_6,
                    degrees.to_radians(),
                    time,
                );
                most = [most[0].max(s), most[1].max(w)];
            }
        }
        most
    }

    const ELEVATIONS: [f32; 11] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 60.0, 80.0];

    /// `cargo test --release --lib cloud_motion_table -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn cloud_motion_table() {
        let clouds = Clouds::new(1, &crate::skyfall::mood::NIGHT);
        for (index, layer) in LAYERS.iter().enumerate() {
            for degrees in ELEVATIONS {
                let [s, w] = fastest(&clouds, index, degrees);
                eprintln!(
                    "MOTION layer {index} ({:.1} km) el {degrees:>4}: shown {:.2} speed {s:6.2} \
                     px/s, warp {w:6.2} px/s",
                    layer.altitude,
                    shown(layer, degrees.to_radians().tan()),
                );
            }
        }
    }

    #[test]
    fn horizon_clouds_crawl_and_speed_falls_towards_the_horizon() {
        let clouds = Clouds::new(1, &crate::skyfall::mood::NIGHT);
        for (index, layer) in LAYERS.iter().enumerate() {
            let speeds = ELEVATIONS.map(|degrees| fastest(&clouds, index, degrees)[0]);
            for (degrees, speed) in ELEVATIONS.iter().zip(speeds) {
                // Wherever a layer shows on the horizon it crawls, and just above it, nearly.
                let limit = match *degrees {
                    d if d <= 1.0 => 2.0,
                    d if d <= 3.0 => 6.0,
                    _ => f32::MAX,
                };
                if shown(layer, degrees.to_radians().tan()) > 0.0 {
                    assert!(
                        speed < limit,
                        "layer {index} at {degrees} deg: {speed} px/s"
                    );
                }
            }
            // Lower is slower, all the way down.
            for pair in speeds.windows(2) {
                assert!(pair[0] <= pair[1] * 1.05, "layer {index}: {speeds:?}");
            }
        }
    }

    #[test]
    fn drift_stays_within_a_tile_however_long_the_scene_runs() {
        for time in [0.0, 1.0, 95.5, 3600.0 * 24.0, 3600.0 * 24.0 * 365.0] {
            for drift in Clouds::drift(time) {
                assert!(
                    drift.wind.iter().all(|w| (0.0..FIELD as f32).contains(w)),
                    "{time}"
                );
                assert!(
                    drift.warp.iter().all(|w| (0.0..WARP as f32).contains(w)),
                    "{time}"
                );
            }
        }
        // A frame later the drift has moved by about one frame of wind, a year in as on day one.
        let step = |time: f64| {
            let (a, b) = (Clouds::drift(time)[1], Clouds::drift(time + 1.0 / 60.0)[1]);
            (b.wind[0] - a.wind[0]).rem_euclid(FIELD as f32)
        };
        let expected = LAYERS[1].wind[0] / 60.0;
        for time in [10.0, 3600.0 * 24.0 * 365.0] {
            assert!(
                (step(time) - expected).abs() < 1e-3,
                "{time}: {}",
                step(time)
            );
        }
    }

    #[test]
    fn all_rows_draws_every_sky_row_and_alternate_rows_skip_half() {
        all_rows_case();
    }

    /// Across a 1080p quarter-res view at several yaws: how much of the cloud base is thick
    /// enough to rain, how much the gate lets through, and the virga's largest alpha.
    #[test]
    #[ignore]
    fn nan_probe() {
        let clouds = Clouds::new(1, &crate::skyfall::mood::GLOAMING);
        for pitch_deg in [-5.0f32, -10.0, -14.0, -17.0, -20.0] {
            for yaw in [1.0f32, 1.5, 1.8, 2.0] {
                for time in [20.0, 50.0] {
                    let mut view = crate::skyfall::camera::View::provisional(0.0);
                    view.yaw = yaw;
                    view.pitch = pitch_deg.to_radians();
                    view.roll = 0.0;
                    let projector = Projector::new(&view, 480, 270);
                    let frame = CloudFrame {
                        cover: [0.0; 4],
                        projector,
                        drift: Clouds::drift(time),
                        sun: (0.0, 0.0),
                        sun_radius: 1.0,
                        sun_heading: [0.3f32.sin(), 0.3f32.cos()],
                        rows: Rows::All,
                        layers: 0b111,
                        virga: 0.0,
                        virga_fall: 0.0,
                        lights: [None; MAX_LIGHTS],
                    };
                    let mut out = vec![[0.0f32; 4]; 480 * 270];
                    clouds.render(&mut out, 480, 270, &frame, 1, &BandClock::new(false));
                    let bad: Vec<usize> = (0..270)
                        .filter(|&y| {
                            out[y * 480..(y + 1) * 480]
                                .iter()
                                .any(|p| p.iter().any(|v| !v.is_finite()))
                        })
                        .collect();
                    if !bad.is_empty() {
                        let y = bad[0];
                        let x = out[y * 480..(y + 1) * 480]
                            .iter()
                            .position(|p| p.iter().any(|v| !v.is_finite()))
                            .unwrap_or(0);
                        let (up, forward) = projector.row_ray(y as f32 + 0.5);
                        eprintln!(
                            "NAN pitch {pitch_deg} yaw {yaw} t {time}: {} rows, first {y} x {x} (horizon {:.1}) up {up:.5} fwd {forward:.4} value {:?}",
                            bad.len(),
                            projector.horizon,
                            out[y * 480 + x]
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn virga_probe() {
        let clouds = Clouds::new(1, &crate::skyfall::mood::GLOAMING);
        for yaw in [-1.0f32, -0.3, 0.3, 1.0, 2.0, 3.0] {
            let mut view = crate::skyfall::camera::View::provisional(0.0);
            view.yaw = yaw;
            view.pitch = 0.0;
            let projector = Projector::new(&view, 480, 270);
            let frame = CloudFrame {
                cover: [0.0; 4],
                projector,
                drift: Clouds::drift(20.0),
                sun: (0.0, 0.0),
                sun_radius: 1.0,
                sun_heading: [0.3f32.sin(), 0.3f32.cos()],
                rows: Rows::All,
                layers: 0b111,
                virga: 1.0,
                virga_fall: 0.0,
                lights: [None; MAX_LIGHTS],
            };
            let mut out = vec![[0.0f32; 4]; 480 * 270];
            clouds.render(&mut out, 480, 270, &frame, 1, &BandClock::new(false));
            let mut off_frame = frame;
            off_frame.virga = 0.0;
            let mut off = vec![[0.0f32; 4]; 480 * 270];
            clouds.render(&mut off, 480, 270, &off_frame, 1, &BandClock::new(false));
            let (mut changed, mut most) = (0, 0.0f32);
            for (a, b) in out.iter().zip(&off) {
                let d = (a[3] - b[3]).abs();
                most = most.max(d);
                changed += usize::from(d > 0.01);
            }
            eprintln!("VIRGA yaw {yaw}: {changed} quarter px over 0.01 alpha, most {most:.3}");
            // The pieces, per column at the cloud base.
            let frame = off_frame;
            let p = &frame.projector;
            let (up, forward) = p.row_ray(p.horizon - VIRGA_BASE * p.focal);
            let low = &LAYERS[0];
            let k = low.altitude / up;
            let (s, c) = p.yaw.sin_cos();
            let (mut thick, mut gated, mut both) = (0, 0, 0);
            let (mut vmin, mut vmax, mut gmin, mut gmax) = (9.0f32, -9.0f32, 9.0f32, -9.0f32);
            for x in 0..480 {
                let dx = (x as f32 + 0.5 - p.cx) / p.focal;
                let (cx, cz) = (k * dx, k * forward);
                let (wx, wz) = (cx * c + cz * s, cz * c - cx * s);
                let [u, w] = field_point(&clouds.warp, low, &frame.drift[0], wx, wz);
                let [value, _, _] = clouds.textures[low.field].mip(0.0).sample(u, w);
                let cells = (FIELD as f32 / VIRGA_CELL.0) as i32;
                let hash = cell_hash(
                    fast_floor(u / VIRGA_CELL.0).rem_euclid(cells),
                    fast_floor(w / VIRGA_CELL.1).rem_euclid(cells),
                );
                let gate = if hash & 0xffff < (VIRGA_RAINING * 65536.0) as u32 {
                    1.0
                } else {
                    -1.0
                };
                vmin = vmin.min(value);
                vmax = vmax.max(value);
                gmin = gmin.min(gate);
                gmax = gmax.max(gate);
                let cover =
                    unit_smooth((value - (low.threshold - low.softness)) * 0.5 / low.softness);
                let t = cover > VIRGA_RAINS + 0.1;
                let g = gate > 0.0;
                thick += usize::from(t);
                gated += usize::from(g);
                both += usize::from(t && g);
            }
            eprintln!(
                "  up {up:.4} k {k:.1} horizon {:.1}: thick {thick} gated {gated} both {both}; value {vmin:.2}..{vmax:.2} gate {gmin:.2}..{gmax:.2}",
                p.horizon
            );
        }
    }

    fn all_rows_case() {
        let clouds = Clouds::new(1, &crate::skyfall::mood::NIGHT);
        let view = crate::skyfall::camera::View::provisional(5.0);
        let (width, height) = (48, 27);
        let projector = Projector::new(&view, width, height);
        let sky = projector.horizon.ceil() as usize;
        let frame = |rows| CloudFrame {
            cover: [0.0; 4],
            projector,
            drift: Clouds::drift(5.0),
            sun: (30.0, 18.0),
            sun_radius: 1.0,
            sun_heading: [0.2, 0.98],
            rows,
            layers: 0b111,
            virga: 1.0,
            virga_fall: 0.0,
            lights: [None; MAX_LIGHTS],
        };
        let sentinel = [f32::NAN; 4];
        let quarter = Rows::Phase { phase: 1, of: 4 };
        for (rows, threads) in [(Rows::All, 1), (Rows::All, 4), (quarter, 3)] {
            let mut out = vec![sentinel; width * height];
            let clock = BandClock::new(false);
            clouds.render(&mut out, width, height, &frame(rows), threads, &clock);
            for (y, row) in out.chunks(width).enumerate() {
                let untouched = row.iter().all(|p| p[3].is_nan());
                let skipped = y + HORIZON_REDRAW < sky && rows == quarter && y % 4 != 1;
                assert_eq!(untouched, skipped, "{rows:?} threads={threads} row {y}");
            }
        }
    }

    /// `cargo test --release --lib deck_empty_probe -- --ignored --nocapture`: the share of the
    /// deck field the empty-block table rules out, by seed.
    #[test]
    #[ignore]
    fn deck_empty_probe() {
        for seed in [1u64, 2, 3, 37] {
            let clouds = Clouds::new(seed, &crate::skyfall::mood::GLOAMING);
            let low = LAYERS[DECK].threshold - LAYERS[DECK].softness;
            let empty = clouds.deck_max.iter().filter(|&&m| m < low - 1e-4).count();
            let raw = clouds.textures[LAYERS[DECK].field].levels[0]
                .texels
                .iter()
                .filter(|t| f32::from(t[0]) / TEXEL_SCALE < low)
                .count();
            eprintln!(
                "DECKEMPTY seed {seed}: table {:.2} empty, texels {:.2} under cover",
                empty as f32 / clouds.deck_max.len() as f32,
                raw as f32 / (FIELD * FIELD) as f32
            );
        }
    }

    #[test]
    fn the_light_through_toward_a_direction_is_what_the_render_lets_through_there() {
        for seed in [1u64, 4] {
            let clouds = Clouds::new(seed, &crate::skyfall::mood::NIGHT);
            let view = crate::skyfall::camera::View::provisional(5.0);
            // A 1080p frame's quarter buffer, which the moon's glade is seen beside.
            let (width, height) = (480, 270);
            let projector = Projector::new(&view, width, height);
            for cover in [0.0f32, 0.3] {
                let frame = CloudFrame {
                    cover: [cover; 4],
                    projector,
                    drift: Clouds::drift(30.0),
                    sun: (-100.0, -100.0),
                    sun_radius: 1.0,
                    sun_heading: [0.2, 0.98],
                    rows: Rows::All,
                    layers: clouds.layers(),
                    virga: 0.0,
                    virga_fall: 0.0,
                    lights: [None; MAX_LIGHTS],
                };
                let mut out = vec![[0.0f32; 4]; width * height];
                clouds.render(&mut out, width, height, &frame, 1, &BandClock::new(false));
                let (mut n, mut diff, mut far) = (0usize, 0.0f32, 0usize);
                for y in 0..height {
                    let (up, forward) = projector.row_ray(y as f32 + 0.5);
                    for x in 0..width {
                        let dx = (x as f32 + 0.5 - projector.cx) / projector.focal;
                        let tan_el = up / (dx * dx + forward * forward).sqrt();
                        if tan_el < 0.02 {
                            continue;
                        }
                        let azimuth = projector.yaw + dx.atan2(forward);
                        let got = clouds.clear_toward(
                            azimuth,
                            tan_el,
                            &frame.drift,
                            frame.cover,
                            frame.layers,
                        );
                        let d = (got - out[y * width + x][3]).abs();
                        n += 1;
                        diff += d;
                        far += usize::from(d > 0.3);
                    }
                }
                let (mean, far) = (diff / n as f32, far as f32 / n as f32);
                eprintln!(
                    "CLEAR seed {seed} cover {cover}: {n} px, mean diff {mean:.3}, past 0.3 {far:.3}"
                );
                // The lookup is a mip level blurrier than the render's finest rows, so cloud
                // edges differ a little (measured: mean 0.05, 3.5% past 0.3, seed 1 clear).
                assert!(n > 20_000, "{n}");
                assert!(
                    mean < 0.08 && far < 0.06,
                    "seed {seed} cover {cover}: {mean} {far}"
                );
            }
            // Below the horizon nothing is in the way.
            assert_eq!(
                clouds.clear_toward(0.3, -0.01, &Clouds::drift(30.0), [0.0; 4], 0b1111),
                1.0
            );
        }
    }

    #[test]
    fn a_cover_offset_moves_how_much_sky_each_layer_covers() {
        let clouds = Clouds::new(1, &crate::skyfall::mood::NIGHT);
        let view = crate::skyfall::camera::View::provisional(5.0);
        let (width, height) = (96, 54);
        let projector = Projector::new(&view, width, height);
        let sky = projector.horizon.floor() as usize;
        let opacity = |cover: [f32; 4]| {
            let frame = CloudFrame {
                cover,
                projector,
                drift: Clouds::drift(5.0),
                sun: (60.0, 36.0),
                sun_radius: 1.0,
                sun_heading: [0.2, 0.98],
                rows: Rows::All,
                layers: 0b111,
                virga: 0.0,
                virga_fall: 0.0,
                lights: [None; MAX_LIGHTS],
            };
            let mut out = vec![[0.0f32; 4]; width * height];
            let clock = BandClock::new(false);
            clouds.render(&mut out, width, height, &frame, 1, &clock);
            out[..sky * width].iter().map(|p| 1.0 - p[3]).sum::<f32>() / (sky * width) as f32
        };
        let shifts = [-0.3f32, -0.1, 0.0, 0.1, 0.3];
        let seen: Vec<f32> = shifts.iter().map(|&d| opacity([d; 4])).collect();
        // More cover for a positive offset, less for a negative, step by step.
        for pair in seen.windows(2) {
            assert!(pair[1] > pair[0] + 0.005, "{shifts:?}: {seen:?}");
        }
        // Clamped either way, and one layer's offset moves that layer only.
        assert_eq!(opacity([2.0; 4]), opacity([MAX_COVER_SHIFT; 4]));
        assert_eq!(opacity([-2.0; 4]), opacity([-MAX_COVER_SHIFT; 4]));
        assert!(opacity([0.3, 0.0, 0.0, 0.0]) > seen[2] + 0.005);
        // The most negative clears the sky.
        assert!(
            opacity([-MAX_COVER_SHIFT; 4]) < 0.002,
            "{}",
            opacity([-1.0; 4])
        );
    }

    #[test]
    fn blended_ramps_run_from_one_moods_to_the_others() {
        use crate::skyfall::mood::{DAWN, NIGHT};
        let (night, dawn) = (Clouds::new(1, &NIGHT), Clouds::new(1, &DAWN));
        let mut blend = Clouds::new(1, &NIGHT);
        let close = |a: &[[f32; 3]], b: &[[f32; 3]]| {
            a.iter()
                .zip(b)
                .all(|(p, q)| p.iter().zip(q).all(|(x, y)| (x - y).abs() < 1e-3))
        };
        blend.blend_ramps(&NIGHT, &DAWN, 0.0);
        assert!(close(&blend.dark, &night.dark) && close(&blend.lit, &night.lit));
        blend.blend_ramps(&NIGHT, &DAWN, 1.0);
        assert!(close(&blend.dark, &dawn.dark) && close(&blend.lit, &dawn.lit));
        blend.blend_ramps(&NIGHT, &DAWN, 0.5);
        let mid = |a: &[[f32; 3]], b: &[[f32; 3]]| -> Vec<[f32; 3]> {
            a.iter()
                .zip(b)
                .map(|(p, q)| std::array::from_fn(|k| (p[k] + q[k]) / 2.0))
                .collect()
        };
        assert!(close(&blend.dark, &mid(&night.dark, &dawn.dark)));
        assert!(close(&blend.lit, &mid(&night.lit, &dawn.lit)));
        assert!(!close(&night.dark, &dawn.dark), "the moods' ramps differ");
    }

    #[test]
    fn about_two_in_five_runs_have_a_deck() {
        let decks = (0..2000u64).filter(|&seed| Clouds::has_deck(seed)).count();
        eprintln!("DECK {decks} of 2000 runs");
        assert!((700..=900).contains(&decks), "{decks}");
    }

    #[test]
    fn the_deck_comes_in_patches_of_small_cells_and_only_when_drawn() {
        // Looking 20 degrees up at several bearings, the deck alone: it covers some of the
        // sky, not all, in many small cells; drawn with the others it adds cover, and left out
        // it changes nothing.
        let clouds = Clouds::new(1, &crate::skyfall::mood::GLOAMING);
        let (width, height) = (480usize, 270usize);
        let (mut covered, mut sky, mut runs, mut added) = (0usize, 0usize, 0usize, 0usize);
        for yaw in [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0] {
            let mut view = crate::skyfall::camera::View::provisional(0.0);
            view.yaw = yaw;
            view.pitch = 20f32.to_radians();
            view.roll = 0.0;
            let frame = |layers: u8| CloudFrame {
                cover: [0.0; 4],
                projector: Projector::new(&view, width, height),
                drift: Clouds::drift(30.0),
                sun: (0.0, 0.0),
                sun_radius: 1.0,
                sun_heading: [0.3f32.sin(), 0.3f32.cos()],
                rows: Rows::All,
                layers,
                virga: 0.0,
                virga_fall: 0.0,
                lights: [None; MAX_LIGHTS],
            };
            let render = |layers: u8| {
                let mut out = vec![[0.0f32; 4]; width * height];
                clouds.render(
                    &mut out,
                    width,
                    height,
                    &frame(layers),
                    1,
                    &BandClock::new(false),
                );
                out
            };
            let (alone, without, with) = (render(1 << DECK), render(0b111), render(0b1111));
            for row in alone.chunks(width) {
                let mut inside = false;
                for p in row {
                    sky += 1;
                    let on = p[3] < 0.7;
                    covered += usize::from(on);
                    runs += usize::from(on && !inside);
                    inside = on;
                }
            }
            added += without
                .iter()
                .zip(&with)
                .filter(|(a, b)| b[3] < a[3] - 0.05)
                .count();
        }
        let share = covered as f32 / sky as f32;
        let mean_run = covered as f32 / runs.max(1) as f32;
        eprintln!(
            "DECK covers {share:.3} of the view in {runs} runs, {mean_run:.1} quarter px each; adds cover to {added}"
        );
        assert!((0.02..0.6).contains(&share), "{share}");
        assert!(runs >= 200 && mean_run < 25.0, "{runs} runs of {mean_run}");
        assert!(added * 2 >= covered, "{added} of {covered}");
    }

    #[test]
    fn a_meteor_in_a_layer_lights_the_cloud_round_it_and_nowhere_else() {
        // Looking north, 25 degrees up: a light 2 km up, 5 km north, in the mid layer, makes
        // the cloud near it brighter and the far side of the sky not; one far above every
        // layer changes nothing.
        let clouds = Clouds::new(1, &crate::skyfall::mood::GLOAMING);
        let (width, height) = (480usize, 270usize);
        let mut view = crate::skyfall::camera::View::provisional(0.0);
        view.yaw = 0.0;
        view.pitch = 25f32.to_radians();
        view.roll = 0.0;
        let projector = Projector::new(&view, width, height);
        let render = |light: Option<CloudLight>| {
            let frame = CloudFrame {
                cover: [0.0; 4],
                projector,
                drift: Clouds::drift(30.0),
                sun: (0.0, 0.0),
                sun_radius: 1.0,
                sun_heading: [0.3f32.sin(), 0.3f32.cos()],
                rows: Rows::All,
                layers: 0b111,
                virga: 0.0,
                virga_fall: 0.0,
                lights: [light, None, None, None],
            };
            let mut out = vec![[0.0f32; 4]; width * height];
            clouds.render(&mut out, width, height, &frame, 1, &BandClock::new(false));
            out
        };
        let light = |up: f32| CloudLight {
            at: [0.0, up, 5.0],
            power: 1.0,
            colour: [255.0, 220.0, 170.0],
        };
        let dark = render(None);
        let lit = render(Some(light(2.0)));
        let above = render(Some(light(30.0)));
        // Where the light is on screen, and how much brighter each pixel got.
        let (lx, ly, _) = projector.project_local(0.0, 2.0, 5.0).expect("in view");
        let (mut near, mut far, mut changed) = (0.0f32, 0.0f32, 0usize);
        for (i, (a, b)) in dark.iter().zip(&lit).enumerate() {
            let gain = (b[0] + b[1] + b[2]) - (a[0] + a[1] + a[2]);
            let (x, y) = ((i % width) as f32, (i / width) as f32);
            let off = (x - lx).hypot(y - ly);
            if off < 40.0 {
                near = near.max(gain);
            } else if off > 200.0 {
                far = far.max(gain);
            }
            changed += usize::from(gain > 1.0);
        }
        let unchanged = dark.iter().zip(&above).all(|(a, b)| a == b);
        eprintln!(
            "CLOUDLIGHT near +{near:.1}, far +{far:.2}, {changed} quarter px brighter; far above changes nothing: {unchanged}"
        );
        assert!(near > 20.0, "{near}");
        // Far off, under one level summed over the channels (measured 0.48).
        assert!(far < 1.0, "{far}");
        assert!(unchanged);
    }

    #[test]
    fn a_level_samples_its_field_back_at_texel_centres() {
        let mut rng = Rng::new(8);
        let field: Vec<f32> = (0..16 * 16).map(|_| rng.range(-3.0, 3.0)).collect();
        let level = Level::new(&field, 16, 1);
        for y in 0..16 {
            for x in 0..16 {
                // Texel centres sit half a texel in.
                let [value, _, _] = level.sample(x as f32 + 0.5, y as f32 + 0.5);
                let want = field[y * 16 + x];
                assert!(
                    (value - want).abs() <= 0.5 / TEXEL_SCALE + 1e-5,
                    "{x},{y}: {value} vs {want}"
                );
            }
        }
        // And the gradient channel holds the central difference.
        let [_, gx, _] = level.sample(5.5, 7.5);
        let want = (field[7 * 16 + 6] - field[7 * 16 + 4]) / 2.0;
        assert!(
            (gx - want).abs() <= 0.5 / TEXEL_SCALE + 1e-5,
            "{gx} vs {want}"
        );
    }

    #[test]
    fn texels_keep_four_thousandths_and_clamp_the_tails() {
        for value in [-7.99, -1.0, -0.00012, 0.0, 0.3337, 2.5, 7.99] {
            let back = f32::from(quantise(value)) / TEXEL_SCALE;
            assert!(
                (back - value).abs() <= 0.5 / TEXEL_SCALE + 1e-6,
                "{value} -> {back}"
            );
        }
        assert_eq!(quantise(100.0), i16::MAX);
        assert_eq!(quantise(-100.0), i16::MIN);
        // A real field stays inside the range: nothing clamps.
        let clouds = Clouds::new(3, &crate::skyfall::mood::NIGHT);
        for texture in &clouds.textures {
            for level in &texture.levels {
                assert!(
                    level
                        .texels
                        .iter()
                        .all(|t| t.iter().all(|&c| c > i16::MIN && c < i16::MAX))
                );
            }
        }
    }

    #[test]
    fn mips_average_and_wrap() {
        let field: Vec<f32> = (0..FIELD * FIELD).map(|i| (i % 7) as f32).collect();
        let texture = Texture::new(&field, FIELD);
        assert_eq!(texture.levels.len(), 7);
        let mean = field.iter().sum::<f32>() / field.len() as f32;
        let top = texture.levels.last().unwrap();
        let top_mean = top
            .texels
            .iter()
            .map(|t| f32::from(t[0]) / TEXEL_SCALE)
            .sum::<f32>()
            / top.texels.len() as f32;
        assert!((top_mean - mean).abs() < 1e-3);
        // Sampling one tile over lands on the same value.
        let a = texture.sample_lod(1.3, 10.25, 77.5);
        let b = texture.sample_lod(1.3, 10.25 + FIELD as f32, 77.5 - FIELD as f32);
        assert!((0..3).all(|i| (a[i] - b[i]).abs() < 1e-4));
    }

    #[test]
    fn bilinear_hits_texel_centres_and_blends_between() {
        let texels = vec![[0.0f32], [1.0], [2.0], [3.0]];
        assert_eq!(bilinear(&texels, 2, 0.0, 0.0), [0.0]);
        assert_eq!(bilinear(&texels, 2, 1.0, 1.0), [3.0]);
        assert_eq!(bilinear(&texels, 2, 0.5, 0.0), [0.5]);
        assert_eq!(bilinear(&texels, 2, 2.0, 0.0), [0.0]);
    }

    #[test]
    fn quarter_samples_clamp_at_the_edges() {
        let quarter = vec![[1.0, 0.0, 0.0, 0.5], [3.0, 0.0, 0.0, 0.5]];
        assert_eq!(sample_quarter(&quarter, 2, 1, 0, 0)[0], 1.0);
        assert_eq!(sample_quarter(&quarter, 2, 1, 3, 0)[0], 3.0);
        assert_eq!(sample_quarter(&quarter, 2, 1, 1, 0)[0], 1.5);
    }

    #[test]
    fn quarter_rows_match_the_reference_sampler() {
        let mut rng = Rng::new(2);
        for (qw, qh) in [(1, 1), (2, 3), (5, 4), (17, 9)] {
            let quarter: Vec<[f32; 4]> = (0..qw * qh)
                .map(|_| std::array::from_fn(|_| rng.unit()))
                .collect();
            // Every half-resolution pixel a quarter buffer of this size serves.
            for y in 0..qh * 2 {
                let row = QuarterRow::new(|q| &quarter[q * qw..(q + 1) * qw], qh, y);
                for x in 0..qw * 2 {
                    let (a, b) = (row.at(x), sample_quarter(&quarter, qw, qh, x, y));
                    assert!(
                        (0..4).all(|c| (a[c] - b[c]).abs() < 1e-5),
                        "{qw}x{qh} at {x},{y}: {a:?} vs {b:?}"
                    );
                }
                // A run filled from any start column matches column by column.
                for start in 0..qw * 2 {
                    let mut run = vec![[0.0f32; 4]; qw * 2 - start];
                    row.fill(start, &mut run);
                    for (offset, got) in run.iter().enumerate() {
                        let want = row.at(start + offset);
                        assert!(
                            (0..4).all(|c| (got[c] - want[c]).abs() < 1e-6),
                            "{qw}x{qh} from {start} at {}: {got:?} vs {want:?}",
                            start + offset
                        );
                    }
                }
            }
        }
    }
}
