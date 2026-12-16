//! Three cloud layers, each a perspective plane overhead at its own altitude (a mode-7
//! ceiling): a high thin cirrus band, mid storm clouds, and a low dark rolling band near the
//! horizon. Their density comes from tileable FFT fields made once, morphed over time by a
//! slowly drifting domain warp, and shaded with meteor-background's dark and lit ramps.
//!
//! Layers are drawn at quarter resolution into premultiplied colour plus transmittance, and
//! the scene samples that bilinearly, so clouds stay soft.

use super::{
    camera::Projector,
    fb::costed_bands,
    fft::{Fft2, spectral_pair},
    mood::Mood,
    noise::Rng,
    profile::BandClock,
    sky::{gradient, smoothstep},
};

const FIELD: usize = 256;
const WARP: usize = 64;
const RAMP_LUT: usize = 256;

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

/// World units are kilometres: the planes sit 0.6, 2 and 6 km over the eye.
const METRES_PER_UNIT: f64 = 1000.0;
/// The weather: a slow, broad field of humidity (the warp texture, sampled this coarsely, in
/// warp texels per kilometre: about a 40 km cycle) that drifts across the wind at this
/// speed, in kilometres a second, and shifts each layer's coverage threshold by this much per
/// unit of the field, so clouds form and thin as it passes rather than only sliding.
const WEATHER_SCALE: f32 = 1.6;
const WEATHER_DRIFT: [f64; 2] = [-0.06, 0.1];
const WEATHER_SWING: f32 = 0.16;

/// A top edge far above any view, for layers that are not bands. Finite, so the fade
/// arithmetic never meets infinity times zero.
const NO_TOP: (f32, f32) = (1.0e3, 2.0e3);

/// Front to back: low, mid, high. Drawing front to back lets a dense near layer hide the rest.
pub const LAYERS: [Layer; 3] = [
    // Low, darker rolling band near the horizon.
    Layer {
        altitude: 0.6,
        scale: 9.0,
        wind: [1.1, 0.3],
        warp_scale: 0.9,
        warp_drift: [0.0065, -0.0045],
        warp_push: 14.0,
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
        wind: [0.55, 0.175],
        warp_scale: 0.35,
        warp_drift: [-0.004, 0.0055],
        warp_push: 18.0,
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
        wind: [0.3, -0.075],
        warp_scale: 0.12,
        warp_drift: [0.003, 0.002],
        warp_push: 10.0,
        threshold: 0.7,
        softness: 0.4,
        opacity: 0.32,
        underlight: 0.5,
        edgelight: 0.5,
        fade: (0.04, 0.12),
        top: NO_TOP,
        field: 0,
    },
];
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
    dark: Vec<[f32; 3]>,
    lit: Vec<[f32; 3]>,
}

/// What a frame's cloud pass needs besides the clouds: the view on the quarter buffer, the
/// time, the sun's position there and its radius in quarter pixels, and the direction toward
/// the sun across the cloud planes.
pub struct CloudFrame {
    pub projector: Projector,
    /// Each layer's drift at this time, from [`Clouds::drift`].
    pub drift: [Drift; 3],
    pub sun: (f32, f32),
    pub sun_radius: f32,
    pub sun_heading: [f32; 2],
    /// Which sky rows to redraw; the rest keep what an earlier frame drew.
    pub rows: Rows,
    /// Which layers to draw, bit i for `LAYERS[i]`: all of them but when profiling one.
    pub layers: u8,
}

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
            .filter(|layer| tan_el > layer.fade.0 && tan_el < layer.top.1)
            .count();
        0.2 + layers as f32
    }
}

/// Moves a `width`-wide buffer's contents `dx` pixels right and `dy` down; what comes into
/// view at an edge repeats the old edge until its row is next redrawn.
pub fn scroll(buffer: &mut [[f32; 4]], width: usize, dx: i32, dy: i32) {
    let height = buffer.len() / width.max(1);
    if dx == 0 && dy == 0 || width == 0 {
        return;
    }
    let (adx, ady) = (dx.unsigned_abs() as usize, dy.unsigned_abs() as usize);
    if adx >= width || ady >= height {
        return;
    }
    if dy > 0 {
        buffer.copy_within(..(height - ady) * width, ady * width);
    } else if dy < 0 {
        buffer.copy_within(ady * width.., 0);
    }
    if dx != 0 {
        for row in buffer.chunks_exact_mut(width) {
            if dx > 0 {
                row.copy_within(..width - adx, adx);
                let edge = row[adx];
                row[..adx].fill(edge);
            } else {
                row.copy_within(adx.., 0);
                let edge = row[width - adx - 1];
                row[width - adx..].fill(edge);
            }
        }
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
    /// Where the weather field sits under this layer, in warp texels.
    pub weather: [f32; 2],
}

impl Clouds {
    /// Each layer's drift at `time` with the eye at world position `camera`, in metres: the
    /// wind, and the ship's travel under planes fixed in the world. The fields tile, so the
    /// offsets are wrapped to a tile in f64 and keep full precision however long the scene
    /// runs.
    pub fn drift(time: f64, camera: (f64, f64)) -> [Drift; 3] {
        let eye = [camera.0 / METRES_PER_UNIT, camera.1 / METRES_PER_UNIT];
        let wrap = |offset: f64, tile: usize| offset.rem_euclid(tile as f64) as f32;
        let mut index = 0.0;
        LAYERS.map(|layer| {
            index += 1.0;
            let wind: [f32; 2] = std::array::from_fn(|i| {
                let offset = eye[i] * f64::from(layer.scale) + f64::from(layer.wind[i]) * time;
                wrap(offset, FIELD)
            });
            let warp: [f32; 2] = std::array::from_fn(|i| {
                let offset = eye[i] * f64::from(layer.warp_scale)
                    + f64::from(layer.warp_drift[i]) * WARP as f64 * time;
                wrap(offset, WARP)
            });
            // Each layer sees its own stretch of the weather, a little apart from the others.
            let weather: [f32; 2] = std::array::from_fn(|i| {
                let offset = (eye[i] + WEATHER_DRIFT[i] * time) * f64::from(WEATHER_SCALE);
                wrap(offset + 17.0 * index, WARP)
            });
            Drift {
                wind,
                warp,
                weather,
            }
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
        let ramp = |stops: &[(f32, u32)]| {
            (0..RAMP_LUT)
                .map(|i| gradient(stops, i as f32 / (RAMP_LUT - 1) as f32))
                .collect()
        };
        Self {
            textures,
            warp,
            dark: ramp(mood.cloud_dark),
            lit: ramp(mood.cloud_lit),
        }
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
        for (offset, row) in band.chunks_exact_mut(width).enumerate() {
            let y = first_row + offset;
            if frame.redraws(y, height) {
                self.render_row(row, y, frame);
            }
        }
    }

    fn render_row(&self, row: &mut [[f32; 4]], y: usize, frame: &CloudFrame) {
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
        let rows = std::array::from_fn::<_, 3, _>(|i| {
            let layer = &LAYERS[i];
            let k = layer.altitude / up;
            // A step down the screen covers the most ground: it picks the mip level.
            let footprint = k * p.cos_pitch * inv_focal / up * layer.scale;
            let drift = frame.drift[i];
            RowLayer {
                layer,
                k,
                mip: self.textures[layer.field].mip(footprint.max(1.0).log2()),
                wind: drift.wind,
                warp: drift.warp,
                weather: drift.weather,
                cover_low: layer.threshold - layer.softness,
                cover_inv: 0.5 / layer.softness,
                fade_inv: 1.0 / (layer.fade.1 - layer.fade.0),
                top_inv: 1.0 / (layer.top.1 - layer.top.0),
            }
        });
        for (x, out) in row.iter_mut().enumerate() {
            let xc = x as f32 + 0.5;
            let dx = (xc - p.cx) * inv_focal;
            let tan_el = up / (dx * dx + forward * forward).sqrt();
            let sun_dx = xc - frame.sun.0;
            let sun_near = 1.0 / (1.0 + (sun_dx * sun_dx + sun_dy2) * inv_sun_r2);
            let glow = 1.0 / (1.0 + tan_el * 9.0);
            let (mut colour, mut transmit) = ([0.0f32; 3], 1.0f32);
            for (index, row_layer) in rows.iter().enumerate() {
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
                let warp = bilinear(
                    &self.warp,
                    WARP,
                    wx * layer.warp_scale + row_layer.warp[0],
                    wz * layer.warp_scale + row_layer.warp[1],
                );
                let u = wx * layer.scale + row_layer.wind[0] + warp[0] * layer.warp_push;
                let v = wz * layer.scale + row_layer.wind[1] + warp[1] * layer.warp_push;
                let [value, gx, gy] = row_layer.mip.sample(u, v);
                // Humid air lowers the threshold, dry air raises it.
                let [humid, _] = bilinear(
                    &self.warp,
                    WARP,
                    wx * WEATHER_SCALE + row_layer.weather[0],
                    wz * WEATHER_SCALE + row_layer.weather[1],
                );
                let cover = unit_smooth(
                    (value - row_layer.cover_low + WEATHER_SWING * humid) * row_layer.cover_inv,
                );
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
                transmit *= 1.0 - alpha;
                if transmit < 1.0 / 512.0 {
                    break;
                }
            }
            *out = [colour[0], colour[1], colour[2], transmit];
        }
    }
}

/// One layer's state for one row.
struct RowLayer<'a> {
    layer: &'a Layer,
    /// Plane distance per unit of ray: the point under a ray is `k * (dx, forward)`.
    k: f32,
    mip: Mip<'a>,
    wind: [f32; 2],
    warp: [f32; 2],
    weather: [f32; 2],
    cover_low: f32,
    cover_inv: f32,
    fade_inv: f32,
    top_inv: f32,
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

    #[test]
    fn the_planes_stay_put_as_the_ship_sails_and_the_weather_moves_across_them() {
        let wrapped = |a: f32, b: f32, tile: usize| (b - a).rem_euclid(tile as f32);
        // A kilometre of travel moves each layer's field by its scale, in texels.
        let (here, there) = (
            Clouds::drift(30.0, (0.0, 0.0)),
            Clouds::drift(30.0, (1000.0, 0.0)),
        );
        for (layer, (a, b)) in LAYERS.iter().zip(here.iter().zip(&there)) {
            let moved = wrapped(a.wind[0], b.wind[0], FIELD);
            assert!(
                (moved - layer.scale).abs() < 1e-3,
                "{moved} vs {}",
                layer.scale
            );
            assert_eq!(a.wind[1], b.wind[1]);
        }
        // Over a minute the weather slides by its drift, not with the wind.
        let (now, later) = (
            Clouds::drift(0.0, (0.0, 0.0)),
            Clouds::drift(60.0, (0.0, 0.0)),
        );
        let slid = wrapped(now[1].weather[1], later[1].weather[1], WARP);
        let want = (WEATHER_DRIFT[1] * 60.0) as f32 * WEATHER_SCALE;
        assert!((slid - want).abs() < 1e-3, "{slid} vs {want}");
        // And each layer sees a different stretch of it.
        assert_ne!(now[0].weather, now[1].weather);
    }

    #[test]
    fn drift_stays_within_a_tile_however_long_the_scene_runs() {
        for time in [0.0, 1.0, 95.5, 3600.0 * 24.0, 3600.0 * 24.0 * 365.0] {
            for drift in Clouds::drift(time, (0.0, 0.0)) {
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
            let (a, b) = (
                Clouds::drift(time, (0.0, 0.0))[1],
                Clouds::drift(time + 1.0 / 60.0, (0.0, 0.0))[1],
            );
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
        let clouds = Clouds::new(1, &crate::skyfall::mood::NIGHT);
        let view = crate::skyfall::camera::View::provisional(5.0);
        let (width, height) = (48, 27);
        let projector = Projector::new(&view, width, height);
        let sky = projector.horizon.ceil() as usize;
        let frame = |rows| CloudFrame {
            projector,
            drift: Clouds::drift(5.0, (0.0, 0.0)),
            sun: (30.0, 18.0),
            sun_radius: 1.0,
            sun_heading: [0.2, 0.98],
            rows,
            layers: 0b111,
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
    fn scrolling_moves_the_buffer_and_repeats_its_edges() {
        let (w, h) = (5usize, 4usize);
        let cell = |x: usize, y: usize| [x as f32, y as f32, 0.0, 1.0];
        let fresh = || (0..w * h).map(|i| cell(i % w, i / w)).collect::<Vec<_>>();
        // Two right, one down: each pixel shows what was up and to the left of it.
        let mut b = fresh();
        scroll(&mut b, w, 2, 1);
        assert_eq!(b[3 * w + 4], cell(2, 2));
        assert_eq!(b[w + 2], cell(0, 0));
        // Columns that came in repeat the old edge.
        assert_eq!(b[w], b[w + 2]);
        // One left, two up.
        let mut b = fresh();
        scroll(&mut b, w, -1, -2);
        assert_eq!(b[0], cell(1, 2));
        assert_eq!(b[w + 3], cell(4, 3));
        assert_eq!(b[w + 4], b[w + 3]);
        // No move, or a move past the edge, leaves it alone.
        let mut b = fresh();
        scroll(&mut b, w, 0, 0);
        scroll(&mut b, w, 9, 0);
        assert_eq!(b, fresh());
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
