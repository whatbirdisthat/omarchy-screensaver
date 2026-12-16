//! The ground: an ocean in front, a coast, mountains behind it and prairie beyond, flown over
//! at a calm speed. Faces are filled darkly at half resolution, lit by the sun, and a bottle
//! green wireframe is drawn over them at full resolution.
//!
//! The zones sit at fixed distances ahead of the camera, a treadmill the ground scrolls
//! through, so the mountains always stay in the background. The grid is world-fixed, so its
//! lines flow with the ground rather than swimming over it. It is eight nested levels, each a
//! ring of rows twice as far apart as the one before and covering twice the distance. Rows are
//! made once, when they come into range; near each level's far edge its in-between vertices
//! morph onto the next level's, so the levels meet without seams or popping.

use std::sync::RwLock;

use super::{
    noise::Perlin,
    palette::hex,
    sky::{SUN, gradient, smoothstep},
    vector::{Band, End, ceil, floor, line},
};

/// Eye height over the sea, and flying speed, in metres and metres a second.
pub const CAMERA_HEIGHT: f32 = 40.0;
pub const SPEED: f64 = 30.0;
pub const LEVELS: usize = 8;
/// Columns per level; column `j` sits at `(j - HALF) * spacing` across the view.
const COLS: usize = 113;
const HALF: i64 = 56;
/// Rows a level's ring holds: its drawn rows plus one either side for normals and morphs.
const RING: usize = 26;
const NEAR: f64 = 128.0;
const SPACING: f64 = 8.0;

/// Zone edges, in metres ahead of the camera.
const COAST: (f32, f32) = (1100.0, 1500.0);
const MOUNTAINS_IN: (f32, f32) = (2500.0, 3500.0);
const MOUNTAINS_OUT: (f32, f32) = (6000.0, 8000.0);
const PRAIRIE: (f32, f32) = (6500.0, 9000.0);
const PEAK: f32 = 420.0;

const LAND_DARK: u32 = 0x010201;
const LAND_LIT: u32 = 0x121a08;
const OCEAN_DARK: u32 = 0x010406;
const OCEAN_LIT: u32 = 0x031014;
const HAZE: u32 = 0x22091a;
const HAZE_STRENGTH: f32 = 0.25;
const LAND_LINES: [(f32, u32); 5] = [
    (0.0, 0x000402),
    (0.30, 0x010b05),
    (0.55, 0x03160a),
    (0.80, 0x072914),
    (1.0, 0x0f4524),
];
const OCEAN_LINES: [(f32, u32); 3] = [(0.0, 0x000303), (0.55, 0x02120f), (1.0, 0x063530)];
const PULSE: u32 = 0x1a5c34;
/// Lines fade out between these on-screen gaps to their neighbours, in canvas pixels.
const THIN_GAP: (f32, f32) = (4.0, 10.0);
const PULSE_STRENGTH: f32 = 0.5;
/// A shockwave's ring speed, width and life, in metres, metres and seconds.
const SHOCK_SPEED: f32 = 350.0;
const SHOCK_WIDTH: f32 = 90.0;
const SHOCK_LIFE: f32 = 6.0;
pub const MAX_IMPACTS: usize = 4;

/// Each level's spacing, and the distances its rows cover.
fn level(l: usize) -> (f64, f64, f64) {
    let scale = (1u64 << l) as f64;
    (SPACING * scale, NEAR * scale, 2.0 * NEAR * scale)
}

/// A meteor strike on the prairie, for the shockwave through the wireframe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    pub x: f32,
    /// World distance along the flight, in metres.
    pub z: f64,
    pub time: f64,
}

/// How much a shockwave lifts line brightness at world point (x, z) at `time`: a ring
/// spreading from the impact and fading over its life.
pub fn shock_lift(impact: &Impact, time: f64, x: f32, z: f64) -> f32 {
    let age = (time - impact.time) as f32;
    if !(0.0..SHOCK_LIFE).contains(&age) {
        return 0.0;
    }
    let dz = (z - impact.z) as f32;
    let dist = ((x - impact.x).powi(2) + dz * dz).sqrt();
    let off = (dist - SHOCK_SPEED * age) / SHOCK_WIDTH;
    if off.abs() > 3.0 {
        return 0.0;
    }
    (-off * off).exp() * (1.0 - age / SHOCK_LIFE)
}

/// One grid vertex this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertex {
    /// Full-resolution canvas position.
    pub sx: f32,
    pub sy: f32,
    /// Distance along the view.
    pub depth: f32,
    /// Lambert light from the sun, 0 to 1.
    pub shade: f32,
    /// Line brightness, 0 to 1, before fading.
    pub bright: f32,
    /// How much land rather than sea, 0 to 1.
    pub land: f32,
    /// How far an in-between vertex has morphed onto the coarser level; its lines fade by it.
    pub morph: f32,
    /// Shockwave brightness lift.
    pub lift: f32,
    /// How much the lines through this vertex along its row, and down its column, show:
    /// they thin out where neighbouring lines crowd closer than a few pixels on screen.
    pub thin_row: f32,
    pub thin_col: f32,
    /// The face shading curve and the haze, worked out here once rather than per face.
    pub relief: f32,
    pub haze: f32,
    pub visible: bool,
}

/// What a frame's terrain needs from the scene.
#[derive(Clone, Copy, Debug)]
pub struct TerrainFrame {
    pub camera_z: f64,
    pub time: f64,
    pub sin_yaw: f32,
    pub cos_yaw: f32,
    /// The full-resolution canvas projection: focal length, centre column and horizon row.
    pub focal: f32,
    pub cx: f32,
    pub horizon: f32,
    pub impacts: [Option<Impact>; MAX_IMPACTS],
}

/// One level's ring of rows and this frame's vertices.
pub struct LevelData {
    /// Per ring slot and column: mountain, prairie and coast noise.
    base: Vec<[f32; 3]>,
    /// Absolute rows `generated.0..generated.1` are in the ring.
    generated: (i64, i64),
    /// This frame's drawn rows, `first..=last`, and their vertices row by row.
    pub first: i64,
    pub last: i64,
    pub vertices: Vec<Vertex>,
    heights: Vec<f32>,
}

impl LevelData {
    pub fn rows(&self) -> usize {
        (self.last - self.first + 1).max(0) as usize
    }

    pub fn vertex(&self, row: usize, col: usize) -> &Vertex {
        &self.vertices[row * COLS + col]
    }

    /// Whether absolute row `first + row` is in between the coarser level's rows.
    pub fn odd_row(&self, row: usize) -> bool {
        (self.first + row as i64).rem_euclid(2) == 1
    }
}

pub fn odd_col(col: usize) -> bool {
    (col as i64 - HALF).rem_euclid(2) == 1
}

pub const fn cols() -> usize {
    COLS
}

pub struct Terrain {
    pub levels: Vec<RwLock<LevelData>>,
    ridges: Perlin,
    rolling: Perlin,
    shore: Perlin,
    sine: Vec<f32>,
}

const SINE: usize = 1024;
/// Ocean swell: wave numbers across and along the view, in radians a metre, and angular
/// speed in radians a second; and how much each adds.
const WAVES: [(f32, f32, f32); 3] = [(0.11, 0.093, 0.9), (-0.071, 0.137, 1.3), (0.19, -0.05, 0.7)];
const WAVE_WEIGHTS: [f32; 3] = [1.0, 0.6, 0.4];

/// A wave's phase at `time`, wrapped to a turn so long sessions keep precision.
fn time_phase(time: f32, speed: f32) -> f32 {
    (time * speed).rem_euclid(std::f32::consts::TAU)
}

impl Terrain {
    pub fn new(seed: u64) -> Self {
        let levels = (0..LEVELS)
            .map(|_| {
                RwLock::new(LevelData {
                    base: vec![[0.0; 3]; RING * COLS],
                    generated: (0, 0),
                    first: 0,
                    last: -1,
                    vertices: vec![Vertex::default(); RING * COLS],
                    heights: vec![0.0; RING * COLS],
                })
            })
            .collect();
        Self {
            levels,
            ridges: Perlin::new(seed ^ 0x5249_4447),
            rolling: Perlin::new(seed ^ 0x524f_4c4c),
            shore: Perlin::new(seed ^ 0x5348_4f52),
            sine: (0..=SINE)
                .map(|i| (i as f32 / SINE as f32 * std::f32::consts::TAU).sin())
                .collect(),
        }
    }

    /// Makes every level's rows for a camera at `camera_z`: the startup cost.
    pub fn warm(&self, camera_z: f64) {
        for l in 0..LEVELS {
            let mut data = self.levels[l].write().expect("terrain level lock");
            let (first, last) = drawn_rows(l, camera_z);
            self.generate(l, &mut data, first - 1, last + 1);
        }
    }

    /// Brings level `l` up to this frame: new rows into its ring, then its vertices.
    pub fn prepare(&self, l: usize, frame: &TerrainFrame) {
        let mut data = self.levels[l].write().expect("terrain level lock");
        let (first, last) = drawn_rows(l, frame.camera_z);
        self.generate(l, &mut data, first - 1, last + 1);
        data.first = first;
        data.last = last;
        self.vertices(l, &mut data, frame);
    }

    fn generate(&self, l: usize, data: &mut LevelData, lo: i64, hi: i64) {
        let (spacing, _, _) = level(l);
        let (old_lo, old_hi) = data.generated;
        for k in lo..=hi {
            if (old_lo..old_hi).contains(&k) {
                continue;
            }
            let slot = k.rem_euclid(RING as i64) as usize;
            let z = k as f64 * spacing;
            for j in 0..COLS {
                let x = (j as i64 - HALF) as f64 * spacing;
                data.base[slot * COLS + j] = self.noise(x, z);
            }
        }
        data.generated = (lo, hi + 1);
    }

    /// Mountain, prairie and coast noise at a world point. Inputs are wrapped to the noise's
    /// 256-unit period in f64, so they keep their precision however far the flight goes.
    fn noise(&self, x: f64, z: f64) -> [f32; 3] {
        let at = |scale: f64| {
            (
                (x / scale).rem_euclid(256.0) as f32,
                (z / scale).rem_euclid(256.0) as f32,
            )
        };
        let (rx, rz) = at(900.0);
        let (mx, mz) = at(4000.0);
        let (px, pz) = at(1500.0);
        let (cx, cz) = at(300.0);
        let ridge = self.ridges.ridged2(rx, rz, 5, 2.0, 0.5);
        let ranges = smoothstep(-0.25, 0.35, self.rolling.fbm2(mx, mz, 2, 2.0, 0.5));
        [
            ridge.powf(1.6) * ranges,
            self.rolling.fbm2(px + 91.0, pz - 37.0, 3, 2.0, 0.5),
            self.shore.fbm2(cx, cz, 3, 2.0, 0.5),
        ]
    }

    /// sin from the table. Truncation stands in for floor: no libm call on CPUs without SSE4.1.
    fn sin(&self, phase: f32) -> f32 {
        let turns = phase * (1.0 / std::f32::consts::TAU);
        let whole = turns as i32 - i32::from(turns < 0.0);
        let t = (turns - whole as f32).clamp(0.0, 1.0) * SINE as f32;
        let i = (t as usize).min(SINE - 1);
        let f = t - i as f32;
        self.sine[i] + (self.sine[(i + 1).min(SINE)] - self.sine[i]) * f
    }

    fn vertices(&self, l: usize, data: &mut LevelData, frame: &TerrainFrame) {
        let (spacing, near, far) = level(l);
        let rows = data.rows();
        let time = frame.time as f32;
        let wave_amp = 1.1 * (1.0 - smoothstep(16.0, 48.0, spacing as f32));
        // The same for every vertex this frame.
        let wave_time = WAVES.map(|(_, _, speed)| time_phase(time, speed));
        let shimmer_time = time_phase(time, 0.6);
        // Heights for the drawn rows and one either side.
        let height_rows = rows + 2;
        for r in 0..height_rows {
            let k = data.first - 1 + r as i64;
            let slot = k.rem_euclid(RING as i64) as usize;
            let z = k as f64 * spacing;
            let d = (z - frame.camera_z) as f32;
            let land = smoothstep(COAST.0, COAST.1, d);
            let mountains = smoothstep(MOUNTAINS_IN.0, MOUNTAINS_IN.1, d)
                * (1.0 - smoothstep(MOUNTAINS_OUT.0, MOUNTAINS_OUT.1, d));
            let prairie = smoothstep(PRAIRIE.0, PRAIRIE.1, d);
            // Each wave's phase along z, in f64 and wrapped to a turn, so it never seams.
            let zp = WAVES
                .map(|(_, kz, _)| (z * f64::from(kz)).rem_euclid(std::f64::consts::TAU) as f32);
            for j in 0..COLS {
                let x = (j as i64 - HALF) as f32 * spacing as f32;
                let [ridge, rolling, shore] = data.base[slot * COLS + j];
                let wave = if wave_amp > 0.0 && land < 1.0 {
                    wave_amp
                        * WAVES
                            .iter()
                            .zip(zp)
                            .zip(WAVE_WEIGHTS)
                            .zip(wave_time)
                            .map(|((((kx, _, _), zp), weight), wt)| {
                                weight * self.sin(x * kx + zp - wt)
                            })
                            .sum::<f32>()
                } else {
                    0.0
                };
                let ground = (3.0 + 9.0 * shore).max(0.5)
                    + mountains * PEAK * ridge
                    + prairie * (8.0 + 14.0 * rolling);
                data.heights[r * COLS + j] = wave + (ground - wave) * land;
            }
        }
        let light = SUN.light();
        let morph_from = (far - 0.4 * (far - near)) as f32;
        let last_level = l + 1 == LEVELS;
        let sun_tan = (SUN.azimuth - frame.sin_yaw.atan2(frame.cos_yaw)).tan();
        let inv_2s = 1.0 / (2.0 * spacing as f32);
        for r in 0..rows {
            let hr = r + 1;
            let k = data.first + r as i64;
            let z = k as f64 * spacing;
            let zr = (z - frame.camera_z) as f32;
            let land = smoothstep(COAST.0, COAST.1, zr);
            let morph = if last_level {
                0.0
            } else {
                smoothstep(morph_from, far as f32, zr)
            };
            let odd_k = k.rem_euclid(2) == 1;
            let shimmer_z = (z * 0.04).rem_euclid(std::f64::consts::TAU) as f32;
            for j in 0..COLS {
                let h = |rr: usize, jj: usize| data.heights[rr * COLS + jj];
                let mut y = h(hr, j);
                let odd_j = odd_col(j);
                if morph > 0.0 && (odd_k || odd_j) {
                    let target = match (odd_k, odd_j) {
                        (true, true) => {
                            (h(hr - 1, j - 1)
                                + h(hr - 1, j + 1)
                                + h(hr + 1, j - 1)
                                + h(hr + 1, j + 1))
                                / 4.0
                        }
                        (true, false) => (h(hr - 1, j) + h(hr + 1, j)) / 2.0,
                        _ => (h(hr, j - 1) + h(hr, j + 1)) / 2.0,
                    };
                    y += (target - y) * morph;
                }
                let (jl, jr) = (j.saturating_sub(1), (j + 1).min(COLS - 1));
                let dhdx = (h(hr, jr) - h(hr, jl)) * inv_2s * 2.0 / (jr - jl) as f32;
                let dhdz = (h(hr + 1, j) - h(hr - 1, j)) * inv_2s;
                let n = [-dhdx, 1.0, -dhdz];
                let len = (n[0] * n[0] + 1.0 + n[2] * n[2]).sqrt();
                let lit = ((n[0] * light[0] + n[1] * light[1] + n[2] * light[2]) / len).max(0.0);
                let shade = (lit * 6.0).min(1.0);
                let x = (j as i64 - HALF) as f32 * spacing as f32;
                let xc = x * frame.cos_yaw - zr * frame.sin_yaw;
                let zc = x * frame.sin_yaw + zr * frame.cos_yaw;
                let visible = zc > 1.0;
                let inv = 1.0 / zc.max(1.0);
                let distance = zc.max(1.0);
                let mut bright = (0.9 - 0.45 * smoothstep(150.0, 9000.0, distance))
                    * (1.0 - 0.85 * smoothstep(6000.0, 26000.0, distance))
                    * (0.75 + 0.25 * shade);
                if land < 1.0 {
                    // A gentle glint where the sun's reflection lies, shimmering with the
                    // waves rather than flickering.
                    let off = (xc * inv - sun_tan) / 0.08;
                    let toward = (-off * off).exp();
                    let shimmer = 0.5 + 0.5 * self.sin(x * 0.05 + shimmer_z - shimmer_time);
                    bright += 0.3 * toward * shimmer * (1.0 - land);
                }
                let lift = frame
                    .impacts
                    .iter()
                    .flatten()
                    .map(|impact| shock_lift(impact, frame.time, x, z))
                    .fold(0.0f32, f32::max);
                data.vertices[r * COLS + j] = Vertex {
                    sx: frame.cx + frame.focal * xc * inv,
                    sy: frame.horizon - frame.focal * (y - CAMERA_HEIGHT) * inv,
                    depth: distance,
                    shade,
                    bright: bright.clamp(0.0, 1.0),
                    land,
                    morph,
                    lift,
                    thin_row: 1.0,
                    thin_col: 1.0,
                    relief: shade * shade.sqrt(),
                    haze: HAZE_STRENGTH * (1.0 - (-distance / 7000.0).exp()),
                    visible,
                };
            }
        }
        // Thin crowded lines: a row line fades as the next row closes to within a few pixels
        // on screen, a column line as the next column does.
        let thin = |gap: f32| smoothstep(THIN_GAP.0, THIN_GAP.1, gap);
        for r in 0..rows {
            let next_r = if r + 1 < rows {
                r + 1
            } else {
                r.saturating_sub(1)
            };
            for j in 0..COLS {
                let next_j = if j + 1 < COLS { j + 1 } else { j - 1 };
                let v = data.vertices[r * COLS + j];
                let below = data.vertices[next_r * COLS + j];
                let beside = data.vertices[r * COLS + next_j];
                let gap_y = (v.sy - below.sy).abs();
                let gap_x = (v.sx - beside.sx).abs();
                let out = &mut data.vertices[r * COLS + j];
                out.thin_row = thin(gap_y);
                out.thin_col = thin(gap_x);
            }
        }
    }
}

/// The absolute rows level `l` draws for a camera at `camera_z`. Each level ends where the
/// next begins, on a row of the coarser grid.
pub fn drawn_rows(l: usize, camera_z: f64) -> (i64, i64) {
    let (spacing, _, far) = level(l);
    let start = if l == 0 {
        camera_z + NEAR
    } else {
        let (prev_spacing, _, prev_far) = level(l - 1);
        ((camera_z + prev_far) / (2.0 * prev_spacing)).ceil() * 2.0 * prev_spacing
    };
    let end = if l + 1 == LEVELS {
        camera_z + far
    } else {
        ((camera_z + far) / (2.0 * spacing)).ceil() * 2.0 * spacing
    };
    (
        (start / spacing).floor() as i64,
        (end / spacing).ceil() as i64,
    )
}

/// A filled face's colour as sRGB values: dark, lit in relief by the sun, hazed with distance.
/// `relief` is the shade curved by [`Vertex::relief`], `haze` as [`Vertex::haze`].
pub fn face_colour(relief: f32, land: f32, haze: f32) -> [f32; 3] {
    let lift = relief;
    let mix = |dark: u32, lit: u32| -> [f32; 3] {
        let (a, b) = (hex(dark), hex(lit));
        std::array::from_fn(|i| a[i] + (b[i] - a[i]) * lift)
    };
    let (sea, ground) = (mix(OCEAN_DARK, OCEAN_LIT), mix(LAND_DARK, LAND_LIT));
    let haze_colour = hex(HAZE);
    std::array::from_fn(|i| {
        let c = sea[i] + (ground[i] - sea[i]) * land;
        c + (haze_colour[i] - c) * haze
    })
}

/// A wireframe line's colour as sRGB values at brightness `bright`.
pub fn line_colour(bright: f32, land: f32, lift: f32) -> [f32; 3] {
    let (sea, ground) = (
        gradient(&OCEAN_LINES, bright),
        gradient(&LAND_LINES, bright),
    );
    let pulse = hex(PULSE);
    let k = (lift * PULSE_STRENGTH).clamp(0.0, PULSE_STRENGTH);
    std::array::from_fn(|i| {
        let c = sea[i] + (ground[i] - sea[i]) * land;
        c + (pulse[i] - c) * k
    })
}

/// A face colour packed for the half-resolution terrain buffer: sRGB values times 8 in the
/// low three bytes, so dark shades keep eighth-of-a-step precision until the dither.
pub fn pack(colour: [f32; 3]) -> u32 {
    // Adding a half and truncating rounds these non-negative values without a libm call.
    let q = |c: f32| (c * 8.0 + 0.5).clamp(0.0, 255.0) as u32;
    q(colour[0]) << 16 | q(colour[1]) << 8 | q(colour[2])
}

pub fn unpack(packed: u32) -> [f32; 3] {
    [
        ((packed >> 16) & 0xff) as f32 / 8.0,
        ((packed >> 8) & 0xff) as f32 / 8.0,
        (packed & 0xff) as f32 / 8.0,
    ]
}

/// No terrain at this half-resolution pixel.
pub const SKY: u16 = u16::MAX;

/// A depth for the terrain buffer: two metres a step.
pub fn depth_code(depth: f32) -> u16 {
    (depth * 0.5).clamp(0.0, 65534.0) as u16
}

/// A band of the half-resolution terrain buffer: depth and packed colour for rows
/// `first_row..first_row + rows`.
pub struct FillBand<'a> {
    pub depth: &'a mut [u16],
    pub colour: &'a mut [u32],
    pub width: usize,
    pub first_row: usize,
    pub rows: usize,
}

/// Fills every visible face, far to near so nearer faces paint over farther ones, into the
/// band. Vertex positions are full-resolution; the band is half.
pub fn fill(levels: &[&LevelData], band: &mut FillBand) {
    band.depth.fill(SKY);
    band.colour.fill(0);
    let (top, bottom) = (band.first_row as f32, (band.first_row + band.rows) as f32);
    for data in levels.iter().rev() {
        let rows = data.rows();
        for r in (0..rows.saturating_sub(1)).rev() {
            for j in 0..COLS - 1 {
                let q = [
                    data.vertex(r, j),
                    data.vertex(r, j + 1),
                    data.vertex(r + 1, j + 1),
                    data.vertex(r + 1, j),
                ];
                if !q.iter().all(|v| v.visible) {
                    continue;
                }
                let ys = q.map(|v| v.sy * 0.5);
                let (ymin, ymax) = ys
                    .iter()
                    .fold((f32::MAX, f32::MIN), |(lo, hi), &y| (lo.min(y), hi.max(y)));
                if ymax < top || ymin >= bottom {
                    continue;
                }
                let xs = q.map(|v| v.sx * 0.5);
                if xs.iter().all(|&x| x < 0.0) || xs.iter().all(|&x| x >= band.width as f32) {
                    continue;
                }
                let avg = |f: fn(&Vertex) -> f32| q.iter().map(|v| f(v)).sum::<f32>() / 4.0;
                let depth = avg(|v| v.depth);
                let colour = pack(face_colour(
                    avg(|v| v.relief),
                    avg(|v| v.land),
                    avg(|v| v.haze),
                ));
                let code = depth_code(depth);
                let p = [0, 1, 2, 3].map(|i| (xs[i], ys[i]));
                triangle(band, [p[0], p[1], p[2]], code, colour);
                triangle(band, [p[0], p[2], p[3]], code, colour);
            }
        }
    }
}

/// The columns `start..end` whose centres lie inside a triangle at height `y`.
fn span_at(p: &[(f32, f32); 3], y: f32, width: i64) -> (i64, i64) {
    let (mut xl, mut xr) = (f32::MAX, f32::MIN);
    for e in 0..3 {
        let (a, b) = (p[e], p[(e + 1) % 3]);
        if (a.1 <= y && b.1 > y) || (b.1 <= y && a.1 > y) {
            let x = a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0);
            xl = xl.min(x);
            xr = xr.max(x);
        }
    }
    if xr < xl {
        return (0, 0);
    }
    (
        ceil(xl - 0.5).clamp(0, width),
        ceil(xr - 0.5).clamp(0, width),
    )
}

/// Where a pixel column's centre line first meets a triangle, from the top.
fn top_at(p: &[(f32, f32); 3], xc: f32) -> f32 {
    let mut top = f32::MAX;
    for e in 0..3 {
        let (a, b) = (p[e], p[(e + 1) % 3]);
        if (a.0 <= xc && b.0 > xc) || (b.0 <= xc && a.0 > xc) {
            top = top.min(a.1 + (xc - a.0) / (b.0 - a.0) * (b.1 - a.1));
        }
    }
    top
}

/// Fills a triangle row by row. A pixel whose column meets the triangle at or above the row's
/// top is solid; one whose column meets it within the row takes the covered share of the row,
/// so silhouettes move by fractions of a pixel. Bottom edges are left full: a nearer face always
/// paints over them, and leaving them full lets no sky show through between faces.
fn triangle(band: &mut FillBand, p: [(f32, f32); 3], depth: u16, colour: u32) {
    let ymin = p.iter().map(|v| v.1).fold(f32::MAX, f32::min);
    let ymax = p.iter().map(|v| v.1).fold(f32::MIN, f32::max);
    let first = floor(ymin).max(band.first_row as i64);
    let last = floor(ymax).min((band.first_row + band.rows) as i64 - 1);
    let width = band.width as i64;
    let solid = colour | 0xff00_0000;
    for y in first..=last {
        let top = y as f32;
        let (s0, s1) = span_at(&p, top, width);
        // At the row's bottom, or just above the triangle's lowest point in its last row.
        let (b0, b1) = span_at(&p, (top + 1.0).min(ymax - 1e-4), width);
        let row = (y as usize - band.first_row) * band.width;
        if s1 > s0 {
            band.depth[row + s0 as usize..row + s1 as usize].fill(depth);
            band.colour[row + s0 as usize..row + s1 as usize].fill(solid);
        }
        // Over terrain already drawn solid, the edge takes the pixel-centre rule; only where
        // sky still shows does it take its exact share, which is the silhouette that moves.
        let (c0, c1) = span_at(&p, top + 0.5, width);
        let (lo, hi) = (b0.min(s0.max(b0)), b1.max(s1.min(b1)));
        for x in lo.min(b0)..hi.max(b1) {
            if (s0..s1).contains(&x) && s1 > s0 {
                continue;
            }
            let i = row + x as usize;
            if band.colour[i] >> 24 == 0xff {
                if (c0..c1).contains(&x) {
                    band.depth[i] = depth;
                    band.colour[i] = solid;
                }
                continue;
            }
            let share = top + 1.0 - top_at(&p, x as f32 + 0.5);
            if share > 0.0 {
                cover(band, i, share.min(1.0), depth, colour);
            }
        }
    }
}

/// Lays a face over a terrain pixel at partial coverage `alpha`, in integers.
fn cover(band: &mut FillBand, i: usize, alpha: f32, depth: u16, colour: u32) {
    let a = (alpha * 255.0 + 0.5) as u32;
    let old = band.colour[i];
    let old_a = old >> 24;
    // Coverage composes as a + old_a (1 - a); colour as the face over what was there, weighted
    // by how much of each shows.
    let out_a = a + old_a * (255 - a) / 255;
    if out_a == 0 {
        return;
    }
    let under = old_a * (255 - a) / 255;
    let channel = |shift: u32| {
        let (f, u) = ((colour >> shift) & 0xff, (old >> shift) & 0xff);
        ((f * a + u * under + out_a / 2) / out_a).min(255) << shift
    };
    band.colour[i] = channel(16) | channel(8) | channel(0) | (out_a.min(255) << 24);
    if alpha >= 0.5 {
        band.depth[i] = depth;
    }
}

/// How much terrain covers a pixel of the terrain buffer, 0 to 1.
pub fn coverage(packed: u32) -> f32 {
    (packed >> 24) as f32 * (1.0 / 255.0)
}

/// Draws every level's wireframe into a band of canvas rows, faded in by `gain`. A line point
/// shows where no nearer face covers it: `depth` is the band's half-resolution depth codes,
/// `half_width` wide from half-resolution row `half_first`.
pub fn draw_lines(
    levels: &[&LevelData],
    band: &mut Band,
    depth: &[u16],
    half_width: usize,
    half_first: usize,
    gain: f32,
) {
    let visible = |x: usize, y: usize, d: f32| {
        let i = (y / 2 - half_first) * half_width + x / 2;
        let face = depth[i];
        // Lines lie on their own faces; a nearer face hides them.
        face == SKY || d * 0.5 <= f32::from(face) * 1.15 + 6.0
    };
    let top = band.first_row as f32 - 2.0;
    let bottom = (band.first_row + band.rows) as f32 + 2.0;
    let width = band.width as f32;
    let segment = |band: &mut Band, a: &Vertex, b: &Vertex, fade: f32| {
        if !a.visible || !b.visible || fade <= 0.0 {
            return;
        }
        if (a.sy < top && b.sy < top) || (a.sy > bottom && b.sy > bottom) {
            return;
        }
        if (a.sx < 0.0 && b.sx < 0.0) || (a.sx >= width && b.sx >= width) {
            return;
        }
        let (ba, bb) = (a.bright * fade, b.bright * fade);
        if ba.max(bb) < 0.02 {
            return;
        }
        let end = |v: &Vertex, bright: f32| End {
            x: v.sx,
            y: v.sy,
            depth: v.depth,
            colour: line_colour(bright, v.land, v.lift).map(|c| c * gain),
        };
        line(band, end(a, ba), end(b, bb), &visible);
    };
    for data in levels {
        let rows = data.rows();
        for r in 0..rows {
            let odd_row = data.odd_row(r);
            for j in 0..COLS {
                let a = data.vertex(r, j);
                if j + 1 < COLS {
                    let b = data.vertex(r, j + 1);
                    // Lines between the coarser level's rows fade out as their vertices morph.
                    let fade = if odd_row {
                        1.0 - (a.morph + b.morph) / 2.0
                    } else {
                        1.0
                    };
                    segment(band, a, b, fade * a.thin_row.min(b.thin_row));
                }
                if r + 1 < rows {
                    let b = data.vertex(r + 1, j);
                    let fade = if odd_col(j) {
                        1.0 - (a.morph + b.morph) / 2.0
                    } else {
                        1.0
                    };
                    segment(band, a, b, fade * a.thin_col.min(b.thin_col));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(camera_z: f64) -> TerrainFrame {
        TerrainFrame {
            camera_z,
            time: camera_z / SPEED,
            sin_yaw: 0.0,
            cos_yaw: 1.0,
            focal: 1371.0,
            cx: 960.0,
            horizon: 756.0,
            impacts: [None; MAX_IMPACTS],
        }
    }

    #[test]
    fn levels_meet_on_a_shared_row_and_fit_their_rings() {
        for camera_z in [0.0, 123.4, 9_876.5, 3.6e6] {
            let mut previous_end: Option<f64> = None;
            for l in 0..LEVELS {
                let (first, last) = drawn_rows(l, camera_z);
                let (spacing, _, _) = level(l);
                assert!(
                    (last - first + 3) as usize <= RING,
                    "level {l} needs {} rows",
                    last - first + 3
                );
                if let Some(end) = previous_end {
                    let start = first as f64 * spacing;
                    assert!(
                        (start - end).abs() < 1e-6,
                        "level {l} starts at {start}, not {end}"
                    );
                }
                previous_end = Some(last as f64 * spacing);
                if l + 1 < LEVELS {
                    // A level ends on the next level's grid.
                    assert_eq!(last.rem_euclid(2), 0, "level {l}");
                }
            }
        }
    }

    #[test]
    fn rows_come_into_the_ring_once_and_stay_put() {
        let terrain = Terrain::new(1);
        terrain.warm(0.0);
        let before = terrain.levels[0].read().unwrap().base.clone();
        let (first, _) = drawn_rows(0, 0.0);
        // Fly one row: a new row appears, the others keep their bytes.
        let f = frame(SPACING);
        terrain.prepare(0, &f);
        let data = terrain.levels[0].read().unwrap();
        let slot = |k: i64| k.rem_euclid(RING as i64) as usize;
        for k in first..first + 10 {
            let s = slot(k);
            assert_eq!(
                &data.base[s * COLS..(s + 1) * COLS],
                &before[s * COLS..(s + 1) * COLS]
            );
        }
        let fresh = Terrain::new(1);
        fresh.warm(SPACING);
        let fresh_data = fresh.levels[0].read().unwrap();
        let (_, last) = drawn_rows(0, SPACING);
        let s = slot(last + 1);
        assert_eq!(
            &data.base[s * COLS..(s + 1) * COLS],
            &fresh_data.base[s * COLS..(s + 1) * COLS]
        );
    }

    #[test]
    fn mountains_rise_in_the_background_and_the_foreground_is_sea() {
        let terrain = Terrain::new(2);
        let f = frame(5000.0);
        terrain.warm(f.camera_z);
        let mut sea_max: f32 = 0.0;
        let mut mountain_max: f32 = 0.0;
        for l in 0..LEVELS {
            terrain.prepare(l, &f);
            let data = terrain.levels[l].read().unwrap();
            let (spacing, _, _) = level(l);
            for r in 0..data.rows() {
                let d = (data.first + r as i64) as f64 * spacing - f.camera_z;
                for j in 0..COLS {
                    let v = data.vertex(r, j);
                    let y = CAMERA_HEIGHT - (v.sy - f.horizon) * v.depth / f.focal;
                    if d < 900.0 {
                        sea_max = sea_max.max(y.abs());
                        assert!(v.land < 0.01);
                    }
                    if (2500.0..4500.0).contains(&d) {
                        mountain_max = mountain_max.max(y);
                    }
                }
            }
        }
        assert!(sea_max < 3.0, "sea swell {sea_max}");
        assert!(mountain_max > 150.0, "tallest mountain {mountain_max}");
    }

    #[test]
    fn levels_morph_onto_the_coarser_grid_at_their_far_edge() {
        let terrain = Terrain::new(3);
        let f = frame(777.0);
        terrain.warm(f.camera_z);
        terrain.prepare(1, &f);
        let data = terrain.levels[1].read().unwrap();
        let last = data.rows() - 1;
        assert!(!data.odd_row(last));
        // On the far row, an in-between column sits exactly between its neighbours.
        for j in 1..COLS - 1 {
            if odd_col(j) {
                let (a, b, c) = (
                    data.vertex(last, j - 1),
                    data.vertex(last, j),
                    data.vertex(last, j + 1),
                );
                assert!((b.morph - 1.0).abs() < 1e-6);
                let mid = (a.sy + c.sy) / 2.0;
                assert!((b.sy - mid).abs() < 0.05, "column {j}: {} vs {mid}", b.sy);
            }
        }
        // Near rows don't morph.
        assert!(data.vertex(0, 1).morph == 0.0);
    }

    #[test]
    fn a_shockwave_ring_spreads_lifts_and_fades() {
        let impact = Impact {
            x: 100.0,
            z: 50_000.0,
            time: 10.0,
        };
        // Two seconds on, the ring is 700 m out.
        let at = |dist: f32, time: f64| shock_lift(&impact, time, 100.0 + dist, 50_000.0);
        assert!(at(700.0, 12.0) > 0.6);
        assert!(at(700.0, 12.0) > at(400.0, 12.0) * 5.0);
        assert_eq!(at(0.0, 9.0), 0.0, "before the impact");
        assert_eq!(
            at(700.0, 10.0 + f64::from(SHOCK_LIFE)),
            0.0,
            "after its life"
        );
        assert!(at(1400.0, 14.0) < at(700.0, 12.0), "it fades as it spreads");
        // Through the terrain: an impact's ring brightens the vertices it passes.
        let terrain = Terrain::new(4);
        let mut f = frame(0.0);
        terrain.warm(0.0);
        f.impacts[0] = Some(Impact {
            x: 0.0,
            z: 3000.0,
            time: f.time - 1.0,
        });
        terrain.prepare(4, &f);
        let data = terrain.levels[4].read().unwrap();
        let lifted = data.vertices[..data.rows() * COLS]
            .iter()
            .filter(|v| v.lift > 0.5)
            .count();
        assert!(lifted > 0, "no vertex on the ring was lifted");
    }

    #[test]
    fn vertices_follow_the_float_horizon_exactly() {
        let terrain = Terrain::new(6);
        let f = frame(2222.0);
        terrain.warm(f.camera_z);
        let at = |horizon: f32| {
            let frame = TerrainFrame { horizon, ..f };
            terrain.prepare(3, &frame);
            let data = terrain.levels[3].read().unwrap();
            data.vertices[..data.rows() * COLS].to_vec()
        };
        let (a, b) = (at(756.0), at(756.37));
        for (u, v) in a.iter().zip(&b) {
            if u.visible {
                assert!((v.sy - u.sy - 0.37).abs() < 1e-3, "{} -> {}", u.sy, v.sy);
                assert_eq!(u.sx, v.sx);
            }
        }
    }

    #[test]
    fn faces_and_lines_stay_dark() {
        use crate::skyfall::palette::luma;
        for shade in [0.0, 0.5, 1.0] {
            for land in [0.0, 1.0] {
                assert!(luma(face_colour(shade, land, 0.0)) < 0.12);
                assert!(luma(face_colour(shade, land, HAZE_STRENGTH)) < 0.12);
            }
        }
        assert!(luma(line_colour(1.0, 1.0, 0.0)) < 0.25);
        assert!(luma(line_colour(1.0, 1.0, 1.0)) < 0.35);
        assert_eq!(unpack(pack([3.125, 0.5, 31.0])), [3.125, 0.5, 31.0]);
    }

    #[test]
    fn a_rising_edge_moves_smoothly_not_a_row_at_a_time() {
        // A wide triangle whose flat top edge rises a tenth of a pixel at a time: the covered
        // area must grow by about a tenth of a row per column each step, with no jumps.
        let (width, rows) = (40usize, 20usize);
        let mut previous = None;
        for step in 0..=30 {
            let top = 10.0 - step as f32 * 0.1;
            let mut depth = vec![SKY; width * rows];
            let mut colour = vec![0u32; width * rows];
            let mut band = FillBand {
                depth: &mut depth,
                colour: &mut colour,
                width,
                first_row: 0,
                rows,
            };
            band.colour.fill(0);
            triangle(
                &mut band,
                [(-100.0, top), (200.0, top), (50.0, 400.0)],
                1,
                0x0001_0101,
            );
            let column = 20;
            let area: f32 = (0..rows)
                .map(|y| coverage(colour[y * width + column]))
                .sum();
            if let Some(before) = previous {
                let grew: f32 = area - before;
                assert!(
                    (0.0..0.2).contains(&grew),
                    "step {step}: area {before} -> {area}"
                );
            }
            previous = Some(area);
        }
    }

    #[test]
    fn a_triangle_fills_the_pixel_centres_inside_it_and_only_its_band() {
        let (width, rows) = (16, 8);
        let mut depth = vec![SKY; width * rows];
        let mut colour = vec![0u32; width * rows];
        let mut band = FillBand {
            depth: &mut depth,
            colour: &mut colour,
            width,
            first_row: 4,
            rows,
        };
        triangle(&mut band, [(2.0, 4.0), (10.0, 4.0), (2.0, 12.0)], 7, 9);
        // Row 4 (band row 0): columns with centres 2.5 to 9.5 are inside the triangle. Column 9
        // leaves it through the hypotenuse, a bottom edge, which counts as full: a nearer face
        // always covers a bottom edge.
        assert_eq!(&depth[2..10], &[7; 8]);
        assert_eq!(depth[1], SKY);
        assert_eq!(depth[10], SKY);
        assert_eq!(coverage(colour[9]), 1.0);
        // The hypotenuse narrows the span down the rows.
        let row = |y: usize| {
            depth[(y - 4) * width..(y - 3) * width]
                .iter()
                .filter(|&&d| d == 7)
                .count()
        };
        assert!(row(5) < row(4) && row(10) < row(6));
        assert_eq!(colour[2], 9 | 0xff00_0000);
        assert_eq!(coverage(colour[2]), 1.0);
        // A sloping top edge covers the pixels it crosses in part: here the top runs from
        // y 4 at x 2 to y 6 at x 10, so in row 5 column 6 (centre 6.5) meets it at 5.125.
        let mut depth = vec![SKY; width * rows];
        let mut colour = vec![0u32; width * rows];
        let mut band = FillBand {
            depth: &mut depth,
            colour: &mut colour,
            width,
            first_row: 4,
            rows,
        };
        triangle(&mut band, [(2.0, 4.0), (10.0, 6.0), (6.0, 11.0)], 3, 9);
        let share = coverage(colour[width + 6]);
        assert!((share - 0.875).abs() < 0.01, "{share}");
    }
}
