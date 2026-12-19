//! The garden's place, built once from the seed: a hillside clearing in the bush, rising to the
//! east, with a low, broken dry-stone wall across it, and the faint glowing mycelium and moss
//! light on the clearing's dark earth.
//!
//! World axes: x east, y up, z north, in metres, the clearing's middle at the origin.

use std::f32::consts::{PI, TAU};

use super::camera::Drift;
use crate::skyfall::noise::{Perlin, Rng};

/// The ground's glow: VEIN_GRID x VEIN_GRID texels VEIN_CELL metres apart, centred on the
/// clearing, of mycelium veins and pools of moss light; and how many pools.
const VEIN_GRID: usize = 768;
const VEIN_CELL: f32 = 0.125;
const VEIN_HALF: f32 = VEIN_GRID as f32 * VEIN_CELL / 2.0;
const MOSS_POOLS: usize = 9;
/// The height grid: GRID x GRID samples CELL metres apart, centred on the clearing.
pub const GRID: usize = 320;
pub const CELL: f32 = 2.0;
const HALF: f32 = GRID as f32 * CELL / 2.0;

/// Beyond the fine grid: FAR_GRID x FAR_GRID heights FAR_CELL metres apart, out past the
/// renderer's far plane, so the far field is a lookup too. Far off a pixel spans metres and
/// the haze has most of it, so the coarse cells don't show.
const FAR_GRID: usize = 304;
const FAR_CELL: f32 = 8.2;
const FAR_HALF: f32 = FAR_GRID as f32 * FAR_CELL / 2.0;

/// The understorey's top above the ground, at its full height.
const CANOPY: f32 = 9.0;
/// The far ash forest's crowns join into a canopy from here out to there, metres.
const ASH_CANOPY_FROM: f32 = 260.0;
const ASH_CANOPY_FULL: f32 = 460.0;
/// The ridge: how far it rises above the clearing, and how far off.
const RIDGE: f32 = 150.0;
const RIDGE_REACH: f32 = 700.0;
/// The clearing's half-length along the contour and half-width across the slope, metres.
pub const CLEARING_ALONG: f32 = 40.0;
pub const CLEARING_ACROSS: f32 = 27.0;

pub struct Ground {
    noise: Perlin,
    canopy_noise: Perlin,
    /// The hill falls this way: a unit vector, (east, north).
    downhill: [f32; 2],
    /// The clearing's radius by bearing, wobbling.
    edge_phase: [f32; 3],
    /// Ground plus canopy, at each grid point.
    heights: Vec<f32>,
    /// How much of each grid point is bush rather than clearing, 0..=1.
    bush: Vec<f32>,
    /// Lighter and darker patches: grass in the clearing, crowns in the bush, -1..=1.
    tone: Vec<f32>,
    /// The surface normal at each grid point.
    normals: Vec<[f32; 3]>,
    /// Ground plus canopy on the coarse far grid.
    far: Vec<f32>,
    /// The veins and the moss light at each glow texel, 0..=255 each.
    glow: Vec<[u8; 2]>,
}

/// The ground's glow table: thin branching veins where two noises cross zero, in patches, and
/// a few soft pools of moss light in the clearing.
fn glow_table(rng: &mut Rng) -> Vec<[u8; 2]> {
    let noise = Perlin::new(rng.next_u64());
    let pools: [(f32, f32, f32); MOSS_POOLS] = std::array::from_fn(|_| {
        let (r, a) = (rng.range(3.0, 30.0), rng.range(0.0, TAU));
        (r * a.cos(), r * a.sin(), rng.range(1.2, 3.0))
    });
    let mut glow = Vec::with_capacity(VEIN_GRID * VEIN_GRID);
    for j in 0..VEIN_GRID {
        for i in 0..VEIN_GRID {
            let x = (i as f32 + 0.5) * VEIN_CELL - VEIN_HALF;
            let z = (j as f32 + 0.5) * VEIN_CELL - VEIN_HALF;
            let wide = 1.0 - noise.noise2(x / 2.4, z / 2.4).abs();
            let fine = 1.0 - noise.noise2(x / 1.1 + 31.0, z / 1.1 - 17.0).abs();
            let patches = smoothstep(-0.25, 0.35, noise.noise2(x / 9.0 + 100.0, z / 9.0));
            let vein = (smoothstep(0.95, 0.995, wide) + 0.5 * smoothstep(0.97, 0.997, fine))
                .min(1.0)
                * patches;
            let moss: f32 = pools
                .iter()
                .map(|&(px, pz, r)| (-((x - px).powi(2) + (z - pz).powi(2)) / (r * r)).exp())
                .sum();
            glow.push([(vein * 255.0) as u8, (moss.min(1.0) * 255.0) as u8]);
        }
    }
    glow
}

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Ground {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x6a09_e667);
        // Downhill towards the west-north-west: down towards Melbourne, from the Dandenongs.
        let fall = rng.range(-0.5, 0.5) + PI * 1.6;
        let mut ground = Self {
            noise: Perlin::new(rng.next_u64()),
            canopy_noise: Perlin::new(rng.next_u64()),
            downhill: [fall.sin(), fall.cos()],
            edge_phase: [
                rng.range(0.0, TAU),
                rng.range(0.0, TAU),
                rng.range(0.0, TAU),
            ],
            heights: Vec::with_capacity(GRID * GRID),
            bush: Vec::with_capacity(GRID * GRID),
            tone: Vec::with_capacity(GRID * GRID),
            normals: Vec::with_capacity(GRID * GRID),
            far: Vec::with_capacity(FAR_GRID * FAR_GRID),
            glow: Vec::new(),
        };
        for j in 0..GRID {
            for i in 0..GRID {
                let (x, z) = Self::grid_point(i, j);
                let b = ground.bush_at(x, z);
                ground.bush.push(b);
                ground.tone.push(ground.tone_at(x, z, b));
                ground
                    .heights
                    .push(ground.land(x, z) + ground.canopy(x, z, b));
            }
        }
        for j in 0..GRID {
            for i in 0..GRID {
                let h =
                    |i: usize, j: usize| ground.heights[j.min(GRID - 1) * GRID + i.min(GRID - 1)];
                let dx = h(i + 1, j) - h(i.saturating_sub(1), j);
                let dz = h(i, j + 1) - h(i, j.saturating_sub(1));
                let span = 2.0 * CELL;
                let n = [-dx / span, 1.0, -dz / span];
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                ground.normals.push(n.map(|v| v / len));
            }
        }
        for j in 0..FAR_GRID {
            for i in 0..FAR_GRID {
                let (x, z) = (
                    i as f32 * FAR_CELL - FAR_HALF,
                    j as f32 * FAR_CELL - FAR_HALF,
                );
                let b = ground.bush_at(x, z);
                ground.far.push(ground.land(x, z) + ground.canopy(x, z, b));
            }
        }
        ground.glow = glow_table(&mut rng);
        ground
    }

    /// The veins and the moss light at (x, z), each 0..=1; none off the glow's table.
    pub fn glow_at(&self, x: f32, z: f32) -> (f32, f32) {
        let (gx, gz) = ((x + VEIN_HALF) / VEIN_CELL, (z + VEIN_HALF) / VEIN_CELL);
        if !(gx >= 0.0 && gz >= 0.0 && gx < VEIN_GRID as f32 && gz < VEIN_GRID as f32) {
            return (0.0, 0.0);
        }
        // Bilinear between the four texels round the point, so near veins stay smooth.
        let (fx, fz) = ((gx - 0.5).max(0.0), (gz - 0.5).max(0.0));
        let (i, j) = (fx as usize, fz as usize);
        let (i1, j1) = ((i + 1).min(VEIN_GRID - 1), (j + 1).min(VEIN_GRID - 1));
        let (tx, tz) = (fx - i as f32, fz - j as f32);
        let at = |i: usize, j: usize| self.glow[j * VEIN_GRID + i].map(f32::from);
        let (a, b, c, d) = (at(i, j), at(i1, j), at(i, j1), at(i1, j1));
        let lerp = |k: usize| {
            let top = a[k] + (b[k] - a[k]) * tx;
            let bottom = c[k] + (d[k] - c[k]) * tx;
            (top + (bottom - top) * tz) / 255.0
        };
        (lerp(0), lerp(1))
    }

    fn grid_point(i: usize, j: usize) -> (f32, f32) {
        (i as f32 * CELL - HALF, j as f32 * CELL - HALF)
    }

    /// Along the slope's contour: a unit vector (east, north), level across the hill.
    pub fn contour(&self) -> [f32; 2] {
        [self.downhill[1], -self.downhill[0]]
    }

    /// The contour's bearing, radians from east, anticlockwise.
    pub fn contour_bearing(&self) -> f32 {
        let c = self.contour();
        c[1].atan2(c[0])
    }

    /// The clearing's radius on bearing `angle` (radians from east, anticlockwise): an
    /// ellipse long along the contour and short across the slope, its edge wobbling.
    pub fn edge(&self, angle: f32) -> f32 {
        let [p, q, r] = self.edge_phase;
        let (s, c) = angle.sin_cos();
        let contour = self.contour();
        let along = c * contour[0] + s * contour[1];
        let across = c * self.downhill[0] + s * self.downhill[1];
        let ellipse =
            1.0 / ((along / CLEARING_ALONG).powi(2) + (across / CLEARING_ACROSS).powi(2)).sqrt();
        ellipse
            + 2.0 * (2.0 * angle + p).sin()
            + 1.5 * (3.0 * angle + q).sin()
            + 1.0 * (5.0 * angle + r).sin()
    }

    /// How much bush stands at (x, z): none in the clearing, all beyond its ragged edge.
    pub fn bush_at(&self, x: f32, z: f32) -> f32 {
        let r = x.hypot(z);
        let edge = self.edge(z.atan2(x));
        smoothstep(edge - 3.0, edge + 7.0, r)
    }

    /// The bare land's height: a hillside rising away from `downhill` to a rounded ridge,
    /// broad smooth spurs and gullies across it, and small lumps only near the clearing.
    pub fn land(&self, x: f32, z: f32) -> f32 {
        let along = -(x * self.downhill[0] + z * self.downhill[1]);
        // About a fifth in the clearing, levelling off to a ridge some 150 m up and falling
        // away below: the Dandenongs' soft, forested skylines, not peaks.
        let rise = RIDGE * (along / RIDGE_REACH).tanh();
        let spurs = 40.0 * self.noise.fbm2(x / 420.0, z / 420.0, 2, 2.0, 0.4);
        let rolls = 4.0 * self.noise.fbm2(x / 70.0 + 13.0, z / 70.0, 2, 2.0, 0.45);
        let near = 1.0 - smoothstep(60.0, 140.0, x.hypot(z));
        let lumps = 0.4 * near * self.noise.fbm2(x / 9.0 + 40.0, z / 9.0, 2, 2.0, 0.5);
        rise + spurs + rolls + lumps
    }

    fn canopy(&self, x: f32, z: f32, bush: f32) -> f32 {
        // The understorey (tree ferns, wattle, musk) as a smooth rolling mass; the mountain
        // ash near enough to draw stand above it one by one. Further off, where they are
        // not drawn, their crowns join into an even, high canopy.
        let rolls = self.canopy_noise.fbm2(x / 35.0, z / 35.0, 2, 2.0, 0.5);
        let understorey = CANOPY + 3.0 * rolls;
        let crowns = self
            .canopy_noise
            .fbm2(x / 140.0 - 7.0, z / 140.0, 2, 2.0, 0.45);
        let ash = smoothstep(ASH_CANOPY_FROM, ASH_CANOPY_FULL, x.hypot(z)) * (48.0 + 10.0 * crowns);
        bush * bush * understorey.max(ash)
    }

    /// The surface the camera sees at (x, z): land, and the bush's canopy above it. Bilinear
    /// on the grid; beyond it, worked out directly.
    pub fn surface(&self, x: f32, z: f32) -> f32 {
        let (gx, gz) = ((x + HALF) / CELL, (z + HALF) / CELL);
        if gx < 0.0 || gz < 0.0 || gx >= (GRID - 1) as f32 || gz >= (GRID - 1) as f32 {
            return self.far_surface(x, z);
        }
        let (i, j) = (gx as usize, gz as usize);
        let (fx, fz) = (gx - i as f32, gz - j as f32);
        let at = j * GRID + i;
        let h = &self.heights;
        let a = h[at] + (h[at + 1] - h[at]) * fx;
        let b = h[at + GRID] + (h[at + GRID + 1] - h[at + GRID]) * fx;
        a + (b - a) * fz
    }

    /// Every grid vertex the surface is made from, as (x, z, height, slack): the bilinear
    /// surface is never higher than the corners of the cell it is in, and those are within
    /// `slack` metres of any point of it. Far vertices well inside the fine grid are left out:
    /// no far cell holding them is ever used.
    pub fn vertices(&self) -> impl Iterator<Item = (f32, f32, f32, f32)> + '_ {
        let fine_slack = CELL * std::f32::consts::SQRT_2;
        let far_slack = FAR_CELL * std::f32::consts::SQRT_2;
        let inner = HALF - CELL - FAR_CELL * 1.5;
        let fine = (0..GRID * GRID).map(move |k| {
            let (x, z) = Self::grid_point(k % GRID, k / GRID);
            (x, z, self.heights[k], fine_slack)
        });
        let far = (0..FAR_GRID * FAR_GRID)
            .map(move |k| {
                let (i, j) = (k % FAR_GRID, k / FAR_GRID);
                (
                    i as f32 * FAR_CELL - FAR_HALF,
                    j as f32 * FAR_CELL - FAR_HALF,
                    self.far[k],
                    far_slack,
                )
            })
            .filter(move |&(x, z, _, _)| x.abs() >= inner || z.abs() >= inner);
        fine.chain(far)
    }

    /// How far out the fine grid is used, measured from the middle along the nearer axis.
    pub const FINE_REACH: f32 = HALF - CELL;

    /// The highest the surface gets within `radius` of (x, z): the highest fine-grid vertex of
    /// any cell that comes that near. Infinite if that reaches past the fine grid.
    pub fn highest_within(&self, x: f32, z: f32, radius: f32) -> f32 {
        let lo = |v: f32| ((v - radius + HALF) / CELL).floor() - 1.0;
        let hi = |v: f32| ((v + radius + HALF) / CELL).ceil() + 1.0;
        let (i0, i1, j0, j1) = (lo(x), hi(x), lo(z), hi(z));
        if i0 < 0.0 || j0 < 0.0 || i1 >= GRID as f32 || j1 >= GRID as f32 {
            return f32::INFINITY;
        }
        let mut highest = f32::NEG_INFINITY;
        for j in j0 as usize..=j1 as usize {
            for i in i0 as usize..=i1 as usize {
                highest = highest.max(self.heights[j * GRID + i]);
            }
        }
        highest
    }

    /// The far grid's surface at (x, z), bilinear; past its edge, the edge's height.
    fn far_surface(&self, x: f32, z: f32) -> f32 {
        let top = (FAR_GRID - 1) as f32 - 1e-3;
        let gx = ((x + FAR_HALF) / FAR_CELL).clamp(0.0, top);
        let gz = ((z + FAR_HALF) / FAR_CELL).clamp(0.0, top);
        let (i, j) = (gx as usize, gz as usize);
        let (fx, fz) = (gx - i as f32, gz - j as f32);
        let at = j * FAR_GRID + i;
        let h = &self.far;
        let a = h[at] + (h[at + 1] - h[at]) * fx;
        let b = h[at + FAR_GRID] + (h[at + FAR_GRID + 1] - h[at + FAR_GRID]) * fx;
        a + (b - a) * fz
    }

    /// The normal and the bush amount at the grid point nearest (x, z); far off, straight up
    /// and all bush.
    fn tone_at(&self, x: f32, z: f32, bush: f32) -> f32 {
        let grass = self.noise.fbm2(x / 7.0 - 50.0, z / 7.0, 2, 2.0, 0.5);
        let crowns = self.canopy_noise.noise2(x / 3.0 - 9.0, z / 3.0 + 5.0);
        (grass + (crowns * 1.4 - grass) * bush).clamp(-1.0, 1.0)
    }

    pub fn texel(&self, x: f32, z: f32) -> ([f32; 3], f32, f32) {
        let (gx, gz) = ((x + HALF) / CELL, (z + HALF) / CELL);
        if gx < 0.0 || gz < 0.0 || gx >= (GRID - 1) as f32 || gz >= (GRID - 1) as f32 {
            return ([0.0, 1.0, 0.0], 1.0, 0.0);
        }
        // Bilinear, so the shading has no facets.
        let (i, j) = (gx as usize, gz as usize);
        let (fx, fz) = (gx - i as f32, gz - j as f32);
        let at = j * GRID + i;
        let weights = [
            (at, (1.0 - fx) * (1.0 - fz)),
            (at + 1, fx * (1.0 - fz)),
            (at + GRID, (1.0 - fx) * fz),
            (at + GRID + 1, fx * fz),
        ];
        let mut normal = [0.0f32; 3];
        let mut bush = 0.0;
        let mut tone = 0.0;
        for (k, w) in weights {
            let n = self.normals[k];
            normal[0] += n[0] * w;
            normal[1] += n[1] * w;
            normal[2] += n[2] * w;
            bush += self.bush[k] * w;
            tone += self.tone[k] * w;
        }
        (normal, bush, tone)
    }
}

/// One stone of the wall: a rounded fieldstone, as three rings of RING corners (its foot, its
/// shoulder, and its narrower top, each anticlockwise seen from above), and its shade.
#[derive(Clone, Copy, Debug)]
pub struct Stone {
    pub corners: [[f32; 3]; Stone::CORNERS],
    /// Each face's outward normal and its middle, made once: a stone never moves.
    pub normals: [[f32; 3]; Stone::FACE_COUNT],
    pub mids: [[f32; 3]; Stone::FACE_COUNT],
    /// The middle of all its corners, and how far the furthest is from it.
    pub centre: [f32; 3],
    pub reach: f32,
    /// Moss and weathering: 0 bare grey stone, 1 green.
    pub moss: f32,
    /// A small per-stone lightness change.
    pub tone: f32,
}

/// The faces of a stone's three rings: the lower sides, the upper sides, and the top in three.
const fn stone_faces() -> [[usize; 4]; Stone::FACE_COUNT] {
    const R: usize = Stone::RING;
    let mut faces = [[0; 4]; Stone::FACE_COUNT];
    let mut k = 0;
    while k < R {
        let n = (k + 1) % R;
        faces[k] = [k, n, R + n, R + k];
        faces[R + k] = [R + k, R + n, 2 * R + n, 2 * R + k];
        k += 1;
    }
    let t = 2 * R;
    faces[2 * R] = [t, t + 1, t + 2, t + 3];
    faces[2 * R + 1] = [t, t + 3, t + 4, t + 7];
    faces[2 * R + 2] = [t + 4, t + 5, t + 6, t + 7];
    faces
}

impl Stone {
    /// Corners in each ring, and in all.
    pub const RING: usize = 8;
    pub const CORNERS: usize = 3 * Self::RING;
    pub const FACE_COUNT: usize = 2 * Self::RING + 3;
    /// The faces, each four corner indices round its edge: face `k` and `RING + k` are the
    /// lower and upper sides below the top's edge `k`; the last three are the top.
    pub const FACES: [[usize; 4]; Self::FACE_COUNT] = stone_faces();

    /// Which of the top's faces has the top's edge `k`.
    pub const fn top_face_of_edge(k: usize) -> usize {
        2 * Self::RING
            + match k {
                0..=2 => 0,
                3 | 7 => 1,
                _ => 2,
            }
    }

    /// The ring of corners the stone stands on.
    pub fn foot(&self) -> &[[f32; 3]] {
        &self.corners[..Self::RING]
    }

    /// The ring of corners on its top.
    pub fn top(&self) -> &[[f32; 3]] {
        &self.corners[2 * Self::RING..]
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        centre: [f32; 3],
        along: f32,
        length: f32,
        width: f32,
        height: f32,
        tilt: f32,
        moss: f32,
        tone: f32,
        rng: &mut Rng,
    ) -> Self {
        let (s, c) = along.sin_cos();
        // `along` is a bearing: its direction is (sin, cos) east, north; across is to its right.
        let along_dir = [s, c];
        let across_dir = [c, -s];
        let (ts, tc) = tilt.sin_cos();
        // Rounded, not boxed: the sides bulge out to a shoulder, then round in to a smaller top,
        // so the stone reads as weathered fieldstone rather than a crate.
        let shoulder = rng.range(0.4, 0.62);
        let inset = rng.range(0.48, 0.7);
        let mut corners = [[0.0; 3]; Self::CORNERS];
        for k in 0..Self::RING {
            let angle = (k as f32 + 0.5) * TAU / Self::RING as f32 + rng.range(-0.14, 0.14);
            let (sin, cos) = angle.sin_cos();
            // A ring of 0.56 of the box's half-sides holds about the box's area.
            let bulge = 0.56 * rng.range(0.88, 1.08);
            let levels = [
                (0, rng.range(0.86, 0.96), 0.0),
                (1, rng.range(0.97, 1.04), shoulder),
                (
                    2,
                    inset * rng.range(0.82, 1.1),
                    1.0 + rng.range(-0.16, 0.06),
                ),
            ];
            for (level, scale, rise) in levels {
                let u = cos * length * bulge * scale;
                let v = sin * width * bulge * scale;
                let w = height * rise;
                // Tilt rolls the stone about its long axis, for fallen stones.
                let (across, up) = (v * tc - w * ts, v * ts + w * tc);
                corners[level * Self::RING + k] = [
                    centre[0] + u * along_dir[0] + across * across_dir[0],
                    centre[1] + up,
                    centre[2] + u * along_dir[1] + across * across_dir[1],
                ];
            }
        }
        Self::with_faces(corners, moss, tone)
    }

    /// A stone of these corners, its faces' normals and middles worked out.
    fn with_faces(corners: [[f32; 3]; Self::CORNERS], moss: f32, tone: f32) -> Self {
        let n = Self::CORNERS as f32;
        let centre: [f32; 3] =
            std::array::from_fn(|i| corners.iter().map(|p| p[i]).sum::<f32>() / n);
        let reach = corners
            .iter()
            .map(|p| {
                ((p[0] - centre[0]).powi(2)
                    + (p[1] - centre[1]).powi(2)
                    + (p[2] - centre[2]).powi(2))
                .sqrt()
            })
            .fold(0.0, f32::max);
        let mut normals = [[0.0; 3]; Self::FACE_COUNT];
        let mut mids = [[0.0; 3]; Self::FACE_COUNT];
        for (f, face) in Self::FACES.iter().enumerate() {
            let [a, b, d] = [corners[face[0]], corners[face[1]], corners[face[3]]];
            let (u, v) = (
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [d[0] - a[0], d[1] - a[1], d[2] - a[2]],
            );
            let mut normal = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let len = normal.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
            normal = normal.map(|x| x / len);
            let mid: [f32; 3] =
                std::array::from_fn(|i| face.iter().map(|&k| corners[k][i]).sum::<f32>() / 4.0);
            // Outward: away from the stone's middle.
            let out: f32 = (0..3).map(|i| normal[i] * (mid[i] - centre[i])).sum();
            if out < 0.0 {
                normal = normal.map(|x| -x);
            }
            normals[f] = normal;
            mids[f] = mid;
        }
        Self {
            corners,
            normals,
            mids,
            centre,
            reach,
            moss,
            tone,
        }
    }
}

pub struct Wall {
    pub stones: Vec<Stone>,
    /// The wall's line on the ground, east and north, for tests and later stages.
    pub line: Vec<[f32; 2]>,
}

/// The wall's line: along the slope's contour, as dry-stone walls run, gently bowed, and
/// `offset` metres up or down the slope from the clearing's middle.
fn wall_line(rng: &mut Rng, turn: f32, offset: f32) -> Vec<[f32; 2]> {
    let bow = rng.range(0.8, 1.8) * if rng.unit() < 0.5 { -1.0 } else { 1.0 };
    let (s, c) = turn.sin_cos();
    (0..=120)
        .map(|k| {
            let t = k as f32 / 120.0;
            let along = -WALL_REACH + 2.0 * WALL_REACH * t;
            let off = offset + bow * (PI * t).sin() + 0.4 * (TAU * 3.0 * t).sin();
            [along * c - off * s, along * s + off * c]
        })
        .collect()
}

/// How far the wall runs either way along the contour, metres: nearly the clearing's length.
const WALL_REACH: f32 = CLEARING_ALONG - 5.0;

/// Distances along `line` (metres) where the camera's loop crosses it.
fn crossings(line: &[[f32; 2]], drift: &Drift) -> Vec<f32> {
    let steps = 4096;
    let mut out = Vec::new();
    let mut previous = drift.at_parameter(0.0);
    for k in 1..=steps {
        let p = drift.at_parameter(k as f64 / steps as f64);
        let (a, b) = (
            [previous[0] as f32, previous[1] as f32],
            [p[0] as f32, p[1] as f32],
        );
        let mut along = 0.0;
        for w in line.windows(2) {
            if let Some(t) = intersect(a, b, w[0], w[1]) {
                out.push(along + t * (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
            }
            along += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        }
        previous = p;
    }
    out
}

/// Where segment a-b crosses c-d, as the fraction along c-d.
fn intersect(a: [f32; 2], b: [f32; 2], c: [f32; 2], d: [f32; 2]) -> Option<f32> {
    let r = [b[0] - a[0], b[1] - a[1]];
    let s = [d[0] - c[0], d[1] - c[1]];
    let den = r[0] * s[1] - r[1] * s[0];
    if den.abs() < 1e-9 {
        return None;
    }
    let ac = [c[0] - a[0], c[1] - a[1]];
    let t = (ac[0] * s[1] - ac[1] * s[0]) / den;
    let u = (ac[0] * r[1] - ac[1] * r[0]) / den;
    ((0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)).then_some(u)
}

/// How far either side of a camera crossing the wall is down to nothing.
pub const PASSAGE: f32 = 1.6;

impl Wall {
    pub fn new(seed: u64, ground: &Ground, drift: &Drift) -> Self {
        let mut rng = Rng::new(seed ^ 0xbb67_ae85);
        // Beside the camera's loop, so the drift runs along it between two crossings.
        let side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
        let offset = side * rng.range(0.55, 0.8) * drift.across() as f32;
        let line = wall_line(&mut rng, ground.contour_bearing(), offset);
        let passages = crossings(&line, drift);
        let path = path_points(drift);
        let noise = Perlin::new(rng.next_u64());
        let mut stones = Vec::new();
        // Walk the line, laying a course of stones, and more on top where the wall still
        // stands; the ruin's height wanders along it, with breaks.
        let mut along = 0.0f32;
        let mut seg = 0usize;
        let mut seg_start = 0.0f32;
        let seg_len = |k: usize| (line[k + 1][0] - line[k][0]).hypot(line[k + 1][1] - line[k][1]);
        loop {
            let length = rng.range(0.35, 0.75);
            let mid = along + length / 2.0;
            while seg + 1 < line.len() - 1 && seg_start + seg_len(seg) < mid {
                seg_start += seg_len(seg);
                seg += 1;
            }
            if seg + 1 >= line.len() || mid - seg_start > seg_len(seg) {
                break;
            }
            let f = (mid - seg_start) / seg_len(seg);
            let (a, b) = (line[seg], line[seg + 1]);
            let (x, z) = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f);
            let bearing = (b[0] - a[0]).atan2(b[1] - a[1]);
            // How much wall stands here: 0..3 courses, ragged; nothing near a passage.
            let standing = 1.8 + 2.4 * noise.fbm2(mid / 6.0, 3.3, 3, 2.0, 0.5);
            let near_passage = passages.iter().any(|&p| (p - mid).abs() < PASSAGE);
            let courses = if near_passage {
                0
            } else {
                standing.round().clamp(0.0, 3.0) as usize
            };
            let mut y = ground.land(x, z) - 0.05;
            for course in 0..courses {
                let height = rng.range(0.18, 0.32);
                let jitter = rng.range(-0.06, 0.06);
                let (jx, jz) = (bearing.cos() * jitter, -bearing.sin() * jitter);
                let width = rng.range(0.42, 0.6) - course as f32 * 0.06;
                // Some foot stones have settled half into the ground; what is on them settles
                // with them.
                let sink = if course == 0 && rng.unit() < 0.4 {
                    height * rng.range(0.2, 0.5)
                } else {
                    0.0
                };
                stones.push(Stone::new(
                    [x + jx, y - sink, z + jz],
                    bearing + rng.range(-0.12, 0.12),
                    length * rng.range(0.85, 1.0),
                    width,
                    height,
                    0.0,
                    (0.25 + 0.5 * rng.unit() - course as f32 * 0.1).clamp(0.0, 1.0),
                    rng.range(-0.12, 0.12),
                    &mut rng,
                ));
                // Rounded stones nestle a little into the ones below.
                y += height * 0.92 - sink;
            }
            // Where the wall is down, some of its stones lie fallen beside it.
            if courses < 2 && !near_passage && rng.unit() < 0.55 {
                let side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
                let out = side * rng.range(0.5, 1.6);
                let (fx, fz) = (x + bearing.cos() * out, z - bearing.sin() * out);
                // Fallen stones have had time to sink, some by half.
                let height = rng.range(0.16, 0.26);
                let sink = height * rng.range(0.05, 0.5);
                stones.push(Stone::new(
                    [fx, ground.land(fx, fz) - 0.06 - sink, fz],
                    bearing + rng.range(-1.2, 1.2),
                    length * rng.range(0.7, 1.0),
                    rng.range(0.35, 0.5),
                    height,
                    rng.range(-0.5, 0.5),
                    (0.5 + 0.5 * rng.unit()).min(1.0),
                    rng.range(-0.15, 0.1),
                    &mut rng,
                ));
            }
            along += length;
        }
        // Whatever the noise laid, nothing stands where the camera walks: fallen stones lie
        // out to the side, and the loop crosses the wall at a slant.
        stones.retain(|s| clear_of(&path, s));
        Self { stones, line }
    }
}

/// How close a stone's foot may come to the camera's path, metres.
const CLEARANCE: f32 = 0.6;

/// The camera's loop as points every 10 cm.
pub(super) fn path_points(drift: &Drift) -> Vec<[f32; 2]> {
    let n = (drift.length() / 0.1).ceil() as usize;
    (0..n)
        .map(|k| {
            let p = drift.point_at(k as f64 * 0.1);
            [p[0] as f32, p[1] as f32]
        })
        .collect()
}

pub(super) fn clear_of(path: &[[f32; 2]], stone: &Stone) -> bool {
    let foot = stone.foot();
    path.iter().all(|p| {
        foot.iter()
            .all(|c| (c[0] - p[0]).hypot(c[2] - p[1]) > CLEARANCE)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clearing_is_open_and_the_bush_stands_round_it() {
        let ground = Ground::new(3);
        assert_eq!(ground.bush_at(0.0, 0.0), 0.0);
        assert_eq!(ground.bush_at(10.0, -12.0), 0.0);
        let mut canopy = 0.0;
        for k in 0..36 {
            let a = k as f32 / 36.0 * TAU;
            let (x, z) = (60.0 * a.cos(), 60.0 * a.sin());
            assert_eq!(ground.bush_at(x, z), 1.0);
            // The canopy stands above the land beyond the edge, ragged but never bare.
            let above = ground.surface(x, z) - ground.land(x, z);
            assert!(above > 1.0, "{above}");
            canopy += above / 36.0;
        }
        assert!((8.0..16.0).contains(&canopy), "{canopy}");
        // The grid and the direct sum agree on the grid points.
        let (x, z) = Ground::grid_point(161, 157);
        let direct = ground.land(x, z) + ground.canopy(x, z, ground.bush_at(x, z));
        assert!((ground.surface(x, z) - direct).abs() < 1e-3);
    }

    #[test]
    fn the_hill_rises_away_from_its_fall() {
        for seed in 0..8 {
            let ground = Ground::new(seed);
            let [dx, dz] = ground.downhill;
            let (up, down) = (
                ground.land(-30.0 * dx, -30.0 * dz),
                ground.land(30.0 * dx, 30.0 * dz),
            );
            assert!(up > down + 2.0, "seed {seed}: {up} {down}");
        }
    }

    fn scene(seed: u64) -> (Ground, Drift, Wall) {
        let ground = Ground::new(seed);
        let drift = Drift::along(seed, f64::from(ground.contour_bearing()));
        let wall = Wall::new(seed, &ground, &drift);
        (ground, drift, wall)
    }

    /// The skyline seen from the clearing's middle at eye height: the highest elevation angle
    /// of the surface on each bearing, degrees, every half degree.
    fn skyline_from_the_middle(ground: &Ground) -> Vec<f32> {
        let eye = ground.land(0.0, 0.0) + 1.6;
        (0..720)
            .map(|k| {
                let a = (k as f32 * 0.5).to_radians();
                let mut highest = f32::MIN;
                let mut r = 45.0;
                while r < 1150.0 {
                    let h = ground.surface(r * a.cos(), r * a.sin());
                    highest = highest.max(((h - eye) / r).atan().to_degrees());
                    r += 4.0;
                }
                highest
            })
            .collect()
    }

    /// The largest bend in a skyline: the second difference over 2 degrees of bearing.
    fn sharpest_bend(skyline: &[f32]) -> f32 {
        let n = skyline.len();
        (0..n)
            .map(|k| (skyline[(k + 4) % n] - 2.0 * skyline[k] + skyline[(k + n - 4) % n]).abs())
            .fold(0.0, f32::max)
    }

    /// The fraction of the loop within `metres` of the wall's line.
    fn near_the_wall(drift: &Drift, wall: &Wall, metres: f32) -> f32 {
        let samples = 400;
        let near = (0..samples)
            .filter(|&k| {
                let p = drift.at_parameter(k as f64 / samples as f64);
                let (x, z) = (p[0] as f32, p[1] as f32);
                wall.line
                    .iter()
                    .any(|q| (q[0] - x).hypot(q[1] - z) < metres)
            })
            .count();
        near as f32 / samples as f32
    }

    /// How steep the clearing is: the mean slope of the bare land inside its edge.
    fn clearing_slope(ground: &Ground) -> f32 {
        let (mut sum, mut n) = (0.0, 0);
        for j in -20..=20 {
            for i in -20..=20 {
                let (x, z) = (i as f32 * 1.5, j as f32 * 1.5);
                if ground.bush_at(x, z) > 0.0 {
                    continue;
                }
                let dx = ground.land(x + 0.5, z) - ground.land(x - 0.5, z);
                let dz = ground.land(x, z + 0.5) - ground.land(x, z - 0.5);
                sum += dx.hypot(dz);
                n += 1;
            }
        }
        sum / n as f32
    }

    #[test]
    fn the_skyline_is_soft_and_rounded() {
        // Measured: at most 0.69 degrees of bend over 2 degrees of bearing (seeds 0-5); W2's
        // jagged crowns gave 2.5 or more.
        for seed in 0..6 {
            let skyline = skyline_from_the_middle(&Ground::new(seed));
            let bend = sharpest_bend(&skyline);
            assert!(bend < 1.5, "seed {seed}: a bend of {bend} degrees");
            let top = skyline.iter().copied().fold(f32::MIN, f32::max);
            assert!(top < 30.0, "seed {seed}: the skyline reaches {top} degrees");
        }
    }

    #[test]
    fn the_clearing_slopes_and_the_drift_runs_beside_the_wall() {
        for seed in 0..6 {
            let (ground, drift, wall) = scene(seed);
            // A hillside, not a valley floor: measured 0.16-0.32.
            let slope = clearing_slope(&ground);
            assert!((0.12..0.4).contains(&slope), "seed {seed}: slope {slope}");
            // Within a few metres of the wall for a good stretch: measured 21-40 % within 4 m.
            let near = near_the_wall(&drift, &wall, 4.0);
            assert!(near > 0.15, "seed {seed}: {near} of the loop near the wall");
            // And through it, by two gaps.
            assert_eq!(crossings(&wall.line, &drift).len(), 2, "seed {seed}");
        }
    }

    #[test]
    fn the_wall_is_low_broken_and_has_fallen_stones() {
        for seed in 0..6 {
            let (ground, _, wall) = scene(seed);
            assert!(
                (80..800).contains(&wall.stones.len()),
                "{}",
                wall.stones.len()
            );
            let tops: Vec<f32> = wall
                .stones
                .iter()
                .map(|s| {
                    let base = ground.land(s.corners[0][0], s.corners[0][2]);
                    s.top().iter().map(|c| c[1]).fold(f32::MIN, f32::max) - base
                })
                .collect();
            // Low: nothing above about a metre.
            assert!(tops.iter().all(|&t| t < 1.2), "{tops:?}");
            // Broken: some stretches one stone high, some higher.
            assert!(tops.iter().any(|&t| t < 0.35));
            assert!(tops.iter().any(|&t| t > 0.5));
            // Fallen stones lie off the wall's line.
            let off_line = wall.stones.iter().filter(|s| {
                let c = s.corners;
                let half = Stone::RING / 2;
                let (x, z) = ((c[0][0] + c[half][0]) / 2.0, (c[0][2] + c[half][2]) / 2.0);
                wall.line
                    .iter()
                    .map(|p| (p[0] - x).hypot(p[1] - z))
                    .fold(f32::MAX, f32::min)
                    > 0.4
            });
            assert!(off_line.count() >= 3, "seed {seed}");
        }
    }

    #[test]
    fn stones_are_rounded_and_some_are_half_sunk() {
        let area = |ring: &[[f32; 3]]| {
            let n = ring.len();
            (0..n)
                .map(|k| {
                    let (a, b) = (ring[k], ring[(k + 1) % n]);
                    a[0] * b[2] - b[0] * a[2]
                })
                .sum::<f32>()
                .abs()
                / 2.0
        };
        let (mut sunk, mut standing) = (0, 0);
        for seed in 0..4 {
            let (ground, _, wall) = scene(seed);
            for s in &wall.stones {
                let shoulder = &s.corners[Stone::RING..2 * Stone::RING];
                // Rounded in to the top: no box.
                assert!(
                    area(s.top()) < 0.75 * area(shoulder),
                    "seed {seed}: a boxy stone"
                );
                let foot = s.foot();
                let n = foot.len() as f32;
                let (x, y, z) = (
                    foot.iter().map(|c| c[0]).sum::<f32>() / n,
                    foot.iter().map(|c| c[1]).sum::<f32>() / n,
                    foot.iter().map(|c| c[2]).sum::<f32>() / n,
                );
                let top = s.top().iter().map(|c| c[1]).fold(f32::MIN, f32::max);
                if top - y > 0.5 || (y - ground.land(x, z)).abs() > 0.5 {
                    // Up the wall, on another stone.
                    continue;
                }
                standing += 1;
                if y < ground.land(x, z) - 0.05 - 0.12 * (top - y) {
                    sunk += 1;
                }
            }
        }
        let share = sunk as f32 / standing as f32;
        assert!((0.1..0.7).contains(&share), "{sunk} of {standing} sunk");
    }

    #[test]
    fn the_camera_passes_the_wall_through_gaps() {
        for seed in 0..10 {
            let (_, drift, wall) = scene(seed);
            let lap = drift.length();
            let mut d = 0.0;
            while d < lap {
                let p = drift.point_at(d);
                let (px, pz) = (p[0] as f32, p[1] as f32);
                for s in &wall.stones {
                    for c in s.foot() {
                        assert!(
                            (c[0] - px).hypot(c[2] - pz) > 0.45,
                            "seed {seed}: the eye walks into a stone at {d} m"
                        );
                    }
                }
                d += 0.25;
            }
        }
    }

    #[test]
    fn the_clearing_glows_with_thin_veins_and_a_few_pools_of_moss() {
        let ground = Ground::new(5);
        let (mut veins, mut moss, mut samples) = (0, 0, 0);
        for j in 0..200 {
            for i in 0..200 {
                let (x, z) = (i as f32 * 0.3 - 30.0, j as f32 * 0.3 - 30.0);
                let (v, m) = ground.glow_at(x, z);
                samples += 1;
                veins += usize::from(v > 0.3);
                moss += usize::from(m > 0.3);
            }
        }
        // Veins thin: a few hundredths of the ground; the moss pools a little more.
        let (vs, ms) = (veins as f32 / samples as f32, moss as f32 / samples as f32);
        assert!((0.01..0.15).contains(&vs), "veins on {vs}");
        assert!((0.005..0.2).contains(&ms), "moss on {ms}");
        // Off the table, nothing.
        assert_eq!(ground.glow_at(400.0, 0.0), (0.0, 0.0));
        assert_eq!(ground.glow_at(f32::NAN, 0.0), (0.0, 0.0));
    }

    #[test]
    fn the_veins_glow_smoothly_up_close() {
        // Walking a centimetre at a time, the glow never jumps: the table is read between its
        // texels, so a near vein is a smooth line and not a row of blocks.
        let ground = Ground::new(5);
        let (mut worst, mut lit) = (0.0f32, 0);
        for k in 0..4000 {
            let x = k as f32 * 0.01 - 20.0;
            let (a, _) = ground.glow_at(x, 3.0);
            let (b, _) = ground.glow_at(x + 0.01, 3.0);
            worst = worst.max((a - b).abs());
            lit += usize::from(a > 0.3);
        }
        assert!(worst < 0.15, "the glow jumps {worst} in a centimetre");
        // Control: the walk crossed veins.
        assert!(lit > 10, "only {lit} lit samples");
    }

    #[test]
    fn the_same_seed_builds_the_same_place() {
        let (_, _, a) = scene(7);
        let (_, _, b) = scene(7);
        let (_, _, c) = scene(8);
        assert_eq!(a.stones.len(), b.stones.len());
        assert_eq!(a.stones[10].corners, b.stones[10].corners);
        assert_ne!(a.line, c.line);
    }
}
