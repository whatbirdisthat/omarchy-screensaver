//! The garden's place, built once from the seed: a hillside clearing in the bush, rising to the
//! east, with a low, broken dry-stone wall across it, and the clearing's contour lines.
//!
//! World axes: x east, y up, z north, in metres, the clearing's middle at the origin.

use std::f32::consts::{PI, TAU};

use super::camera::Drift;
use crate::skyfall::noise::{Perlin, Rng};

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

/// The bush's canopy above the ground, at its full height.
const CANOPY: f32 = 12.0;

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
        ground
    }

    fn grid_point(i: usize, j: usize) -> (f32, f32) {
        (i as f32 * CELL - HALF, j as f32 * CELL - HALF)
    }

    /// The clearing's radius on bearing `angle` (radians from east, anticlockwise).
    pub fn edge(&self, angle: f32) -> f32 {
        let [a, b, c] = self.edge_phase;
        44.0 + 3.5 * (2.0 * angle + a).sin()
            + 2.5 * (3.0 * angle + b).sin()
            + 1.5 * (5.0 * angle + c).sin()
    }

    /// How much bush stands at (x, z): none in the clearing, all beyond its ragged edge.
    pub fn bush_at(&self, x: f32, z: f32) -> f32 {
        let r = x.hypot(z);
        let edge = self.edge(z.atan2(x));
        smoothstep(edge - 3.0, edge + 7.0, r)
    }

    /// The bare land's height: a hillside rising away from `downhill`, with rolls and lumps.
    pub fn land(&self, x: f32, z: f32) -> f32 {
        let along = -(x * self.downhill[0] + z * self.downhill[1]);
        let rise = 0.13 * along + 0.00012 * along * along.abs();
        rise + 7.0 * self.noise.fbm2(x / 90.0, z / 90.0, 3, 2.0, 0.5)
            + 0.5 * self.noise.fbm2(x / 9.0 + 40.0, z / 9.0, 2, 2.0, 0.5)
    }

    fn canopy(&self, x: f32, z: f32, bush: f32) -> f32 {
        // Crowns of a few metres on a rolling canopy, ragged where it meets the clearing.
        let rolls = self.canopy_noise.fbm2(x / 30.0, z / 30.0, 2, 2.0, 0.5);
        let crowns = self.canopy_noise.noise2(x / 4.5 + 31.0, z / 4.5 - 17.0);
        bush * bush * (CANOPY + 6.0 * rolls + 3.5 * crowns)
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

/// One stone of the wall: a box, as its eight corners (bottom four, then top four, each
/// anticlockwise seen from above), and its shade.
#[derive(Clone, Copy, Debug)]
pub struct Stone {
    pub corners: [[f32; 3]; 8],
    /// Moss and weathering: 0 bare grey stone, 1 green.
    pub moss: f32,
    /// A small per-stone lightness change.
    pub tone: f32,
}

impl Stone {
    /// The box faces, each four corner indices anticlockwise seen from outside.
    pub const FACES: [[usize; 4]; 5] = [
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];

    #[allow(clippy::too_many_arguments)]
    fn new(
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
        let mut corners = [[0.0; 3]; 8];
        // Anticlockwise seen from above: along and across in the stone's own frame.
        let base = [(-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)];
        for (k, (u, v)) in base.into_iter().enumerate() {
            for (level, w) in [(0, 0.0), (4, height)] {
                // Tilt rolls the stone about its long axis, for fallen stones.
                let v = v * width / 2.0;
                let (across, up) = (v * tc - w * ts, v * ts + w * tc);
                let u = u * length / 2.0;
                corners[k + level] = [
                    centre[0] + u * along_dir[0] + across * across_dir[0],
                    centre[1] + up,
                    centre[2] + u * along_dir[1] + across * across_dir[1],
                ];
            }
        }
        // No stone is a box: every corner is nudged, the top ones most, so the wall reads as
        // fieldstone rather than brick.
        let (l, w, h) = (length * 0.12, width * 0.12, height * 0.18);
        for (k, corner) in corners.iter_mut().enumerate() {
            let top = if k >= 4 { 1.0 } else { 0.5 };
            corner[0] += rng.range(-l, l) * top + rng.range(-w, w) * top * 0.5;
            corner[2] += rng.range(-l, l) * top + rng.range(-w, w) * top * 0.5;
            if k >= 4 {
                corner[1] += rng.range(-h, h * 0.5);
            }
        }
        Self {
            corners,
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

/// The wall's line: across the clearing, gently bowed.
fn wall_line(rng: &mut Rng) -> Vec<[f32; 2]> {
    let turn = rng.range(0.0, TAU);
    let bow = rng.range(3.0, 7.0);
    let (s, c) = turn.sin_cos();
    (0..=120)
        .map(|k| {
            let t = k as f32 / 120.0;
            let along = -33.0 + 66.0 * t;
            let off = bow * (PI * t).sin() + 0.6 * (TAU * 3.0 * t).sin();
            [along * c - off * s, along * s + off * c]
        })
        .collect()
}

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
        let line = wall_line(&mut rng);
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
            let standing = 1.25 + 2.3 * noise.fbm2(mid / 6.0, 3.3, 3, 2.0, 0.5);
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
                stones.push(Stone::new(
                    [x + jx, y, z + jz],
                    bearing + rng.range(-0.12, 0.12),
                    length * rng.range(0.85, 1.0),
                    width,
                    height,
                    0.0,
                    (0.25 + 0.5 * rng.unit() - course as f32 * 0.1).clamp(0.0, 1.0),
                    rng.range(-0.12, 0.12),
                    &mut rng,
                ));
                y += height * 0.96;
            }
            // Where the wall is down, some of its stones lie fallen beside it.
            if courses < 2 && !near_passage && rng.unit() < 0.55 {
                let side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
                let out = side * rng.range(0.5, 1.6);
                let (fx, fz) = (x + bearing.cos() * out, z - bearing.sin() * out);
                stones.push(Stone::new(
                    [fx, ground.land(fx, fz) - 0.06, fz],
                    bearing + rng.range(-1.2, 1.2),
                    length * rng.range(0.7, 1.0),
                    rng.range(0.35, 0.5),
                    rng.range(0.16, 0.26),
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
fn path_points(drift: &Drift) -> Vec<[f32; 2]> {
    let n = (drift.length() / 0.1).ceil() as usize;
    (0..n)
        .map(|k| {
            let p = drift.point_at(k as f64 * 0.1);
            [p[0] as f32, p[1] as f32]
        })
        .collect()
}

fn clear_of(path: &[[f32; 2]], stone: &Stone) -> bool {
    let foot = &stone.corners[..4];
    path.iter().all(|p| {
        foot.iter()
            .all(|c| (c[0] - p[0]).hypot(c[2] - p[1]) > CLEARANCE)
    })
}

/// The clearing's contour lines: segments on the bare ground every `INTERVAL` metres of
/// height, by marching squares, lifted a little off it.
pub const INTERVAL: f32 = 0.5;

pub fn contours(ground: &Ground, radius: f32) -> Vec<[[f32; 3]; 2]> {
    let step = CELL;
    let n = (2.0 * radius / step) as i32;
    let mut out = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let (x0, z0) = (-radius + i as f32 * step, -radius + j as f32 * step);
            let corners = [
                (x0, z0),
                (x0 + step, z0),
                (x0 + step, z0 + step),
                (x0, z0 + step),
            ];
            if corners.iter().any(|&(x, z)| ground.bush_at(x, z) > 0.3) {
                continue;
            }
            let h = corners.map(|(x, z)| ground.land(x, z));
            let lo = h.iter().copied().fold(f32::MAX, f32::min);
            let hi = h.iter().copied().fold(f32::MIN, f32::max);
            let mut level = (lo / INTERVAL).ceil() * INTERVAL;
            while level < hi {
                let mut ends = [[0.0f32; 3]; 4];
                let mut count = 0;
                for e in 0..4 {
                    let (a, b) = (e, (e + 1) % 4);
                    let (ha, hb) = (h[a], h[b]);
                    if (ha < level) != (hb < level) {
                        let t = (level - ha) / (hb - ha);
                        let (xa, za) = corners[a];
                        let (xb, zb) = corners[b];
                        ends[count] = [xa + (xb - xa) * t, level + 0.03, za + (zb - za) * t];
                        count += 1;
                    }
                }
                // Two crossings make one segment; four (a saddle) make two.
                for k in (0..count - count % 2).step_by(2) {
                    out.push([ends[k], ends[k + 1]]);
                }
                level += INTERVAL;
            }
        }
    }
    out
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
        let drift = Drift::new(seed);
        let wall = Wall::new(seed, &ground, &drift);
        (ground, drift, wall)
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
                    s.corners[4..].iter().map(|c| c[1]).fold(f32::MIN, f32::max) - base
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
                let (x, z) = ((c[0][0] + c[2][0]) / 2.0, (c[0][2] + c[2][2]) / 2.0);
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
    fn the_camera_passes_the_wall_through_gaps() {
        for seed in 0..10 {
            let (_, drift, wall) = scene(seed);
            let lap = drift.length();
            let mut d = 0.0;
            while d < lap {
                let p = drift.point_at(d);
                let (px, pz) = (p[0] as f32, p[1] as f32);
                for s in &wall.stones {
                    for c in &s.corners[..4] {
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
    fn contours_follow_the_ground_in_the_clearing() {
        let ground = Ground::new(5);
        let lines = contours(&ground, 40.0);
        assert!(lines.len() > 200, "{}", lines.len());
        for [a, b] in &lines {
            for p in [a, b] {
                assert!((p[1] - 0.03 - ground.land(p[0], p[2])).abs() < 0.2, "{p:?}");
                let level = (p[1] - 0.03) / INTERVAL;
                assert!((level - level.round()).abs() < 1e-3);
            }
        }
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
