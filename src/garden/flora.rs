//! The garden's mountain ash, seeded by place and built once, ringing the clearing and filling
//! the bush: near-silhouettes now, the faerie garden's glass plants (`glass`) glowing under
//! them. Each frame they are culled to the view and drawn in less detail far off: trunks and
//! crowns as half-resolution fills, limbs as full-resolution Wu lines. Nothing allocates per
//! frame: the line segments go into a buffer made at build time.

use std::{f32::consts::TAU, sync::Mutex};

use super::{
    pool::Pool,
    render::{self, Buffers, NEAR, Rows, View},
    scene::Ground,
    sky::Light,
    wind::Wind,
};
use crate::skyfall::{
    fb::{MAX_BANDS, costed_starts, split_bands},
    noise::Rng,
    palette::{bayer_threshold, dither_pixel},
};

/// Mountain ash are drawn out to here; beyond, their crowns are the ground's far canopy.
pub const ASH_RANGE: f32 = 260.0;
/// Limbs from an ash's trunk to its crown clusters are drawn within this.
const LIMB_DRAW: f32 = 130.0;
/// Most clusters in an ash crown.
const MAX_CLUSTERS: usize = 5;
/// Branchlets hanging from each crown cluster, drawn within LIMB_DRAW, and soft leaf masses
/// (puffs) in each cluster near and far.
const DROOPS: usize = 3;
const PUFFS_NEAR: usize = 3;
const PUFFS_FAR: usize = 2;

/// A mountain ash (Eucalyptus regnans): a very tall, straight pale trunk, dark rough bark at its
/// foot, and a high, open crown of a few clusters.
#[derive(Clone, Copy, Debug)]
pub struct Ash {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub height: f32,
    pub radius: f32,
    pub clusters: u8,
    pub seed: u32,
    pub phase: f32,
}

/// A line to draw at full resolution: world ends, colour, and the distance it fades out by.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub colour: [f32; 3],
    pub range: f32,
}

pub struct Flora {
    pub ash: Vec<Ash>,
    /// This frame's limbs; its capacity is the most any frame can need.
    segments: Vec<Segment>,
    /// This frame's crown puffs, likewise, and their cost on each half-resolution row.
    puffs: Vec<Puff>,
    row_cost: Vec<f32>,
    /// This frame's trunks on the screen: two pieces an ash at the most.
    trunks: Vec<Trunk>,
}

/// A piece of an ash's trunk on the half-resolution screen, ready to draw, and the rows it
/// spans.
#[derive(Clone, Copy, Debug)]
enum Trunk {
    /// A tapering quad: corners (column, row, inverse depth), how many after clipping.
    Fill {
        poly: [(f32, f32, f32); render::MAX_CORNERS],
        n: usize,
        colour: [f32; 3],
        rows: (usize, usize),
    },
    /// Thinner than a pixel: a column of them, its ends (column, row, depth) and its steps
    /// `from..=to` of `steps`.
    Stroke {
        a: (f32, f32, f32),
        b: (f32, f32, f32),
        steps: i32,
        from: i32,
        to: i32,
        colour: [f32; 3],
        rows: (usize, usize),
    },
}

/// A small integer hash, for per-plant detail worked out each frame instead of stored.
fn hash(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

/// The gap in the canopy over the clearing: out to GAP_FULL metres past the clearing's edge
/// the ash are felled by GAP_FELL in every one and the rest keep GAP_THIN fewer crown
/// clusters, easing back to the whole bush by GAP_EDGE. By each tree's own seed, so nothing
/// else in the layout moves.
const GAP_FULL: f32 = 30.0;
const GAP_EDGE: f32 = 80.0;
const GAP_FELL: f32 = 0.6;
const GAP_THIN: f32 = 3.0;

fn open_the_gap(ash: &mut Vec<Ash>, ground: &Ground) {
    ash.retain_mut(|tree| {
        let beyond = tree.x.hypot(tree.z) - ground.edge(tree.z.atan2(tree.x));
        let gap = 1.0 - smoothstep(GAP_FULL, GAP_EDGE, beyond);
        if gap <= 0.0 {
            return true;
        }
        if unit(hash(tree.seed ^ 0x6a09_e667)) < gap * GAP_FELL {
            return false;
        }
        let fewer = (gap * GAP_THIN).round() as u8;
        tree.clusters = tree.clusters.saturating_sub(fewer).max(1);
        true
    });
}

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A hash as 0..1.
fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

pub(super) fn near_any(points: &[[f32; 2]], x: f32, z: f32, metres: f32) -> bool {
    points.iter().any(|p| {
        (p[0] - x).abs() < metres
            && (p[1] - z).abs() < metres
            && (p[0] - x).hypot(p[1] - z) < metres
    })
}

impl Flora {
    pub fn new(seed: u64, ground: &Ground) -> Self {
        let mut rng = Rng::new(seed ^ 0x3c6e_f372);
        // The draw that seeded the tree ferns' clumps, kept so the ash stand where they did.
        let _ = rng.next_u64();

        // Mountain ash: a jittered grid in the bush, thinner at the clearing's edge.
        let mut ash = Vec::new();
        let cell = 15.5;
        let n = (ASH_RANGE / cell).ceil() as i32;
        for j in -n..=n {
            for i in -n..=n {
                let x = i as f32 * cell + rng.range(-5.5, 5.5);
                let z = j as f32 * cell + rng.range(-5.5, 5.5);
                let roll = rng.unit();
                if x.hypot(z) > ASH_RANGE {
                    continue;
                }
                let b = ground.bush_at(x, z);
                let keep = if b >= 0.5 {
                    0.6
                } else if b >= 0.2 {
                    0.35
                } else {
                    0.0
                };
                if roll >= keep {
                    continue;
                }
                let height = rng.range(60.0, 90.0);
                ash.push(Ash {
                    x,
                    y: ground.land(x, z),
                    z,
                    height,
                    radius: height * rng.range(0.006, 0.009),
                    clusters: rng.range(3.0, MAX_CLUSTERS as f32 + 0.99) as u8,
                    seed: rng.next_u64() as u32,
                    phase: rng.range(0.0, TAU),
                });
            }
        }

        open_the_gap(&mut ash, ground);

        let most_puffs = ash.len() * MAX_CLUSTERS * PUFFS_NEAR;
        let most = ash.len() * MAX_CLUSTERS * (1 + DROOPS);
        Self {
            ash,
            segments: Vec::with_capacity(most),
            puffs: Vec::with_capacity(most_puffs),
            row_cost: Vec::new(),
            trunks: Vec::new(),
        }
    }

    /// This frame's line segments, as last prepared.
    /// Whether the sky shows from `eye` towards `azimuth` (radians clockwise from north) and
    /// `altitude` (radians up) past every ash crown, each taken as its clusters' still
    /// ellipsoids. Allocates nothing; a few thousand tests, so for now and then, not per pixel.
    pub fn sky_open(&self, eye: [f32; 3], azimuth: f32, altitude: f32) -> bool {
        let (sa, ca) = azimuth.sin_cos();
        let (se, ce) = altitude.sin_cos();
        let d = [ce * sa, se, ce * ca];
        let still = Wind::still();
        for tree in &self.ash {
            let size = crown_size(tree);
            let (wide, tall) = (size * CROWN_WIDE, size * CROWN_TALL);
            for k in 0..tree.clusters as usize {
                let c = cluster(tree, k, &still);
                // Squash the cluster's height into a sphere of its width.
                let o = [c[0] - eye[0], (c[1] - eye[1]) * wide / tall, c[2] - eye[2]];
                let dir = [d[0], d[1] * wide / tall, d[2]];
                let dd = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
                let along = (o[0] * dir[0] + o[1] * dir[1] + o[2] * dir[2]) / dd;
                if along <= 0.0 {
                    continue;
                }
                let miss = [
                    o[0] - dir[0] * along,
                    o[1] - dir[1] * along,
                    o[2] - dir[2] * along,
                ];
                if miss[0] * miss[0] + miss[1] * miss[1] + miss[2] * miss[2] < wide * wide {
                    return false;
                }
            }
        }
        true
    }

    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Works out this frame's limbs into the segment buffer, within its capacity.
    pub fn prepare(&mut self, view: &View, rows: usize, light: &Light, wind: &Wind) {
        let rows = rows as f32;
        let capacity = self.segments.capacity();
        self.segments.clear();
        let limb_colour = lit(BARK, light, 0.5);
        let droop_colour = lit(LEAVES.map(|c| c * 0.8), light, 0.5);
        for tree in &self.ash {
            let Some(distance) = in_view(
                view,
                [tree.x, tree.y, tree.z],
                tree.height * 0.25,
                LIMB_DRAW,
            ) else {
                continue;
            };
            let _ = distance;
            let base = trunk_top(tree, wind);
            for k in 0..tree.clusters as usize {
                let centre = cluster(tree, k, wind);
                if !on_screen(view, centre, 2.0, rows) && !on_screen(view, base, 2.0, rows) {
                    continue;
                }
                self.segments.push(Segment {
                    a: base,
                    b: centre,
                    colour: limb_colour,
                    range: LIMB_DRAW,
                });
                // Branchlets hang from under the cluster's leaves, swinging a little more
                // than it does.
                let size = crown_size(tree);
                for j in 0..DROOPS {
                    let h = hash(tree.seed ^ ((k * 7 + j) as u32 + 99).wrapping_mul(0x2545_f491));
                    let (a, out) = (unit(h) * TAU, size * (0.2 + 0.7 * unit(hash(h))));
                    let top = [
                        centre[0] + out * a.cos(),
                        centre[1] - size * 0.25,
                        centre[2] + out * a.sin(),
                    ];
                    let drop = size * (0.7 + 0.9 * unit(hash(h ^ 0x68e3_1da4)));
                    let [dx, dz] = wind.sway(
                        tree.x,
                        tree.z,
                        0.15 * drop,
                        0.16,
                        tree.phase + (k * 3 + j) as f32,
                    );
                    self.segments.push(Segment {
                        a: top,
                        b: [
                            top[0] + 0.25 * out * a.cos() + dx,
                            top[1] - drop,
                            top[2] + 0.25 * out * a.sin() + dz,
                        ],
                        colour: droop_colour,
                        range: LIMB_DRAW,
                    });
                }
            }
        }
        debug_assert!(
            self.segments.len() <= capacity,
            "segments outgrew their buffer"
        );
    }
}

/// `albedo` under `light`: ambient, and the sun on a face turned `facing` of the way to it.
fn lit(albedo: [f32; 3], light: &Light, facing: f32) -> [f32; 3] {
    let sun = light.towards_sun[1].max(0.0).sqrt() * facing + 0.25 * facing;
    std::array::from_fn(|i| albedo[i] * (light.ambient[i] + light.direct[i] * sun.min(1.0)))
}

/// Whether a thing at `p`, `size` metres across, is in front of the eye, within the field and
/// within `range`: its distance along the view if so.
fn in_view(view: &View, p: [f32; 3], size: f32, range: f32) -> Option<f32> {
    let (dx, dz) = (p[0] - view.eye[0], p[2] - view.eye[2]);
    if dx * dx + dz * dz > range * range {
        return None;
    }
    let c = view.camera(p);
    let half = view.half_field();
    (c[2] > -size && c[0].abs() < c[2].max(0.0) * half + size).then_some(c[2].max(NEAR))
}

/// Whether `p` is on a `rows`-high half-resolution screen, give or take `margin` metres.
fn on_screen(view: &View, p: [f32; 3], margin: f32, rows: f32) -> bool {
    let c = view.camera(p);
    if c[2] < NEAR {
        return false;
    }
    let (sx, sy) = view.screen(c);
    let m = view.scale(c) * margin;
    sx > -m && sx < 2.0 * view.centre_x + m && sy > -m && sy < rows + m
}

/// Where an ash's trunk gives way to its crown, swaying a little in the wind.
fn trunk_top(tree: &Ash, wind: &Wind) -> [f32; 3] {
    let h = tree.height * 0.72;
    let [dx, dz] = wind.sway(tree.x, tree.z, 0.25 * tree.height / 75.0, 0.12, tree.phase);
    [tree.x + dx, tree.y + h, tree.z + dz]
}

/// The middle of an ash's crown cluster `k`, swaying more the higher it is.
fn cluster(tree: &Ash, k: usize, wind: &Wind) -> [f32; 3] {
    let h = hash(tree.seed ^ (k as u32 + 1).wrapping_mul(0x85eb_ca6b));
    let (a, out, up) = (unit(h) * TAU, unit(hash(h)), unit(hash(h ^ 0x27d4_eb2f)));
    let height = tree.height * (0.74 + 0.22 * up);
    // Close in to the trunk, so each crown belongs to its own tree.
    let spread = tree.height * (0.02 + 0.07 * out);
    let reach = 1.6 * (height / 75.0).powi(2);
    let [dx, dz] = wind.sway(
        tree.x,
        tree.z,
        reach,
        0.1 + 0.04 * up,
        tree.phase + k as f32,
    );
    [
        tree.x + spread * a.cos() + dx,
        tree.y + height,
        tree.z + spread * a.sin() + dz,
    ]
}

/// Ash leaves' albedo, and their limbs': dark, so the ash stand nearly as silhouettes over
/// the glowing glass.
const LEAVES: [f32; 3] = [0.1, 0.125, 0.105];
const BARK: [f32; 3] = [0.2, 0.19, 0.18];

/// A crown cluster's reach about its middle, across and up, in its sizes: its puffs'.
const CROWN_WIDE: f32 = 1.1;
const CROWN_TALL: f32 = 0.7;

/// How big one of an ash's crown clusters is, metres.
fn crown_size(tree: &Ash) -> f32 {
    tree.height * 0.06
}

/// Crown noise is looked up every this many pixels along a row, and interpolated between.
const NOISE_STEP: usize = 4;

/// Smooth value noise in 0..1 on a unit lattice, seeded.
fn value_noise(x: f32, y: f32, seed: u32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (tx, ty) = (x - fx, y - fy);
    let (tx, ty) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let (ix, iy) = (fx as i32 as u32, fy as i32 as u32);
    let at = |i: u32, j: u32| {
        unit(hash(
            seed ^ i.wrapping_mul(0x8da6_b343) ^ j.wrapping_mul(0xd816_3841),
        ))
    };
    let (nx, ny) = (ix.wrapping_add(1), iy.wrapping_add(1));
    let top = at(ix, iy) + (at(nx, iy) - at(ix, iy)) * tx;
    let bottom = at(ix, ny) + (at(nx, ny) - at(ix, ny)) * tx;
    top + (bottom - top) * ty
}

/// A soft, open mass of leaves at half resolution: an ellipse `rx` by `ry` pixels round
/// (`sx`, `sy`), `depth` away, thinning to its ragged edge and holed by noise that moves with
/// it, so sky shows through. Ordered dither against the coverage gives soft edges and no
/// hard squares. Lit on top, darker beneath.
fn puff(
    band: &mut Band,
    (sx, sy, depth): (f32, f32, f32),
    (rx, ry): (f32, f32),
    (top, beneath): ([f32; 3], [f32; 3]),
    seed: u32,
) {
    let w = band.width;
    let (first, last) = (band.first_row, band.first_row + band.pixels.len() / w);
    if rx < 0.75 {
        // Smaller than a pixel: a single, half-covered one.
        let (x, y) = (sx.floor(), sy.floor());
        if x >= 0.0 && y >= first as f32 && (x as usize) < w && (y as usize) < last {
            let (x, y) = (x as usize, y as usize);
            let i = (y - first) * w + x;
            let t = bayer_threshold(x, y);
            if t < 0.5 && depth <= band.depth[i] + 0.05 {
                band.depth[i] = depth.min(band.depth[i]);
                band.pixels[i] = dither_pixel(top, t);
            }
        }
        return;
    }
    let (x0, x1) = (
        (sx - rx).floor().max(0.0) as usize,
        ((sx + rx).ceil().max(0.0) as usize).min(w),
    );
    let (y0, y1) = (
        ((sy - ry).floor().max(0.0) as usize).max(first),
        ((sy + ry).ceil().max(0.0) as usize).min(last),
    );
    // Noise about three blobs across, whatever the size on screen, offset per puff.
    let (ox, oy) = (unit(seed) * 97.0, unit(hash(seed)) * 97.0);
    let cells = 2.8;
    for y in y0..y1 {
        let v = (y as f32 + 0.5 - sy) / ry;
        let v2 = v * v;
        if v2 >= 1.0 {
            continue;
        }
        let colour = mix3(top, beneath, (0.5 + 0.5 * v).clamp(0.0, 1.0));
        let row = (y - first) * w;
        // Only the row's span inside the ellipse.
        let half = rx * (1.0 - v2).sqrt();
        let (xs, xe) = (
            ((sx - half - 0.5).ceil().max(0.0) as usize).max(x0),
            ((sx + half - 0.5).floor() + 1.0).clamp(0.0, x1 as f32) as usize,
        );
        // The noise is smooth over several pixels: sample it every NOISE_STEP pixels along
        // the row and interpolate between.
        let vn = v * cells * 1.6 + oy;
        let noise_at = |x: usize| value_noise((x as f32 + 0.5 - sx) / rx * cells + ox, vn, seed);
        let (mut base, mut n0, mut n1) = (usize::MAX, 0.0, 0.0);
        for x in xs..xe {
            let u = (x as f32 + 0.5 - sx) / rx;
            let d2 = u * u + v2;
            if d2 >= 1.0 {
                continue;
            }
            let t = bayer_threshold(x, y);
            let fall = ((1.0 - d2) * 2.4).min(1.0);
            // Coverage is never more than the falloff: skip the noise where it cannot reach
            // the threshold.
            if fall < t || depth > band.depth[row + x] + 0.05 {
                continue;
            }
            if base == usize::MAX || x >= base + 2 * NOISE_STEP {
                base = x;
                (n0, n1) = (noise_at(x), noise_at(x + NOISE_STEP));
            } else if x >= base + NOISE_STEP {
                base += NOISE_STEP;
                (n0, n1) = (n1, noise_at(base + NOISE_STEP));
            }
            let n = n0 + (n1 - n0) * ((x - base) as f32 / NOISE_STEP as f32);
            // High contrast: mostly solid leaves, real gaps of sky, dither only between.
            if fall * ((n - 0.3) * 4.0).clamp(0.0, 1.0) < t {
                continue;
            }
            let i = row + x;
            band.depth[i] = depth.min(band.depth[i]);
            band.pixels[i] = dither_pixel(colour, t);
        }
    }
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

/// One half-resolution pixel of `rows`, if nearer than what is there (within `bias` for
/// things that stand on the ground at the same depth).
fn plot(rows: &mut Rows, x: i32, y: i32, depth: f32, colour: [f32; 3], bias: f32) {
    let w = rows.width as i32;
    if x < 0 || x >= w || y < rows.first as i32 || y >= rows.last as i32 {
        return;
    }
    let i = rows.at(x as usize, y as usize);
    if depth <= rows.depth[i] * bias + 0.05 {
        rows.depth[i] = depth.min(rows.depth[i]);
        rows.pixels[i] = dither_pixel(colour, bayer_threshold(x as usize, y as usize));
    }
}

/// A thin half-resolution stroke between camera-frame points, depth-tested, as a piece; the
/// frame `h` rows high.
fn stroke(view: &View, a: [f32; 3], b: [f32; 3], colour: [f32; 3], h: usize) -> Option<Trunk> {
    if a[2] < NEAR || b[2] < NEAR {
        return None;
    }
    let ((ax, ay), (bx, by)) = (view.screen(a), view.screen(b));
    let steps = (bx - ax)
        .abs()
        .max((by - ay).abs())
        .ceil()
        .clamp(1.0, 4000.0) as i32;
    // Only the part between the top and bottom rows.
    let rows = h as f32;
    let (mut from, mut to) = (0, steps);
    if (by - ay).abs() > 0.5 {
        let (t0, t1) = ((0.0 - ay) / (by - ay), (rows - ay) / (by - ay));
        let (lo, hi) = (t0.min(t1).max(0.0), t0.max(t1).min(1.0));
        if lo > hi {
            return None;
        }
        from = (lo * steps as f32).floor() as i32;
        to = (hi * steps as f32).ceil() as i32;
    }
    let (top, bottom) = (ay.min(by), ay.max(by));
    Some(Trunk::Stroke {
        a: (ax, ay, a[2]),
        b: (bx, by, b[2]),
        steps,
        from,
        to,
        colour,
        rows: (
            top.max(0.0) as usize,
            ((bottom + 1.0).max(0.0) as usize + 1).min(h),
        ),
    })
}

/// A camera-frame quad, four corners, filled at half resolution with depth, as a piece; the
/// frame `h` rows high.
fn quad(view: &View, corners: [[f32; 3]; 4], colour: [f32; 3], h: usize) -> Option<Trunk> {
    if corners.iter().all(|c| c[2] < NEAR) {
        return None;
    }
    let (clipped, n) = render::clip_near(&corners);
    if n < 3 {
        return None;
    }
    let mut poly = [(0.0f32, 0.0f32, 0.0f32); render::MAX_CORNERS];
    for k in 0..n {
        let (sx, sy) = view.screen(clipped[k]);
        poly[k] = (sx, sy, 1.0 / clipped[k][2]);
    }
    let rows = render::poly_rows(&poly[..n], h);
    (rows.0 < rows.1).then_some(Trunk::Fill {
        poly,
        n,
        colour,
        rows,
    })
}

/// A tapering upright between two heights of an ash's trunk, facing the eye, as a piece; the
/// frame `h` rows high.
fn trunk_piece(
    view: &View,
    (foot, foot_radius): ([f32; 3], f32),
    (head, head_radius): ([f32; 3], f32),
    colour: [f32; 3],
    h: usize,
) -> Option<Trunk> {
    let (cf, ch) = (view.camera(foot), view.camera(head));
    let width = view.scale(cf) * foot_radius * 2.0;
    if width < 1.2 {
        // Thinner than a pixel: a single column of them.
        return stroke(view, cf, ch, colour, h);
    }
    quad(
        view,
        [
            [cf[0] - foot_radius, cf[1], cf[2]],
            [cf[0] + foot_radius, cf[1], cf[2]],
            [ch[0] + head_radius, ch[1], ch[2]],
            [ch[0] - head_radius, ch[1], ch[2]],
        ],
        colour,
        h,
    )
}

impl Trunk {
    /// Draws the piece's part in `rows`.
    fn draw(&self, rows: &mut Rows) {
        match *self {
            Trunk::Fill {
                poly, n, colour, ..
            } => render::fill(rows, &poly[..n], colour),
            Trunk::Stroke {
                a,
                b,
                steps,
                from,
                to,
                colour,
                ..
            } => {
                for k in from..=to {
                    let t = k as f32 / steps as f32;
                    let y = (a.1 + (b.1 - a.1) * t) as i32;
                    if y < rows.first as i32 || y >= rows.last as i32 {
                        continue;
                    }
                    let depth = a.2 + (b.2 - a.2) * t;
                    plot(rows, (a.0 + (b.0 - a.0) * t) as i32, y, depth, colour, 1.02);
                }
            }
        }
    }

    fn rows(&self) -> (usize, usize) {
        match *self {
            Trunk::Fill { rows, .. } | Trunk::Stroke { rows, .. } => rows,
        }
    }
}

/// Some rows of the half-resolution frame and their depths, from `first_row`.
struct Band<'a> {
    pixels: &'a mut [u32],
    depth: &'a mut [f32],
    width: usize,
    first_row: usize,
}

/// One of this frame's crown puffs, on the half-resolution screen.
#[derive(Clone, Copy, Debug, Default)]
struct Puff {
    at: (f32, f32, f32),
    radii: (f32, f32),
    colours: ([f32; 3], [f32; 3]),
    seed: u32,
}

/// The ash crowns, drawn after `fills`. Their puffs are gathered first, then drawn in bands
/// of rows of about equal cost, one a share of the pool (the crowns crowd the top of the
/// frame). Allocates nothing.
pub fn crowns(
    buffers: &mut Buffers,
    view: &View,
    light: &Light,
    wind: &Wind,
    flora: &mut Flora,
    pool: &Pool,
) {
    let (w, h) = (buffers.fb.width, buffers.fb.height);
    flora.gather_puffs(view, light, wind, h);
    let (puffs, row_cost) = (&flora.puffs, &flora.row_cost);
    if pool.shares() <= 1 {
        let mut band = Band {
            pixels: &mut buffers.fb.pixels,
            depth: &mut buffers.depth,
            width: w,
            first_row: 0,
        };
        draw_puffs(&mut band, puffs);
        return;
    }
    // More bands than shares, dealt as the shares come free.
    let starts = costed_starts(h, MAX_BANDS, |y| row_cost[y]);
    let mut bands = split_bands(&mut buffers.fb.pixels[..w * h], w, &starts)
        .into_iter()
        .zip(split_bands(&mut buffers.depth[..w * h], w, &starts))
        .enumerate()
        .map(|(b, (pixels, depth))| Band {
            pixels,
            depth,
            width: w,
            first_row: starts[b],
        });
    let bands: [_; MAX_BANDS] = std::array::from_fn(|_| Mutex::new(bands.next()));
    pool.deal(MAX_BANDS, &|_, b| {
        if let Some(mut band) = render::take(&bands, b).filter(|band| !band.pixels.is_empty()) {
            draw_puffs(&mut band, puffs);
        }
    });
}

/// The puffs that reach `band`, in the order they were gathered.
fn draw_puffs(band: &mut Band, puffs: &[Puff]) {
    let (first, last) = (
        band.first_row as f32,
        (band.first_row + band.pixels.len() / band.width) as f32,
    );
    for p in puffs {
        if p.at.1 + p.radii.1 < first || p.at.1 - p.radii.1 > last {
            continue;
        }
        puff(band, p.at, p.radii, p.colours, p.seed);
    }
}

impl Flora {
    /// This frame's crown puffs, and about what each half-resolution row of them costs.
    fn gather_puffs(&mut self, view: &View, light: &Light, wind: &Wind, height: usize) {
        let capacity = self.puffs.capacity();
        self.puffs.clear();
        if self.row_cost.len() != height + 1 {
            // Only when the frame's size changes.
            self.row_cost = vec![0.0; height + 1];
        }
        self.row_cost.fill(0.0);
        let rows = height as f32;
        for tree in &self.ash {
            let Some(distance) =
                in_view(view, [tree.x, tree.y, tree.z], tree.height * 0.3, ASH_RANGE)
            else {
                continue;
            };
            let shade = |albedo: [f32; 3]| render::haze(lit(albedo, light, 0.6), light, distance);
            // The crown: a few soft, open masses of leaves round each cluster, flattened, lit
            // on top and darker beneath, with sky through them; fewer far off.
            let puffs = if distance < 150.0 {
                PUFFS_NEAR
            } else {
                PUFFS_FAR
            };
            let (lit_top, under) = (shade(LEAVES), shade(LEAVES.map(|c| c * 0.62)));
            let size = crown_size(tree);
            for k in 0..tree.clusters as usize {
                let centre = cluster(tree, k, wind);
                if !on_screen(view, centre, size * 1.6, rows) {
                    continue;
                }
                for m in 0..puffs {
                    let h = hash(tree.seed ^ ((k * 31 + m) as u32).wrapping_mul(0xc2b2_ae35));
                    let p = [
                        centre[0] + size * (unit(h) - 0.5) * 1.4,
                        centre[1] + size * (unit(hash(h)) - 0.5) * 0.6,
                        centre[2] + size * (unit(hash(h ^ 0x165_667b1)) - 0.5) * 1.4,
                    ];
                    let c = view.camera(p);
                    if c[2] < NEAR {
                        continue;
                    }
                    let (sx, sy) = view.screen(c);
                    let radius = size * (0.55 + 0.4 * unit(hash(h ^ 0x3c6e_f372)));
                    let rx = view.scale(c) * radius;
                    let tone = 0.9 + 0.2 * unit(hash(h ^ 0x0a54_ff53));
                    let ry = rx * 0.55;
                    // Rows it covers, by a running difference: about its width each.
                    let (y0, y1) = (
                        (sy - ry).floor().clamp(0.0, rows) as usize,
                        (sy + ry).ceil().clamp(0.0, rows) as usize,
                    );
                    if y0 < y1 {
                        self.row_cost[y0] += 2.0 * rx + 1.0;
                        self.row_cost[y1] -= 2.0 * rx + 1.0;
                    }
                    self.puffs.push(Puff {
                        at: (sx, sy, c[2]),
                        radii: (rx, ry),
                        colours: (lit_top.map(|v| v * tone), under.map(|v| v * tone)),
                        seed: h,
                    });
                }
            }
        }
        let mut running = 0.0;
        for cost in self.row_cost.iter_mut() {
            running += *cost;
            *cost = running.max(0.0) + 1.0;
        }
        debug_assert!(self.puffs.len() <= capacity, "puffs outgrew their buffer");
    }
}

/// The plants' half-resolution fills: ash trunks; the crowns are
/// [`crowns`].
pub fn fills(
    buffers: &mut Buffers,
    view: &View,
    light: &Light,
    wind: &Wind,
    flora: &mut Flora,
    pool: &Pool,
) {
    let pale = [0.21f32, 0.2, 0.21];
    let stocking = [0.11f32, 0.095, 0.085];
    let h = buffers.fb.height;
    let trunks = &mut flora.trunks;
    trunks.clear();
    // Once, the first time: two pieces an ash at the most.
    trunks.reserve(2 * flora.ash.len());
    for tree in &flora.ash {
        let Some(distance) = in_view(view, [tree.x, tree.y, tree.z], tree.height * 0.3, ASH_RANGE)
        else {
            continue;
        };
        let foot = [tree.x, tree.y - 0.5, tree.z];
        let knee = [tree.x, tree.y + 8.0, tree.z];
        let top = trunk_top(tree, wind);
        let shade = |albedo: [f32; 3]| render::haze(lit(albedo, light, 0.6), light, distance);
        trunks.extend(trunk_piece(
            view,
            (foot, tree.radius * 1.15),
            (knee, tree.radius),
            shade(stocking),
            h,
        ));
        trunks.extend(trunk_piece(
            view,
            (knee, tree.radius),
            (top, tree.radius * 0.35),
            shade(pale),
            h,
        ));
    }
    // The pieces in order, each share its own rows of them: the same pixels however shared.
    let trunks = &flora.trunks;
    render::rows_dealt(buffers, pool, &|rows| {
        for trunk in trunks {
            let (first, last) = trunk.rows();
            if last > rows.first && first < rows.last {
                trunk.draw(rows);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{camera::Drift, scene::Wall};

    fn place(seed: u64) -> (Ground, Drift, Wall, Flora) {
        let ground = Ground::new(seed);
        let drift = Drift::along(seed, f64::from(ground.contour_bearing()));
        let wall = Wall::new(seed, &ground, &drift);
        let flora = Flora::new(seed, &ground);
        (ground, drift, wall, flora)
    }

    /// The share of the sky open past the crowns, from points along the drift, between
    /// `low` and `high` degrees up.
    fn open_share(ground: &Ground, drift: &Drift, flora: &Flora, low: f32, high: f32) -> f32 {
        let (mut open, mut all) = (0, 0);
        let steps = 24;
        for i in 0..steps {
            let p = drift.point_at(drift.length() * i as f64 / steps as f64);
            let (x, z) = (p[0] as f32, p[1] as f32);
            let eye = [x, ground.land(x, z) + 1.6, z];
            let mut alt = low;
            while alt <= high {
                for a in (0..360).step_by(10) {
                    all += 1;
                    open +=
                        usize::from(flora.sky_open(eye, (a as f32).to_radians(), alt.to_radians()));
                }
                alt += 5.0;
            }
        }
        open as f32 / all as f32
    }

    #[test]
    fn a_gap_opens_overhead_framed_by_crowns_lower_down() {
        for seed in [1, 7] {
            let (ground, drift, _, flora) = place(seed);
            let high = open_share(&ground, &drift, &flora, 40.0, 60.0);
            let higher = open_share(&ground, &drift, &flora, 60.0, 80.0);
            let low = open_share(&ground, &drift, &flora, 25.0, 40.0);
            assert!(
                high >= 0.8 && higher >= 0.93,
                "seed {seed}: {high} {higher}"
            );
            assert!(low <= 0.7, "seed {seed}: framed only {low}");
        }
    }

    #[test]
    #[ignore = "a probe: prints how open the sky is over the drift"]
    fn probe_the_gap() {
        for seed in [1, 4, 7, 11] {
            let (ground, drift, _, flora) = place(seed);
            eprintln!(
                "seed {seed}: ash {} open 25-40 {:.2} 40-60 {:.2} 60-80 {:.2}",
                flora.ash.len(),
                open_share(&ground, &drift, &flora, 25.0, 40.0),
                open_share(&ground, &drift, &flora, 40.0, 60.0),
                open_share(&ground, &drift, &flora, 60.0, 80.0),
            );
        }
    }

    #[test]
    fn every_crown_sits_close_on_its_own_trunk() {
        let (_, _, _, flora) = place(4);
        let wind = Wind::new(&super::super::weather::Reading::default(), 0.0);
        assert!(flora.ash.len() > 20, "{}", flora.ash.len());
        for tree in &flora.ash {
            for k in 0..tree.clusters as usize {
                let c = cluster(tree, k, &wind);
                let off = (c[0] - tree.x).hypot(c[2] - tree.z);
                assert!(
                    off <= 0.1 * tree.height,
                    "a cluster {off} m off a {} m trunk",
                    tree.height
                );
                assert!(
                    c[1] - tree.y >= 0.7 * tree.height,
                    "a cluster low on its trunk"
                );
            }
        }
    }

    #[test]
    fn a_crown_is_open_in_clumps_not_stippled() {
        // A big puff on its own: count leaf and sky in its middle, and how many of its gaps of
        // sky are more than a pixel wide.
        let (mut inner, mut leaf, mut holes, mut wide, mut edge, mut edge_leaf) =
            (0, 0, 0, 0, 0, 0);
        for seed in 0..8u32 {
            let mut buffers = Buffers::new();
            buffers.fit(400, 400);
            let seed = hash(seed + 1);
            let width = buffers.fb.width;
            let mut band = Band {
                pixels: &mut buffers.fb.pixels,
                depth: &mut buffers.depth,
                width,
                first_row: 0,
            };
            puff(
                &mut band,
                (100.0, 100.0, 50.0),
                (80.0, 44.0),
                ([90.0, 110.0, 80.0], [50.0, 60.0, 40.0]),
                seed,
            );
            let w = buffers.fb.width;
            let covered = |x: usize, y: usize| buffers.depth[y * w + x].is_finite();
            for y in 57..143 {
                for x in 21..179 {
                    let (u, v) = (
                        (x as f32 + 0.5 - 100.0) / 80.0,
                        (y as f32 + 0.5 - 100.0) / 44.0,
                    );
                    let d2 = u * u + v * v;
                    if d2 < 0.4 {
                        inner += 1;
                        if covered(x, y) {
                            leaf += 1;
                        } else {
                            holes += 1;
                            if !covered(x - 1, y) || !covered(x + 1, y) {
                                wide += 1;
                            }
                        }
                    } else if (0.85..1.0).contains(&d2) {
                        edge += 1;
                        if covered(x, y) {
                            edge_leaf += 1;
                        }
                    }
                }
            }
        }
        let solid = leaf as f32 / inner as f32;
        let rim = edge_leaf as f32 / edge as f32;
        // Mostly leaves, with sky through.
        assert!((0.5..0.95).contains(&solid), "{solid}");
        // Gaps are clumps of sky, not a dither's single pixels.
        assert!(wide as f32 >= 0.7 * holes as f32, "{wide} of {holes}");
        // Softer at the edge than in the middle.
        assert!(rim < 0.6 * solid, "edge {rim}, middle {solid}");
    }

    #[test]
    fn the_crowns_are_the_same_on_any_number_of_threads() {
        use super::super::{camera::Pose, sky};
        let (ground, drift, _, mut flora) = place(6);
        let light = sky::light(30.0, 300.0);
        let wind = Wind::new(&super::super::weather::Reading::default(), 3.0);
        let mut drew = 0;
        for k in 0..4 {
            let mut pose: Pose = drift.pose(f64::from(k) * 61.0, |x, z| ground.land(x, z));
            // Looking up into the canopy.
            pose.pitch = 0.35;
            let mut frame = |threads: usize| {
                let mut buffers = Buffers::new();
                buffers.fit(640, 360);
                let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
                crowns(
                    &mut buffers,
                    &view,
                    &light,
                    &wind,
                    &mut flora,
                    &Pool::new(threads),
                );
                (buffers.fb.pixels.clone(), buffers.depth.clone())
            };
            let one = frame(1);
            drew += one.0.iter().filter(|&&p| p != 0).count();
            for threads in [2, 3, 4] {
                assert!(frame(threads) == one, "{threads} threads drew other crowns");
            }
        }
        assert!(drew > 5000, "the crowns drew {drew} pixels");
    }

    #[test]
    fn the_trunks_are_the_same_on_any_number_of_threads() {
        use super::super::sky;
        let (ground, drift, _, mut flora) = place(6);
        let light = sky::light(20.0, 300.0);
        let wind = Wind::new(&super::super::weather::Reading::default(), 3.0);
        let (mut drew, mut thin) = (0, 0);
        for k in 0..4 {
            let pose: super::super::camera::Pose =
                drift.pose(f64::from(k) * 61.0, |x, z| ground.land(x, z));
            let mut frame = |threads: usize| {
                let mut buffers = Buffers::new();
                buffers.fit(640, 360);
                let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
                fills(
                    &mut buffers,
                    &view,
                    &light,
                    &wind,
                    &mut flora,
                    &Pool::new(threads),
                );
                let strokes = flora
                    .trunks
                    .iter()
                    .filter(|t| matches!(t, Trunk::Stroke { .. }))
                    .count();
                (buffers.fb.pixels.clone(), buffers.depth.clone(), strokes)
            };
            let one = frame(1);
            drew += one.0.iter().filter(|&&p| p != 0).count();
            thin += one.2;
            for threads in [2, 3, 4] {
                assert!(frame(threads) == one, "{threads} threads drew other trunks");
            }
        }
        // Positive controls: trunks were drawn, the far ones as strokes.
        assert!(
            drew > 5000 && thin > 10,
            "the trunks drew {drew} pixels, {thin} strokes"
        );
    }

    #[test]
    fn the_bush_is_ash_round_the_clearing() {
        for seed in 0..4 {
            let (ground, _, _, flora) = place(seed);
            assert!(
                (300..2000).contains(&flora.ash.len()),
                "seed {seed}: {} ash",
                flora.ash.len()
            );
            // Ash stand in the bush, very tall, none in the open clearing.
            for tree in &flora.ash {
                assert!(ground.bush_at(tree.x, tree.z) >= 0.2);
                assert!((60.0..=90.0).contains(&tree.height));
            }
            // Some ash ring the clearing closely.
            let ring = flora.ash.iter().filter(|t| t.x.hypot(t.z) < 70.0).count();
            assert!(ring >= 8, "seed {seed}: {ring} ash near the clearing");
        }
    }

    #[test]
    fn a_frame_fits_its_segment_buffer_and_draws_plants() {
        use super::super::{camera::Pose, sky};
        let (ground, drift, _, mut flora) = place(2);
        let light = sky::light(40.0, 30.0);
        let reading = super::super::weather::Reading {
            wind_kmh: 70.0,
            gust_kmh: 110.0,
            ..Default::default()
        };
        let capacity = flora.segments.capacity();
        let mut drew = 0;
        for k in 0..12 {
            let pose: Pose = drift.pose(f64::from(k) * 97.0, |x, z| ground.land(x, z));
            let view = View::new(&pose, 320, 180);
            let wind = Wind::new(&reading, f64::from(k) * 97.0);
            flora.prepare(&view, 180, &light, &wind);
            assert!(flora.segments.len() <= capacity);
            assert_eq!(flora.segments.capacity(), capacity, "the buffer grew");
            let mut buffers = Buffers::new();
            buffers.fit(640, 360);
            let before = buffers.fb.pixels.clone();
            fills(
                &mut buffers,
                &view,
                &light,
                &wind,
                &mut flora,
                &Pool::new(1),
            );
            drew += buffers
                .fb
                .pixels
                .iter()
                .zip(&before)
                .filter(|(a, b)| a != b)
                .count();
        }
        assert!(drew > 1000, "the plants drew {drew} pixels in 12 views");
    }
}
