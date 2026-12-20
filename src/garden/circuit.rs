//! The ground as a living circuit board, in looks to choose between (`GARDEN_GROUND`): glowing
//! traces on the dark earth that carry the garden's light to its plants. A rail of traces runs
//! along the foot of the ruin; from it the light goes out to every plant's root, where a pad
//! takes it in, and slow pulses travel along the traces toward the plants.
//!
//! - `traces`: a board's routing, traces running straight and at 45 degrees with rounded
//!   corners, in bundles from the rail across the clearing, each plant tapping the nearest.
//! - `grown` (the default): the same plan grown rather than routed, roots that wander and
//!   branch toward the plants, half circuit and half mycelium.
//! - `plates`: the cracked plates kept, their seams glowing traces, with vias where three meet.
//! - `contours`: traces along the hill's contours, rails of equal height, each plant tapping
//!   the one beside it.
//!
//! Every board is built once from the seed, as pieces the cracks' network sorts and culls,
//! and drawn crisp at full resolution by `Glow`. Nothing allocates per frame.

use std::f32::consts::{PI, TAU};

use super::{
    fog::Fog,
    glass::{self, Kind, Plant},
    mycelium::{self, Mycelium, Thread},
    pool::Pool,
    render::{self, Buffers, LINE_CEILING, NEAR, View},
    scene::{Ground, Wall},
    sky::Light,
};
use crate::skyfall::{noise::Rng, palette::cap_luma, vector::Band};

/// The ground's look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Floor {
    /// The cracked earth with its mycelium glow (F3).
    Cracks,
    Traces,
    Grown,
    Plates,
    Contours,
}

impl Floor {
    pub const ALL: [Floor; 5] = [
        Floor::Cracks,
        Floor::Traces,
        Floor::Grown,
        Floor::Plates,
        Floor::Contours,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Floor::Cracks => "cracks",
            Floor::Traces => "traces",
            Floor::Grown => "grown",
            Floor::Plates => "plates",
            Floor::Contours => "contours",
        }
    }

    /// The ground the garden has unless told otherwise: the grown board, the user's choice.
    pub const DEFAULT: Floor = Floor::Grown;

    /// `GARDEN_GROUND=<name>`: a development hook choosing the ground's look. Unset, the
    /// default; unknown, the default with a word on stderr.
    pub fn from_env() -> Self {
        let text = std::env::var_os("GARDEN_GROUND");
        Self::named(text.as_ref().map(|t| t.to_string_lossy()).as_deref())
    }

    /// The look `name` names, as `from_env` reads it.
    pub fn named(name: Option<&str>) -> Self {
        let Some(name) = name.map(str::trim) else {
            return Self::DEFAULT;
        };
        Self::ALL
            .into_iter()
            .find(|f| f.name() == name)
            .unwrap_or_else(|| {
                eprintln!(
                    "walled-garden: GARDEN_GROUND {name:?} is not one of cracks, traces, grown, \
                     plates, contours; the {}",
                    Self::DEFAULT.name()
                );
                Self::DEFAULT
            })
    }
}

/// What a piece of board is: a trace, a pad at a plant's root, or a via or node where traces
/// meet.
pub const TRACE: u8 = 1;
pub const PAD: u8 = 2;
pub const VIA: u8 = 3;

/// The board lies within this far of the clearing's middle, metres, on open ground.
const RANGE: f32 = 34.0;
/// No piece is longer than this, metres, so the network's buckets find it.
const PIECE: f32 = 0.6;
/// How far above the surface a trace lies, metres: just enough to clear its depth.
const LIFT: f32 = 0.025;
/// Half-widths, metres: the rail's traces, a bus's, a plant's tap, a ring's.
const RAIL_WIDTH: f32 = 0.016;
const BUS_WIDTH: f32 = 0.013;
const TAP_WIDTH: f32 = 0.011;
const RING_WIDTH: f32 = 0.009;
/// Bundled traces' spacing, metres.
const PITCH: f32 = 0.075;
/// A pad's outer ring round a plant's root, metres, and a via's.
const PAD_RADIUS: f32 = 0.22;
const VIA_RADIUS: f32 = 0.045;

/// The board's pieces, sorted and culled as the cracks' are.
pub struct Board {
    pub net: Mycelium,
    /// How bright its traces are, of the common level: a dense board is dimmer, so the night
    /// stays as dark on the whole.
    gain: f32,
}

impl Board {
    /// The board for `floor`, or none for the cracks.
    pub fn new(
        floor: Floor,
        seed: u64,
        ground: &Ground,
        wall: &Wall,
        plants: &[Plant],
        cracks: &Mycelium,
    ) -> Option<Self> {
        let mut rng = Rng::new(seed ^ 0x9b05_688c);
        let mut b = Builder {
            ground,
            threads: Vec::new(),
            frame: Frame::of(ground),
            wall: WallMask::of(wall),
        };
        let roots = fed(&b, plants);
        match floor {
            Floor::Cracks => return None,
            Floor::Traces => routed(&mut b, &mut rng, wall, &roots),
            Floor::Grown => grown(&mut b, &mut rng, wall, &roots),
            Floor::Plates => plates(&mut b, cracks, &roots),
            Floor::Contours => contours(&mut b, &roots),
        }
        let gain = match floor {
            Floor::Traces => 0.29,
            Floor::Plates => 0.45,
            Floor::Contours => 0.75,
            // Dimmed from 0.8 (F7c) so a misty night stays as dark as the cracks leave it.
            Floor::Grown => 0.3,
            Floor::Cracks => 1.0,
        };
        Some(Self {
            net: Mycelium::from_threads(b.threads),
            gain,
        })
    }
}

/// The roots the board feeds: every plant's on the open ground but the vines', which hang
/// from the trees.
fn fed(b: &Builder, plants: &[Plant]) -> Vec<[f32; 2]> {
    plants
        .iter()
        .filter(|p| p.kind != Kind::Vine)
        .map(|p| [p.x, p.z])
        .filter(|&p| b.open(p))
        .collect()
}

/// The board's square frame on the ground: along the hill's contour and across it, so that
/// the routing's straight runs lie level or straight down the slope.
#[derive(Clone, Copy)]
struct Frame {
    u: [f32; 2],
    v: [f32; 2],
}

impl Frame {
    fn of(ground: &Ground) -> Self {
        let u = ground.contour();
        Self {
            u,
            v: [-u[1], u[0]],
        }
    }

    /// The world direction `k` eighths of a turn round from along the contour.
    fn heading(&self, k: i32) -> [f32; 2] {
        let a = k.rem_euclid(8) as f32 * PI / 4.0;
        let (c, s) = (a.cos(), a.sin());
        [c * self.u[0] + s * self.v[0], c * self.u[1] + s * self.v[1]]
    }

    fn uv(&self, p: [f32; 2]) -> [f32; 2] {
        [dot(p, self.u), dot(p, self.v)]
    }

    fn world(&self, q: [f32; 2]) -> [f32; 2] {
        [
            q[0] * self.u[0] + q[1] * self.v[0],
            q[0] * self.u[1] + q[1] * self.v[1],
        ]
    }

    /// From `p` to `q` as a board routes it: a run at 45 degrees and a straight run, in that
    /// order or the other.
    fn route(&self, p: [f32; 2], q: [f32; 2], diagonal_first: bool) -> Vec<[f32; 2]> {
        let (a, b) = (self.uv(p), self.uv(q));
        let (du, dv) = (b[0] - a[0], b[1] - a[1]);
        let m = du.abs().min(dv.abs());
        let diagonal = [m * du.signum(), m * dv.signum()];
        let straight = [du - diagonal[0], dv - diagonal[1]];
        let first = if diagonal_first { diagonal } else { straight };
        let corner = self.world([a[0] + first[0], a[1] + first[1]]);
        let mut points = vec![p];
        if dist(corner, p) > 0.05 && dist(corner, q) > 0.05 {
            points.push(corner);
        }
        points.push(q);
        points
    }
}

/// The ground under the ruin's stones, on a grid: no board runs under them, where it would
/// show through their faces.
struct WallMask {
    under: Vec<bool>,
}

impl WallMask {
    const CELL: f32 = 0.1;
    const SIDE: usize = (2.0 * RANGE / Self::CELL) as usize;
    /// How far from the wall's line its stones reach, metres.
    const REACH: f32 = 0.7;

    fn of(wall: &Wall) -> Self {
        let mut under = vec![false; Self::SIDE * Self::SIDE];
        let reach = (Self::REACH / Self::CELL).ceil() as i32;
        for w in wall.line.windows(2) {
            let n = (dist(w[0], w[1]) / Self::CELL).ceil().max(1.0) as usize;
            for k in 0..=n {
                let p = lerp(w[0], w[1], k as f32 / n as f32);
                let (ci, cj) = (Self::index(p[0]), Self::index(p[1]));
                for dj in -reach..=reach {
                    for di in -reach..=reach {
                        let (i, j) = (ci + di, cj + dj);
                        let centre = [Self::middle(i), Self::middle(j)];
                        if dist(centre, p) <= Self::REACH
                            && (0..Self::SIDE as i32).contains(&i)
                            && (0..Self::SIDE as i32).contains(&j)
                        {
                            under[j as usize * Self::SIDE + i as usize] = true;
                        }
                    }
                }
            }
        }
        Self { under }
    }

    fn index(v: f32) -> i32 {
        ((v + RANGE) / Self::CELL).floor() as i32
    }

    fn middle(i: i32) -> f32 {
        (i as f32 + 0.5) * Self::CELL - RANGE
    }

    fn holds(&self, p: [f32; 2]) -> bool {
        let (i, j) = (Self::index(p[0]), Self::index(p[1]));
        (0..Self::SIDE as i32).contains(&i)
            && (0..Self::SIDE as i32).contains(&j)
            && self.under[j as usize * Self::SIDE + i as usize]
    }
}

struct Builder<'a> {
    ground: &'a Ground,
    threads: Vec<Thread>,
    frame: Frame,
    wall: WallMask,
}

impl Builder<'_> {
    fn open(&self, p: [f32; 2]) -> bool {
        p[0].hypot(p[1]) <= RANGE && self.ground.bush_at(p[0], p[1]) <= 0.6 && !self.wall.holds(p)
    }

    fn lift(&self, p: [f32; 2]) -> [f32; 3] {
        [p[0], self.ground.surface(p[0], p[1]) + LIFT, p[1]]
    }

    /// The line through `points` as pieces, the pulse's way along it starting at `s0` and
    /// growing toward its end; its half-width `width` at the start and `taper` of that at the
    /// end. Pieces off the open ground are left out. Gives the way along at its end.
    fn line(
        &mut self,
        points: &[[f32; 2]],
        s0: f32,
        (width, taper): (f32, f32),
        kind: u8,
        phase: f32,
    ) -> f32 {
        let total: f32 = points.windows(2).map(|w| dist(w[0], w[1])).sum();
        let mut along = 0.0;
        for w in points.windows(2) {
            let l = dist(w[0], w[1]);
            let n = (l / PIECE).ceil().max(1.0) as usize;
            for k in 0..n {
                let (t0, t1) = (k as f32 / n as f32, (k + 1) as f32 / n as f32);
                let (p, q) = (lerp(w[0], w[1], t0), lerp(w[0], w[1], t1));
                let (s_p, s_q) = (along + l * t0, along + l * t1);
                if !self.open(p) || !self.open(q) {
                    continue;
                }
                let wide = |s: f32| width * (1.0 + (taper - 1.0) * s / total.max(1e-6));
                self.threads.push(Thread {
                    a: self.lift(p),
                    b: self.lift(q),
                    s: [s0 + s_p, s0 + s_q],
                    w: [wide(s_p), wide(s_q)],
                    phase,
                    kind,
                });
            }
            along += l;
        }
        s0 + total
    }

    /// A ring of `radius` round `c` on the ground, its pulse's way all `s`.
    fn ring(&mut self, c: [f32; 2], radius: f32, s: f32, kind: u8, phase: f32) {
        let n = if radius > 0.1 { 12 } else { 6 };
        for k in 0..n {
            let at = |k: usize| {
                let a = TAU * k as f32 / n as f32;
                [c[0] + radius * a.cos(), c[1] + radius * a.sin()]
            };
            let (p, q) = (at(k), at(k + 1));
            if !self.open(p) || !self.open(q) {
                continue;
            }
            self.threads.push(Thread {
                a: self.lift(p),
                b: self.lift(q),
                s: [s, s],
                w: [RING_WIDTH; 2],
                phase,
                kind,
            });
        }
    }

    /// A plant's pad: two rings round its root.
    fn pad(&mut self, root: [f32; 2], s: f32) {
        self.ring(root, PAD_RADIUS, s, PAD, 0.0);
        self.ring(root, 0.6 * PAD_RADIUS, s, PAD, 0.0);
    }
}

/// Points along `points` every `gap` metres, with the way along at each from `s0`.
fn samples(points: &[[f32; 2]], s0: f32, gap: f32) -> Vec<([f32; 2], f32)> {
    let mut out = Vec::new();
    let mut along = 0.0;
    let mut next = 0.0;
    for w in points.windows(2) {
        let l = dist(w[0], w[1]);
        while next <= along + l {
            out.push((lerp(w[0], w[1], (next - along) / l.max(1e-6)), s0 + next));
            next += gap;
        }
        along += l;
    }
    out
}

/// `points` with each corner rounded to an arc of about `radius`, no more than nearly half
/// of either side.
fn fillet(points: &[[f32; 2]], radius: f32) -> Vec<[f32; 2]> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let mut out = vec![points[0]];
    for k in 1..points.len() - 1 {
        let (a, p, b) = (points[k - 1], points[k], points[k + 1]);
        let (la, lb) = (dist(a, p), dist(p, b));
        let d1 = [(p[0] - a[0]) / la.max(1e-6), (p[1] - a[1]) / la.max(1e-6)];
        let d2 = [(b[0] - p[0]) / lb.max(1e-6), (b[1] - p[1]) / lb.max(1e-6)];
        let turn = dot(d1, d2).clamp(-1.0, 1.0).acos();
        let t = (radius * (turn / 2.0).tan()).min(0.45 * la.min(lb));
        if turn < 0.05 || t < 0.01 {
            out.push(p);
            continue;
        }
        let start = [p[0] - d1[0] * t, p[1] - d1[1] * t];
        let end = [p[0] + d2[0] * t, p[1] + d2[1] * t];
        // A quadratic curve through the corner: near a circle's arc for these turns.
        for k in 0..=4 {
            let u = k as f32 / 4.0;
            let (w0, w1, w2) = ((1.0 - u) * (1.0 - u), 2.0 * u * (1.0 - u), u * u);
            out.push([
                w0 * start[0] + w1 * p[0] + w2 * end[0],
                w0 * start[1] + w1 * p[1] + w2 * end[1],
            ]);
        }
    }
    out.push(points[points.len() - 1]);
    out
}

/// `points` moved `d` metres to their left, mitred at the corners.
fn offset(points: &[[f32; 2]], d: f32) -> Vec<[f32; 2]> {
    let normal = |a: [f32; 2], b: [f32; 2]| {
        let l = dist(a, b).max(1e-6);
        [-(b[1] - a[1]) / l, (b[0] - a[0]) / l]
    };
    (0..points.len())
        .map(|k| {
            let n1 = (k > 0).then(|| normal(points[k - 1], points[k]));
            let n2 = (k + 1 < points.len()).then(|| normal(points[k], points[k + 1]));
            let n = match (n1, n2) {
                (Some(a), Some(b)) => {
                    let m = [a[0] + b[0], a[1] + b[1]];
                    let l = m[0].hypot(m[1]).max(1e-6);
                    let m = [m[0] / l, m[1] / l];
                    let s = 1.0 / dot(m, a).max(0.3);
                    [m[0] * s, m[1] * s]
                }
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => [0.0, 0.0],
            };
            [points[k][0] + n[0] * d, points[k][1] + n[1] * d]
        })
        .collect()
}

/// The ruin's foot on the clearing's side, a little out from the wall.
fn rail_line(b: &Builder, wall: &Wall) -> Vec<[f32; 2]> {
    let line = &wall.line;
    let mid = line[line.len() / 2];
    let side = offset(line, 0.6);
    let other = offset(line, -0.6);
    // The side toward the clearing's middle.
    let near = |l: &[[f32; 2]]| {
        let p = l[l.len() / 2];
        p[0].hypot(p[1]) < mid[0].hypot(mid[1])
    };
    let foot = if near(&side) { side } else { other };
    // Kept to the open ground: the rail starts and ends where it reaches the clearing.
    let open: Vec<[f32; 2]> = foot.into_iter().filter(|&p| b.open(p)).collect();
    let length: f32 = open.windows(2).map(|w| dist(w[0], w[1])).sum();
    if length >= 10.0 {
        return open;
    }
    // Where the ruin stands off the clearing, a spine along the contour through its middle
    // carries the light instead.
    let spine: Vec<[f32; 2]> = (-34..=34)
        .map(|k| b.frame.world([k as f32, 0.0]))
        .filter(|&p| b.open(p))
        .collect();
    spine
}

/// Traces: a board's routing.
fn routed(b: &mut Builder, rng: &mut Rng, wall: &Wall, roots: &[[f32; 2]]) {
    let frame = b.frame;
    // The rail: the ruin's foot, routed in runs straight and at 45 degrees between points
    // every few metres along it, three traces abreast.
    let foot = rail_line(b, wall);
    let mut rail = Vec::new();
    for (k, &(p, _)) in samples(&foot, 0.0, 5.0).iter().enumerate() {
        match rail.last().copied() {
            None => rail.push(p),
            Some(last) => {
                let route = frame.route(last, p, k % 2 == 0);
                rail.extend_from_slice(&route[1..]);
            }
        }
    }
    let mut taps: Vec<([f32; 2], f32)> = Vec::new();
    if rail.len() >= 2 {
        for (i, d) in [-2.0f32, -1.0, 0.0, 1.0, 2.0].into_iter().enumerate() {
            let line = fillet(&offset(&rail, d * PITCH), 0.35);
            b.line(&line, 0.0, (RAIL_WIDTH, 1.0), TRACE, 0.04 * i as f32);
        }
        taps.extend(samples(&rail, 0.0, 0.4));
    }
    // Buses off the rail every few metres, out across the clearing on whichever side is
    // open, bundles of three to six traces that turn at 45 degrees now and then and branch.
    let mut next = rng.range(2.0, 4.0);
    for &(start, s) in &samples(&rail, 0.0, 0.5) {
        if s < next {
            continue;
        }
        next = s + rng.range(3.0, 5.0);
        // Straight across the contour, into the clearing.
        for k0 in [2, 6] {
            let h = frame.heading(k0);
            if !b.open([start[0] + 2.0 * h[0], start[1] + 2.0 * h[1]]) || rng.unit() < 0.2 {
                continue;
            }
            let (lines, most) = (3 + rng.below(4), rng.range(12.0, 40.0));
            bus(b, rng, &mut taps, (start, s), k0, (lines, most), 0);
        }
    }
    // Each plant taps the nearest trace, nearest first, so later plants may tap a tap: the
    // light goes out to every root as a tree.
    let mut order: Vec<[f32; 2]> = roots.to_vec();
    let nearest = |taps: &[([f32; 2], f32)], r: [f32; 2]| {
        taps.iter()
            .copied()
            .min_by(|a, b| dist(a.0, r).total_cmp(&dist(b.0, r)))
    };
    order.sort_by(|a, c| {
        let d = |r: [f32; 2]| nearest(&taps, r).map_or(f32::MAX, |t| dist(t.0, r));
        d(*a).total_cmp(&d(*c))
    });
    for root in order {
        let Some((tap, s)) = nearest(&taps, root) else {
            b.pad(root, 0.0);
            continue;
        };
        let reach = dist(tap, root);
        if reach > PAD_RADIUS + 0.1 {
            // To the pad's edge.
            let mut route = frame.route(tap, root, rng.unit() < 0.5);
            let n = route.len();
            let (p, q) = (route[n - 2], route[n - 1]);
            let l = dist(p, q).max(1e-6);
            route[n - 1] = lerp(p, q, ((l - PAD_RADIUS) / l).max(0.0));
            let route = fillet(&route, 0.25);
            let end = b.line(&route, s, (TAP_WIDTH, 1.0), TRACE, 0.0);
            b.ring(tap, VIA_RADIUS, s, VIA, 0.0);
            b.pad(root, end);
            taps.extend(samples(&route, s, 0.4));
        } else {
            b.pad(root, s);
        }
    }
}

/// A bus of `lines` traces from `start` (its pulse's way `s` there) in board heading `k0`,
/// up to `most` metres, turning at 45 degrees now and then, never further from `k0`; vias at
/// its ends, test points off its side, and narrower buses branching off it.
fn bus(
    b: &mut Builder,
    rng: &mut Rng,
    taps: &mut Vec<([f32; 2], f32)>,
    (start, s): ([f32; 2], f32),
    k0: i32,
    (lines, most): (usize, f32),
    depth: u32,
) {
    let frame = b.frame;
    let mut points = vec![start];
    let (mut k, mut length) = (k0, 0.0);
    while length < most {
        let run = rng.range(2.0, 4.5);
        let h = frame.heading(k);
        let last = points[points.len() - 1];
        let p = [last[0] + run * h[0], last[1] + run * h[1]];
        if !b.open(p) {
            break;
        }
        points.push(p);
        length += run;
        if rng.unit() < 0.45 {
            k = if k == k0 {
                k0 + if rng.unit() < 0.5 { 1 } else { -1 }
            } else {
                k0
            };
        }
    }
    if points.len() < 2 {
        return;
    }
    for i in 0..lines {
        let d = (i as f32 - (lines - 1) as f32 / 2.0) * PITCH;
        let line = fillet(&offset(&points, d), 0.3);
        let end = b.line(&line, s, (BUS_WIDTH, 1.0), TRACE, 0.04 * i as f32);
        b.ring(line[0], VIA_RADIUS, s, VIA, 0.0);
        b.ring(line[line.len() - 1], VIA_RADIUS, end, VIA, 0.0);
    }
    taps.extend(samples(&points, s, 0.4));
    for &(p, sp) in samples(&points, s, 2.0).iter().skip(1) {
        let roll = rng.unit();
        if depth < 2 && roll < 0.22 {
            // A narrower bus branching off, at 45 or 90 degrees.
            let side = if rng.unit() < 0.5 { 1 } else { -1 };
            let turn = if rng.unit() < 0.5 { 1 } else { 2 };
            let fewer = (lines - 1).max(1).min(1 + rng.below(lines));
            bus(
                b,
                rng,
                taps,
                (p, sp),
                k0 + side * turn,
                (fewer, 0.6 * most),
                depth + 1,
            );
        } else if roll < 0.5 {
            // A test point: a short stub at 45 degrees off the bus, a via at its end.
            let side = if rng.unit() < 0.5 { 1 } else { -1 };
            let h = frame.heading(k0 + side);
            let l = rng.range(0.5, 1.1);
            let q = [p[0] + l * h[0], p[1] + l * h[1]];
            let end = b.line(&[p, q], sp, (TAP_WIDTH, 1.0), TRACE, 0.0);
            b.ring(q, VIA_RADIUS, end, VIA, 0.0);
        }
    }
}

/// A grown root's step, metres.
const STEP: f32 = 0.15;

/// A root's path from `p`: heading `h`, bending toward `target` if any by `pull`, its way
/// wandering; at most `most` metres, stopping off the open ground.
fn walk(
    b: &Builder,
    rng: &mut Rng,
    p: [f32; 2],
    mut h: f32,
    (target, pull): (Option<[f32; 2]>, f32),
    most: f32,
) -> Vec<[f32; 2]> {
    let mut points = vec![p];
    let mut wander = 0.0f32;
    let mut length = 0.0;
    while length < most {
        let last = points[points.len() - 1];
        if let Some(t) = target {
            if dist(last, t) < STEP * 1.5 {
                points.push(t);
                break;
            }
            let want = (t[1] - last[1]).atan2(t[0] - last[0]);
            let turn = (want - h + PI).rem_euclid(TAU) - PI;
            h += (pull * turn).clamp(-0.3, 0.3);
        }
        wander = 0.8 * wander + 0.2 * rng.range(-1.0, 1.0);
        h += 0.25 * wander;
        let q = [last[0] + STEP * h.cos(), last[1] + STEP * h.sin()];
        if !b.open(q) {
            break;
        }
        points.push(q);
        length += STEP;
    }
    points
}

/// Root hairs off a root: short, tapering, curling away, a node where about half branch.
fn hairs(b: &mut Builder, rng: &mut Rng, points: &[[f32; 2]], s0: f32, chance: f32) {
    let along = samples(points, s0, 0.5);
    for w in along.windows(2) {
        if rng.unit() >= chance {
            continue;
        }
        let ((p, s), (q, _)) = (w[0], w[1]);
        let way = (q[1] - p[1]).atan2(q[0] - p[0]);
        let side = if rng.unit() < 0.5 { 1.0 } else { -1.0 };
        let h = way + side * rng.range(0.5, 1.1);
        let most = rng.range(0.3, 1.2);
        let hair = walk(b, rng, p, h, (None, 0.0), most);
        if hair.len() > 2 {
            b.line(&hair, s, (0.7 * TAP_WIDTH, 0.3), TRACE, 0.0);
            if rng.unit() < 0.5 {
                b.ring(p, 0.035, s, VIA, 0.0);
            }
        }
    }
}

/// A root from `start` (its pulse's way `s` there) heading `h`, `width` wide at its start and
/// up to `most` metres long, tapering; its hairs, and roots branching off it, narrower and
/// shorter, three deep.
fn branch(
    b: &mut Builder,
    rng: &mut Rng,
    taps: &mut Vec<([f32; 2], f32)>,
    (start, s): ([f32; 2], f32),
    h: f32,
    (width, most): (f32, f32),
    depth: u32,
) {
    let root = walk(b, rng, start, h, (None, 0.0), most);
    if root.len() < 3 {
        return;
    }
    b.line(&root, s, (width, 0.35), TRACE, 0.0);
    hairs(b, rng, &root, s, 0.35);
    taps.extend(samples(&root, s, 0.4));
    if depth >= 3 {
        return;
    }
    let along = samples(&root, s, 1.5);
    for w in along.windows(2).skip(1) {
        if rng.unit() >= 0.4 {
            continue;
        }
        let ((p, sp), (q, _)) = (w[0], w[1]);
        let way = (q[1] - p[1]).atan2(q[0] - p[0]);
        let side = if rng.unit() < 0.5 { 1.0 } else { -1.0 };
        b.ring(p, 0.035, sp, VIA, 0.0);
        let turn = side * rng.range(0.4, 0.9);
        branch(
            b,
            rng,
            taps,
            (p, sp),
            way + turn,
            (0.7 * width, 0.55 * most),
            depth + 1,
        );
    }
}

/// Grown: the same plan as roots, wandering and branching toward the plants.
fn grown(b: &mut Builder, rng: &mut Rng, wall: &Wall, roots: &[[f32; 2]]) {
    let frame = b.frame;
    let foot = rail_line(b, wall);
    let mut taps: Vec<([f32; 2], f32)> = Vec::new();
    // The rail: a root along the ruin's foot from one guide point to the next.
    let mut rail = Vec::new();
    for &(p, _) in &samples(&foot, 0.0, 3.0) {
        match rail.last().copied() {
            None => rail.push(p),
            Some(last) => {
                let h = (p[1] - last[1]).atan2(p[0] - last[0]);
                let leg = walk(b, rng, last, h, (Some(p), 0.35), 6.0);
                rail.extend_from_slice(&leg[1..]);
            }
        }
    }
    if rail.len() >= 2 {
        b.line(&rail, 0.0, (RAIL_WIDTH, 1.0), TRACE, 0.0);
        // A second strand, braided along beside it.
        let beside = offset(&rail, 0.09);
        b.line(&beside, 0.0, (0.6 * RAIL_WIDTH, 1.0), TRACE, 0.05);
        hairs(b, rng, &rail, 0.0, 0.3);
        taps.extend(samples(&rail, 0.0, 0.4));
    }
    // Roots out across the clearing every few metres, tapering, branching and branching
    // again, with hairs.
    let mut next = rng.range(2.0, 4.0);
    for &(start, s) in &samples(&rail, 0.0, 0.5) {
        if s < next {
            continue;
        }
        next = s + rng.range(2.0, 3.5);
        for k0 in [2, 6] {
            let h = frame.heading(k0);
            if !b.open([start[0] + 2.0 * h[0], start[1] + 2.0 * h[1]]) || rng.unit() < 0.2 {
                continue;
            }
            let heading = h[1].atan2(h[0]) + rng.range(-0.3, 0.3);
            let most = rng.range(12.0, 30.0);
            branch(b, rng, &mut taps, (start, s), heading, (BUS_WIDTH, most), 0);
        }
    }
    // Each plant: a root grown from the nearest, ending in a ring and a fan of root hairs.
    for &root in roots {
        let found = taps
            .iter()
            .copied()
            .min_by(|a, c| dist(a.0, root).total_cmp(&dist(c.0, root)));
        let s_end = if let Some((tap, s)) = found {
            let h = (root[1] - tap[1]).atan2(root[0] - tap[0]) + rng.range(-0.6, 0.6);
            let most = 3.0 * dist(tap, root) + 1.0;
            let mut path = walk(b, rng, tap, h, (Some(root), 0.3), most);
            // A root that wandered short of its plant goes the rest of the way straight.
            if dist(path[path.len() - 1], root) > 0.01 {
                path.push(root);
            }
            let end = b.line(&path, s, (TAP_WIDTH, 0.8), TRACE, 0.0);
            b.ring(tap, 0.035, s, VIA, 0.0);
            taps.extend(samples(&path, s, 0.4));
            end
        } else {
            0.0
        };
        b.ring(root, 0.6 * PAD_RADIUS, s_end, PAD, 0.0);
        let fan = 5 + rng.below(4);
        for k in 0..fan {
            let h = TAU * (k as f32 + rng.range(-0.3, 0.3)) / fan as f32;
            let p = [
                root[0] + 0.6 * PAD_RADIUS * h.cos(),
                root[1] + 0.6 * PAD_RADIUS * h.sin(),
            ];
            let most = rng.range(0.2, 0.5);
            let hair = walk(b, rng, p, h, (None, 0.0), most);
            b.line(&hair, s_end, (0.7 * TAP_WIDTH, 0.3), TRACE, 0.0);
        }
    }
}

/// The way along toward the nearest plant at `p`: growing as it nears one, so the pulses
/// travel in toward the plants.
fn toward(roots: &[[f32; 2]], p: [f32; 2]) -> f32 {
    -roots.iter().map(|&r| dist(r, p)).fold(40.0f32, f32::min)
}

/// Plates: the cracks' network as seams of trace, vias where three or more meet.
fn plates(b: &mut Builder, cracks: &Mycelium, roots: &[[f32; 2]]) {
    use std::collections::HashMap;
    let key = |p: [f32; 3]| ((p[0] * 500.0).round() as i32, (p[2] * 500.0).round() as i32);
    let mut meet: HashMap<(i32, i32), ([f32; 3], u32)> = HashMap::new();
    for t in &cracks.threads {
        if !b.open([t.a[0], t.a[2]]) || !b.open([t.b[0], t.b[2]]) {
            continue;
        }
        let s = |p: [f32; 3]| toward(roots, [p[0], p[2]]);
        b.threads.push(Thread {
            s: [s(t.a), s(t.b)],
            w: t.w.map(|w| 0.32 * w),
            phase: 0.0,
            kind: TRACE,
            ..*t
        });
        for p in [t.a, t.b] {
            meet.entry(key(p)).or_insert((p, 0)).1 += 1;
        }
    }
    let mut junctions: Vec<[f32; 3]> = meet
        .into_values()
        .filter(|&(_, n)| n >= 3)
        .map(|(p, _)| p)
        .collect();
    // In a fixed order, whatever the map's.
    junctions.sort_by_key(|p| key(*p));
    for p in junctions {
        let at = [p[0], p[2]];
        b.ring(at, 0.035, toward(roots, at), VIA, 0.0);
    }
    for &root in roots {
        b.pad(root, 0.0);
    }
}

/// Contours: traces along the hill's lines of equal height, every so many centimetres up,
/// each fifth a little wider; each plant taps the nearest by a short stub.
fn contours(b: &mut Builder, roots: &[[f32; 2]]) {
    const CELL: f32 = 0.25;
    const RISE: f32 = 0.22;
    let n = (2.0 * RANGE / CELL) as i32;
    let at = |i: i32| -RANGE + i as f32 * CELL;
    let height = |x: f32, z: f32| b.ground.surface(x, z);
    // Marching squares, a row of corner heights at a time.
    let mut below: Vec<f32> = (0..=n).map(|i| height(at(i), at(0))).collect();
    let mut above = vec![0.0f32; n as usize + 1];
    for j in 0..n {
        for i in 0..=n {
            above[i as usize] = height(at(i), at(j + 1));
        }
        for i in 0..n {
            let (x0, z0) = (at(i), at(j));
            if !b.open([x0 + CELL / 2.0, z0 + CELL / 2.0]) {
                continue;
            }
            let h = [
                below[i as usize],
                below[i as usize + 1],
                above[i as usize + 1],
                above[i as usize],
            ];
            let corners = [
                [x0, z0],
                [x0 + CELL, z0],
                [x0 + CELL, z0 + CELL],
                [x0, z0 + CELL],
            ];
            let lo = h.iter().copied().fold(f32::MAX, f32::min);
            let hi = h.iter().copied().fold(f32::MIN, f32::max);
            let mut level = (lo / RISE).ceil() as i32;
            while (level as f32) * RISE < hi {
                let l = level as f32 * RISE;
                // Where the level crosses the cell's edges.
                let mut cuts = [[0.0f32; 2]; 4];
                let mut found = 0;
                for e in 0..4 {
                    let (ha, hb) = (h[e], h[(e + 1) % 4]);
                    if (ha < l) != (hb < l) {
                        let t = (l - ha) / (hb - ha);
                        cuts[found] = lerp(corners[e], corners[(e + 1) % 4], t);
                        found += 1;
                    }
                }
                let major = level.rem_euclid(5) == 0;
                let width = if major { BUS_WIDTH } else { 0.75 * TAP_WIDTH };
                for pair in cuts[..found].chunks_exact(2) {
                    let (p, q) = (pair[0], pair[1]);
                    if !b.open(p) || !b.open(q) {
                        continue;
                    }
                    let (sp, sq) = (toward(roots, p), toward(roots, q));
                    let (p3, q3) = (b.lift(p), b.lift(q));
                    b.threads.push(Thread {
                        a: p3,
                        b: q3,
                        s: [sp, sq],
                        w: [width; 2],
                        phase: 0.0,
                        kind: TRACE,
                    });
                }
                level += 1;
            }
        }
        std::mem::swap(&mut below, &mut above);
    }
    // Each plant's stub: straight down the slope from its pad to the next contour below.
    for &root in roots {
        let h0 = height(root[0], root[1]);
        let level = (h0 / RISE).floor() * RISE;
        let down = {
            let e = 0.05;
            let gx = height(root[0] + e, root[1]) - height(root[0] - e, root[1]);
            let gz = height(root[0], root[1] + e) - height(root[0], root[1] - e);
            let l = gx.hypot(gz).max(1e-6);
            [-gx / l, -gz / l]
        };
        let start = [
            root[0] + PAD_RADIUS * down[0],
            root[1] + PAD_RADIUS * down[1],
        ];
        let mut end = start;
        let mut l = 0.0;
        while height(end[0], end[1]) > level && l < 3.0 {
            l += 0.05;
            end = [start[0] + l * down[0], start[1] + l * down[1]];
        }
        if l > 0.0 && l < 3.0 {
            let s_end = toward(roots, end);
            b.line(&[end, start], s_end, (TAP_WIDTH, 1.0), TRACE, 0.0);
            b.ring(end, VIA_RADIUS, s_end, VIA, 0.0);
        }
        b.pad(root, 0.0);
    }
}

/// A trace's light at its brightest between pulses, and a pulse's light at its crest.
const TRACE_RGB: [f32; 3] = [38.0, 150.0, 132.0];
const PULSE_RGB: [f32; 3] = [110.0, 215.0, 165.0];
/// The brass of a pad round a plant's root, and a via's.
const PAD_RGB: [f32; 3] = [150.0, 128.0, 64.0];
const VIA_RGB: [f32; 3] = [60.0, 160.0, 140.0];
/// How bright the traces are between pulses, of TRACE_RGB, and a pad.
const BASE: f32 = 0.42;
const PAD_BASE: f32 = 0.45;
/// What still glows by day, of the night's glow.
const DAY_GLOW: f32 = 0.1;
/// How much of the ground's light a trace's etched channel takes away, at night and by day.
const ETCH: (f32, f32) = (0.35, 0.5);
/// A pulse's crest along a trace may stand to this luma, the night's peak; where it reaches a
/// plant's pad, to PULSE_CEILING, a small core. And a core's widest half, pixels on a canvas
/// 1080 rows high.
const CREST_CEILING: f32 = 0.345;
const PULSE_CEILING: f32 = 0.48;
const MOST_HALF: f32 = 2.2;
/// A pulse's wavelength, metres, and how long one takes to pass a point, seconds: over 1.5 s
/// of easing in and out.
const WAVE: f32 = 6.0;
const PERIOD: f32 = 12.0;

/// How far through its pulse a point `s` metres along is at `time`: 0 between pulses, rising
/// smoothly to 1 at a crest. The crests travel toward growing `s`, WAVE / PERIOD metres a
/// second.
#[inline]
pub fn pulse(s: f32, phase: f32, time: f32) -> f32 {
    let f = (s / WAVE - time / PERIOD + phase).rem_euclid(1.0);
    let w = 0.5 - 0.5 * (TAU * f).cos();
    let w2 = w * w;
    w2 * w2 * w2
}

/// One straight piece of board on the canvas, for this frame.
#[derive(Clone, Copy, Debug, Default)]
struct Piece {
    a: [f32; 2],
    b: [f32; 2],
    z: [f32; 2],
    /// The core's half-width on the canvas at each end, pixels.
    r: [f32; 2],
    /// How much shows at each end, fading with distance; and the pulse at each end.
    fade: [f32; 2],
    pulse: [f32; 2],
    kind: u8,
}

/// The board drawn: the pieces in view this frame, kept between frames.
pub struct Glow {
    pieces: Vec<Piece>,
    /// The glow with the dark, the etch's depth, and the canvas against 1080 rows.
    emit: f32,
    etch: f32,
    scale: f32,
}

impl Glow {
    pub fn new(board: &Board) -> Self {
        Self {
            pieces: Vec::with_capacity(board.net.threads.len()),
            emit: 0.0,
            etch: 0.0,
            scale: 1.0,
        }
    }

    /// The pieces in view this frame, on the canvas (twice the buffer's resolution).
    pub fn prepare(&mut self, view: &View, light: &Light, board: &Board, time: f64) {
        self.pieces.clear();
        // With the dark as the plants wake: 0 by day, 1 at night, most of the way at dusk.
        let e = glass::emission(light.altitude);
        let night = ((e - glass::emission(90.0)) / (1.0 - glass::emission(90.0))).clamp(0.0, 1.0);
        self.emit = board.gain * (DAY_GLOW + (1.0 - DAY_GLOW) * night);
        self.etch = ETCH.1 + (ETCH.0 - ETCH.1) * night;
        self.scale = 4.0 * view.centre_y / 1080.0;
        let time = time.rem_euclid(PERIOD as f64 * 1000.0) as f32;
        let focal = 2.0 * view.focal;
        let most = MOST_HALF * self.scale;
        for row in board.net.around(view.eye[0], view.eye[2], mycelium::REACH) {
            for thread in row {
                let Some(ends) = Mycelium::near(view, thread) else {
                    continue;
                };
                if let Some(p) = piece(view, thread, ends, (focal, most), time) {
                    self.pieces.push(p);
                }
            }
        }
    }

    /// The board over the canvas.
    pub fn draw(
        &self,
        canvas: &mut [u8],
        size: (usize, usize),
        (buffers, fog): (&Buffers, &Fog),
        pool: &Pool,
    ) {
        if self.pieces.is_empty() {
            return;
        }
        let (emit, etch) = (self.emit, self.etch);
        render::dealt(canvas, size, pool, &|band| {
            let (hw, depth) = (buffers.fb.width, &buffers.depth);
            let visible = |x: usize, y: usize, d: f32| {
                let i = (y / 2) * hw + x / 2;
                d <= depth.get(i).copied().unwrap_or(f32::INFINITY) * 1.03 + 0.06
            };
            let veil = |x: usize, y: usize| fog.keep(x / 2, y / 2);
            for p in &self.pieces {
                draw_piece(band, p, (emit, etch), (&visible, &veil));
            }
        });
    }

    /// How many pieces are in view this frame.
    pub fn in_view(&self) -> usize {
        self.pieces.len()
    }
}

/// `thread` as a piece on the canvas from its camera-frame ends, or nothing if it is behind
/// the eye, off the frame or too far to show.
fn piece(
    view: &View,
    thread: &Thread,
    (mut ca, mut cb): ([f32; 3], [f32; 3]),
    (focal, most): (f32, f32),
    time: f32,
) -> Option<Piece> {
    let (mut sa, mut sb) = (thread.s[0], thread.s[1]);
    let (mut wa, mut wb) = (thread.w[0], thread.w[1]);
    if ca[2] < NEAR || cb[2] < NEAR {
        let t = (NEAR - ca[2]) / (cb[2] - ca[2]);
        let cut: [f32; 3] = std::array::from_fn(|i| ca[i] + (cb[i] - ca[i]) * t);
        let (s, w) = (sa + (sb - sa) * t, wa + (wb - wa) * t);
        if ca[2] < NEAR {
            (ca, sa, wa) = (cut, s, w);
        } else {
            (cb, sb, wb) = (cut, s, w);
        }
    }
    let fade = |c: [f32; 3]| {
        ((mycelium::REACH - c[2]) / (mycelium::REACH - mycelium::FULL)).clamp(0.0, 1.0)
    };
    let (fa, fb) = (fade(ca), fade(cb));
    if fa.max(fb) <= 0.0 {
        return None;
    }
    let on_canvas = |c: [f32; 3]| {
        let (x, y) = view.screen(c);
        [2.0 * x, 2.0 * y]
    };
    let (a, b) = (on_canvas(ca), on_canvas(cb));
    let (frame, rows) = (4.0 * view.centre_x, 4.0 * view.centre_y);
    let margin = most + 2.0;
    if a[0].max(b[0]) < -margin
        || a[0].min(b[0]) > frame + margin
        || a[1].max(b[1]) < -margin
        || a[1].min(b[1]) > rows + margin
    {
        return None;
    }
    // As wide on the canvas as the trace is on the ground, seen from here: fine near, thin
    // far, a hairline at last.
    let half = |w: f32, c: [f32; 3]| (focal * w / c[2]).min(most);
    Some(Piece {
        a,
        b,
        z: [ca[2], cb[2]],
        r: [half(wa, ca), half(wb, cb)],
        fade: [fa, fb],
        pulse: [pulse(sa, thread.phase, time), pulse(sb, thread.phase, time)],
        kind: thread.kind,
    })
}

/// One piece into one band of canvas rows: its etched channel and its glowing core, both
/// anti-aliased, a step along the piece at a time. A core under a pixel wide covers its
/// pixels only in part: a hairline. Hidden where the scenery stands nearer, veiled by fog.
fn draw_piece(
    band: &mut Band,
    p: &Piece,
    (emit, etch): (f32, f32),
    (visible, veil): (
        &impl Fn(usize, usize, f32) -> bool,
        &impl Fn(usize, usize) -> f32,
    ),
) {
    let widest = p.r[0].max(p.r[1]) + 1.0;
    let (top, bottom) = (band.first_row as f32, (band.first_row + band.rows) as f32);
    if p.a[1].max(p.b[1]) + widest + 3.0 < top || p.a[1].min(p.b[1]) - widest - 3.0 > bottom {
        return;
    }
    let (colour, base) = match p.kind {
        PAD => (PAD_RGB, PAD_BASE),
        VIA => (VIA_RGB, BASE),
        _ => (TRACE_RGB, BASE),
    };
    let lerp2 = |v: [f32; 2], t: f32| v[0] + (v[1] - v[0]) * t;
    let (dx, dy) = (p.b[0] - p.a[0], p.b[1] - p.a[1]);
    let steep = dy.abs() > dx.abs();
    let major_run = dx.abs().max(dy.abs());
    let steps = major_run.ceil().max(1.0) as usize;
    let slant = if major_run > 1e-4 {
        dx.hypot(dy) / major_run
    } else {
        1.0
    };
    let reach = widest * slant + 1.0;
    let (first, last) = if dy.abs() > 1e-6 {
        let (t0, t1) = ((top - reach - p.a[1]) / dy, (bottom + reach - p.a[1]) / dy);
        let (lo, hi) = (t0.min(t1), t0.max(t1));
        (
            (lo * steps as f32).floor().max(0.0) as usize,
            ((hi * steps as f32).ceil().max(0.0) as usize).min(steps),
        )
    } else {
        (0, steps)
    };
    let width = band.width as f32;
    for k in first..=last {
        let t = k as f32 / steps as f32;
        let (x, y) = (p.a[0] + dx * t, p.a[1] + dy * t);
        let depth = lerp2(p.z, t);
        let end = if k == 0 || k == steps { 0.5 } else { 1.0 };
        let v = end * veil(x.max(0.0) as usize, y.max(0.0) as usize) * lerp2(p.fade, t);
        if v < 0.01 {
            continue;
        }
        let (major, minor) = if steep { (y, x) } else { (x, y) };
        let major = major.floor();
        // The core at least half a pixel either side, as faint as it is narrower.
        let r = lerp2(p.r, t);
        let half = r.max(0.5) * slant;
        let thin = (r / 0.5).min(1.0);
        let channel = (r + 0.7) * slant;
        let crest = lerp2(p.pulse, t);
        let glow = emit * v * thin;
        let rgb: [f32; 3] =
            std::array::from_fn(|c| glow * (colour[c] * base + PULSE_RGB[c] * crest));
        // A crest along a trace or through a via stays under the night's peak; only where it
        // reaches a plant's pad does its middle stand brighter, a small core.
        // (A near pad is no small core: its crest keeps to the trace's.)
        let ceiling = if p.kind != PAD || r > 1.0 {
            LINE_CEILING + (CREST_CEILING - LINE_CEILING) * crest
        } else {
            let crest4 = crest * crest * crest * crest;
            LINE_CEILING + (PULSE_CEILING - LINE_CEILING) * crest4
        };
        let shade = etch * v;
        // The minor axis's pixels on the band, and the major's pixel there at all.
        let (lo, hi) = if steep {
            (0.0, width - 1.0)
        } else {
            (top, bottom - 1.0)
        };
        if steep {
            if major < top || major >= bottom {
                continue;
            }
        } else if major < 0.0 || major >= width {
            continue;
        }
        let first_m = ((minor - channel).floor()).max(lo) as i32;
        let last_m = ((minor + channel).floor()).min(hi) as i32;
        let (core_lo, core_hi) = ((minor - half).floor() as i32, (minor + half).floor() as i32);
        for m in first_m..=last_m {
            let (m0, m1) = (m as f32, m as f32 + 1.0);
            let cover = |c: f32, h: f32| ((c + h).min(m1) - (c - h).max(m0)).clamp(0.0, 1.0);
            let (px, py) = if steep {
                (m0 as usize, major as usize)
            } else {
                (major as usize, m0 as usize)
            };
            if !visible(px, py, depth) {
                continue;
            }
            let i = ((py - band.first_row) * band.width + px) * 4;
            let pixel = &mut band.pixels[i..i + 4];
            let in_channel = cover(minor, channel);
            if in_channel * shade >= 1.0 / 64.0 {
                let keep = 256 - (shade * in_channel * 256.0) as u32;
                for c in &mut pixel[..3] {
                    *c = ((u32::from(*c) * keep + 128) >> 8) as u8;
                }
            }
            if m < core_lo || m > core_hi {
                continue;
            }
            let in_core = cover(minor, half);
            if in_core > 0.0 {
                add_under(pixel, rgb.map(|c| c * in_core), ceiling);
            }
        }
    }
}

/// Adds light `rgb` (sRGB values) to the canvas pixel `px` (BGRA), under `ceiling`: never past
/// it, nor darkening a pixel already past it.
#[inline]
fn add_under(px: &mut [u8], rgb: [f32; 3], ceiling: f32) {
    let was = [f32::from(px[2]), f32::from(px[1]), f32::from(px[0])];
    let sum: [f32; 3] = std::array::from_fn(|c| was[c] + rgb[c]);
    let out = if luma(sum) > ceiling {
        cap_luma(sum, ceiling.max(luma(was)))
    } else {
        sum
    };
    px[2] = (out[0] + 0.5) as u8;
    px[1] = (out[1] + 0.5) as u8;
    px[0] = (out[2] + 0.5) as u8;
}

/// Luma as the frame's is measured: Rec. 709 weights on the sRGB values.
fn luma(rgb: [f32; 3]) -> f32 {
    (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255.0
}

fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn lerp(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{Garden, camera::Drift, flora::Flora, glass::Glass};
    use crate::options::Options;

    struct Scene {
        seed: u64,
        ground: Ground,
        drift: Drift,
        wall: Wall,
        glass: Glass,
        cracks: Mycelium,
    }

    fn scene(seed: u64) -> Scene {
        let ground = Ground::new(seed);
        let drift = Drift::along(seed, f64::from(ground.contour_bearing()));
        let wall = Wall::new(seed, &ground, &drift);
        let flora = Flora::new(seed, &ground);
        let glass = Glass::new(seed, &ground, &drift, &wall, &flora.ash);
        let cracks = Mycelium::new(seed, &ground);
        Scene {
            seed,
            ground,
            drift,
            wall,
            glass,
            cracks,
        }
    }

    impl Scene {
        fn board(&self, floor: Floor) -> Board {
            Board::new(
                floor,
                self.seed,
                &self.ground,
                &self.wall,
                &self.glass.plants,
                &self.cracks,
            )
            .expect("a board")
        }

        fn roots(&self) -> Vec<[f32; 2]> {
            let b = Builder {
                ground: &self.ground,
                threads: Vec::new(),
                frame: Frame::of(&self.ground),
                wall: WallMask::of(&self.wall),
            };
            fed(&b, &self.glass.plants)
        }
    }

    fn flat(p: [f32; 3]) -> [f32; 2] {
        [p[0], p[2]]
    }

    #[test]
    fn the_cracks_are_no_board_and_the_hook_names_every_look() {
        let s = scene(5);
        assert!(
            Board::new(
                Floor::Cracks,
                5,
                &s.ground,
                &s.wall,
                &s.glass.plants,
                &s.cracks
            )
            .is_none()
        );
        let names: Vec<&str> = Floor::ALL.iter().map(|f| f.name()).collect();
        assert_eq!(names, ["cracks", "traces", "grown", "plates", "contours"]);
        // Unset or unknown, the grown board; the cracks and the others by name.
        assert_eq!(Floor::named(None), Floor::Grown);
        assert_eq!(Floor::named(Some("bogus")), Floor::Grown);
        assert_eq!(Floor::named(Some("cracks")), Floor::Cracks);
        assert_eq!(Floor::named(Some(" plates\n")), Floor::Plates);
        for floor in Floor::ALL {
            assert_eq!(Floor::named(Some(floor.name())), floor);
        }
    }

    #[test]
    fn every_plant_on_open_ground_has_a_pad_and_the_routed_boards_feed_it() {
        let s = scene(5);
        let roots = s.roots();
        assert!(roots.len() >= 10, "{} plants", roots.len());
        for floor in &Floor::ALL[1..] {
            let board = s.board(*floor);
            let pads = roots
                .iter()
                .filter(|&&r| {
                    board
                        .net
                        .threads
                        .iter()
                        .any(|t| t.kind == PAD && dist(flat(t.a), r) < PAD_RADIUS + 0.01)
                })
                .count();
            assert!(pads * 10 >= roots.len() * 9, "{floor:?}: {pads} pads");
        }
        // On the routed boards a trace comes in to each pad, its pulse running inward: its
        // way along grows toward the plant.
        for floor in [Floor::Traces, Floor::Grown] {
            let board = s.board(floor);
            let fed = roots
                .iter()
                .filter(|&&r| {
                    board.net.threads.iter().any(|t| {
                        let (da, db) = (dist(flat(t.a), r), dist(flat(t.b), r));
                        t.kind == TRACE
                            && da.min(db) < PAD_RADIUS + 0.05
                            && (da - db) * (t.s[1] - t.s[0]) > 0.0
                    })
                })
                .count();
            assert!(fed * 10 >= roots.len() * 8, "{floor:?}: {fed} fed");
        }
    }

    #[test]
    fn a_pulse_travels_toward_growing_way_and_eases_in_and_out_over_seconds() {
        // The crest a second on lies WAVE / PERIOD metres further along.
        let crest = |time: f32| {
            (0..6000)
                .map(|k| k as f32 * 0.001)
                .max_by(|&a, &b| pulse(a, 0.0, time).total_cmp(&pulse(b, 0.0, time)))
                .unwrap()
        };
        let moved = crest(1.0) - crest(0.0);
        assert!((moved - WAVE / PERIOD).abs() < 0.01, "{moved}");
        // At one point, frame by frame at 120 a second: no jump, and from faint to full over
        // more than a second and a half.
        let mut last = pulse(0.0, 0.0, 0.0);
        let (mut rose_from, mut rise) = (None, 0.0f32);
        for k in 1..(PERIOD * 120.0) as i32 {
            let t = k as f32 / 120.0;
            let p = pulse(0.0, 0.0, t);
            assert!((p - last).abs() < 0.02, "a jump at {t}");
            if p > 0.05 && last <= 0.05 {
                rose_from = Some(t);
            }
            if p > 0.999
                && let Some(from) = rose_from
            {
                rise = rise.max(t - from);
            }
            last = p;
        }
        assert!(rise >= 1.5, "rose in {rise} s");
    }

    #[test]
    fn a_route_is_a_run_at_45_degrees_and_a_straight_one() {
        let s = scene(5);
        let frame = Frame::of(&s.ground);
        let mut rng = Rng::new(9);
        for _ in 0..300 {
            let p = [rng.range(-20.0, 20.0), rng.range(-20.0, 20.0)];
            let q = [rng.range(-20.0, 20.0), rng.range(-20.0, 20.0)];
            for diagonal_first in [false, true] {
                let path = frame.route(p, q, diagonal_first);
                assert!(path.len() <= 3);
                assert_eq!((path[0], path[path.len() - 1]), (p, q));
                for (k, w) in path.windows(2).enumerate() {
                    let uv = frame.uv([w[1][0] - w[0][0], w[1][1] - w[0][1]]);
                    // Where a corner fell within 5 cm of an end it is dropped, and the run
                    // strays that much at most.
                    let off = if path.len() == 3 { 1e-3 } else { 0.051 };
                    let diagonal = (uv[0].abs() - uv[1].abs()).abs() / 2f32.sqrt() < off;
                    let straight = uv[0].abs().min(uv[1].abs()) < off;
                    assert!(diagonal || straight, "{uv:?}");
                    if path.len() == 3 {
                        assert_eq!(diagonal && !straight, (k == 0) == diagonal_first);
                    }
                }
            }
        }
    }

    #[test]
    fn traces_run_straight_and_at_45_degrees_and_grown_roots_wander() {
        let s = scene(5);
        let frame = Frame::of(&s.ground);
        let share = |board: &Board| {
            let (mut square, mut all) = (0.0f32, 0.0f32);
            for t in board.net.threads.iter().filter(|t| t.kind == TRACE) {
                let d = [t.b[0] - t.a[0], t.b[2] - t.a[2]];
                let l = d[0].hypot(d[1]);
                let uv = frame.uv(d);
                let angle = uv[1].atan2(uv[0]).rem_euclid(PI / 4.0);
                let off = angle.min(PI / 4.0 - angle);
                if off < 3f32.to_radians() {
                    square += l;
                }
                all += l;
            }
            square / all
        };
        let traces = share(&s.board(Floor::Traces));
        let grown = share(&s.board(Floor::Grown));
        assert!(traces > 0.85, "traces {traces}");
        assert!(grown < 0.3, "grown {grown}");
    }

    #[test]
    fn no_board_runs_under_the_ruin_or_past_the_open_ground() {
        let s = scene(5);
        let to_wall = |p: [f32; 2]| {
            s.wall
                .line
                .windows(2)
                .map(|w| {
                    let (d, l) = ([w[1][0] - w[0][0], w[1][1] - w[0][1]], dist(w[0], w[1]));
                    let t = (dot([p[0] - w[0][0], p[1] - w[0][1]], d) / (l * l)).clamp(0.0, 1.0);
                    dist(p, lerp(w[0], w[1], t))
                })
                .fold(f32::MAX, f32::min)
        };
        for floor in &Floor::ALL[1..] {
            let board = s.board(*floor);
            for t in &board.net.threads {
                for p in [flat(t.a), flat(t.b)] {
                    assert!(to_wall(p) > WallMask::REACH - 0.1, "{floor:?} at {p:?}");
                    assert!(p[0].hypot(p[1]) <= RANGE + 0.01);
                    assert!(s.ground.bush_at(p[0], p[1]) <= 0.6);
                }
                assert!(dist(flat(t.a), flat(t.b)) <= PIECE + 1e-3);
                assert!((t.a[1] - s.ground.surface(t.a[0], t.a[2]) - LIFT).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn a_board_is_the_same_from_the_same_seed() {
        let (one, two) = (scene(5), scene(5));
        for floor in &Floor::ALL[1..] {
            let (a, b) = (one.board(*floor), two.board(*floor));
            assert!(a.net.threads.len() > 1000);
            assert_eq!(
                format!("{:?}", a.net.threads),
                format!("{:?}", b.net.threads),
                "{floor:?}"
            );
        }
        assert_ne!(
            format!("{:?}", one.board(Floor::Traces).net.threads),
            format!("{:?}", scene(6).board(Floor::Traces).net.threads)
        );
    }

    /// The board's drawing as it was before its pixels were clipped to the band at once,
    /// pixel by pixel: what the quicker drawing must match byte for byte.
    fn draw_piece_plain(
        band: &mut Band,
        p: &Piece,
        (emit, etch): (f32, f32),
        (visible, veil): (
            &impl Fn(usize, usize, f32) -> bool,
            &impl Fn(usize, usize) -> f32,
        ),
    ) {
        let widest = p.r[0].max(p.r[1]) + 1.0;
        let (top, bottom) = (band.first_row as f32, (band.first_row + band.rows) as f32);
        if p.a[1].max(p.b[1]) + widest + 3.0 < top || p.a[1].min(p.b[1]) - widest - 3.0 > bottom {
            return;
        }
        let (colour, base) = match p.kind {
            PAD => (PAD_RGB, PAD_BASE),
            VIA => (VIA_RGB, BASE),
            _ => (TRACE_RGB, BASE),
        };
        let lerp2 = |v: [f32; 2], t: f32| v[0] + (v[1] - v[0]) * t;
        let (dx, dy) = (p.b[0] - p.a[0], p.b[1] - p.a[1]);
        let steep = dy.abs() > dx.abs();
        let major_run = dx.abs().max(dy.abs());
        let steps = major_run.ceil().max(1.0) as usize;
        let slant = if major_run > 1e-4 {
            dx.hypot(dy) / major_run
        } else {
            1.0
        };
        let reach = widest * slant + 1.0;
        let (first, last) = if dy.abs() > 1e-6 {
            let (t0, t1) = ((top - reach - p.a[1]) / dy, (bottom + reach - p.a[1]) / dy);
            let (lo, hi) = (t0.min(t1), t0.max(t1));
            (
                (lo * steps as f32).floor().max(0.0) as usize,
                ((hi * steps as f32).ceil().max(0.0) as usize).min(steps),
            )
        } else {
            (0, steps)
        };
        let width = band.width as f32;
        for k in first..=last {
            let t = k as f32 / steps as f32;
            let (x, y) = (p.a[0] + dx * t, p.a[1] + dy * t);
            let depth = lerp2(p.z, t);
            let end = if k == 0 || k == steps { 0.5 } else { 1.0 };
            let v = end * veil(x.max(0.0) as usize, y.max(0.0) as usize) * lerp2(p.fade, t);
            if v < 0.01 {
                continue;
            }
            let (major, minor) = if steep { (y, x) } else { (x, y) };
            let major = major.floor();
            // The core at least half a pixel either side, as faint as it is narrower.
            let r = lerp2(p.r, t);
            let half = r.max(0.5) * slant;
            let thin = (r / 0.5).min(1.0);
            let channel = (r + 0.7) * slant;
            let crest = lerp2(p.pulse, t);
            let glow = emit * v * thin;
            let rgb: [f32; 3] =
                std::array::from_fn(|c| glow * (colour[c] * base + PULSE_RGB[c] * crest));
            // A crest along a trace or through a via stays under the night's peak; only where it
            // reaches a plant's pad does its middle stand brighter, a small core.
            // (A near pad is no small core: its crest keeps to the trace's.)
            let ceiling = if p.kind != PAD || r > 1.0 {
                LINE_CEILING + (CREST_CEILING - LINE_CEILING) * crest
            } else {
                let crest4 = crest * crest * crest * crest;
                LINE_CEILING + (PULSE_CEILING - LINE_CEILING) * crest4
            };
            let shade = etch * v;
            for m in (minor - channel).floor() as i32..=(minor + channel).floor() as i32 {
                let (m0, m1) = (m as f32, m as f32 + 1.0);
                let cover = |c: f32, h: f32| ((c + h).min(m1) - (c - h).max(m0)).clamp(0.0, 1.0);
                let (px, py) = if steep { (m0, major) } else { (major, m0) };
                if px < 0.0 || px >= width || py < top || py >= bottom {
                    continue;
                }
                let (px, py) = (px as usize, py as usize);
                if !visible(px, py, depth) {
                    continue;
                }
                let i = ((py - band.first_row) * band.width + px) * 4;
                let pixel = &mut band.pixels[i..i + 4];
                let in_channel = cover(minor, channel);
                if in_channel * shade >= 1.0 / 64.0 {
                    let keep = 256 - (shade * in_channel * 256.0) as u32;
                    for c in &mut pixel[..3] {
                        *c = ((u32::from(*c) * keep + 128) >> 8) as u8;
                    }
                }
                let in_core = cover(minor, half);
                if in_core > 0.0 {
                    add_under(pixel, rgb.map(|c| c * in_core), ceiling);
                }
            }
        }
    }

    #[test]
    fn the_quick_drawing_lays_the_same_bytes_as_the_plain_one() {
        use crate::garden::sky::light;
        let s = scene(5);
        let (w, h) = (1920usize, 1080usize);
        let mut buffers = Buffers::new();
        buffers.fit(w / 2, h / 2);
        let fog = crate::garden::fog::Fog::new(s.seed, &s.ground, s.glass.plant_spots());
        let pool = Pool::new(4);
        for floor in &Floor::ALL[1..] {
            let board = s.board(*floor);
            let mut glow = Glow::new(&board);
            for (t, altitude) in [(670, -30.0), (1500, -30.0), (2600, 5.0), (3300, 40.0)] {
                let pose = s.drift.pose(f64::from(t), |x, z| s.ground.land(x, z));
                let view = View::new(&pose, w / 2, h / 2);
                glow.prepare(&view, &light(altitude, 0.0), &board, 7.0);
                let mut quick = vec![40u8; w * h * 4];
                glow.draw(&mut quick, (w, h), (&buffers, &fog), &pool);
                let mut plain = vec![40u8; w * h * 4];
                let (emit, etch) = (glow.emit, glow.etch);
                render::dealt(&mut plain, (w, h), &pool, &|band| {
                    let hw = buffers.fb.width;
                    let visible = |x: usize, y: usize, d: f32| {
                        let i = (y / 2) * hw + x / 2;
                        d <= buffers.depth.get(i).copied().unwrap_or(f32::INFINITY) * 1.03 + 0.06
                    };
                    let veil = |x: usize, y: usize| fog.keep(x / 2, y / 2);
                    for p in &glow.pieces {
                        draw_piece_plain(band, p, (emit, etch), (&visible, &veil));
                    }
                });
                assert!(plain.iter().any(|&c| c != 40));
                assert!(quick == plain, "{floor:?} at {t}");
            }
        }
    }

    #[test]
    fn a_board_is_the_same_on_any_number_of_threads() {
        use crate::garden::sky::light;
        let s = scene(5);
        // A grey frame, so the etched channels darken it as the cores light it, at 1080p
        // where the bands are many and the board crosses their edges.
        let (w, h) = (1920usize, 1080usize);
        let mut buffers = Buffers::new();
        buffers.fit(w / 2, h / 2);
        let fog = crate::garden::fog::Fog::new(s.seed, &s.ground, s.glass.plant_spots());
        for floor in &Floor::ALL[1..] {
            let board = s.board(*floor);
            let mut glow = Glow::new(&board);
            let mut drawn = 0;
            for t in [670, 1500, 2600, 3300] {
                let pose = s.drift.pose(f64::from(t), |x, z| s.ground.land(x, z));
                let view = View::new(&pose, w / 2, h / 2);
                glow.prepare(&view, &light(-30.0, 0.0), &board, 7.0);
                drawn += glow.in_view();
                let draw = |threads: usize| {
                    let mut canvas = vec![40u8; w * h * 4];
                    glow.draw(&mut canvas, (w, h), (&buffers, &fog), &Pool::new(threads));
                    canvas
                };
                let one = draw(1);
                assert!(one.iter().any(|&c| c != 40));
                assert!(draw(4) == one, "{floor:?} at {t}");
            }
            assert!(drawn > 1000, "{floor:?}: {drawn}");
        }
    }

    #[test]
    fn a_board_glows_with_the_dark_under_its_ceilings() {
        use crate::garden::sky::light;
        use crate::skyfall::palette::luma_stats;
        let s = scene(5);
        let board = s.board(Floor::Traces);
        // Over a black frame, from the camera's way where the most of the board is in view.
        let (w, h) = (640usize, 360usize);
        let mut buffers = Buffers::new();
        buffers.fit(w, h);
        let fog = crate::garden::fog::Fog::new(s.seed, &s.ground, s.glass.plant_spots());
        let pool = Pool::new(1);
        let draw = |glow: &mut Glow, view: &View, altitude: f32, time: f64| {
            glow.prepare(view, &light(altitude, 0.0), &board, time);
            let mut canvas = vec![0u8; w * h * 4];
            glow.draw(&mut canvas, (w, h), (&buffers, &fog), &pool);
            canvas
        };
        let mut glow = Glow::new(&board);
        let view = (0..3600)
            .step_by(20)
            .map(|t| {
                let pose = s.drift.pose(f64::from(t), |x, z| s.ground.land(x, z));
                View::new(&pose, w / 2, h / 2)
            })
            .max_by_key(|v| {
                glow.prepare(v, &light(-30.0, 0.0), &board, 0.0);
                glow.in_view()
            })
            .unwrap();
        let lit = |c: &[u8]| c.chunks_exact(4).filter(|p| p[..3] != [0, 0, 0]).count();
        let mut brightest = 0.0f32;
        for k in 0..24 {
            let night = draw(&mut glow, &view, -30.0, f64::from(k) * 0.5);
            assert!(lit(&night) > 2000, "{} lit", lit(&night));
            let stats = luma_stats(&night);
            assert!(
                stats.max as f32 <= PULSE_CEILING + 1.5 / 255.0,
                "{}",
                stats.max
            );
            // Only the pads' small cores stand over the traces' crests.
            assert!(
                stats.peak as f32 <= CREST_CEILING + 1.5 / 255.0,
                "{}",
                stats.peak
            );
            brightest = brightest.max(stats.max as f32);
        }
        // The pulses' crests stand over the traces between them.
        assert!(brightest > CREST_CEILING - 0.03, "{brightest}");
        // By day, a tenth of the glow: the traces are dark lines.
        let day = luma_stats(&draw(&mut glow, &view, 40.0, 0.0)).mean;
        let night = luma_stats(&draw(&mut glow, &view, -30.0, 0.0)).mean;
        assert!(day < 0.3 * night, "day {day}, night {night}");
    }

    #[test]
    fn the_grown_board_glows_no_brighter_than_a_misty_night_allows() {
        // The user's call (F7c): dim the grown traces on every night, so the misty one
        // stays at or under a 4.2 % mean.
        use crate::garden::sky::light;
        use crate::skyfall::palette::luma_stats;
        let s = scene(5);
        let board = s.board(Floor::Grown);
        let (w, h) = (640usize, 360usize);
        let mut buffers = Buffers::new();
        buffers.fit(w, h);
        let fog = crate::garden::fog::Fog::new(s.seed, &s.ground, s.glass.plant_spots());
        let pool = Pool::new(1);
        let mut glow = Glow::new(&board);
        let view = (0..3600)
            .step_by(20)
            .map(|t| {
                let pose = s.drift.pose(f64::from(t), |x, z| s.ground.land(x, z));
                View::new(&pose, w / 2, h / 2)
            })
            .max_by_key(|v| {
                glow.prepare(v, &light(-30.0, 0.0), &board, 0.0);
                glow.in_view()
            })
            .unwrap();
        let mut mean = 0.0f64;
        for k in 0..8 {
            glow.prepare(&view, &light(-30.0, 0.0), &board, f64::from(k) * 1.5);
            let mut canvas = vec![0u8; w * h * 4];
            glow.draw(&mut canvas, (w, h), (&buffers, &fog), &pool);
            mean += luma_stats(&canvas).mean / 8.0;
        }
        // On its own over black, from where the most of it is in view: 0.0081 at gain 0.3,
        // 0.0194 at F7b's 0.8. Over 0.0095 the misty night goes past a 4.2 % mean; under
        // 0.006 the traces have all but gone.
        assert!((0.006..0.0095).contains(&mean), "{mean}");
    }

    #[test]
    #[ignore = "a probe: writes a top-down map of each board"]
    fn probe_maps() {
        let seed = Garden::new(&Options {
            headless: true,
            ..Options::default()
        })
        .seed;
        let ground = Ground::new(seed);
        let drift = Drift::along(seed, f64::from(ground.contour_bearing()));
        let wall = Wall::new(seed, &ground, &drift);
        let flora = Flora::new(seed, &ground);
        let glass = Glass::new(seed, &ground, &drift, &wall, &flora.ash);
        let cracks = Mycelium::new(seed, &ground);
        let out = std::env::var("PROBE_OUT").unwrap_or("/tmp".into());
        let size = 1360usize;
        let px = |p: [f32; 3]| {
            (
                ((p[0] + 34.0) * 20.0) as usize,
                ((p[2] + 34.0) * 20.0) as usize,
            )
        };
        for floor in &Floor::ALL[1..] {
            let board = Board::new(*floor, seed, &ground, &wall, &glass.plants, &cracks).unwrap();
            let mut img = vec![0u8; size * size * 3];
            let mut put = |(x, y): (usize, usize), c: [u8; 3]| {
                if x < size && y < size {
                    img[(y * size + x) * 3..][..3].copy_from_slice(&c);
                }
            };
            for t in &board.net.threads {
                for k in 0..=8 {
                    let f = k as f32 / 8.0;
                    let p: [f32; 3] = std::array::from_fn(|i| t.a[i] + (t.b[i] - t.a[i]) * f);
                    let c = match t.kind {
                        PAD => [255, 200, 80],
                        VIA => [120, 255, 200],
                        _ => [40, 170, 150],
                    };
                    put(px(p), c);
                }
            }
            for s in 0..3600 {
                let pose = drift.pose(f64::from(s), |x, z| ground.land(x, z));
                put(px([pose.x, 0.0, pose.z]), [200, 60, 200]);
            }
            for p in &glass.plants {
                put(px([p.x, 0.0, p.z]), [255, 80, 80]);
            }
            let mut file = format!("P6 {size} {size} 255\n").into_bytes();
            file.extend_from_slice(&img);
            std::fs::write(format!("{out}/map-{}.ppm", floor.name()), file).unwrap();
            println!("{} {} pieces", floor.name(), board.net.threads.len());
        }
    }
}
