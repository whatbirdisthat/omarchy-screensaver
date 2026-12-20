//! The cracked earth: a network of cracks over the clearing's floor, like dried mud, built
//! once from the seed. The cracks part the ground into irregular plates: each run of crack
//! goes from one junction to the next in a few short straight pieces that change direction
//! sharply, and runs meet three at a junction, in Ys and Ts. A run is widest in its middle and
//! tapers to a hairline at each end; some plates are split partway by a short spur off a run.
//! `cracks` draws them every frame, a faint glow pulse travelling out through the network from
//! the clearing's middle. Nothing allocates per frame.

use std::f32::consts::{PI, TAU};

use super::{
    render::{NEAR, View},
    scene::Ground,
};
use crate::skyfall::noise::Rng;

/// The cracks lie within this far of the clearing's middle, metres, where it is open.
const RANGE: f32 = 34.0;
/// The plates' spacing, metres, and how far each plate's centre strays from its grid point,
/// of the spacing: under a half, so every plate's neighbours lie within two grid steps.
const SPACING: f32 = 0.95;
const STRAY: f32 = 0.42;
/// The share of runs left out, merging plates into larger, irregular ones.
const MERGED: f32 = 0.15;
/// The share of runs with a spur partway into a plate, and a spur's length, of the spacing.
const SPURRED: f32 = 0.2;
const SPUR: (f32, f32) = (0.22, 0.4);
/// Cracks are drawn out to REACH metres, at full strength within FULL: beyond, the plates are
/// too small on the frame to draw crisply.
pub const REACH: f32 = 14.0;
pub const FULL: f32 = 5.0;
/// How far above the surface a crack lies, metres: just enough to clear its depth.
const LIFT: f32 = 0.025;
/// A run's half-width in its middle, metres, and what is left of it at its ends.
pub const WIDTH: (f32, f32) = (0.026, 0.05);
pub const HAIR: f32 = 0.1;
/// The side of a square of the grid of buckets the pieces are sorted into, metres.
const BUCKET: f32 = 4.0;

/// One straight piece of crack: its ends on the ground, how far each lies from the clearing's
/// middle (the pulse runs outward), its half-width at each end, and its run's phase.
#[derive(Clone, Copy, Debug)]
pub struct Thread {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub s: [f32; 2],
    pub w: [f32; 2],
    pub phase: f32,
    /// What the piece is, for a ground that draws more than one kind: 0 for a crack.
    pub kind: u8,
}

pub struct Mycelium {
    /// The pieces, sorted by bucket, row by row.
    pub threads: Vec<Thread>,
    /// Where each bucket's pieces start in `threads`, row by row, and one past the last.
    starts: Vec<u32>,
    /// Buckets along a side, and the world position of the grid's corner.
    side: usize,
    corner: f32,
}

/// How wide a run is `t` of the way along it, of its middle's width: a hairline at its ends.
#[inline]
pub fn taper(t: f32) -> f32 {
    HAIR + (1.0 - HAIR) * (PI * t.clamp(0.0, 1.0)).sin().max(0.0).powf(0.6)
}

/// The polygon `poly` (with each edge's label: the neighbour whose bisector made it) clipped
/// to the side of the line `n·x <= c` holding `keep`, labelling the new edge `label`.
fn clip(poly: &[([f32; 2], i64)], n: [f32; 2], c: f32, label: i64) -> Vec<([f32; 2], i64)> {
    let inside = |p: [f32; 2]| n[0] * p[0] + n[1] * p[1] <= c;
    let mut out = Vec::with_capacity(poly.len() + 1);
    for k in 0..poly.len() {
        let (p, lp) = poly[k];
        let (q, _) = poly[(k + 1) % poly.len()];
        let (pi, qi) = (inside(p), inside(q));
        let cut = || {
            let (dp, dq) = (n[0] * p[0] + n[1] * p[1] - c, n[0] * q[0] + n[1] * q[1] - c);
            let t = dp / (dp - dq);
            [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]
        };
        // Each vertex carries the label of the edge that leaves it.
        if pi {
            out.push((p, lp));
            if !qi {
                out.push((cut(), label));
            }
        } else if qi {
            out.push((cut(), lp));
        }
    }
    out
}

impl Mycelium {
    pub fn new(seed: u64, ground: &Ground) -> Self {
        let mut rng = Rng::new(seed ^ 0x510e_527f);
        // The plates' centres on a jittered grid.
        let n = (2.0 * (RANGE + 2.0 * SPACING) / SPACING).ceil() as i64;
        let origin = -(n as f32) * SPACING / 2.0;
        let centres: Vec<[f32; 2]> = (0..n * n)
            .map(|k| {
                let (i, j) = (k % n, k / n);
                [
                    origin + (i as f32 + 0.5 + rng.range(-STRAY, STRAY)) * SPACING,
                    origin + (j as f32 + 0.5 + rng.range(-STRAY, STRAY)) * SPACING,
                ]
            })
            .collect();
        let open = |p: [f32; 2]| p[0].hypot(p[1]) <= RANGE && ground.bush_at(p[0], p[1]) <= 0.5;
        // The runs: the edges between neighbouring plates, each once.
        let mut runs: Vec<([f32; 2], [f32; 2])> = Vec::new();
        for j in 2..n - 2 {
            for i in 2..n - 2 {
                let me = j * n + i;
                let c = centres[me as usize];
                if c[0].hypot(c[1]) > RANGE + 2.0 * SPACING {
                    continue;
                }
                let h = 2.0 * SPACING;
                let mut poly: Vec<([f32; 2], i64)> = [[-h, -h], [h, -h], [h, h], [-h, h]]
                    .iter()
                    .map(|d| ([c[0] + d[0], c[1] + d[1]], -1))
                    .collect();
                for dj in -2..=2 {
                    for di in -2..=2 {
                        if di == 0 && dj == 0 {
                            continue;
                        }
                        let other = (j + dj) * n + (i + di);
                        let o = centres[other as usize];
                        // The bisector: nearer this centre than the other.
                        let d = [o[0] - c[0], o[1] - c[1]];
                        let mid = [(o[0] + c[0]) / 2.0, (o[1] + c[1]) / 2.0];
                        poly = clip(&poly, d, d[0] * mid[0] + d[1] * mid[1], other);
                    }
                }
                for k in 0..poly.len() {
                    let (p, label) = poly[k];
                    let (q, _) = poly[(k + 1) % poly.len()];
                    if label > me {
                        runs.push((p, q));
                    }
                }
            }
        }
        let mut threads = Vec::new();
        for (p, q) in runs {
            let mid = [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0];
            // Draw every run's dice, kept or not, so the network does not shift with the bush.
            let (merge, width, phase) = (
                rng.unit(),
                rng.range(WIDTH.0, WIDTH.1),
                rng.range(0.0, 0.15),
            );
            let spur = rng.unit();
            if merge < MERGED || !open(mid) || !open(p) || !open(q) {
                continue;
            }
            let points = jagged(&mut rng, p, q);
            if !points.iter().all(|&x| open(x)) {
                continue;
            }
            push_run(&mut threads, ground, &points, (width, 1.0), phase);
            if spur < SPURRED && points.len() > 2 {
                // Off a corner partway along, roughly square to the run, into a plate.
                let at = points[1 + rng.below(points.len() - 2)];
                let along = (q[1] - p[1]).atan2(q[0] - p[0]);
                let side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
                let heading = along + side * (PI / 2.0 + rng.range(-0.4, 0.4));
                let length = rng.range(SPUR.0, SPUR.1) * SPACING;
                let end = [
                    at[0] + length * heading.cos(),
                    at[1] + length * heading.sin(),
                ];
                let points = jagged(&mut rng, at, end);
                if points.iter().all(|&x| open(x)) {
                    // Wide where it leaves the run, a hairline at its tip.
                    push_run(&mut threads, ground, &points, (0.7 * width, 0.0), phase);
                }
            }
        }
        // Sorted into buckets, so a frame visits only the pieces near the eye.
        Self::from_threads(threads)
    }

    /// A network of `threads`, sorted into buckets for `around`. Each must be shorter than
    /// SPACING, so that `around` finds every one reaching into its range.
    pub fn from_threads(mut threads: Vec<Thread>) -> Self {
        let side = (2.0 * RANGE / BUCKET).ceil() as usize + 2;
        let corner = -(side as f32) * BUCKET / 2.0;
        let bucket = |t: &Thread| {
            let at = |v: f32| (((v - corner) / BUCKET) as usize).min(side - 1);
            let (x, z) = ((t.a[0] + t.b[0]) / 2.0, (t.a[2] + t.b[2]) / 2.0);
            at(z) * side + at(x)
        };
        threads.sort_by_key(|t| bucket(t));
        let mut starts = vec![0u32; side * side + 1];
        for t in &threads {
            starts[bucket(t) + 1] += 1;
        }
        for k in 1..starts.len() {
            starts[k] += starts[k - 1];
        }
        Self {
            threads,
            starts,
            side,
            corner,
        }
    }

    /// The pieces in the buckets within `reach` of `(x, z)`, a row of buckets at a time: every
    /// piece with an end that near, and some farther.
    pub fn around(&self, x: f32, z: f32, reach: f32) -> impl Iterator<Item = &[Thread]> {
        // A piece is bucketed by its middle, up to half a piece from either end.
        let reach = reach + SPACING;
        let at = |v: f32| {
            ((v - self.corner) / BUCKET)
                .floor()
                .clamp(0.0, (self.side - 1) as f32) as usize
        };
        let (x0, x1) = (at(x - reach), at(x + reach));
        let (z0, z1) = (at(z - reach), at(z + reach));
        (z0..=z1).map(move |row| {
            let first = self.starts[row * self.side + x0] as usize;
            let last = self.starts[row * self.side + x1 + 1] as usize;
            &self.threads[first..last]
        })
    }

    /// How strongly the crack glows at `s` metres from the middle at `time`: a faint steady
    /// glow with a soft pulse travelling outward, never flashing.
    #[inline]
    pub fn pulse(s: f32, phase: f32, time: f32) -> f32 {
        let f = (s * 0.35 - time * 0.22 + phase).rem_euclid(1.0);
        let w = 0.5 - 0.5 * (TAU * f).cos();
        0.3 + 0.7 * w * w * w
    }

    /// Whether `thread` could show from `view`: near enough and not wholly behind the eye.
    #[inline]
    pub fn near(view: &View, thread: &Thread) -> Option<([f32; 3], [f32; 3])> {
        let (dx, dz) = (thread.a[0] - view.eye[0], thread.a[2] - view.eye[2]);
        if dx * dx + dz * dz > REACH * REACH {
            return None;
        }
        let (a, b) = (view.camera(thread.a), view.camera(thread.b));
        (a[2] >= NEAR || b[2] >= NEAR).then_some((a, b))
    }
}

/// A run from `p` to `q` as a few short straight pieces, each corner pushed off the line to
/// one side or the other, so the run zigzags.
fn jagged(rng: &mut Rng, p: [f32; 2], q: [f32; 2]) -> Vec<[f32; 2]> {
    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
    let length = dx.hypot(dy);
    let pieces = ((length / 0.3).round() as u32).clamp(2, 4);
    let across = [-dy / length.max(1e-6), dx / length.max(1e-6)];
    let mut side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
    let mut points = vec![p];
    for k in 1..pieces {
        let t = (k as f32 + rng.range(-0.18, 0.18)) / pieces as f32;
        let off = side * rng.range(0.05, 0.13) * length;
        points.push([
            p[0] + dx * t + across[0] * off,
            p[1] + dy * t + across[1] * off,
        ]);
        // Mostly alternating, sometimes the same way twice.
        if rng.unit() < 0.75 {
            side = -side;
        }
    }
    points.push(q);
    points
}

/// The pieces of one run through `points`, `width` wide in its middle; `ends` says how wide
/// its start is, of the middle (1 for a hairline at both ends, as a run tapers; 0 for a spur,
/// which tapers from its start to a hairline at its tip).
fn push_run(
    threads: &mut Vec<Thread>,
    ground: &Ground,
    points: &[[f32; 2]],
    (width, ends): (f32, f32),
    phase: f32,
) {
    let total: f32 = points
        .windows(2)
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .sum();
    let lift = |x: [f32; 2]| [x[0], ground.surface(x[0], x[1]) + LIFT, x[1]];
    let wide = |t: f32| {
        if ends > 0.5 {
            width * taper(t)
        } else {
            width * (HAIR + (1.0 - HAIR) * (1.0 - t).powf(0.7))
        }
    };
    let mut along = 0.0;
    for w in points.windows(2) {
        let l = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        let (t0, t1) = (along / total, (along + l) / total);
        threads.push(Thread {
            a: lift(w[0]),
            b: lift(w[1]),
            s: [w[0][0].hypot(w[0][1]), w[1][0].hypot(w[1][1])],
            w: [wide(t0), wide(t1)],
            phase,
            kind: 0,
        });
        along += l;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn net() -> (Ground, Mycelium) {
        let ground = Ground::new(5);
        let net = Mycelium::new(5, &ground);
        (ground, net)
    }

    /// Ends within a millimetre, as one key.
    fn key(p: [f32; 3]) -> (i32, i32) {
        (
            (p[0] * 1000.0).round() as i32,
            (p[2] * 1000.0).round() as i32,
        )
    }

    #[test]
    fn the_ground_is_parted_into_plates_by_cracks_meeting_three_at_a_junction() {
        let (ground, net) = net();
        let n = net.threads.len();
        assert!((8_000..60_000).contains(&n), "{n} pieces");
        for t in &net.threads {
            assert!(ground.bush_at(t.a[0], t.a[2]) <= 0.5 && t.a[0].hypot(t.a[2]) <= RANGE + 0.01);
            assert!((t.a[1] - ground.surface(t.a[0], t.a[2]) - LIFT).abs() < 1e-3);
        }
        // How many pieces meet at each point: 2 along a run, 3 where runs meet, 1 at the tip
        // of a spur or the end left where a run was merged away.
        let mut meet: HashMap<(i32, i32), u32> = HashMap::new();
        for t in &net.threads {
            *meet.entry(key(t.a)).or_default() += 1;
            *meet.entry(key(t.b)).or_default() += 1;
        }
        let count = |k: u32| meet.values().filter(|&&v| v == k).count();
        let (ends, bends, junctions) = (count(1), count(2), count(3) + count(4));
        assert!(junctions > 2000, "{junctions} junctions");
        assert!(
            bends > 2 * junctions,
            "{bends} bends, {junctions} junctions"
        );
        assert!(
            ends < junctions / 2,
            "{ends} loose ends against {junctions} junctions"
        );
        // Plates of about the spacing: runs a plate's side long.
        let pieces_per_metre = n as f32
            / net
                .threads
                .iter()
                .map(|t| (t.b[0] - t.a[0]).hypot(t.b[2] - t.a[2]))
                .sum::<f32>();
        assert!((2.5..8.0).contains(&pieces_per_metre), "{pieces_per_metre}");
    }

    #[test]
    fn a_run_zigzags_in_short_straight_pieces_with_sharp_turns() {
        let (_, net) = net();
        let mut by_start: HashMap<(i32, i32), Vec<&Thread>> = HashMap::new();
        for t in &net.threads {
            by_start.entry(key(t.a)).or_default().push(t);
        }
        let heading = |t: &Thread| (t.b[2] - t.a[2]).atan2(t.b[0] - t.a[0]);
        let (mut sharp, mut turns) = (0, 0);
        for t in &net.threads {
            let l = (t.b[0] - t.a[0]).hypot(t.b[2] - t.a[2]);
            assert!(l < 0.8 * SPACING, "a piece {l} m long");
            // The piece going on from this one along its run: the one starting where it ends.
            for next in by_start.get(&key(t.b)).into_iter().flatten() {
                if next.phase != t.phase || (next.w[0] - t.w[1]).abs() > 1e-6 {
                    continue;
                }
                let turn = (heading(next) - heading(t) + 3.0 * PI).rem_euclid(TAU) - PI;
                turns += 1;
                sharp += usize::from(turn.abs() > 0.25);
            }
        }
        assert!(turns > 5000, "{turns}");
        assert!(sharp * 2 > turns, "{sharp} of {turns} turns sharp");
    }

    #[test]
    fn a_run_is_widest_in_its_middle_and_a_hairline_at_its_ends() {
        assert!((taper(0.0) - HAIR).abs() < 1e-6 && (taper(1.0) - HAIR).abs() < 1e-6);
        assert!((taper(0.5) - 1.0).abs() < 1e-6);
        assert!(taper(0.25) > taper(0.1) && taper(0.25) < taper(0.5));
        let (_, net) = net();
        let widest = WIDTH.1 + 1e-6;
        assert!(net.threads.iter().all(|t| {
            t.w.iter()
                .all(|&w| w <= widest && w >= WIDTH.0 * HAIR * 0.69)
        }));
        // Pieces starting at a junction or a loose end start as hairlines, mostly.
        let hairline = net
            .threads
            .iter()
            .filter(|t| t.w[0] <= WIDTH.1 * HAIR + 1e-6)
            .count();
        let wide = net
            .threads
            .iter()
            .filter(|t| t.w[0].max(t.w[1]) > 0.6 * WIDTH.0)
            .count();
        assert!(hairline * 4 > net.threads.len(), "{hairline}");
        assert!(wide * 3 > net.threads.len(), "{wide}");
    }

    #[test]
    fn the_buckets_round_the_eye_hold_every_piece_within_reach() {
        let (_, net) = net();
        for (x, z) in [(0.0, 0.0), (12.0, -7.0), (-30.0, 20.0), (60.0, 60.0)] {
            let mut found = 0;
            for row in net.around(x, z, REACH) {
                found += row
                    .iter()
                    .filter(|t| (t.a[0] - x).hypot(t.a[2] - z) <= REACH)
                    .count();
            }
            let all = net
                .threads
                .iter()
                .filter(|t| (t.a[0] - x).hypot(t.a[2] - z) <= REACH)
                .count();
            assert_eq!(found, all, "at {x},{z}");
            if x.abs() < 40.0 {
                assert!(all > 500, "{all} near {x},{z}");
            }
        }
    }

    #[test]
    fn the_pulse_travels_out_softly() {
        // Never dark, never flashing: from 0.3 to 1, and a small change from frame to frame.
        let mut last = Mycelium::pulse(1.0, 0.2, 0.0);
        for k in 1..3000 {
            let p = Mycelium::pulse(1.0, 0.2, k as f32 / 30.0);
            assert!((0.3 - 1e-4..=1.0 + 1e-4).contains(&p));
            assert!((p - last).abs() < 0.03, "a jump of {}", p - last);
            last = p;
        }
        // Outward: the brightest point moves to larger s as time goes on.
        let peak = |time: f32| {
            (0..400)
                .map(|k| k as f32 * 0.01)
                .max_by(|&a, &b| {
                    Mycelium::pulse(a, 0.0, time).total_cmp(&Mycelium::pulse(b, 0.0, time))
                })
                .unwrap()
        };
        let (p0, p1) = (peak(1.0), peak(2.0));
        assert!(p1 > p0, "{p0} then {p1}");
    }
}
