//! The mycelium: a network of fine glowing threads branching over the clearing's floor, built
//! once from the seed and drawn every frame as full-resolution anti-aliased lines with a faint
//! pulse travelling out along each thread from its root. Nothing allocates per frame.

use std::f32::consts::TAU;

use super::{
    render::{NEAR, View},
    scene::Ground,
};
use crate::skyfall::noise::Rng;

/// Threads grow within this far of the clearing's middle, metres, where it is open.
const RANGE: f32 = 34.0;
/// How many roots the network grows from, and each step's length, metres.
const ROOTS: usize = 55;
const STEP: f32 = 0.22;
/// Threads are drawn out to REACH metres, at full strength within FULL.
pub const REACH: f32 = 16.0;
pub const FULL: f32 = 6.0;
/// How far above the surface a thread lies, metres: just enough to clear its depth.
const LIFT: f32 = 0.025;

/// One piece of thread: its ends on the ground, the distance along the thread from its root
/// at each end, and the thread's phase.
#[derive(Clone, Copy, Debug)]
pub struct Thread {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub s: [f32; 2],
    pub phase: f32,
}

pub struct Mycelium {
    pub threads: Vec<Thread>,
}

impl Mycelium {
    pub fn new(seed: u64, ground: &Ground) -> Self {
        let mut rng = Rng::new(seed ^ 0x510e_527f);
        let mut threads = Vec::new();
        // A stack of strands still to grow: start, heading, distance so far, depth, phase.
        let mut todo: Vec<([f32; 2], f32, f32, u32, f32)> = Vec::new();
        for _ in 0..ROOTS {
            let (r, a) = (RANGE * rng.unit().sqrt(), rng.range(0.0, TAU));
            let at = [r * a.cos(), r * a.sin()];
            if ground.bush_at(at[0], at[1]) > 0.4 {
                continue;
            }
            // Two or three strands out from each root.
            let phase = rng.unit();
            for k in 0..2 + rng.below(2) {
                let heading = rng.range(0.0, TAU) + k as f32 * 2.1;
                todo.push((at, heading, 0.0, 0, phase));
            }
        }
        while let Some((start, mut heading, mut s, depth, phase)) = todo.pop() {
            let steps = 6 + rng.below(if depth == 0 { 22 } else { 12 });
            let mut p = start;
            for _ in 0..steps {
                // Wandering, but on the whole straight on: hyphae reach out, they do not coil.
                heading += rng.range(-0.22, 0.22);
                let q = [p[0] + STEP * heading.cos(), p[1] + STEP * heading.sin()];
                if q[0].hypot(q[1]) > RANGE || ground.bush_at(q[0], q[1]) > 0.5 {
                    break;
                }
                let lift = |x: [f32; 2]| [x[0], ground.surface(x[0], x[1]) + LIFT, x[1]];
                threads.push(Thread {
                    a: lift(p),
                    b: lift(q),
                    s: [s, s + STEP],
                    phase,
                });
                s += STEP;
                p = q;
                if depth < 4 && rng.unit() < 0.08 {
                    let side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
                    todo.push((p, heading + side * rng.range(0.4, 0.9), s, depth + 1, phase));
                }
            }
        }
        Self { threads }
    }

    /// How strongly the thread glows at `s` metres from its root at `time`: a faint steady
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_threads_branch_over_the_open_clearing() {
        let ground = Ground::new(5);
        let net = Mycelium::new(5, &ground);
        let n = net.threads.len();
        assert!((1500..12_000).contains(&n), "{n} threads");
        // Fine: every piece a short step, lying on the ground in the open.
        for t in &net.threads {
            let l = (t.b[0] - t.a[0]).hypot(t.b[2] - t.a[2]);
            assert!((l - STEP).abs() < 1e-3);
            assert!(ground.bush_at(t.a[0], t.a[2]) <= 0.5);
            assert!((t.a[1] - ground.surface(t.a[0], t.a[2]) - LIFT).abs() < 1e-3);
        }
        // Branching: some pieces start partway along a thread from a point another piece
        // ends at, and turn away from it.
        let branches = net
            .threads
            .windows(2)
            .filter(|w| w[1].a != w[0].b && w[1].s[0] > 0.0)
            .count();
        assert!(branches > 40, "{branches} branches");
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
