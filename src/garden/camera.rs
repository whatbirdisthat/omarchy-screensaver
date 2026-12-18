//! The camera's drift: eye height 1.6 m, along a smooth closed loop through and around the
//! clearing at about a tenth of walking pace, looking along the way and in towards the
//! clearing, with an occasional slow glance round. The loop is a sum of a few whole-turn
//! sinusoids, so its end is its start with matching heading and curvature: there is no join.

use std::f64::consts::TAU;

use crate::skyfall::noise::Rng;

pub const EYE_HEIGHT: f32 = 1.6;
/// About a tenth of walking pace (1.4 m/s).
pub const SPEED: f64 = 0.14;
/// Samples of the loop's arc length, made once.
const SAMPLES: usize = 2048;

/// Where the eye is and which way it looks: yaw clockwise from north, pitch up, radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub yaw: f32,
    pub pitch: f32,
}

pub struct Drift {
    /// The loop's shape: radii, wobble amplitudes and phases, and its turn on the ground.
    rx: f64,
    rz: f64,
    wobble: [(f64, f64, f64); 2],
    turn: f64,
    /// Cumulative arc length at each of SAMPLES + 1 evenly spaced loop parameters.
    lengths: Vec<f64>,
    /// Glance phases.
    phases: [f64; 3],
}

impl Drift {
    /// A loop for `seed`, turned at random.
    pub fn new(seed: u64) -> Self {
        let turn = f64::from(Rng::new(seed ^ 0x51ed_270b).range(0.0, TAU as f32));
        Self::along(seed, turn)
    }

    /// A loop for `seed`, long along the bearing `turn` (radians from east, anticlockwise):
    /// along the slope's contour, it traverses the hillside.
    pub fn along(seed: u64, turn: f64) -> Self {
        let mut rng = Rng::new(seed ^ 0xd21f_7a3c);
        let mut r = |lo: f64, hi: f64| f64::from(rng.range(lo as f32, hi as f32));
        let mut drift = Self {
            rx: r(21.0, 24.0),
            rz: r(11.0, 13.0),
            wobble: [
                (r(1.5, 3.0), 2.0, r(0.0, TAU)),
                (r(1.0, 2.0), 3.0, r(0.0, TAU)),
            ],
            turn,
            lengths: Vec::with_capacity(SAMPLES + 1),
            phases: [r(0.0, TAU), r(0.0, TAU), r(0.0, TAU)],
        };
        let mut total = 0.0;
        let mut last = drift.at_parameter(0.0);
        drift.lengths.push(0.0);
        for i in 1..=SAMPLES {
            let p = drift.at_parameter(i as f64 / SAMPLES as f64);
            total += (p[0] - last[0]).hypot(p[1] - last[1]);
            drift.lengths.push(total);
            last = p;
        }
        drift
    }

    /// The loop's half-width across its long axis, metres, before its wobbles.
    pub fn across(&self) -> f64 {
        self.rz
    }

    /// The loop's length in metres.
    pub fn length(&self) -> f64 {
        self.lengths[SAMPLES]
    }

    /// How long one lap takes, seconds.
    pub fn lap_seconds(&self) -> f64 {
        self.length() / SPEED
    }

    /// The point at loop parameter `u` (any real; one lap per unit): east, north metres.
    pub fn at_parameter(&self, u: f64) -> [f64; 2] {
        let theta = TAU * u;
        let mut x = self.rx * theta.cos();
        let mut z = self.rz * theta.sin();
        let [(a, ka, pa), (b, kb, pb)] = self.wobble;
        x += a * (ka * theta + pa).cos();
        z += b * (kb * theta + pb).sin();
        let (s, c) = self.turn.sin_cos();
        [x * c - z * s, x * s + z * c]
    }

    /// The loop parameter `distance` metres along the loop, by the arc-length table.
    fn parameter_at(&self, distance: f64) -> f64 {
        let length = self.length();
        let d = distance.rem_euclid(length);
        // Binary search the table: no allocation.
        let (mut lo, mut hi) = (0usize, SAMPLES);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.lengths[mid] <= d {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let span = self.lengths[hi] - self.lengths[lo];
        let f = if span > 0.0 {
            (d - self.lengths[lo]) / span
        } else {
            0.0
        };
        (lo as f64 + f) / SAMPLES as f64
    }

    /// The point `distance` metres along the loop.
    pub fn point_at(&self, distance: f64) -> [f64; 2] {
        self.at_parameter(self.parameter_at(distance))
    }

    /// The pose at `time` seconds, standing on `ground(x, z)`.
    pub fn pose(&self, time: f64, ground: impl Fn(f32, f32) -> f32) -> Pose {
        let distance = time * SPEED;
        let u = self.parameter_at(distance);
        let p = self.at_parameter(u);
        // The tangent, by a small symmetric difference in the parameter.
        let (ahead, behind) = (self.at_parameter(u + 1e-4), self.at_parameter(u - 1e-4));
        let (tx, tz) = (ahead[0] - behind[0], ahead[1] - behind[1]);
        let t_len = tx.hypot(tz).max(1e-9);
        // Look along the way and partly in towards the middle of the clearing. On this loop
        // the inward direction is never opposite the tangent, so the sum never vanishes.
        let r_len = p[0].hypot(p[1]).max(1e-9);
        let (lx, lz) = (
            tx / t_len - 0.6 * p[0] / r_len,
            tz / t_len - 0.6 * p[1] / r_len,
        );
        let [g1, g2, g3] = self.phases;
        // Glances: slow, incommensurate swings, together at most about 2.5 degrees a second.
        let glance = 0.26 * (TAU * time / 97.0 + g1).sin() + 0.1 * (TAU * time / 43.0 + g2).sin();
        let pitch = -0.05 + 0.035 * (TAU * time / 71.0 + g3).sin();
        let yaw = lx.atan2(lz) + glance;
        let (x, z) = (p[0] as f32, p[1] as f32);
        Pose {
            x,
            y: ground(x, z) + EYE_HEIGHT,
            z,
            yaw: yaw.rem_euclid(TAU) as f32,
            pitch: pitch as f32,
        }
    }

    /// The farthest the loop goes from the middle of the clearing.
    pub fn reach(&self) -> f64 {
        (0..SAMPLES)
            .map(|i| {
                let p = self.at_parameter(i as f64 / SAMPLES as f64);
                p[0].hypot(p[1])
            })
            .fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wrap(a: f64) -> f64 {
        (a + std::f64::consts::PI).rem_euclid(TAU) - std::f64::consts::PI
    }

    #[test]
    fn the_loop_closes_without_a_join() {
        let drift = Drift::new(4);
        let lap = drift.lap_seconds();
        let flat = |_: f32, _: f32| 0.0;
        for t in [0.0, 1000.0] {
            let a = drift.pose(t, flat);
            let b = drift.pose(t + lap, flat);
            assert!(
                (a.x - b.x).abs() < 1e-3 && (a.z - b.z).abs() < 1e-3,
                "{a:?} {b:?}"
            );
        }
        // Across the join the eye moves as it does anywhere else: no jump in place or heading.
        let mut previous = drift.pose(lap - 2.0, flat);
        let mut t = lap - 2.0;
        while t < lap + 2.0 {
            t += 0.05;
            let next = drift.pose(t, flat);
            let step = f64::from((next.x - previous.x).hypot(next.z - previous.z));
            assert!(step < SPEED * 0.05 * 1.3, "{step} at {t}");
            previous = next;
        }
    }

    #[test]
    fn drifts_at_a_tenth_of_walking_pace_and_turns_slowly() {
        for seed in 0..6 {
            let drift = Drift::new(seed);
            let lap = drift.lap_seconds();
            assert!(
                (60.0..300.0).contains(&drift.length()),
                "{}",
                drift.length()
            );
            let flat = |_: f32, _: f32| 0.0;
            let dt = 0.5;
            let mut previous = drift.pose(0.0, flat);
            let (mut fastest_turn, mut fastest, mut slowest) = (0.0f64, 0.0f64, f64::MAX);
            let mut t = 0.0;
            while t < lap {
                t += dt;
                let next = drift.pose(t, flat);
                let speed = f64::from((next.x - previous.x).hypot(next.z - previous.z)) / dt;
                fastest = fastest.max(speed);
                slowest = slowest.min(speed);
                let turn = wrap(f64::from(next.yaw - previous.yaw)).abs().to_degrees() / dt;
                fastest_turn = fastest_turn.max(turn);
                assert!(f64::from((next.pitch - previous.pitch).abs()).to_degrees() / dt < 1.0);
                previous = next;
            }
            assert!(
                slowest > SPEED * 0.95 && fastest < SPEED * 1.05,
                "{slowest} {fastest}"
            );
            assert!(
                fastest_turn < 4.0,
                "seed {seed}: {fastest_turn} degrees a second"
            );
        }
    }

    #[test]
    fn stands_at_eye_height_and_stays_inside_the_bush() {
        let drift = Drift::new(9);
        let pose = drift.pose(12.0, |x, z| 0.1 * x + 0.05 * z + 3.0);
        let ground = 0.1 * pose.x + 0.05 * pose.z + 3.0;
        assert!((pose.y - ground - EYE_HEIGHT).abs() < 1e-4);
        for seed in 0..20 {
            assert!(Drift::new(seed).reach() < 30.0);
        }
    }
}
