//! The ship the eye rides on, and where the eye looks. The hull rides the same swell the sea
//! grid draws: the sea's height under bow, stern, port and starboard drives a damped response
//! in roll, pitch and heave, slow and smooth as a big ship's. The gaze rests on the horizon
//! towards the coast, wanders a little, and turns, eased, to anything it is asked to follow.

use super::{camera::View, terrain};

/// Hull length and beam, in metres: where the swell is sampled.
const LENGTH: f64 = 140.0;
const BEAM: f64 = 24.0;
/// Each motion's natural period in seconds and damping ratio, and how much of the swell's
/// slope the hull follows: a big hull averages the waves along it.
const ROLL: Motion = Motion {
    period: 10.5,
    damping: 0.15,
    follow: 0.28,
};
const PITCH: Motion = Motion {
    period: 7.0,
    damping: 0.30,
    follow: 0.8,
};
const HEAVE: Motion = Motion {
    period: 6.5,
    damping: 0.35,
    follow: 0.7,
};
/// The head keeps itself partly level against the hull's roll.
const ROLL_SEEN: f32 = 0.7;
/// The gaze at rest: this far to port of the course, towards the coast, level.
const REST_YAW: f32 = -50.0 * std::f32::consts::PI / 180.0;
/// The gaze wanders this far either side of rest, over these periods in seconds.
const WANDER: (f32, f32) = (0.12, 0.025);
const WANDER_PERIODS: (f64, f64) = (47.0, 31.0);
/// How fast the gaze settles on a target: a critically damped spring's angular frequency.
const GAZE_RATE: f32 = 0.5;
/// The gaze never turns faster than this, in radians a second: about 13 degrees.
const MAX_TURN: f32 = 13.0 * std::f32::consts::PI / 180.0;
/// The longest step the motions are integrated over; longer steps are cut up.
const MAX_STEP: f64 = 1.0 / 120.0;

struct Motion {
    period: f32,
    damping: f32,
    follow: f32,
}

impl Motion {
    /// One semi-implicit Euler step of a damped spring towards `target`.
    fn step(&self, value: &mut f32, rate: &mut f32, target: f32, dt: f32) {
        let omega = std::f32::consts::TAU / self.period;
        let accel =
            omega * omega * (target * self.follow - *value) - 2.0 * self.damping * omega * *rate;
        *rate += accel * dt;
        *value += *rate * dt;
    }
}

/// The hull's motion: roll (positive heels to starboard), pitch (positive bow up), heave
/// (metres up), each with its rate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ship {
    pub roll: f32,
    roll_rate: f32,
    pub pitch: f32,
    pitch_rate: f32,
    pub heave: f32,
    heave_rate: f32,
}

impl Ship {
    /// Advances the hull from `time` by `dt` seconds.
    pub fn step(&mut self, time: f64, dt: f64) {
        let mut t = time;
        let end = time + dt.max(0.0);
        while t < end {
            let h = (end - t).min(MAX_STEP);
            self.step_once(t + h, h as f32);
            t += h;
        }
    }

    fn step_once(&mut self, time: f64, dt: f32) {
        let (x, z) = terrain::ship_position(time);
        let (s, c) = terrain::ship_heading(time).sin_cos();
        // The sea's height `along` metres ahead and `across` to starboard of the hull's centre.
        let sea = |along: f64, across: f64| {
            terrain::sea_height(x + along * s + across * c, z + along * c - across * s, time)
        };
        let (bow, stern) = (sea(LENGTH / 2.0, 0.0), sea(-LENGTH / 2.0, 0.0));
        let (port, starboard) = (sea(0.0, -BEAM / 2.0), sea(0.0, BEAM / 2.0));
        let roll = ((port - starboard) / BEAM as f32).atan();
        let pitch = ((bow - stern) / LENGTH as f32).atan();
        let heave = (bow + stern + port + starboard) / 4.0;
        ROLL.step(&mut self.roll, &mut self.roll_rate, roll, dt);
        PITCH.step(&mut self.pitch, &mut self.pitch_rate, pitch, dt);
        HEAVE.step(&mut self.heave, &mut self.heave_rate, heave, dt);
    }
}

/// Where the eye looks, relative to the ship's heading: yaw (positive to starboard) and pitch
/// (positive up), easing towards a target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gaze {
    pub yaw: f32,
    pub pitch: f32,
    yaw_rate: f32,
    pitch_rate: f32,
    /// A world direction to follow (azimuth, elevation) until a time, then back to rest.
    follow: Option<(f32, f32, f64)>,
}

impl Default for Gaze {
    fn default() -> Self {
        Self {
            yaw: REST_YAW,
            pitch: 0.0,
            yaw_rate: 0.0,
            pitch_rate: 0.0,
            follow: None,
        }
    }
}

impl Gaze {
    /// Turns the gaze, eased, to a world direction until `until`, then back to rest.
    pub fn look(&mut self, azimuth: f32, elevation: f32, until: f64) {
        self.follow = Some((azimuth, elevation, until));
    }

    /// Advances the gaze from `time` by `dt` seconds.
    pub fn step(&mut self, time: f64, dt: f64) {
        let mut t = time;
        let end = time + dt.max(0.0);
        while t < end {
            let h = (end - t).min(MAX_STEP);
            self.step_once(t + h, h as f32);
            t += h;
        }
    }

    fn step_once(&mut self, time: f64, dt: f32) {
        let heading = terrain::ship_heading(time) as f32;
        let (yaw, pitch) = match self.follow {
            Some((azimuth, elevation, until)) if time < until => {
                (wrap(azimuth - heading - self.yaw) + self.yaw, elevation)
            }
            _ => {
                self.follow = None;
                let wander = |period: f64, phase: f64| {
                    ((time / period + phase) * std::f64::consts::TAU).sin() as f32
                };
                (
                    REST_YAW + WANDER.0 * wander(WANDER_PERIODS.0, 0.0),
                    WANDER.1 * wander(WANDER_PERIODS.1, 0.3),
                )
            }
        };
        let spring = |value: &mut f32, rate: &mut f32, target: f32| {
            let accel = GAZE_RATE * GAZE_RATE * (target - *value) - 2.0 * GAZE_RATE * *rate;
            *rate += accel * dt;
            *value += *rate * dt;
        };
        let (yaw_was, pitch_was) = (self.yaw, self.pitch);
        spring(&mut self.yaw, &mut self.yaw_rate, yaw);
        spring(&mut self.pitch, &mut self.pitch_rate, pitch);
        // However far it has to go, it turns no faster than MAX_TURN.
        let turn = self.yaw_rate.hypot(self.pitch_rate);
        if turn > MAX_TURN {
            let k = MAX_TURN / turn;
            self.yaw_rate *= k;
            self.pitch_rate *= k;
            self.yaw = yaw_was + self.yaw_rate * dt;
            self.pitch = pitch_was + self.pitch_rate * dt;
        }
    }
}

/// An angle wrapped into [-π, π).
fn wrap(a: f32) -> f32 {
    super::camera::wrap_angle(a)
}

/// The view at `time` from the ship's bridge: the gaze turned by the ship's heading, the hull's
/// pitch and roll projected onto the line of sight.
pub fn view(ship: &Ship, gaze: &Gaze, time: f64, base: &View) -> View {
    let heading = terrain::ship_heading(time) as f32;
    // Relative to the gaze, the hull's pitch and roll split into a nod and a tilt.
    let (s, c) = gaze.yaw.sin_cos();
    let nod = ship.pitch * c - ship.roll * s;
    let tilt = ship.roll * c + ship.pitch * s;
    View {
        yaw: wrap(heading + gaze.yaw),
        pitch: gaze.pitch + nod,
        roll: tilt * ROLL_SEEN,
        ..*base
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ten minutes at 120 Hz: the extremes of each motion, and its largest change in a tick.
    fn ride() -> ([f32; 3], [f32; 3]) {
        let mut ship = Ship::default();
        let (mut most, mut fastest) = ([0.0f32; 3], [0.0f32; 3]);
        let dt = 1.0 / 120.0;
        for i in 0..72_000 {
            let before = ship;
            ship.step(i as f64 * dt, dt);
            if i < 2400 {
                continue;
            }
            for (k, (now, was)) in [
                (ship.roll, before.roll),
                (ship.pitch, before.pitch),
                (ship.heave, before.heave),
            ]
            .into_iter()
            .enumerate()
            {
                most[k] = most[k].max(now.abs());
                fastest[k] = fastest[k].max((now - was).abs());
            }
        }
        (most, fastest)
    }

    #[test]
    fn the_hull_rolls_a_few_degrees_and_pitches_and_heaves_less_smoothly() {
        let (most, fastest) = ride();
        let degrees = |r: f32| r.to_degrees();
        assert!(
            (1.0..=6.0).contains(&degrees(most[0])),
            "roll {}",
            degrees(most[0])
        );
        assert!(
            degrees(most[1]) < degrees(most[0]) && degrees(most[1]) > 0.1,
            "pitch {}",
            degrees(most[1])
        );
        assert!((0.2..=3.0).contains(&most[2]), "heave {} m", most[2]);
        // Smooth: no motion moves more than a few hundredths of a degree a tick.
        assert!(
            degrees(fastest[0]) < 0.05 && degrees(fastest[1]) < 0.05,
            "{fastest:?}"
        );
        assert!(fastest[2] < 0.01, "{fastest:?}");
    }

    /// Steps the gaze for `seconds` at 120 Hz from `time`; returns its fastest turn.
    fn run(gaze: &mut Gaze, time: &mut f64, seconds: f64) -> f32 {
        let dt = 1.0 / 120.0;
        let mut fastest = 0.0f32;
        for _ in 0..(seconds * 120.0) as usize {
            let before = (gaze.yaw, gaze.pitch);
            gaze.step(*time, dt);
            *time += dt;
            let turned = (gaze.yaw - before.0).hypot(gaze.pitch - before.1);
            fastest = fastest.max(turned / dt as f32);
        }
        fastest
    }

    #[test]
    fn the_gaze_rests_on_the_coast_and_eases_to_what_it_follows() {
        let mut gaze = Gaze::default();
        let mut time = 0.0;
        run(&mut gaze, &mut time, 30.0);
        assert!(
            (gaze.yaw - REST_YAW).abs() < WANDER.0 + 0.02,
            "{}",
            gaze.yaw
        );
        // Asked to look at a point high to starboard, it gets there, never faster than about
        // 13 degrees a second, and comes back after.
        let heading = terrain::ship_heading(time) as f32;
        gaze.look(heading + 0.4, 0.6, time + 16.0);
        let fastest = run(&mut gaze, &mut time, 16.0);
        assert!(
            (gaze.yaw - 0.4).abs() < 0.05 && (gaze.pitch - 0.6).abs() < 0.05,
            "{gaze:?}"
        );
        assert!(
            fastest.to_degrees() < 13.1,
            "{} deg/s",
            fastest.to_degrees()
        );
        let back = run(&mut gaze, &mut time, 20.0);
        assert!(back.to_degrees() < 13.1, "{} deg/s", back.to_degrees());
        assert!(
            (gaze.yaw - REST_YAW).abs() < WANDER.0 + 0.05,
            "{}",
            gaze.yaw
        );
    }
}
