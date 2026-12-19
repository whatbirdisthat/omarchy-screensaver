//! The ship the eye rides on, and where the eye looks. The hull rides the same swell the sea
//! grid draws: the sea's height under bow, stern, port and starboard drives a damped response
//! in roll, pitch and heave, slow and smooth as a big ship's. The gaze rests on the horizon
//! towards the land round the cove, holding its bearing as the ship turns, wanders a little,
//! and turns, eased, to anything it is asked to follow.

use super::{
    camera::View,
    king::{King, MAX_KINGS},
    meteors::{self, Ring},
    world::{self, Round, Sea, TODAY},
};

/// Hull length and beam, in metres: where the swell is sampled.
pub const LENGTH: f64 = 140.0;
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
/// Pitch follows the slope over the forward half as well as end to end, by this share: a ring
/// wave about a hull's length long lifts the bow while bow and stern sit level.
const BOW_SHARE: f32 = 0.5;
/// Slamming: a bow that rose `SLAM_LIFT` metres clear of the water under it and comes back
/// down faster than `SLAM_SPEED` (m/s) relative to it slams. The pitch rate keeps
/// `SLAM_KEEP` of itself, and the camera jolts at `JOLT_HZ` for `JOLT_LIFE` seconds, up to
/// `JOLT_PITCH` radians and `JOLT_HEAVE` metres at a slam of strength 1.
pub const SLAM_LIFT: f32 = 3.0;
pub const SLAM_SPEED: f32 = 3.0;
/// A slam needs a ring wave at least this high (m) under the bow while it was clear: rounding
/// the cove the ship sometimes heads into the swell, which lifts the bow as high as a ring
/// does, and a ship pitching in a swell does not slam.
const SLAM_RING: f32 = 0.5;
const SLAM_KEEP: f32 = 0.3;
const JOLT_HZ: f32 = 8.0;
const JOLT_LIFE: f32 = 0.28;
const JOLT_PITCH: f32 = 0.004;
const JOLT_HEAVE: f32 = 0.12;
/// The head keeps itself partly level against the hull's roll.
const ROLL_SEEN: f32 = 0.7;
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
    /// The bow's height over the water under it, beyond its height in still water, and
    /// whether it has lifted clear since it was last in.
    pub clearance: f32,
    lifted: bool,
    /// The highest ring wave under the bow since it lifted clear.
    ring_seen: f32,
    /// Slams so far, and the last one's time and strength.
    pub slams: u32,
    pub slam: Option<(f64, f32)>,
    /// The camera's jolt now: pitch (radians) and heave (metres).
    pub jolt: (f32, f32),
    /// The sea it rides and the round it sails, and the king waves rolling through it.
    pub sea: Sea,
    pub kings: [Option<King>; MAX_KINGS],
}

impl Ship {
    /// A hull at rest on `sea`, sailing its round.
    pub fn on(sea: Sea) -> Self {
        Self {
            sea,
            ..Self::default()
        }
    }

    /// How hard the hull is moving: its roll and pitch rates and a share of its heave rate,
    /// combined (radians a second, about).
    pub fn motion(&self) -> f32 {
        let heave = self.heave_rate * 0.03;
        (self.roll_rate * self.roll_rate + self.pitch_rate * self.pitch_rate + heave * heave).sqrt()
    }

    /// Advances the hull from `time` by `dt` seconds, on the swell and any `rings`.
    pub fn step(&mut self, time: f64, dt: f64, rings: &[Option<Ring>]) {
        let mut t = time;
        let end = time + dt.max(0.0);
        while t < end {
            let h = (end - t).min(MAX_STEP);
            self.step_once(t + h, h as f32, rings);
            t += h;
        }
    }

    fn step_once(&mut self, time: f64, dt: f32, rings: &[Option<Ring>]) {
        let (x, z) = self.sea.ship_position(time);
        let (s, c) = self.sea.ship_heading(time).sin_cos();
        // The sea's height `along` metres ahead and `across` to starboard of the hull's centre.
        let ring = |along: f64, across: f64| {
            let (px, pz) = (x + along * s + across * c, z + along * c - across * s);
            rings
                .iter()
                .flatten()
                .map(|ring| meteors::ring_height(ring, px, pz, time))
                .sum::<f32>()
        };
        let sea = |along: f64, across: f64| {
            let (px, pz) = (x + along * s + across * c, z + along * c - across * s);
            self.sea.height_at(px, pz, time)
                + ring(along, across)
                + self
                    .kings
                    .iter()
                    .flatten()
                    .map(|king| king.height_at(px, pz, time))
                    .sum::<f32>()
        };
        let (bow, stern) = (sea(LENGTH / 2.0, 0.0), sea(-LENGTH / 2.0, 0.0));
        let (port, starboard) = (sea(0.0, -BEAM / 2.0), sea(0.0, BEAM / 2.0));
        let middle = sea(0.0, 0.0);
        let roll = ((port - starboard) / BEAM as f32).atan();
        let pitch = (((bow - stern) / LENGTH as f32) * (1.0 - BOW_SHARE)
            + ((bow - middle) / (LENGTH / 2.0) as f32) * BOW_SHARE)
            .atan();
        let heave = (bow + stern + port + starboard) / 4.0;
        ROLL.step(&mut self.roll, &mut self.roll_rate, roll, dt);
        PITCH.step(&mut self.pitch, &mut self.pitch_rate, pitch, dt);
        HEAVE.step(&mut self.heave, &mut self.heave_rate, heave, dt);
        // The bow over the water under it: lifted clear, then back in fast, it slams.
        let bow_height = self.heave + self.pitch.sin() * (LENGTH / 2.0) as f32;
        let clearance = bow_height - bow;
        let speed = (clearance - self.clearance) / dt.max(1e-6);
        self.clearance = clearance;
        if clearance > SLAM_LIFT {
            if !self.lifted {
                self.ring_seen = 0.0;
            }
            self.lifted = true;
        }
        if self.lifted {
            self.ring_seen = self.ring_seen.max(ring(LENGTH / 2.0, 0.0).abs());
        }
        if clearance < 0.0 && self.lifted {
            self.lifted = false;
            if -speed > SLAM_SPEED && self.ring_seen >= SLAM_RING {
                let strength = (-speed / SLAM_SPEED - 1.0).clamp(0.2, 2.0);
                self.pitch_rate *= SLAM_KEEP;
                self.slams += 1;
                self.slam = Some((time, strength));
            }
        }
        self.jolt = match self.slam {
            Some((at, strength)) if ((time - at) as f32) < JOLT_LIFE => {
                let t = (time - at) as f32;
                let fade = (1.0 - t / JOLT_LIFE) * (1.0 - t / JOLT_LIFE);
                let shake = (t * JOLT_HZ * std::f32::consts::TAU).sin() * fade * strength;
                (-JOLT_PITCH * shake, -JOLT_HEAVE * shake)
            }
            _ => (0.0, 0.0),
        };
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
    /// The ship's round, whose heading the gaze turns with.
    round: Round,
}

impl Default for Gaze {
    fn default() -> Self {
        Self::on(TODAY.round)
    }
}

impl Gaze {
    /// A gaze at rest from the bridge of a ship sailing `round`.
    pub fn on(round: Round) -> Self {
        Self {
            yaw: rest_yaw(&round, 0.0),
            pitch: 0.0,
            yaw_rate: 0.0,
            pitch_rate: 0.0,
            follow: None,
            round,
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
        let heading = self.round.heading(time) as f32;
        let (yaw, pitch) = match self.follow {
            Some((azimuth, elevation, until)) if time < until => {
                (wrap(azimuth - heading - self.yaw) + self.yaw, elevation)
            }
            _ => {
                self.follow = None;
                let wander = |period: f64, phase: f64| {
                    ((time / period + phase) * std::f64::consts::TAU).sin() as f32
                };
                let rest = rest_yaw(&self.round, time) + WANDER.0 * wander(WANDER_PERIODS.0, 0.0);
                (
                    wrap(rest - self.yaw) + self.yaw,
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

/// Where the eye rests at `time`, as a world azimuth: towards the land (world.rs).
pub fn rest_azimuth(time: f64) -> f32 {
    world::rest_azimuth(time)
}

/// The gaze at rest at `time`, relative to the heading of a ship sailing `round`: the rest
/// bearing, level.
pub fn rest_yaw(round: &Round, time: f64) -> f32 {
    wrap(world::rest_azimuth(time) - round.heading(time) as f32)
}

/// An angle wrapped into [-π, π).
fn wrap(a: f32) -> f32 {
    super::camera::wrap_angle(a)
}

/// The view at `time` from the ship's bridge: the gaze turned by the ship's heading, the hull's
/// pitch and roll projected onto the line of sight.
pub fn view(ship: &Ship, gaze: &Gaze, time: f64, base: &View) -> View {
    let heading = ship.sea.ship_heading(time) as f32;
    // Relative to the gaze, the hull's pitch and roll split into a nod and a tilt.
    let (s, c) = gaze.yaw.sin_cos();
    let nod = ship.pitch * c - ship.roll * s;
    let tilt = ship.roll * c + ship.pitch * s;
    View {
        yaw: wrap(heading + gaze.yaw),
        pitch: gaze.pitch + nod + ship.jolt.0,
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
            ship.step(i as f64 * dt, dt, &[]);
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
        // Rounding the cove the ship heads every way: into the swell it pitches more than it
        // rolls, still gently.
        assert!(
            (0.1..=3.0).contains(&degrees(most[1])),
            "pitch {}",
            degrees(most[1])
        );
        assert!((0.2..=3.0).contains(&most[2]), "heave {} m", most[2]);
        // Smooth: no motion moves more than a few hundredths of a degree a tick.
        assert!(
            degrees(fastest[0]) < 0.05 && degrees(fastest[1]) < 0.05,
            "{fastest:?}"
        );
        // Heave under 1.5 m/s (heading into the swell it reaches about 1.2).
        assert!(fastest[2] < 0.0125, "{fastest:?}");
    }

    #[test]
    fn a_passing_ring_wave_rocks_the_ship_harder_within_bounds() {
        // Where impacts land: towards the land, 500 m out, as the shower aims them; on a fixed
        // bearing over the north cliffs (the eye's rest at 30 s before its swing widened), so
        // the ring meets the hull the same way whatever the gaze does.
        let bearing = 41.95f32.to_radians();
        let (x, z) = TODAY.ship_position(30.0);
        let ring = [Some(Ring {
            x: x + 500.0 * f64::from(bearing.sin()),
            z: z + 500.0 * f64::from(bearing.cos()),
            time: 30.0,
            amplitude: meteors::RING_PEAK,
        })];
        let most = |rings: &[Option<Ring>]| {
            let mut ship = Ship::default();
            let mut most = [0.0f32; 3];
            let dt = 1.0 / 120.0;
            for i in 0..(110 * 120) {
                let time = i as f64 * dt;
                ship.step(time, dt, rings);
                if time > 30.0 {
                    for (m, v) in most.iter_mut().zip([ship.roll, ship.pitch, ship.heave]) {
                        *m = m.max(v.abs());
                    }
                }
            }
            most
        };
        let mut seen = (0.0f32, 0.0f64);
        for i in 0..(110 * 10) {
            let time = i as f64 / 10.0;
            let (x, z) = TODAY.ship_position(time);
            if let Some(r) = &ring[0] {
                let h = meteors::ring_height(r, x, z, time).abs();
                if h > seen.0 {
                    seen = (h, time);
                }
            }
        }
        eprintln!(
            "RING largest ring height at the ship {:.3} m at {:.1} s",
            seen.0, seen.1
        );
        let (calm, rocked) = (most(&[]), most(&ring));
        eprintln!("RING ship calm {calm:?} rocked {rocked:?}");
        assert!(rocked[2] > calm[2] * 1.3, "heave {calm:?} -> {rocked:?}");
        assert!(
            rocked[0] > calm[0] * 1.2 || rocked[1] > calm[1] * 1.2,
            "{calm:?} -> {rocked:?}"
        );
        // Harder, but still a ship: under 12 degrees of roll or pitch and 4 m of heave.
        assert!(
            rocked[0] < 0.21 && rocked[1] < 0.21 && rocked[2] < 4.0,
            "{rocked:?}"
        );
    }

    #[test]
    fn a_close_strike_ahead_slams_the_bow_and_the_swell_alone_does_not() {
        // Ten calm minutes, then each of a few strikes 300-450 m ahead: impact and upswell
        // rings at full size.
        let dt = 1.0 / 120.0;
        let ride = |rings: &[Option<Ring>], seconds: f64| {
            let mut ship = Ship::default();
            let (mut low, mut high) = (0.0f32, 0.0f32);
            // Each re-entry: the peak clearance before it and the speed down through zero.
            let (mut peak, mut was, mut entries) = (0.0f32, 0.0f32, Vec::new());
            for i in 0..(seconds * 120.0) as usize {
                ship.step(i as f64 * dt, dt, rings);
                if i > 2400 {
                    low = low.min(ship.clearance);
                    high = high.max(ship.clearance);
                    peak = peak.max(ship.clearance);
                    if was >= 0.0 && ship.clearance < 0.0 {
                        entries.push((peak, (was - ship.clearance) / dt as f32));
                        peak = 0.0;
                    }
                }
                was = ship.clearance;
            }
            entries.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!(
                "SLAM entries (peak, speed) fastest: {:?}",
                &entries[..entries.len().min(6)]
            );
            (ship.slams, low, high, ship.slam)
        };
        // A whole round of the cove: the ship heads every way across the swell.
        let calm = ride(&[], 1900.0);
        eprintln!("SLAM calm: {calm:?}");
        let mut struck = Vec::new();
        for at_time in [30.0f64, 700.0, 1300.0] {
            for (distance, off) in [(300.0f64, 0.0f32), (350.0, 10.0), (450.0, -10.0)] {
                let bearing = TODAY.ship_heading(at_time) as f32 + off.to_radians();
                let (x, z) = TODAY.ship_position(at_time);
                let at = (
                    x + distance * f64::from(bearing.sin()),
                    z + distance * f64::from(bearing.cos()),
                );
                let ring = |time: f64, share: f32| {
                    Some(Ring {
                        x: at.0,
                        z: at.1,
                        time,
                        amplitude: meteors::RING_PEAK * share,
                    })
                };
                let result = ride(
                    &[ring(at_time, 1.0), ring(at_time + 1.8, 0.6)],
                    at_time + 80.0,
                );
                eprintln!("SLAM strike at {at_time} s, {distance} m {off} deg: {result:?}");
                struck.push((at_time, distance, result));
            }
        }
        assert_eq!(calm.0, 0, "the swell alone slammed: {calm:?}");
        // Whether a ring lifts the bow clear depends on where the swell has it when the ring
        // arrives: most close strikes ahead slam, not every one (measured: 6 of 9).
        let slammed = struck.iter().filter(|(_, _, r)| r.0 >= 1).count();
        assert!(
            slammed >= 5,
            "{slammed} of {} strikes slammed",
            struck.len()
        );
    }

    #[test]
    fn the_closest_biggest_ocean_strike_keeps_the_ship_within_bounds() {
        // An impact's ring and its upswell's, at full size 300 m out, on bearings across the
        // sector strikes land in and abeam.
        let dt = 1.0 / 120.0;
        for degrees in [0.0f32, 15.0, 25.0, 40.0, 90.0] {
            let bearing = TODAY.ship_heading(30.0) as f32 + degrees.to_radians();
            let (x, z) = TODAY.ship_position(30.0);
            let at = (
                x + 300.0 * f64::from(bearing.sin()),
                z + 300.0 * f64::from(bearing.cos()),
            );
            let rings = [
                Some(Ring {
                    x: at.0,
                    z: at.1,
                    time: 30.0,
                    amplitude: meteors::RING_PEAK,
                }),
                Some(Ring {
                    x: at.0,
                    z: at.1,
                    time: 31.8,
                    amplitude: meteors::RING_PEAK * 0.6,
                }),
            ];
            let mut ship = Ship::default();
            let mut most = [0.0f32; 3];
            for i in 0..(110 * 120) {
                let time = i as f64 * dt;
                ship.step(time, dt, &rings);
                for (m, v) in most.iter_mut().zip([ship.roll, ship.pitch, ship.heave]) {
                    *m = m.max(v.abs());
                }
            }
            eprintln!(
                "RINGCAP {degrees} deg: roll {:.1} deg pitch {:.1} deg heave {:.2} m",
                most[0].to_degrees(),
                most[1].to_degrees(),
                most[2]
            );
            assert!(
                most[0] < 0.21 && most[1] < 0.21 && most[2] < 4.0,
                "{degrees}: {most:?}"
            );
        }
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
            wrap(gaze.yaw - rest_yaw(&TODAY.round, time)).abs() < WANDER.0 + 0.02,
            "{} against {}",
            gaze.yaw,
            rest_yaw(&TODAY.round, time)
        );
        // Asked to look at a point high to starboard, it gets there, never faster than about
        // 13 degrees a second, and comes back after.
        let heading = TODAY.ship_heading(time) as f32;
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
            wrap(gaze.yaw - rest_yaw(&TODAY.round, time)).abs() < WANDER.0 + 0.05,
            "{} against {}",
            gaze.yaw,
            rest_yaw(&TODAY.round, time)
        );
    }
}
