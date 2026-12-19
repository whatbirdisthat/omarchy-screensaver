//! Looking up: on a clear enough night, every few minutes, the eye leaves the drift and tilts
//! slowly up through the gap in the canopy, to the moon if it shows there, else to the
//! Southern Cross and the Pointers or the Milky Way's core if they are up, else straight up
//! into the stars; it holds there a while, then eases back down to the drift. At dusk it may
//! look instead to a bright planet or a crescent low in the west. Everything is eased at both
//! ends and never turns faster than skyfall's gaze, 13 degrees a second.

use std::f32::consts::PI;

use super::camera::Pose;
use super::heavens::Sights;

/// A gaze comes round once in this many seconds.
pub const PERIOD: f64 = 240.0;
/// It starts this many seconds into its period, give or take up to EARLIEST_SPREAD more.
const EARLIEST: f64 = 25.0;
const EARLIEST_SPREAD: f64 = 70.0;
/// It holds on its target for HOLD seconds, give or take up to HOLD_SPREAD more.
const HOLD: f64 = 20.0;
const HOLD_SPREAD: f64 = 20.0;
/// It tilts up, and back down, over this long at least and at most, seconds.
const SHORTEST: f64 = 8.0;
const LONGEST: f64 = 12.0;
/// The fastest it may turn, degrees a second: under skyfall's cap of 13 with room for the
/// drift's own glances.
const FASTEST: f64 = 10.0;
/// The most it turns off the drift's heading towards its target, degrees.
const MOST_TURN: f32 = 40.0;
/// Straight up into the stars: the view's middle this high, degrees; its top near 80.
const ZENITH_PITCH: f32 = 55.0;
/// The lowest and highest a raised view's middle goes at night, degrees.
const LOWEST_NIGHT: f32 = 25.0;
const HIGHEST: f32 = 55.0;
/// A target lower than this, degrees, is not through the gap at night.
const GAP_FLOOR: f32 = 30.0;
/// The cloud (oktas) and fog beyond which the gaze stays down.
const MOST_OKTAS: f32 = 4.0;
const MOST_FOG: f32 = 0.3;

/// What the gaze looks to: the view's middle's elevation, degrees, and the azimuth to turn
/// towards, if any.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target {
    pub pitch: f32,
    pub azimuth: Option<f32>,
}

/// One gaze: when it starts, how long it takes to tilt, how long it holds, and to what.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plan {
    start: f64,
    tilt: f64,
    hold: f64,
    target: Target,
}

/// The sky as the gaze reads it.
#[derive(Clone, Copy, Debug)]
pub struct Conditions {
    /// The sun's altitude, degrees.
    pub sun: f32,
    pub oktas: f32,
    pub fog: f32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Gaze {
    /// The period the plan was made for, and the plan.
    period: Option<i64>,
    plan: Option<Plan>,
    /// A gaze forced for dumps: held from the start to its end time, then eased down.
    forced: Option<Plan>,
    /// No gaze starts before this, scene seconds: a showcase's events have the first minute.
    not_before: f64,
}

/// A small integer hash, as 0..1.
fn unit(mut h: u32) -> f64 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    f64::from(h >> 8) / f64::from(1u32 << 24)
}

/// Eased from 0 to 1 over 0..1, flat at both ends; its steepest is 1.875.
fn ease(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * x * (10.0 + x * (6.0 * x - 15.0))
}

fn wrap(degrees: f32) -> f32 {
    (degrees + 180.0).rem_euclid(360.0) - 180.0
}

/// Where to look tonight, if anywhere: `open(azimuth, altitude)` says whether the sky shows
/// that way past the crowns.
pub fn choose(
    sights: &Sights,
    sky: &Conditions,
    open: impl Fn(f32, f32) -> bool,
) -> Option<Target> {
    if sky.oktas > MOST_OKTAS || sky.fog > MOST_FOG || sky.sun > -3.0 {
        return None;
    }
    if sky.sun > -12.0 {
        // Dusk: a bright planet or a crescent low in the west, if it shows.
        let low_west =
            |alt: f32, az: f32| (4.0..32.0).contains(&alt) && (200.0..340.0).contains(&az);
        let crescent = sights
            .moon
            .filter(|&(alt, az, lit)| lit < 0.5 && low_west(alt, az) && open(az, alt))
            .map(|(alt, az, _)| (alt, az));
        let (alt, az, magnitude) = sights.planet;
        let planet = (magnitude < -1.0 && low_west(alt, az) && open(az, alt)).then_some((alt, az));
        return crescent.or(planet).map(|(alt, az)| Target {
            pitch: (alt - 3.0).max(6.0),
            azimuth: Some(az),
        });
    }
    let up = |(alt, az): (f32, f32)| alt >= GAP_FLOOR && open(az, alt);
    let toward = |(alt, az): (f32, f32), below: f32| Target {
        pitch: (alt - below).clamp(LOWEST_NIGHT, HIGHEST),
        azimuth: Some(az),
    };
    if let Some((alt, az, lit)) = sights.moon
        && lit >= 0.1
        && up((alt, az))
    {
        return Some(toward((alt, az), 8.0));
    }
    for sight in [sights.cross, sights.core] {
        if up(sight) {
            return Some(toward(sight, 5.0));
        }
    }
    Some(Target {
        pitch: ZENITH_PITCH,
        azimuth: None,
    })
}

impl Gaze {
    /// A gaze to `elevation` and `azimuth` degrees from the start until `until` seconds:
    /// `GARDEN_LOOK`, for dumps.
    pub fn force(&mut self, elevation: f32, azimuth: f32, until: f64) {
        self.forced = Some(Plan {
            start: -LONGEST,
            tilt: LONGEST,
            hold: until.max(0.0),
            target: Target {
                pitch: elevation.clamp(-HIGHEST, HIGHEST),
                azimuth: Some(azimuth),
            },
        });
    }

    /// Keeps the eye down until `time`, scene seconds.
    pub fn hold_off(&mut self, time: f64) {
        self.not_before = time;
    }

    /// Makes the plan for the period `time` falls in, once, reading the sky through `sky`.
    /// `drift` is the pose the gaze leaves from, for how far it has to turn.
    pub fn plan(&mut self, time: f64, drift: &Pose, choose: impl FnOnce() -> Option<Target>) {
        let period = (time / PERIOD).floor() as i64;
        if self.period == Some(period) {
            return;
        }
        self.period = Some(period);
        let seed = (period as u32).wrapping_mul(0x9e37_79b9);
        let start =
            (period as f64 * PERIOD + EARLIEST + EARLIEST_SPREAD * unit(seed)).max(self.not_before);
        let hold = HOLD + HOLD_SPREAD * unit(seed ^ 0x5bd1_e995);
        self.plan = choose().map(|target| {
            let lift = f64::from(target.pitch - drift.pitch.to_degrees()).abs();
            let turn = target.azimuth.map_or(0.0, |az| {
                f64::from(wrap(az - drift.yaw.to_degrees()).abs().min(MOST_TURN))
            });
            // Eased, the steepest rate is 1.875 times the mean.
            let tilt = (1.875 * lift.hypot(turn) / FASTEST).clamp(SHORTEST, LONGEST);
            Plan {
                start,
                tilt,
                hold,
                target,
            }
        });
    }

    /// How far up the gaze is at `time`, 0 (on the drift) to 1 (on its target), and to what.
    fn weight(&self, time: f64) -> Option<(f64, Target)> {
        let plan = self.forced.or(self.plan)?;
        let t = time - plan.start;
        let up = plan.tilt + plan.hold;
        let e = if t <= 0.0 || t >= up + plan.tilt {
            return None;
        } else if t < plan.tilt {
            ease(t / plan.tilt)
        } else if t <= up {
            1.0
        } else {
            1.0 - ease((t - up) / plan.tilt)
        };
        Some((e, plan.target))
    }

    /// Whether the gaze is off the drift at `time`.
    pub fn active(&self, time: f64) -> bool {
        self.weight(time).is_some()
    }

    /// The drift's `pose` at `time`, raised and turned by the gaze.
    pub fn turn(&self, time: f64, pose: Pose) -> Pose {
        let Some((e, target)) = self.weight(time) else {
            return pose;
        };
        let e = e as f32;
        let pitch = pose.pitch + e * (target.pitch.to_radians() - pose.pitch);
        let turn = target.azimuth.map_or(0.0, |az| {
            wrap(az - pose.yaw.to_degrees())
                .clamp(-MOST_TURN, MOST_TURN)
                .to_radians()
        });
        Pose {
            pitch,
            yaw: (pose.yaw + e * turn).rem_euclid(2.0 * PI),
            ..pose
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::camera::Drift;
    use super::*;

    fn night() -> Conditions {
        Conditions {
            sun: -30.0,
            oktas: 0.0,
            fog: 0.0,
        }
    }

    fn sights() -> Sights {
        Sights {
            moon: None,
            cross: (10.0, 190.0),
            core: (-20.0, 250.0),
            planet: (-5.0, 280.0, -2.0),
        }
    }

    /// The angle between two poses' views, degrees.
    fn apart(a: &Pose, b: &Pose) -> f64 {
        let v = |p: &Pose| {
            let (sy, cy) = f64::from(p.yaw).sin_cos();
            let (sp, cp) = f64::from(p.pitch).sin_cos();
            [cp * sy, sp, cp * cy]
        };
        let (u, w) = (v(a), v(b));
        (u[0] * w[0] + u[1] * w[1] + u[2] * w[2])
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    }

    #[test]
    fn looks_to_the_moon_then_the_cross_then_the_core_then_straight_up() {
        let open = |_: f32, _: f32| true;
        let mut s = sights();
        // Nothing of note up: straight up, no turn.
        let t = choose(&s, &night(), open).unwrap();
        assert_eq!((t.pitch, t.azimuth), (ZENITH_PITCH, None));
        s.core = (50.0, 120.0);
        assert_eq!(choose(&s, &night(), open).unwrap().azimuth, Some(120.0));
        s.cross = (45.0, 180.0);
        let t = choose(&s, &night(), open).unwrap();
        assert_eq!((t.pitch, t.azimuth), (40.0, Some(180.0)));
        s.moon = Some((70.0, 20.0, 0.9));
        let t = choose(&s, &night(), open).unwrap();
        assert_eq!((t.pitch, t.azimuth), (HIGHEST, Some(20.0)));
        // Behind the crowns, the moon is passed over.
        let t = choose(&s, &night(), |az, _| az != 20.0).unwrap();
        assert_eq!(t.azimuth, Some(180.0));
        // Cloud, fog or day keep the eye down.
        for sky in [
            Conditions {
                oktas: 5.0,
                ..night()
            },
            Conditions {
                fog: 0.5,
                ..night()
            },
            Conditions {
                sun: 10.0,
                ..night()
            },
        ] {
            assert_eq!(choose(&s, &sky, open), None, "{sky:?}");
        }
        // Half cloud still looks up.
        assert!(
            choose(
                &s,
                &Conditions {
                    oktas: 4.0,
                    ..night()
                },
                open
            )
            .is_some()
        );
    }

    #[test]
    fn at_dusk_it_looks_to_a_bright_planet_or_crescent_in_the_west() {
        let open = |_: f32, _: f32| true;
        let dusk = Conditions {
            sun: -8.0,
            ..night()
        };
        let mut s = sights();
        assert_eq!(choose(&s, &dusk, open), None);
        s.planet = (18.0, 300.0, -2.2);
        let t = choose(&s, &dusk, open).unwrap();
        assert_eq!((t.pitch, t.azimuth), (15.0, Some(300.0)));
        // A crescent first.
        s.moon = Some((10.0, 290.0, 0.07));
        assert_eq!(choose(&s, &dusk, open).unwrap().azimuth, Some(290.0));
        // A faint planet, or one in the east, is no reason.
        s.moon = None;
        s.planet = (18.0, 300.0, 0.5);
        assert_eq!(choose(&s, &dusk, open), None);
        s.planet = (18.0, 90.0, -2.2);
        assert_eq!(choose(&s, &dusk, open), None);
    }

    #[test]
    fn rises_eased_and_slow_holds_then_comes_back_down() {
        let drift = Drift::along(1, 0.3);
        for target in [
            Target {
                pitch: ZENITH_PITCH,
                azimuth: None,
            },
            Target {
                pitch: 40.0,
                azimuth: Some(120.0),
            },
            Target {
                pitch: 12.0,
                azimuth: Some(300.0),
            },
        ] {
            let mut gaze = Gaze::default();
            let pose_at = |t: f64| drift.pose(t, |_, _| 0.0);
            gaze.plan(PERIOD * 3.0, &pose_at(PERIOD * 3.0), || Some(target));
            let plan = gaze.plan.unwrap();
            assert!(
                (PERIOD * 3.0 + EARLIEST..PERIOD * 3.0 + EARLIEST + EARLIEST_SPREAD)
                    .contains(&plan.start)
            );
            assert!((SHORTEST..=LONGEST).contains(&plan.tilt));
            let end = plan.start + 2.0 * plan.tilt + plan.hold;
            assert!(end < PERIOD * 4.0, "{plan:?}");
            let (mut fastest, mut highest) = (0.0f64, f32::MIN);
            let dt = 1.0 / 60.0;
            let mut last = gaze.turn(plan.start - 1.0, pose_at(plan.start - 1.0));
            assert_eq!(last, pose_at(plan.start - 1.0));
            let mut t = plan.start - 1.0;
            while t < end + 1.0 {
                t += dt;
                let now = gaze.turn(t, pose_at(t));
                fastest = fastest.max(apart(&last, &now) / dt);
                highest = highest.max(now.pitch.to_degrees());
                last = now;
            }
            assert!(fastest < 13.0, "{target:?}: {fastest} deg/s");
            assert!((highest - target.pitch).abs() < 0.01, "{highest}");
            // Back on the drift after.
            assert_eq!(gaze.turn(end + 0.5, pose_at(end + 0.5)), pose_at(end + 0.5));
            // Held on the target, its way kept within the turn's reach.
            let held = gaze.turn(
                plan.start + plan.tilt + 1.0,
                pose_at(plan.start + plan.tilt + 1.0),
            );
            if let Some(az) = target.azimuth {
                let off = wrap(az - held.yaw.to_degrees()).abs();
                let reach = wrap(az - pose_at(plan.start + plan.tilt + 1.0).yaw.to_degrees()).abs();
                assert!(
                    off < 0.01 || (reach - off - MOST_TURN).abs() < 0.01,
                    "{off} {reach}"
                );
            }
        }
    }

    #[test]
    fn a_new_plan_only_once_a_period_and_none_when_the_sky_says_no() {
        let drift = Drift::along(1, 0.3);
        let pose = drift.pose(0.0, |_, _| 0.0);
        let mut gaze = Gaze::default();
        let mut asked = 0;
        for k in 0..100 {
            gaze.plan(k as f64, &pose, || {
                asked += 1;
                None
            });
        }
        assert_eq!(asked, 1);
        assert!(!(0..(PERIOD as i32)).any(|t| gaze.active(f64::from(t))));
        // Forced, it is up from the first frame until its end.
        gaze.force(50.0, 180.0, 30.0);
        assert!(gaze.active(0.0));
        let up = gaze.turn(10.0, pose);
        assert!((up.pitch.to_degrees() - 50.0).abs() < 1e-3);
        assert!(!gaze.active(30.0 + LONGEST + 0.1));
    }

    #[test]
    fn held_off_the_eye_stays_down_until_then_and_still_looks_up() {
        let drift = Drift::along(1, 0.3);
        let pose = drift.pose(0.0, |_, _| 0.0);
        let up = || {
            Some(Target {
                pitch: 50.0,
                azimuth: None,
            })
        };
        // Some seed's first gaze comes inside the first minute; held off to 70 s, none does,
        // and each still looks up once it may.
        let mut early = 0;
        for period in 0..40 {
            let start = f64::from(period) * PERIOD;
            let first = |hold: Option<f64>| {
                let mut gaze = Gaze::default();
                if let Some(hold) = hold {
                    gaze.hold_off(start + hold);
                }
                gaze.plan(start, &pose, up);
                (0..PERIOD as i32 * 2)
                    .map(|t| start + f64::from(t) * 0.5)
                    .find(|&t| gaze.active(t))
                    .map(|t| t - start)
            };
            let free = first(None).expect("a gaze");
            early += usize::from(free < 60.0);
            let held = first(Some(70.0)).expect("a gaze, held off");
            assert!(held >= 70.0, "period {period}: up at {held} s");
        }
        assert!(early > 0, "no gaze came within the first minute anyway");
    }
}
