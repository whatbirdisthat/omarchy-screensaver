//! The world's compass, the cove the ship lies in, and the ship's slow round inside it.
//!
//! World x runs east and z north, in metres; an azimuth is radians clockwise from north, so a
//! direction at azimuth `a` is `(sin a, cos a)`. The cove is centred on the origin. Land wraps
//! it from a north-west headland clockwise through tall cliffs to the north, cliffs again to
//! the east-north-east and sandy beaches to the east, to a low south-east headland; the sea
//! is open from the south-east round through the south to the north-west. The ship rounds a
//! wide ellipse in the cove at about two knots, always well off the shore, and the eye rests
//! towards the land.

use std::f64::consts::{PI, TAU};

/// Degrees to radians.
const fn deg(d: f64) -> f64 {
    d * PI / 180.0
}

/// The world azimuth from one point to another, in (-π, π].
pub fn azimuth(dx: f64, dz: f64) -> f64 {
    dx.atan2(dz)
}

/// Where the land arc starts (the north-west headland) and how far clockwise it runs (to the
/// south-east headland).
pub const LAND_FROM: f64 = deg(300.0);
pub const LAND_SPAN: f64 = deg(190.0);
/// Past either end of the arc the land tapers away: inland distance falls by this share of
/// the range per radian outside the arc, so each headland is a wedge narrowing out to sea.
const HEADLAND_TAPER: f64 = 6.0;

/// The coast round the cove, by compass bearing from its centre: the shore's distance (m),
/// the cliffs' height (m), how much of the shore is cliff (0 a beach, 1 sheer), and how high
/// the land behind rises, as a share of the tallest mountains. Bearings run clockwise from
/// the north-west headland; between entries, values ease from one to the next.
const COAST: [(f64, [f64; 4]); 10] = [
    (300.0, [1450.0, 45.0, 1.0, 0.35]),
    (330.0, [1490.0, 90.0, 1.0, 0.7]),
    (355.0, [1570.0, 140.0, 1.0, 1.0]),
    (20.0, [1530.0, 130.0, 1.0, 1.0]),
    (60.0, [1320.0, 85.0, 1.0, 0.6]),
    (72.0, [1290.0, 60.0, 0.9, 0.45]),
    (80.0, [1260.0, 0.0, 0.0, 0.3]),
    (95.0, [1230.0, 0.0, 0.0, 0.25]),
    (115.0, [1320.0, 12.0, 0.3, 0.15]),
    (130.0, [1450.0, 18.0, 0.5, 0.1]),
];

/// The coast's character at one bearing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coast {
    /// Distance of the shore from the cove's centre (m).
    pub radius: f64,
    /// Cliff height (m) and how much of a cliff, 0 to 1.
    pub cliff_height: f32,
    pub cliff: f32,
    /// How high the land behind rises, a share of the tallest mountains.
    pub relief: f32,
}

/// How far clockwise of the north-west headland a bearing lies, in [0, 2π).
fn round_from_headland(a: f64) -> f64 {
    (a - LAND_FROM).rem_euclid(TAU)
}

/// The coast at bearing `a` from the cove's centre; past the arc's ends, the end's.
pub fn coast(a: f64) -> Coast {
    let along = round_from_headland(a);
    let along = if along <= LAND_SPAN {
        along
    } else if along - LAND_SPAN < TAU - along {
        LAND_SPAN
    } else {
        0.0
    };
    let at = |i: usize| round_from_headland(deg(COAST[i].0));
    let mut i = 0;
    while i + 2 < COAST.len() && at(i + 1) <= along {
        i += 1;
    }
    let (a0, a1) = (at(i), at(i + 1));
    let t = ((along - a0) / (a1 - a0)).clamp(0.0, 1.0);
    let t = t * t * (3.0 - 2.0 * t);
    let v: [f64; 4] =
        std::array::from_fn(|k| COAST[i].1[k] + (COAST[i + 1].1[k] - COAST[i].1[k]) * t);
    Coast {
        radius: v[0],
        cliff_height: v[1] as f32,
        cliff: v[2] as f32,
        relief: v[3] as f32,
    }
}

/// How far inland a world point lies from the cove's shore (m, negative out at sea), before
/// the shore's own noise, and the coast there.
pub fn inland(x: f64, z: f64) -> (f64, Coast) {
    let r = x.hypot(z);
    let a = azimuth(x, z);
    let c = coast(a);
    let along = round_from_headland(a);
    let outside = if along <= LAND_SPAN {
        0.0
    } else {
        (along - LAND_SPAN).min(TAU - along)
    };
    (r - c.radius - outside * r * HEADLAND_TAPER, c)
}

/// The ship's speed round its ellipse (m/s, about two knots).
pub const SPEED: f64 = 1.03;

/// The ship's round: an ellipse about `centre` (m, east and north) with semi-axes `axes` (m,
/// east-west and north-south), starting at `phase`, going round anticlockwise as seen from
/// above for `sense` 1 (the land arc mostly to port) or clockwise for -1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Round {
    pub centre: (f64, f64),
    pub axes: (f64, f64),
    pub phase: f64,
    pub sense: f64,
}

impl Round {
    /// Where the ship is at `time`, in world metres (x, z).
    pub fn position(&self, time: f64) -> (f64, f64) {
        let omega = SPEED / (0.5 * (self.axes.0 + self.axes.1));
        let phase = self.phase + self.sense * omega * time;
        let (s, c) = phase.sin_cos();
        (
            self.centre.0 + self.axes.0 * c,
            self.centre.1 + self.axes.1 * s,
        )
    }

    /// The ship's heading at `time`: along its round.
    pub fn heading(&self, time: f64) -> f64 {
        let (a, b) = (self.position(time - 0.5), self.position(time + 0.5));
        azimuth(b.0 - a.0, b.1 - a.1)
    }
}

/// The sea and the ship's course on one run: the ship's round; three waves, each a
/// wavevector (radians a metre, east and north: it travels along it) and an angular speed
/// (radians a second), with their weights and overall height (m); the wind over the sea (m/s,
/// east, up and north) that spray and foam drift on, and its strength (m/s); and how many of
/// 256 whitecap chances break where a crest is steep enough.
///
/// The first two waves are the wind sea, the third the ocean swell, rolling in from the open
/// sea whatever the wind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sea {
    pub round: Round,
    pub waves: [(f32, f32, f32); 3],
    pub weights: [f32; 3],
    pub height: f32,
    pub wind: [f32; 3],
    pub strength: f32,
    pub cap_share: u32,
    /// About how often a king wave rolls in (s); never, for an infinite gap.
    pub king_every: f32,
}

impl Default for Sea {
    fn default() -> Self {
        TODAY
    }
}

/// The sea every run had before the wind and course varied: the reference for
/// `SKYFALL_WIND=default` and for tests that need a fixed sea.
pub const TODAY: Sea = Sea {
    round: Round {
        centre: (0.0, -50.0),
        axes: (380.0, 230.0),
        phase: 0.6,
        sense: 1.0,
    },
    waves: [(0.11, 0.093, 0.9), (-0.071, 0.137, 1.3), (0.19, -0.05, 0.7)],
    weights: [1.0, 0.6, 0.4],
    height: 1.1,
    wind: [3.0, 0.0, 1.5],
    strength: 3.354,
    cap_share: 160,
    king_every: f32::INFINITY,
};

/// Per-run variety: the wind's strength runs from `WIND_RANGE.0` to `.1` m/s, weighted
/// towards the gentle end by this power of a uniform draw; the wind sea's height goes with
/// the strength to `WIND_SEA_POWER` (clamped to `WIND_SEA_HEIGHT`), and its waves lengthen
/// with it (clamped to `WIND_SEA_LENGTH`). The ocean swell comes from a bearing between
/// `SWELL_FROM` (degrees, all open sea), `SWELL_LENGTH` metres long, `SWELL_HEIGHT` metres high.
const WIND_RANGE: (f32, f32) = (2.0, 10.0);
const WIND_WEIGHTING: f32 = 1.8;
const WIND_SEA_POWER: f32 = 1.2;
const WIND_SEA_HEIGHT: (f32, f32) = (0.4, 2.4);
const WIND_SEA_LENGTH: (f32, f32) = (0.77, 1.7);
const SWELL_FROM: (f32, f32) = (140.0, 290.0);
const SWELL_LENGTH: (f32, f32) = (50.0, 120.0);
const SWELL_HEIGHT: (f32, f32) = (0.25, 0.9);
/// The waves' angular speed as a share of deep water's, `sqrt(g k)`: the sea's own pace.
const WAVE_PACE: f32 = 0.76;
/// The round: its centre within this many metres of the cove's usual one, its semi-axes in
/// these ranges (m): always well off the shore, and never so far from it that an ocean strike
/// finds no room between ship and shore (it wants 650 to 1550 m of water along its bearing).
const ROUND_SHIFT: f64 = 60.0;
const ROUND_AXES_X: (f64, f64) = (320.0, 400.0);
const ROUND_AXES_Z: (f64, f64) = (190.0, 245.0);
/// Whitecaps: none to speak of below the first strength, today's share by the second, and
/// more on to every chance at the last pair's top.
const CAPS_FROM: (f32, f32) = (2.2, 4.0);
const CAPS_MORE: (f32, f32) = (6.0, 10.0);
/// King waves: about every `KING_EVERY.0` seconds in light air, every `.1` in a fresh
/// breeze.
const KING_EVERY: (f32, f32) = (300.0, 120.0);

/// A small, seeded draw for the sea: SplitMix64, as the cove's facing.
struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, (lo, hi): (f64, f64)) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

impl Sea {
    /// The sea and course for the run with `seed`.
    pub fn for_run(seed: u64) -> Sea {
        let mut draw = Draw(seed ^ 0x5749_4e44);
        let f = |(lo, hi): (f32, f32)| (f64::from(lo), f64::from(hi));
        let strength = (f64::from(WIND_RANGE.0)
            + f64::from(WIND_RANGE.1 - WIND_RANGE.0) * draw.unit().powf(f64::from(WIND_WEIGHTING)))
            as f32;
        let bearing = draw.range((0.0, TAU)) as f32;
        // The ocean swell, from the open sea.
        let from = draw.range(f(SWELL_FROM)).to_radians() as f32;
        let k = std::f32::consts::TAU / draw.range(f(SWELL_LENGTH)) as f32;
        let swell_height = draw.range(f(SWELL_HEIGHT)) as f32;
        let (fs, fc) = from.sin_cos();
        // The round.
        let shift = ROUND_SHIFT * draw.unit().sqrt();
        let turn = draw.range((0.0, TAU));
        let round = Round {
            centre: (
                TODAY.round.centre.0 + shift * turn.sin(),
                TODAY.round.centre.1 + shift * turn.cos(),
            ),
            axes: (draw.range(ROUND_AXES_X), draw.range(ROUND_AXES_Z)),
            phase: draw.range((0.0, TAU)),
            sense: if draw.unit() < 0.5 { 1.0 } else { -1.0 },
        };
        Sea {
            round,
            waves: [
                TODAY.waves[0],
                TODAY.waves[1],
                (-fs * k, -fc * k, WAVE_PACE * (9.81 * k).sqrt()),
            ],
            weights: [
                TODAY.weights[0],
                TODAY.weights[1],
                swell_height / TODAY.height,
            ],
            ..TODAY
        }
        .with_wind(bearing, strength)
    }

    /// The sea for this run: [`TODAY`]'s with `SKYFALL_WIND=default`, the run's own
    /// otherwise; `SKYFALL_WIND=bearing,strength` (degrees the wind blows towards, m/s) sets
    /// the run's wind and its wind sea, keeping its swell and course.
    pub fn chosen(seed: u64) -> Sea {
        match std::env::var("SKYFALL_WIND").ok().as_deref() {
            Some("default") => TODAY,
            Some(spec) => {
                let mut parts = spec.split(',').filter_map(|p| p.trim().parse::<f32>().ok());
                match (parts.next(), parts.next()) {
                    (Some(bearing), Some(strength)) => {
                        Sea::for_run(seed).with_wind(bearing.to_radians(), strength)
                    }
                    _ => {
                        eprintln!("SKYFALL_WIND wants bearing,strength or default");
                        Sea::for_run(seed)
                    }
                }
            }
            None => Sea::for_run(seed),
        }
    }

    /// This sea with the wind blowing towards `bearing` (radians) at `strength` (m/s), and the
    /// wind sea and whitecaps that go with it; the swell and the round kept.
    pub fn with_wind(self, bearing: f32, strength: f32) -> Sea {
        // The wind sea: today's two wind waves, turned with the wind, longer and higher with
        // its strength.
        let strength = strength.clamp(WIND_RANGE.0, WIND_RANGE.1);
        let (ws, wc) = bearing.sin_cos();
        let base = TODAY.wind[0].atan2(TODAY.wind[2]);
        let (ts, tc) = (bearing - base).sin_cos();
        let ratio = strength / TODAY.strength;
        let lengthen = ratio.sqrt().clamp(WIND_SEA_LENGTH.0, WIND_SEA_LENGTH.1);
        let higher = ratio
            .powf(WIND_SEA_POWER)
            .clamp(WIND_SEA_HEIGHT.0, WIND_SEA_HEIGHT.1);
        let wind_wave = |(kx, kz, speed): (f32, f32, f32)| {
            let (kx, kz) = (
                (kx * tc + kz * ts) / lengthen,
                (kz * tc - kx * ts) / lengthen,
            );
            (kx, kz, speed / lengthen.sqrt())
        };
        let ease = |(e0, e1): (f32, f32), x: f32| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let caps = TODAY.cap_share as f32 * ease(CAPS_FROM, strength)
            + (256.0 - TODAY.cap_share as f32) * ease(CAPS_MORE, strength);
        Sea {
            waves: [
                wind_wave(TODAY.waves[0]),
                wind_wave(TODAY.waves[1]),
                self.waves[2],
            ],
            weights: [
                TODAY.weights[0] * higher,
                TODAY.weights[1] * higher,
                self.weights[2],
            ],
            wind: [strength * ws, 0.0, strength * wc],
            strength,
            cap_share: (caps.round() as u32).min(256),
            king_every: {
                let t = ((strength - WIND_RANGE.0) / (WIND_RANGE.1 - WIND_RANGE.0)).clamp(0.0, 1.0);
                KING_EVERY.0 + (KING_EVERY.1 - KING_EVERY.0) * t
            },
            ..self
        }
    }

    /// Where the ship is at `time`.
    pub fn ship_position(&self, time: f64) -> (f64, f64) {
        self.round.position(time)
    }

    /// The ship's heading at `time`.
    pub fn ship_heading(&self, time: f64) -> f64 {
        self.round.heading(time)
    }

    /// The sea's height in metres at a world point and time: the waves the sea grid draws, in
    /// full precision.
    pub fn height_at(&self, x: f64, z: f64, time: f64) -> f32 {
        self.waves
            .iter()
            .zip(self.weights)
            .map(|(&(kx, kz, speed), weight)| {
                let phase = x * f64::from(kx) + z * f64::from(kz) - time * f64::from(speed);
                weight * phase.rem_euclid(TAU).sin() as f32
            })
            .sum::<f32>()
            * self.height
    }

    /// The sea's height at (x, z) and its slope east and north, by central differences over a
    /// metre: the waves are tens of metres long.
    pub fn slope_at(&self, x: f64, z: f64, time: f64) -> (f32, f32, f32) {
        let h = self.height_at(x, z, time);
        let gx = self.height_at(x + 0.5, z, time) - self.height_at(x - 0.5, z, time);
        let gz = self.height_at(x, z + 0.5, time) - self.height_at(x, z - 0.5, time);
        (h, gx, gz)
    }
}

/// The eye rests towards the land: a world azimuth easing slowly between the north-north-west
/// and the east-north-east, over the cliffs and the mountains behind them, its right-hand
/// side reaching the beaches.
const REST_CENTRE: f64 = deg(35.0);
const REST_SWING: f64 = deg(40.0);
const REST_PERIOD: f64 = 290.0;

/// Where the eye rests at `time`, as a world azimuth.
pub fn rest_azimuth(time: f64) -> f32 {
    (REST_CENTRE + REST_SWING * (time / REST_PERIOD * TAU).sin()) as f32
}

/// On runs whose cove faces the low sun, the land behind the eastern beaches lies low: a
/// coastal plain between these bearings (degrees), full between the inner two and easing
/// out to the outer two, with the mountains either side.
const PLAIN: [f64; 4] = [58.0, 74.0, 112.0, 128.0];

/// How much of the coastal plain is at bearing `a` (world azimuth from the cove's centre):
/// 0 outside it, 1 across its middle.
pub fn plain_share(a: f64) -> f32 {
    let d = a.rem_euclid(TAU);
    let ease = |e0: f64, e1: f64, x: f64| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let (p0, p1, p2, p3) = (deg(PLAIN[0]), deg(PLAIN[1]), deg(PLAIN[2]), deg(PLAIN[3]));
    (ease(p0, p1, d) * (1.0 - ease(p2, p3, d))) as f32
}

/// Whether bearing `a` (world azimuth) looks from the cove out to open sea.
pub fn seaward(a: f64) -> bool {
    round_from_headland(a) > LAND_SPAN
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compass_puts_cliffs_north_beaches_east_and_open_sea_south() {
        let at = |d: f64| coast(deg(d));
        assert!(at(0.0).cliff > 0.99 && at(0.0).cliff_height > 120.0);
        assert!(at(310.0).cliff > 0.99 && at(310.0).cliff_height < at(0.0).cliff_height);
        assert!(at(65.0).cliff > 0.6);
        assert!(at(95.0).cliff < 0.01 && at(95.0).cliff_height < 1.0);
        for d in [140.0, 180.0, 240.0, 290.0] {
            assert!(seaward(deg(d)), "{d}");
        }
        for d in [305.0, 0.0, 60.0, 95.0, 125.0] {
            assert!(!seaward(deg(d)), "{d}");
        }
        // Land along the arc, sea past its ends far out.
        let point = |d: f64, r: f64| {
            let (s, c) = deg(d).sin_cos();
            inland(s * r, c * r).0
        };
        assert!(point(0.0, 2500.0) > 0.0 && point(0.0, 1000.0) < 0.0);
        assert!(point(200.0, 15_000.0) < 0.0 && point(250.0, 15_000.0) < 0.0);
        // A headland narrows out to sea.
        assert!(point(298.0, 3000.0) > 0.0 && point(285.0, 3000.0) < 0.0);
    }

    /// The nearest and farthest shore from `round` over one trip round it, sampled `samples`
    /// times, with the eye's rest checked to be over land; asserts the ship's speed.
    fn shore_span(round: &Round, samples: u32, step: f64) -> (f64, f64) {
        let (mut nearest, mut farthest) = (f64::MAX, 0.0f64);
        let mut last = round.position(0.0);
        let trip = TAU * 0.5 * (round.axes.0 + round.axes.1) / SPEED;
        for k in 1..=samples {
            let t = trip * f64::from(k) / f64::from(samples);
            let (x, z) = round.position(t);
            let speed = (x - last.0).hypot(z - last.1) / (trip / f64::from(samples));
            assert!((0.5..1.6).contains(&speed), "{speed} m/s");
            last = (x, z);
            // The nearest shore, along every bearing round the land arc.
            let shore = (0..=190)
                .map(|d| {
                    let a = LAND_FROM + deg(f64::from(d));
                    let (s, c) = a.sin_cos();
                    let mut r = 0.0;
                    while inland(x + s * r, z + c * r).0 < 0.0 && r < 20_000.0 {
                        r += step;
                    }
                    r
                })
                .fold(f64::MAX, f64::min);
            nearest = nearest.min(shore);
            farthest = farthest.max(shore);
            let rest = f64::from(rest_azimuth(t));
            assert!(!seaward(rest), "rest {}", rest.to_degrees());
        }
        (nearest, farthest)
    }

    #[test]
    fn the_ship_rounds_the_cove_slowly_and_the_eye_rests_on_the_land() {
        let (nearest, farthest) = shore_span(&TODAY.round, 2000, 10.0);
        assert!(
            nearest >= 820.0 && farthest <= 1460.0,
            "{nearest} {farthest}"
        );
    }

    /// `cargo test --release --lib sea_probe -- --ignored --nocapture`: each seed's wind, wind
    /// sea, swell and round, for picking sheets.
    #[test]
    #[ignore]
    fn sea_probe() {
        for seed in 0..60u64 {
            let s = Sea::for_run(seed);
            let bearing = |kx: f32, kz: f32| kx.atan2(kz).to_degrees().rem_euclid(360.0);
            let (kx, kz, _) = s.waves[2];
            eprintln!(
                "SEA {seed}: wind {:.1} m/s towards {:.0}; wind sea x{:.2}, {:.0} m; swell from {:.0}, {:.0} m long, {:.2} m; caps {}; round sense {}",
                s.strength,
                bearing(s.wind[0], s.wind[2]),
                s.weights[0] / TODAY.weights[0],
                std::f32::consts::TAU / s.waves[0].0.hypot(s.waves[0].1),
                bearing(-kx, -kz),
                std::f32::consts::TAU / kx.hypot(kz),
                s.weights[2] * s.height,
                s.cap_share,
                s.round.sense
            );
        }
    }

    #[test]
    fn every_runs_round_keeps_well_off_the_shore() {
        let (mut worst, mut senses) = (f64::MAX, [0usize; 2]);
        for seed in 0..48u64 {
            let round = Sea::for_run(seed).round;
            senses[usize::from(round.sense > 0.0)] += 1;
            let (nearest, farthest) = shore_span(&round, 120, 20.0);
            assert!(
                nearest >= 750.0 && farthest <= 1550.0,
                "seed {seed}: {nearest} {farthest} {round:?}"
            );
            worst = worst.min(nearest);
        }
        eprintln!(
            "ROUNDS nearest shore {worst:.0} m; anticlockwise {} clockwise {}",
            senses[1], senses[0]
        );
        assert!(senses[0] > 10 && senses[1] > 10, "{senses:?}");
    }

    #[test]
    fn the_runs_winds_are_mostly_gentle_and_sometimes_fresh_and_today_is_reachable() {
        let seas: Vec<Sea> = (0..400u64).map(Sea::for_run).collect();
        let share = |lo: f32, hi: f32| {
            seas.iter()
                .filter(|s| (lo..hi).contains(&s.strength))
                .count() as f32
                / seas.len() as f32
        };
        let (gentle, fresh) = (share(2.0, 5.0), share(8.0, 10.01));
        eprintln!("WINDS gentle {gentle:.2} fresh {fresh:.2}");
        assert!(
            gentle > 0.5 && fresh > 0.05 && fresh < 0.25,
            "{gentle} {fresh}"
        );
        for sea in &seas {
            // The wind sea runs with the wind; the swell comes in from the open sea.
            let wind = sea.wind[0].atan2(sea.wind[2]);
            let mean = |w: (f32, f32, f32)| w.0.atan2(w.1);
            let wind_sea = mean(sea.waves[0]).sin() + mean(sea.waves[1]).sin();
            let wind_sea = wind_sea.atan2(mean(sea.waves[0]).cos() + mean(sea.waves[1]).cos());
            let today_off = {
                let t = TODAY.wind[0].atan2(TODAY.wind[2]);
                let m = (mean(TODAY.waves[0]).sin() + mean(TODAY.waves[1]).sin())
                    .atan2(mean(TODAY.waves[0]).cos() + mean(TODAY.waves[1]).cos());
                m - t
            };
            let off = (wind_sea - wind - today_off).rem_euclid(std::f32::consts::TAU);
            assert!(off.min(std::f32::consts::TAU - off) < 1e-3, "{sea:?}");
            let from = f64::from((-sea.waves[2].0).atan2(-sea.waves[2].1));
            assert!(seaward(from), "swell from {}", from.to_degrees());
            assert!(sea.cap_share <= 256);
        }
        // Calm runs break almost nothing; fresh ones more than today.
        let calm = TODAY.with_wind(1.0, 2.0);
        let fresh = TODAY.with_wind(1.0, 10.0);
        assert!(
            calm.cap_share < 10 && fresh.cap_share > TODAY.cap_share,
            "{calm:?} {fresh:?}"
        );
        assert!(calm.weights[0] < TODAY.weights[0] && fresh.weights[0] > TODAY.weights[0]);
    }
}
