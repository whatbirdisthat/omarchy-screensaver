//! King waves: now and then a short set of crests far bigger than the rest of the swell rolls
//! in from the open sea, lifts and rocks the ship as it passes, and breaks on the cliffs and
//! beaches with tall spray. Each is a long-crested set of one to three humps travelling across
//! the cove along the swell's way; nothing is worked out for one while none is running.

use super::{noise::Rng, world::Sea};

/// At most this many king waves under way at once.
pub const MAX_KINGS: usize = 3;
/// A crest's speed (m/s: a long swell's, about a 15 s period).
pub const KING_SPEED: f32 = 24.0;
/// Each hump's half-width (m, of its sech² profile): about the hull's length, so the ship
/// rises on it rather than straddling it, and wide enough for the 32 m grid that draws the
/// water out to the cliffs.
pub const KING_WIDTH: f32 = 70.0;
/// Between a set's crests (m), and how much lower each is than the one before.
pub const KING_GAP: f32 = 260.0;
const KING_SET_FALL: f32 = 0.75;
/// A wave's run, along its way, from where its leading crest starts out at sea (m behind the
/// ship) to where it ends (m past the ship, beyond the farthest shore); it fades in and out
/// over `KING_FADE` metres at each end.
const KING_START: f32 = 1600.0;
const KING_END: f32 = 2600.0;
const KING_FADE: f32 = 300.0;
/// Its height out at sea: this many times the run's highest crest of wind sea and swell
/// together, held between these (m), so it always stands out from the rest.
const KING_OVER: f32 = 1.6;
const KING_HEIGHT: (f32, f32) = (2.5, 4.5);
/// It comes along the swell's own bearing, give or take this (radians).
const KING_SPREAD: f32 = 0.3;
/// A set has one crest, two or three: these shares.
const KING_SETS: (f32, f32) = (0.45, 0.8);
/// Past this many widths from a crest, a hump adds under a two-thousandth of its height
/// (2 mm on the tallest).
const KING_REACH: f32 = 4.5;

/// One king wave, or a short set of them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct King {
    /// Where the leading crest is at `pass_time` (where the ship is then), and the way it
    /// travels (a unit vector, east and north).
    pub pass: (f64, f64),
    pub pass_time: f64,
    pub dir: (f32, f32),
    /// The leading crest's height out at sea (m), and how many crests the set has.
    pub height: f32,
    pub crests: u8,
}

/// sech²(u) and tanh(u), from one exponential: with e = exp(-2|u|), sech² = 4e / (1 + e)²
/// and |tanh| = (1 - e) / (1 + e).
#[inline(always)]
fn sech2_tanh(u: f32) -> (f32, f32) {
    let e = (-2.0 * u.abs()).exp();
    let inv = 1.0 / (1.0 + e);
    (4.0 * e * inv * inv, ((1.0 - e) * inv).copysign(u))
}

fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl King {
    /// How far the leading crest has come past `pass` along its way at `time` (m; negative
    /// before it reaches the ship).
    pub fn run(&self, time: f64) -> f32 {
        (f64::from(KING_SPEED) * (time - self.pass_time)) as f32
    }

    /// Whether it is under way at `time`.
    pub fn alive(&self, time: f64) -> bool {
        let r = self.run(time);
        r > -KING_START && r < KING_END + f32::from(self.crests) * KING_GAP
    }

    /// Its strength at `time`: fading in far out at sea and out beyond the last shore.
    fn fade(&self, time: f64) -> f32 {
        let r = self.run(time);
        ease((r + KING_START) / KING_FADE)
            * ease((KING_END + f32::from(self.crests) * KING_GAP - r) / KING_FADE)
    }

    /// How far ahead of the leading crest (x, z) lies at `time`, along the wave's way (m;
    /// negative behind it).
    pub fn ahead(&self, x: f64, z: f64, time: f64) -> f32 {
        let along = (x - self.pass.0) as f32 * self.dir.0 + (z - self.pass.1) as f32 * self.dir.1;
        along - self.run(time)
    }

    /// Crest `j`'s height out at sea (m).
    pub fn crest_height(&self, j: u8) -> f32 {
        self.height * KING_SET_FALL.powi(i32::from(j))
    }

    /// The sea's lift from the set at (x, z) at `time` (m), and its slope east and north.
    pub fn slope_at(&self, x: f64, z: f64, time: f64) -> (f32, f32, f32) {
        if !self.alive(time) {
            return (0.0, 0.0, 0.0);
        }
        let s = self.ahead(x, z, time);
        let behind_last = f32::from(self.crests.saturating_sub(1)) * KING_GAP;
        if s > KING_REACH * KING_WIDTH || s < -behind_last - KING_REACH * KING_WIDTH {
            return (0.0, 0.0, 0.0);
        }
        let (mut h, mut dh) = (0.0f32, 0.0f32);
        for j in 0..self.crests {
            let u = (s + f32::from(j) * KING_GAP) / KING_WIDTH;
            if u.abs() >= KING_REACH {
                continue;
            }
            let (sech2, tanh) = sech2_tanh(u);
            let a = self.crest_height(j);
            h += a * sech2;
            // d/ds sech²(u) = -2 sech² tanh / width.
            dh += -2.0 * a * sech2 * tanh / KING_WIDTH;
        }
        let fade = self.fade(time);
        (h * fade, dh * fade * self.dir.0, dh * fade * self.dir.1)
    }

    /// The sea's lift from the set at (x, z) at `time` (m): as [`King::slope_at`]'s first,
    /// without the slope.
    pub fn height_at(&self, x: f64, z: f64, time: f64) -> f32 {
        if !self.alive(time) {
            return 0.0;
        }
        let s = self.ahead(x, z, time);
        let behind_last = f32::from(self.crests.saturating_sub(1)) * KING_GAP;
        if s > KING_REACH * KING_WIDTH || s < -behind_last - KING_REACH * KING_WIDTH {
            return 0.0;
        }
        let mut h = 0.0f32;
        for j in 0..self.crests {
            let u = (s + f32::from(j) * KING_GAP) / KING_WIDTH;
            if u.abs() < KING_REACH {
                h += self.crest_height(j) * sech2_tanh(u).0;
            }
        }
        h * self.fade(time)
    }

    /// Crest `j`'s height at `time` where it stands, faded: what breaks on a shore.
    pub fn breaking(&self, j: u8, time: f64) -> f32 {
        self.crest_height(j) * self.fade(time)
    }

    /// Whether crest `j` reached (x, z) between `then` and `now`.
    pub fn reached(&self, j: u8, x: f64, z: f64, then: f64, now: f64) -> bool {
        let gap = f32::from(j) * KING_GAP;
        self.ahead(x, z, then) + gap > 0.0 && self.ahead(x, z, now) + gap <= 0.0
    }

    /// A point on crest `j` at `time`, `across` metres to the right of its way from the line
    /// through `pass`.
    pub fn crest_point(&self, j: u8, time: f64, across: f32) -> (f64, f64) {
        let along = self.run(time) - f32::from(j) * KING_GAP;
        let (dx, dz) = self.dir;
        (
            self.pass.0 + f64::from(along * dx + across * dz),
            self.pass.1 + f64::from(along * dz - across * dx),
        )
    }
}

/// The run's king waves: those under way, and when the next comes.
pub struct Kings {
    pub waves: [Option<King>; MAX_KINGS],
    next: f64,
    rng: Rng,
}

impl Kings {
    pub fn new(seed: u64) -> Self {
        Self {
            waves: [None; MAX_KINGS],
            next: f64::NAN,
            rng: Rng::new(seed ^ 0x4b49_4e47),
        }
    }

    /// The waves under way.
    pub fn iter(&self) -> impl Iterator<Item = &King> {
        self.waves.iter().flatten()
    }

    /// Lets the waves that have run their course go, and on `sea` sends the next when its
    /// time comes (if `scheduled`): about every `sea.king_every` seconds, the gaps varying.
    pub fn step(&mut self, now: f64, sea: &Sea, scheduled: bool) {
        for wave in &mut self.waves {
            if wave.is_some_and(|w| !w.alive(now)) {
                *wave = None;
            }
        }
        if !sea.king_every.is_finite() || !scheduled {
            return;
        }
        let every = f64::from(sea.king_every);
        if self.next.is_nan() {
            self.next = now + every * f64::from(self.rng.range(0.3, 1.0));
        }
        if now >= self.next {
            let from = swell_from(sea) + self.rng.range(-KING_SPREAD, KING_SPREAD);
            self.send(sea, now, from, f64::from(KING_START / KING_SPEED));
            self.next = now + every * f64::from(self.rng.range(0.6, 1.4));
        }
    }

    /// Sends a set from `from` (the bearing it comes from, radians) whose leading crest passes
    /// the ship `delay` seconds after `now`.
    pub fn send(&mut self, sea: &Sea, now: f64, from: f32, delay: f64) {
        let draw = self.rng.unit();
        let crests = if draw < KING_SETS.0 {
            1
        } else if draw < KING_SETS.1 {
            2
        } else {
            3
        };
        self.send_set(sea, now, from, delay, crests);
    }

    /// Sends a set of `crests` from `from` whose leading crest passes the ship `delay` seconds
    /// after `now` (before it, for a negative delay: the set is already on its way in).
    pub fn send_set(&mut self, sea: &Sea, now: f64, from: f32, delay: f64, crests: u8) {
        let pass_time = now + delay;
        let highest: f32 = sea.weights.iter().sum::<f32>() * sea.height;
        let (s, c) = from.sin_cos();
        let king = King {
            pass: sea.ship_position(pass_time),
            pass_time,
            dir: (-s, -c),
            height: (KING_OVER * highest).clamp(KING_HEIGHT.0, KING_HEIGHT.1),
            crests,
        };
        let slot = self
            .waves
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| {
                // The oldest makes way.
                (0..MAX_KINGS)
                    .min_by(|&a, &b| {
                        let t = |i: usize| self.waves[i].map_or(f64::MAX, |w| w.pass_time);
                        t(a).total_cmp(&t(b))
                    })
                    .unwrap_or(0)
            });
        self.waves[slot] = Some(king);
    }

    /// The sea's lift from every wave under way at (x, z), `time`, with its slope.
    pub fn slope_at(&self, x: f64, z: f64, time: f64) -> (f32, f32, f32) {
        self.iter().fold((0.0, 0.0, 0.0), |(h, gx, gz), w| {
            let (dh, dx, dz) = w.slope_at(x, z, time);
            (h + dh, gx + dx, gz + dz)
        })
    }
}

/// The bearing the run's ocean swell comes from (radians).
pub fn swell_from(sea: &Sea) -> f32 {
    let (kx, kz, _) = sea.waves[2];
    (-kx).atan2(-kz)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skyfall::world::{self, TODAY};

    #[test]
    fn a_king_wave_is_a_tall_hump_travelling_along_its_way_then_gone() {
        let mut kings = Kings::new(1);
        let sea = Sea::for_run(3);
        kings.send(&sea, 0.0, 200f32.to_radians(), 20.0);
        let king = *kings.iter().next().expect("sent");
        // It comes from the south-south-west, so it travels north-north-east.
        assert!(king.dir.1 > 0.9 && king.dir.0 > 0.0, "{king:?}");
        // At the pass time its leading crest stands where the ship is, at its full height.
        let (x, z) = sea.ship_position(20.0);
        let h = king.height_at(x, z, 20.0);
        assert!((h - king.height).abs() < 0.05 * king.height, "{h} {king:?}");
        // Bigger than the swell and wind sea can be together.
        let most_else: f32 = sea.weights.iter().sum::<f32>() * sea.height;
        assert!(
            king.height > 1.5 * most_else.min(2.0) && king.height >= 2.0,
            "{king:?} {most_else}"
        );
        // A crest width ahead it has fallen away; it moves on at its speed.
        let ahead = |d: f32| {
            king.height_at(
                x + f64::from(king.dir.0 * d),
                z + f64::from(king.dir.1 * d),
                20.0,
            )
        };
        assert!(ahead(3.0 * KING_WIDTH) < 0.02 * king.height);
        let later = king.height_at(
            x + f64::from(king.dir.0 * KING_SPEED * 10.0),
            z + f64::from(king.dir.1 * KING_SPEED * 10.0),
            30.0,
        );
        assert!((later - king.height).abs() < 0.05 * king.height, "{later}");
        // The slope is the height's derivative along its way.
        let (h0, gx, gz) = king.slope_at(x + 20.0, z + 30.0, 20.0);
        let step = 0.5;
        let hx = king.height_at(x + 20.0 + step, z + 30.0, 20.0)
            - king.height_at(x + 20.0 - step, z + 30.0, 20.0);
        let hz = king.height_at(x + 20.0, z + 30.0 + step, 20.0)
            - king.height_at(x + 20.0, z + 30.0 - step, 20.0);
        assert!(
            (gx - hx).abs() < 2e-3 && (gz - hz).abs() < 2e-3,
            "{h0} {gx} {hx} {gz} {hz}"
        );
        // Long after, it has run its course.
        kings.step(400.0, &sea, false);
        assert_eq!(kings.iter().count(), 0);
    }

    #[test]
    fn king_waves_come_every_few_minutes_more_often_when_rough_and_never_on_todays_sea() {
        let count = |sea: Sea, seed: u64| {
            let mut kings = Kings::new(seed);
            let mut passes: Vec<u64> = Vec::new();
            for k in 0..(3600 * 2) {
                let now = f64::from(k) * 0.5;
                kings.step(now, &sea, true);
                for wave in kings.iter() {
                    let key = wave.pass_time.to_bits();
                    if !passes.contains(&key) {
                        passes.push(key);
                    }
                }
            }
            passes.len()
        };
        let calm = TODAY.with_wind(1.0, 2.0);
        let fresh = TODAY.with_wind(1.0, 10.0);
        let (c, f) = (
            count(calm, 1) + count(calm, 2),
            count(fresh, 1) + count(fresh, 2),
        );
        eprintln!(
            "KINGS an hour: calm {:.1}, fresh {:.1}",
            c as f32 / 2.0,
            f as f32 / 2.0
        );
        // About one every five minutes in light air, every two in a fresh breeze.
        assert!((16..=32).contains(&c) && (40..=80).contains(&f), "{c} {f}");
        assert_eq!(count(world::TODAY, 1), 0);
    }
}
