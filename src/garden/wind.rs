//! Wind for the garden's plants, from the smoothed weather: a steady lean downwind that grows
//! with the wind, a slow sway at each plant's own pace, and gusts that travel downwind across
//! the clearing as broad bands. Everything is a smooth function of place and time, so nothing
//! jumps from frame to frame; a calm day is almost still.

use std::f64::consts::TAU;

use super::weather::Reading;

/// The wind (km/h) at which a plant sways its full `reach`.
const FULL_WIND: f32 = 45.0;
/// Gusts this far above the mean wind (km/h) push a plant a further full `reach`.
const FULL_GUST: f32 = 25.0;
/// Gust bands: their length along the wind, metres, and how fast they cross the ground for
/// each km/h of wind, m/s. Far slower than the air: the eye follows a ripple, not a flicker.
const GUST_LENGTH: f64 = 35.0;
const GUST_PACE: f64 = 0.06;
/// The fastest a plant's own sway may be, Hz: grass. Trees and fronds are slower.
pub const MAX_SWAY_HZ: f32 = 0.35;

#[derive(Clone, Copy, Debug)]
pub struct Wind {
    /// The way the wind blows, a unit vector (east, north).
    towards: [f32; 2],
    /// The mean wind and the gusts above it, each over its full measure: 0 is still.
    strength: f32,
    gusts: f32,
    /// How fast gust bands cross the ground, m/s.
    pace: f64,
    /// Seconds, the garden's own clock.
    time: f64,
}

impl Wind {
    pub fn new(reading: &Reading, time: f64) -> Self {
        let [east, north] = reading.wind_from;
        let mean = reading.wind_kmh.max(0.0);
        Self {
            towards: [-east, -north],
            strength: (mean / FULL_WIND).min(2.0),
            gusts: ((reading.gust_kmh - mean).max(0.0) / FULL_GUST).min(1.5),
            pace: GUST_PACE * f64::from(mean.max(4.0)),
            time,
        }
    }

    /// No wind at all: everything stands where it grows.
    pub fn still() -> Self {
        Self {
            towards: [1.0, 0.0],
            strength: 0.0,
            gusts: 0.0,
            pace: 0.0,
            time: 0.0,
        }
    }

    /// How strong the gust is at (x, z) now, 0..=1: broad bands travelling downwind.
    pub fn gust_at(&self, x: f32, z: f32) -> f32 {
        let along = f64::from(x * self.towards[0] + z * self.towards[1]);
        let band = |length: f64, offset: f64| {
            let phase = (along - self.pace * self.time) / length + offset;
            (0.5 + 0.5 * (TAU * phase).sin()) as f32
        };
        // A long band, broken by a shorter one moving with it: gusts come and go unevenly.
        let long = band(GUST_LENGTH, 0.0);
        let short = band(GUST_LENGTH * 0.37, 0.31);
        long * long * long * (0.55 + 0.45 * short)
    }

    /// How fast (east, north, m/s) the air carries something light, like a mote of pollen,
    /// at (x, z): the mean wind and the gust there.
    pub fn drift(&self, x: f32, z: f32) -> [f32; 2] {
        let speed = 0.6 * self.strength + 0.5 * self.gusts * self.gust_at(x, z);
        [self.towards[0] * speed, self.towards[1] * speed]
    }

    /// How far (east, north, metres) the wind moves a point at (x, z) that sways `reach`
    /// metres in a full wind, at its own pace `hz` and `phase`.
    pub fn sway(&self, x: f32, z: f32, reach: f32, hz: f32, phase: f32) -> [f32; 2] {
        let s = self.strength;
        let hz = hz.min(MAX_SWAY_HZ);
        let t = TAU * f64::from(hz) * self.time + f64::from(phase);
        let swing = (t.sin() + 0.35 * (1.73 * t + 1.1).sin()) as f32;
        let across = (0.8 * t + 2.3).sin() as f32;
        // The lean keeps growing with the wind; the swing about it stops growing at 1.2.
        let along = 0.3 * s * s + 0.25 * s.min(1.2) * swing + 0.6 * self.gusts * self.gust_at(x, z);
        let side = 0.08 * s * across;
        let [e, n] = self.towards;
        [
            reach * (along * e - side * n),
            reach * (along * n + side * e),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wind(kmh: f32, gust: f32, from_deg: f32, time: f64) -> Wind {
        let (east, north) = from_deg.to_radians().sin_cos();
        let reading = Reading {
            wind_kmh: kmh,
            gust_kmh: gust,
            wind_from: [east, north],
            ..Reading::default()
        };
        Wind::new(&reading, time)
    }

    fn length(v: [f32; 2]) -> f32 {
        v[0].hypot(v[1])
    }

    #[test]
    fn a_calm_day_is_almost_still_and_a_gale_moves_things() {
        let mut calm = 0.0f32;
        let mut strong = 0.0f32;
        for k in 0..600 {
            let t = f64::from(k) * 0.1;
            calm = calm.max(length(
                wind(2.0, 3.0, 270.0, t).sway(3.0, 4.0, 1.0, 0.3, 0.7),
            ));
            strong = strong.max(length(
                wind(45.0, 70.0, 270.0, t).sway(3.0, 4.0, 1.0, 0.3, 0.7),
            ));
        }
        assert!(calm < 0.03, "calm moves {calm} of its reach");
        assert!(strong > 0.6, "a gale moves only {strong} of its reach");
    }

    #[test]
    fn things_lean_downwind() {
        // Wind from the west (270) blows east.
        let mut east = 0.0;
        for k in 0..300 {
            let w = wind(45.0, 45.0, 270.0, f64::from(k) * 0.1);
            east += w.sway(0.0, 0.0, 1.0, 0.25, 0.0)[0];
        }
        assert!(east / 300.0 > 0.2, "{}", east / 300.0);
    }

    #[test]
    fn it_never_jumps_between_frames() {
        // At 30 frames a second, in a strong gusty wind, a plant moves a small part of its
        // reach from one frame to the next: motion, not flicker.
        let dt = 1.0 / 30.0;
        let mut worst = 0.0f32;
        for k in 0..3000 {
            let t = f64::from(k) * dt;
            for (x, z) in [(0.0, 0.0), (17.0, -9.0), (-40.0, 23.0)] {
                let a = wind(70.0, 110.0, 200.0, t).sway(x, z, 1.0, MAX_SWAY_HZ, 1.3);
                let b = wind(70.0, 110.0, 200.0, t + dt).sway(x, z, 1.0, MAX_SWAY_HZ, 1.3);
                worst = worst.max(length([b[0] - a[0], b[1] - a[1]]));
            }
        }
        assert!(worst < 0.06, "{worst} of its reach in a frame");
    }

    #[test]
    fn gusts_travel_downwind() {
        // Wind from the south (180) blows north: a gust's crest moves north over time.
        let crest = |t: f64| {
            let w = wind(45.0, 70.0, 180.0, t);
            (0..400)
                .map(|k| k as f32 * 0.25)
                .max_by(|a, b| w.gust_at(0.0, *a).total_cmp(&w.gust_at(0.0, *b)))
                .unwrap()
        };
        let (before, after) = (crest(0.0), crest(2.0));
        let moved = after - before;
        // About GUST_PACE * 45 = 2.7 m/s: some 5.4 m in 2 s.
        assert!((3.0..8.0).contains(&moved), "{before} -> {after}");
        for t in [0.0, 5.0, 11.0] {
            for x in [-30.0, 0.0, 30.0] {
                let g = wind(45.0, 70.0, 180.0, t).gust_at(x, 7.0);
                assert!((0.0..=1.0).contains(&g), "{g}");
            }
        }
    }
}
