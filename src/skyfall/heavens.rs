//! The real sky over the scene: the catalogue's stars where they stand for an observer at an
//! instant, turning with the hours, among fainter stars thickest along the Milky Way, and the
//! sun's compass bearing as it sets (or rises) that day. Positions come from
//! [`crate::celestial`]; this turns them into the scene's [`Star`]s.
//!
//! The scene's clock runs from `start` (Unix seconds). Live runs start at the real time and
//! place; headless runs and tests at a fixed reference, so frames stay reproducible.

use std::f32::consts::{PI, TAU};

use crate::celestial::{
    Equatorial, Observer,
    coords::Horizontal,
    coords::to_horizontal,
    galaxy::{brightness, galactic},
    moon::{moon, topocentric},
    planets::{PLANETS, planet},
    stars::{Horizon, STAR_COUNT, places, star, tint, unit},
    sun::sun,
    time::{julian_day, local_sidereal, parse_iso8601},
};

use super::{noise::Rng, sky::Star};

/// The reference sky for headless runs and tests: Sydney, at local midnight on the evening of
/// 2026-12-18 (13:00 UTC).
pub const REFERENCE: (Observer, &str) = (
    Observer {
        latitude: -33.87,
        longitude: 151.21,
    },
    "2026-12-18T13:00:00Z",
);

/// The showcase reel's sky (`SKYFALL_SHOWCASE=1`), from the reference place: local
/// midnight on 2027-07-12, the Milky Way's core overhead, and the moon, two-thirds lit,
/// 48 degrees from the Cross with both 23 degrees up in the south-west: the closest the
/// two come, dark and both well up, in the year from the reference (`moon_and_cross_probe`).
pub const SHOWCASE_TIME: &str = "2027-07-12T14:00:00Z";

/// Whether this run plays the showcase reel.
pub fn showcase_on() -> bool {
    std::env::var_os("SKYFALL_SHOWCASE").is_some_and(|v| v == "1")
}

/// Whether this run plays the sun reel (`SKYFALL_SHOWCASE=sun`): a dawn or gloaming cove
/// facing the low sun, which the eye's own resting swing brings into view about 20 s in.
pub fn sun_reel_on() -> bool {
    std::env::var_os("SKYFALL_SHOWCASE").is_some_and(|v| v == "sun")
}

/// The moon reel's sky (`SKYFALL_SHOWCASE=moon`), from the reference place: 21:45 on
/// Christmas Eve 2026, the moon full and rising, 10 degrees up at bearing 47, over the eye's
/// resting swing, so its glade lies on the water ahead now and then without the eye being
/// turned to it (`moon_reel_probe`).
pub const MOON_REEL_TIME: &str = "2026-12-24T10:45:00Z";

/// Whether this run plays the moon reel: see [`MOON_REEL_TIME`].
pub fn moon_reel_on() -> bool {
    std::env::var_os("SKYFALL_SHOWCASE").is_some_and(|v| v == "moon")
}

/// Where and when the sky is, for a run: `SKYFALL_TIME` (an ISO 8601 UTC time) and
/// `--location` win; otherwise live runs take the time now and the system time zone's place,
/// and headless runs keep the [`REFERENCE`] (None), so their frames are reproducible.
pub fn sky_for(location: Option<Observer>, headless: bool) -> Option<(Observer, f64)> {
    let time = std::env::var("SKYFALL_TIME").ok().and_then(|text| {
        let time = parse_iso8601(&text);
        if time.is_none() {
            eprintln!("SKYFALL_TIME wants an ISO 8601 time such as 2026-12-18T13:00:00Z");
        }
        time
    });
    // The reel keeps its own night, from the reference place unless told otherwise.
    if showcase_on() {
        let start = time.or_else(|| parse_iso8601(SHOWCASE_TIME));
        return start.map(|start| (location.unwrap_or(REFERENCE.0), start));
    }
    if headless && location.is_none() && time.is_none() {
        return None;
    }
    let observer = location
        .or_else(|| {
            (!headless)
                .then(crate::celestial::observer_from_system)
                .flatten()
        })
        .unwrap_or(REFERENCE.0);
    let start = time
        .or_else(|| (!headless).then(now))
        .unwrap_or_else(|| parse_iso8601(REFERENCE.1).expect("a valid reference time"));
    Some((observer, start))
}

/// The moon as the scene draws it: where it stands, how much of it is lit, and which way its
/// bright limb faces on the sky, as a unit vector (right, up) about its centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoonSky {
    /// Compass bearing in radians, -pi to pi, as the stars'.
    pub azimuth: f32,
    pub tan_el: f32,
    /// The illuminated fraction, 0 (new) to 1 (full).
    pub illuminated: f32,
    pub limb: [f32; 2],
}

/// The moon from `observer` at `unix` seconds, if its centre is up (or less than a degree
/// down, so its disc sets whole). Its bright limb faces the sun: the sun's direction, taken
/// along the sky at the moon and laid on the local right and up there.
pub fn moon_sky(observer: Observer, unix: f64) -> Option<MoonSky> {
    let jd = julian_day(unix);
    let lst = local_sidereal(jd, observer.longitude);
    let the_sun = sun(jd);
    let the_moon = moon(jd, &the_sun);
    let seen = topocentric(
        to_horizontal(the_moon.place, lst, observer.latitude),
        the_moon.distance,
    );
    if !(-1.0..80.0).contains(&seen.altitude) {
        return None;
    }
    let towards = |h: Horizontal| {
        let (alt, az) = (h.altitude.to_radians(), h.azimuth.to_radians());
        [alt.cos() * az.sin(), alt.cos() * az.cos(), alt.sin()]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let m = towards(seen);
    let s = towards(to_horizontal(the_sun.place, lst, observer.latitude));
    let along = dot(s, m);
    let t = [
        s[0] - along * m[0],
        s[1] - along * m[1],
        s[2] - along * m[2],
    ];
    let (alt, az) = (seen.altitude.to_radians(), seen.azimuth.to_radians());
    let right = [az.cos(), -az.sin(), 0.0];
    let up = [-alt.sin() * az.sin(), -alt.sin() * az.cos(), alt.cos()];
    let (x, y) = (dot(t, right), dot(t, up));
    let n = x.hypot(y);
    let limb = if n > 1e-9 {
        [(x / n) as f32, (y / n) as f32]
    } else {
        [0.0, 1.0]
    };
    Some(MoonSky {
        azimuth: ((az + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            - std::f64::consts::PI) as f32,
        tan_el: alt.tan() as f32,
        illuminated: the_moon.illuminated as f32,
        limb,
    })
}

/// Unix seconds now.
fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Fainter stars than the catalogue's, scattered over the sphere, thickest along the band.
const FAINT: usize = 19_000;
/// How often the moon is worked out again, in scene seconds: it crosses its own width
/// in about an hour.
const MOON_REFRESH: f64 = 2.0;
/// How often the stars' places are worked out again, in scene seconds: they turn a
/// tenth of a pixel a second.
const REFRESH: f64 = 0.5;
/// Compass sectors the stars are sorted into, so a frame visits only those in view.
const SECTORS: usize = 64;
/// Slack around a view's reach in azimuth, radians: a star turns about 0.002 degrees
/// between sortings.
const SECTOR_SLACK: f32 = 0.02;
/// Stars between the horizon and this tangent of elevation (about 72 degrees).
const MAX_TAN_EL: f32 = 3.0;
/// sRGB values a star adds at full twinkle: magnitude 5.5 to -1.5, and the faint field's.
const VALUE: (f32, f32) = (8.0, 46.0);
const FAINT_VALUE: (f32, f32) = (5.0, 12.0);
/// Stars brighter than this magnitude are drawn as small crosses.
const CROSS_MAGNITUDE: f32 = 2.0;
/// Stars brighter than this (about twenty: Sirius, Canopus, the Pointers, Acrux and the
/// rest) are small soft points instead, with these sRGB values from magnitude 1.5 to
/// -1.5: a little over the old field's brightest (46), and well under the night's object
/// cap. They twinkle a quarter as deep, so they never strobe.
const GLOW_MAGNITUDE: f32 = 1.5;
const GLOW_VALUE: (f32, f32) = (52.0, 72.0);
const GLOW_TWINKLE: f32 = 0.25;
/// How much of a star's blackbody hue shows: the eye sees star colours faintly.
const HUE: f32 = 0.45;
const TWINKLE_PERIOD: (f32, f32) = (4.0, 11.0);
const TWINKLE_DEPTH: (f32, f32) = (0.10, 0.40);

/// A star's (or planet's) sRGB value at full twinkle, and whether it is drawn as a cross or a
/// soft point, by its magnitude.
fn by_magnitude(magnitude: f32) -> (f32, bool, bool) {
    if magnitude < GLOW_MAGNITUDE {
        let up = ((GLOW_MAGNITUDE - magnitude) / 3.0).clamp(0.0, 1.0);
        (
            GLOW_VALUE.0 + (GLOW_VALUE.1 - GLOW_VALUE.0) * up,
            false,
            true,
        )
    } else {
        let bright = ((5.5 - magnitude) / 7.0).clamp(0.0, 1.0).powf(1.1);
        let value = VALUE.0 + (VALUE.1 - VALUE.0) * bright;
        (value, magnitude < CROSS_MAGNITUDE, false)
    }
}

/// One star's look, fixed for the run.
#[derive(Clone, Copy, Debug)]
struct Look {
    colour: [f32; 3],
    cross: bool,
    glow: bool,
    period: f32,
    phase: f32,
    depth: f32,
}

pub struct Heavens {
    observer: Observer,
    /// Unix seconds at scene time 0.
    start: f64,
    /// Every star's place at `places_jd` as a unit vector: the catalogue, then the faint.
    places: Box<[[f32; 3]]>,
    /// The faint stars' J2000 places, precessed with the catalogue's.
    faint: Box<[Equatorial]>,
    looks: Box<[Look]>,
    places_jd: f64,
    /// When the planets' places were last worked out, as a Julian day.
    planets_jd: f64,
    moon: Option<MoonSky>,
    /// The scene time the moon was last worked out at.
    moon_time: f64,
    refreshed: Option<f64>,
    /// Every star, one per place: those not up have a negative `tan_el`.
    pub stars: Vec<Star>,
    /// The next place to work out again.
    cursor: usize,
    /// The stars that are up, by compass sector: sector `s` is
    /// `order[starts[s]..starts[s + 1]]`, sorted again once every star has been worked out.
    order: Box<[u32]>,
    starts: [u32; SECTORS + 1],
    since_sort: usize,
    /// The turn from equatorial to galactic axes, and from the observer's east, north
    /// and up to galactic axes as last worked out.
    equatorial_galactic: [[f32; 3]; 3],
    galactic: [[f32; 3]; 3],
    /// The compass bearing of the cove's north, radians: the turn every bearing handed
    /// out is taken back by, and its sine and cosine. Zero leaves the compass as it is.
    cove_turn: f32,
    turn_sin_cos: (f32, f32),
}

impl Heavens {
    pub fn new(seed: u64, observer: Observer, start: f64) -> Self {
        let mut rng = Rng::new(seed ^ 0x4845_4156);
        let mut looks = Vec::with_capacity(STAR_COUNT + FAINT);
        let twinkle = |rng: &mut Rng| {
            (
                rng.range(TWINKLE_PERIOD.0, TWINKLE_PERIOD.1),
                rng.range(0.0, TAU),
                rng.range(TWINKLE_DEPTH.0, TWINKLE_DEPTH.1),
            )
        };
        for i in 0..STAR_COUNT {
            let s = star(i);
            let (value, cross, glow) = by_magnitude(s.magnitude);
            let hue = tint(s.colour).map(|c| 1.0 - HUE + HUE * c);
            let top = hue.iter().fold(0.0f32, |a, &b| a.max(b));
            let (period, phase, depth) = twinkle(&mut rng);
            looks.push(Look {
                colour: hue.map(|c| c / top * value),
                cross,
                glow,
                period,
                phase,
                depth: if glow { depth * GLOW_TWINKLE } else { depth },
            });
        }
        let mut faint = Vec::with_capacity(FAINT);
        while faint.len() < FAINT {
            // Uniform on the sphere, kept more often near the galactic plane.
            let ra = rng.range(0.0, 360.0);
            let dec = rng.range(-1.0, 1.0).asin().to_degrees();
            let place = Equatorial {
                ra: f64::from(ra),
                dec: f64::from(dec),
            };
            let band = brightness(galactic(place));
            if rng.unit() > 0.3 + 0.7 * band {
                continue;
            }
            let value = FAINT_VALUE.0 + (FAINT_VALUE.1 - FAINT_VALUE.0) * rng.unit();
            let warmth = rng.range(-1.0, 1.0);
            let (period, phase, depth) = twinkle(&mut rng);
            looks.push(Look {
                colour: [1.0 + 0.10 * warmth, 1.0, 1.0 - 0.12 * warmth].map(|t| t * value),
                cross: false,
                glow: false,
                period,
                phase,
                depth,
            });
            faint.push(place);
        }
        // The planets, after the faint stars: tinted, and steady, as planets shine. Their
        // brightness is the start's: it changes over weeks.
        let jd = julian_day(start);
        for p in PLANETS {
            let (value, cross, glow) = by_magnitude(planet(p, jd).magnitude as f32);
            looks.push(Look {
                colour: p.tint().map(|c| c * value),
                cross,
                glow,
                period: TWINKLE_PERIOD.0,
                phase: 0.0,
                depth: 0.0,
            });
        }
        let mut heavens = Self {
            observer,
            start,
            places: vec![[0.0; 3]; STAR_COUNT + FAINT + PLANETS.len()].into_boxed_slice(),
            faint: faint.into_boxed_slice(),
            looks: looks.into_boxed_slice(),
            places_jd: f64::NAN,
            planets_jd: f64::NAN,
            moon: None,
            moon_time: f64::NAN,
            refreshed: None,
            stars: Vec::new(),
            cursor: 0,
            order: vec![0; STAR_COUNT + FAINT + PLANETS.len()].into_boxed_slice(),
            starts: [0; SECTORS + 1],
            since_sort: 0,
            equatorial_galactic: super::milkyway::equatorial_to_galactic(),
            galactic: [[0.0; 3]; 3],
            cove_turn: 0.0,
            turn_sin_cos: (0.0, 1.0),
        };
        heavens.stars = heavens
            .looks
            .iter()
            .map(|look| Star {
                layer: 1,
                azimuth: 0.0,
                sin_az: 0.0,
                cos_az: 1.0,
                tan_el: -1.0,
                colour: look.colour,
                cross: look.cross,
                glow: look.glow,
                period: look.period,
                phase: look.phase,
                depth: look.depth,
            })
            .collect();
        heavens.update(0.0);
        heavens
    }

    /// The reference sky of [`REFERENCE`].
    pub fn reference(seed: u64) -> Self {
        let start = parse_iso8601(REFERENCE.1).expect("a valid reference time");
        Self::new(seed, REFERENCE.0, start)
    }

    /// The catalogue's stars, in its order: the figures' lines join these.
    pub fn catalogue(&self) -> &[Star] {
        &self.stars[..STAR_COUNT]
    }

    /// The moon, if it is up, as last worked out.
    pub fn moon(&self) -> Option<MoonSky> {
        self.moon
    }

    /// The turn from the observer's east, north and up to galactic axes, as rows.
    pub fn to_galactic(&self) -> [[f32; 3]; 3] {
        self.galactic
    }

    /// The most stars ever above the horizon at once.
    pub fn capacity(&self) -> usize {
        self.places.len()
    }

    pub fn observer(&self) -> Observer {
        self.observer
    }

    /// Unix seconds at scene time 0.
    pub fn start(&self) -> f64 {
        self.start
    }

    /// Turns the cove against the compass: its north at compass bearing `turn` (radians).
    /// Every bearing is worked out again at the next [`Heavens::update`].
    pub fn set_cove_turn(&mut self, turn: f32) {
        self.cove_turn = turn;
        self.turn_sin_cos = turn.sin_cos();
        self.refreshed = None;
        self.moon_time = f64::NAN;
    }

    /// The compass bearing of the cove's north, radians.
    pub fn cove_turn(&self) -> f32 {
        self.cove_turn
    }

    /// A compass bearing as the cove sees it.
    fn to_cove(&self, azimuth: f32) -> f32 {
        if self.cove_turn == 0.0 {
            azimuth
        } else {
            super::camera::wrap_angle(azimuth - self.cove_turn)
        }
    }

    /// Brings the stars to scene time `time`. Each star is worked out again once every
    /// [`REFRESH`] seconds, a share of them each call in proportion to the time passed, so
    /// no frame pays for them all. Allocates nothing.
    pub fn update(&mut self, time: f64) {
        if self.moon_time.is_nan() || (time - self.moon_time).abs() >= MOON_REFRESH {
            self.moon = moon_sky(self.observer, self.start + time).map(|m| MoonSky {
                azimuth: self.to_cove(m.azimuth),
                ..m
            });
            self.moon_time = time;
        }
        let n = self.places.len();
        let due = match self.refreshed {
            None => n,
            Some(at) if (time - at).abs() >= REFRESH => n,
            Some(at) => ((time - at).abs() / REFRESH * n as f64) as usize,
        };
        if due == 0 {
            return;
        }
        self.refreshed = Some(time);
        let jd = julian_day(self.start + time);
        // Precession moves a star about 0.004 degrees a day.
        if self.places_jd.is_nan() || (self.places_jd - jd).abs() >= 1.0 {
            let (catalogue, faint) = self.places.split_at_mut(STAR_COUNT);
            places(
                jd,
                catalogue.try_into().expect("one place per catalogued star"),
            );
            let angles = crate::celestial::coords::precession_angles(jd);
            for (v, &place) in faint.iter_mut().zip(self.faint.iter()) {
                *v = unit(crate::celestial::coords::precess(place, angles));
            }
            self.places_jd = jd;
        }
        // The planets move up to a degree and a half a day: worked out again each hour.
        if self.planets_jd.is_nan() || (self.planets_jd - jd).abs() >= 1.0 / 24.0 {
            let base = STAR_COUNT + FAINT;
            for (k, &p) in PLANETS.iter().enumerate() {
                self.places[base + k] = unit(planet(p, jd).place);
            }
            self.planets_jd = jd;
        }
        let horizon = Horizon::new(
            local_sidereal(jd, self.observer.longitude),
            self.observer.latitude,
        );
        // East, north and up to galactic: the horizon's turn undone (its columns are the
        // equatorial axes seen from here), then the galactic turn.
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|e| horizon.turn(e));
        let m = self.equatorial_galactic;
        self.galactic = std::array::from_fn(|r| {
            std::array::from_fn(|c| (0..3).map(|k| m[r][k] * axes[k][c]).sum())
        });
        // In the cove's frame: its east and north are the compass's turned by the cove.
        if self.cove_turn != 0.0 {
            let (s, c) = self.turn_sin_cos;
            for row in &mut self.galactic {
                let (e, n) = (row[0], row[1]);
                row[0] = e * c - n * s;
                row[1] = e * s + n * c;
            }
        }
        for _ in 0..due {
            let i = self.cursor;
            self.cursor = (self.cursor + 1) % n;
            let [east, north, up] = horizon.turn(self.places[i]);
            let (east, north) = if self.cove_turn == 0.0 {
                (east, north)
            } else {
                let (s, c) = self.turn_sin_cos;
                (east * c - north * s, north * c + east * s)
            };
            let flat = (east * east + north * north).sqrt();
            let slot = &mut self.stars[i];
            if up <= 0.0 || flat < 1e-4 || up > MAX_TAN_EL * flat {
                // Below the horizon or near the zenith: not drawn.
                slot.tan_el = -1.0;
                continue;
            }
            slot.azimuth = east.atan2(north);
            slot.sin_az = east / flat;
            slot.cos_az = north / flat;
            slot.tan_el = up / flat;
        }
        self.since_sort += due;
        if self.since_sort >= n {
            self.sort();
            self.since_sort = 0;
        }
    }

    /// The compass sector of an azimuth in radians, -pi to pi.
    fn sector(azimuth: f32) -> usize {
        (((azimuth + PI) / TAU * SECTORS as f32) as usize).min(SECTORS - 1)
    }

    /// Sorts the stars that are up into their sectors. Allocates nothing.
    fn sort(&mut self) {
        self.starts = [0; SECTORS + 1];
        for star in self.stars.iter().filter(|s| s.tan_el >= 0.0) {
            self.starts[Self::sector(star.azimuth) + 1] += 1;
        }
        for s in 0..SECTORS {
            self.starts[s + 1] += self.starts[s];
        }
        let mut next = self.starts;
        for (i, star) in self.stars.iter().enumerate() {
            if star.tan_el >= 0.0 {
                let slot = &mut next[Self::sector(star.azimuth)];
                self.order[*slot as usize] = i as u32;
                *slot += 1;
            }
        }
    }

    /// The stars up within `reach` radians of compass bearing `yaw`, as last sorted, and any
    /// that set since (which the drawing passes over).
    pub fn visible(&self, yaw: f32, reach: f32) -> impl Iterator<Item = &Star> {
        let width = TAU / SECTORS as f32;
        let (first, count) = if reach + SECTOR_SLACK >= PI {
            (0, SECTORS)
        } else {
            let lo = ((yaw - reach - SECTOR_SLACK + PI) / width).floor() as i64;
            let hi = ((yaw + reach + SECTOR_SLACK + PI) / width).floor() as i64;
            (lo, ((hi - lo + 1) as usize).min(SECTORS))
        };
        (0..count).flat_map(move |k| {
            let s = (first + k as i64).rem_euclid(SECTORS as i64) as usize;
            self.order[self.starts[s] as usize..self.starts[s + 1] as usize]
                .iter()
                .map(|&i| &self.stars[i as usize])
        })
    }

    /// How many stars are up, as last worked out.
    pub fn up(&self) -> usize {
        self.stars.iter().filter(|s| s.tan_el > 0.0).count()
    }

    /// The sun's bearing in the cove's frame, radians, as it sets on the day of scene time
    /// 0, or as it rises when `rising`; None where it neither rises nor sets that day.
    pub fn sun_azimuth(&self, rising: bool) -> Option<f32> {
        sun_crossing(self.observer, self.start, rising).map(|a| self.to_cove(a))
    }
}

/// The sun's altitude, degrees, for an observer at Unix second `unix`.
fn sun_altitude(observer: Observer, unix: f64) -> (f64, f64) {
    let jd = julian_day(unix);
    let h = to_horizontal(
        sun(jd).place,
        local_sidereal(jd, observer.longitude),
        observer.latitude,
    );
    (h.altitude, h.azimuth)
}

/// Where the sun crosses the horizon (its upper limb, with refraction: -0.833 degrees) on the
/// local solar day of `unix`: setting after local noon, or rising before it.
fn sun_crossing(observer: Observer, unix: f64, rising: bool) -> Option<f32> {
    const HORIZON: f64 = -0.833;
    // Local mean noon of the day: longitude moves it four minutes a degree.
    let shift = observer.longitude * 240.0;
    let noon = ((unix + shift) / 86_400.0).floor() * 86_400.0 + 43_200.0 - shift;
    let step = if rising { -600.0 } else { 600.0 };
    let above = |t: f64| sun_altitude(observer, t).0 > HORIZON;
    let mut t = noon;
    for _ in 0..(13 * 6) {
        let next = t + step;
        if above(t) && !above(next) {
            // Halve the ten minutes down to a second.
            let (mut lit, mut dark) = (t, next);
            for _ in 0..10 {
                let mid = 0.5 * (lit + dark);
                if above(mid) {
                    lit = mid;
                } else {
                    dark = mid;
                }
            }
            return Some(sun_altitude(observer, lit).1.to_radians() as f32);
        }
        t = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reference_sky_has_its_stars_up_and_turning() {
        let mut heavens = Heavens::reference(1);
        let up = heavens.up();
        // About half the sphere is above the horizon, less the zenith cap left out.
        assert!(
            up > (STAR_COUNT + FAINT) / 3 && up < (STAR_COUNT + FAINT) * 2 / 3,
            "{up}"
        );
        assert!(
            heavens
                .stars
                .iter()
                .all(|s| s.tan_el == -1.0 || (s.tan_el > 0.0 && s.tan_el <= MAX_TAN_EL))
        );
        // An hour on, the sky has turned about 15 degrees: Sirius has moved.
        let sirius = |h: &Heavens| {
            let s = h
                .stars
                .iter()
                .find(|s| s.tan_el > 0.0 && s.glow && s.colour.iter().sum::<f32>() > 3.0 * 66.0)
                .copied();
            s.map(|s| (s.azimuth, s.tan_el))
        };
        let before = sirius(&heavens).expect("Sirius is up at midnight in December");
        heavens.update(3600.0);
        let after = sirius(&heavens).expect("and an hour later");
        assert!(
            (after.0 - before.0).abs() > 0.05 || (after.1 - before.1).abs() > 0.05,
            "{before:?} {after:?}"
        );
        let capacity = heavens.stars.capacity();
        heavens.update(7200.0);
        assert_eq!(heavens.stars.capacity(), capacity, "no reallocation");
    }

    /// `cargo test --release --lib refresh_cost_probe -- --ignored --nocapture`: what keeping
    /// the stars' places up to date costs a 60 Hz frame, on one thread.
    #[test]
    #[ignore]
    fn refresh_cost_probe() {
        let mut heavens = Heavens::reference(1);
        let mut times = Vec::new();
        for i in 1..=400 {
            let started = std::time::Instant::now();
            heavens.update(f64::from(i) / 60.0);
            times.push(started.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "REFRESH median {:.3} ms p90 {:.3} ms max {:.3} ms, {} stars up of {}",
            times[times.len() / 2],
            times[times.len() * 9 / 10],
            times[times.len() - 1],
            heavens.up(),
            heavens.capacity()
        );
    }

    #[test]
    fn the_planets_stand_where_the_ephemeris_puts_them_and_hold_steady() {
        // Every ninth night for a year from the reference midnight, at 20:30, midnight and
        // 04:30, so each planet, the fast ones and the evening and morning ones too, is checked
        // up in several places.
        let mut heavens = Heavens::reference(1);
        let mut seen = [0usize; PLANETS.len()];
        let times = (0..365).step_by(9).flat_map(|night| {
            [-3.5f64, 0.0, 4.5].map(|hours| f64::from(night) * 86_400.0 + hours * 3600.0)
        });
        for time in times {
            heavens.update(time);
            let jd = julian_day(heavens.start + time);
            let lst = local_sidereal(jd, heavens.observer.longitude);
            for (k, &p) in PLANETS.iter().enumerate() {
                let i = STAR_COUNT + FAINT + k;
                let (s, look) = (heavens.stars[i], heavens.looks[i]);
                assert_eq!(look.depth, 0.0, "{p:?} twinkles");
                // The spherical formulae, apart from the drawing's turn of unit vectors.
                let h = to_horizontal(planet(p, jd).place, lst, heavens.observer.latitude);
                if !(0.5..70.0).contains(&h.altitude) {
                    assert!(h.altitude > -0.5 || s.tan_el < 0.0, "{p:?} below but drawn");
                    continue;
                }
                seen[k] += 1;
                let alt = f64::from(s.tan_el.atan().to_degrees());
                let az = f64::from(s.azimuth.to_degrees());
                assert!(
                    (alt - h.altitude).abs() < 0.05,
                    "{p:?}: {alt} up, not {}",
                    h.altitude
                );
                let off = (az - h.azimuth + 540.0).rem_euclid(360.0) - 180.0;
                assert!(off.abs() < 0.1, "{p:?}: bearing {az}, not {}", h.azimuth);
            }
        }
        assert!(seen.iter().all(|&n| n >= 3), "planets seen up: {seen:?}");
    }

    /// `cargo test --release --lib moon_and_cross_probe -- --ignored --nocapture`: dark hours
    /// of the year from the reference when the moon and Acrux are both up and close.
    #[test]
    #[ignore]
    fn moon_and_cross_probe() {
        let start = parse_iso8601(REFERENCE.1).expect("a valid reference time");
        let acrux = (0..STAR_COUNT)
            .find(|&i| star(i).hr == 4730)
            .expect("in the table");
        let observer = REFERENCE.0;
        let mut best = Vec::new();
        for hour in 0..24 * 365 {
            let unix = start + f64::from(hour) * 3600.0;
            let jd = julian_day(unix);
            let lst = local_sidereal(jd, observer.longitude);
            let the_sun = to_horizontal(sun(jd).place, lst, observer.latitude);
            if the_sun.altitude > -12.0 {
                continue;
            }
            let Some(m) = moon_sky(observer, unix) else {
                continue;
            };
            let cross = to_horizontal(star(acrux).place, lst, observer.latitude);
            let moon_alt = m.tan_el.atan().to_degrees();
            if moon_alt < 12.0 || cross.altitude < 12.0 {
                continue;
            }
            let v = |alt: f64, az: f64| {
                let (a, z) = (alt.to_radians(), az.to_radians());
                [a.cos() * z.sin(), a.cos() * z.cos(), a.sin()]
            };
            let p = v(f64::from(moon_alt), f64::from(m.azimuth.to_degrees()));
            let q = v(cross.altitude, cross.azimuth);
            let apart = (p[0] * q[0] + p[1] * q[1] + p[2] * q[2])
                .acos()
                .to_degrees();
            best.push((
                apart,
                hour,
                moon_alt,
                m.azimuth.to_degrees(),
                m.illuminated,
                cross,
            ));
        }
        best.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (apart, hour, alt, az, lit, cross) in best.iter().take(12) {
            eprintln!(
                "CROSS {apart:.1} apart at +{hour} h: moon {alt:.1} up at {:.1}, lit {lit:.2}; Acrux {:.1} up at {:.1}",
                az.rem_euclid(360.0),
                cross.altitude,
                cross.azimuth
            );
        }
    }

    /// `cargo test --release --lib moon_reel_probe -- --ignored --nocapture`: dark hours of
    /// the year from the reference when a bright moon stands low over the eye's resting swing
    /// (cove bearings 15 to 55 degrees, 6 to 16 up, at least 85% lit), best first: nearest
    /// bearing 35, 10 up, full.
    #[test]
    #[ignore]
    fn moon_reel_probe() {
        let start = parse_iso8601(REFERENCE.1).expect("a valid reference time");
        let observer = REFERENCE.0;
        let mut best = Vec::new();
        for step in 0..24 * 4 * 365 {
            let unix = start + f64::from(step) * 900.0;
            let jd = julian_day(unix);
            let lst = local_sidereal(jd, observer.longitude);
            if to_horizontal(sun(jd).place, lst, observer.latitude).altitude > -15.0 {
                continue;
            }
            let Some(m) = moon_sky(observer, unix) else {
                continue;
            };
            let (alt, az) = (
                m.tan_el.atan().to_degrees(),
                m.azimuth.to_degrees().rem_euclid(360.0),
            );
            if !(6.0..=16.0).contains(&alt) || !(15.0..=55.0).contains(&az) || m.illuminated < 0.85
            {
                continue;
            }
            let score = ((az - 35.0) / 20.0).powi(2)
                + ((alt - 10.0) / 5.0).powi(2)
                + ((1.0 - m.illuminated) / 0.15).powi(2);
            best.push((score, step, alt, az, m.illuminated));
        }
        best.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (score, step, alt, az, lit) in best.iter().take(12) {
            eprintln!(
                "MOONREEL {score:.2} at +{:.2} h: alt {alt:.1} az {az:.1} lit {lit:.3}",
                f64::from(*step) / 4.0
            );
        }
    }

    /// `cargo test --release --lib moon_phase_probe -- --ignored --nocapture`: for each phase
    /// (full, half, crescent), the first dark hour in the 60 days from the reference with the
    /// moon that lit, 5 to 20 degrees up at any bearing; and the first dark hour with the
    /// moon down. Lines `PHASE name unix bearing elevation` for render-m510a.sh.
    #[test]
    #[ignore]
    fn moon_phase_probe() {
        let start = parse_iso8601(REFERENCE.1).expect("a valid reference time");
        let observer = REFERENCE.0;
        let bands = [
            ("full", 0.95, 1.0),
            ("half", 0.4, 0.6),
            ("crescent", 0.1, 0.3),
        ];
        let mut found = [false; 4];
        for step in 0..24 * 4 * 60 {
            let unix = start + f64::from(step) * 900.0;
            let jd = julian_day(unix);
            let lst = local_sidereal(jd, observer.longitude);
            if to_horizontal(sun(jd).place, lst, observer.latitude).altitude > -15.0 {
                continue;
            }
            let Some(m) = moon_sky(observer, unix) else {
                if !found[3] {
                    found[3] = true;
                    println!("PHASE down {unix:.0} 35 4");
                }
                continue;
            };
            let (alt, az) = (
                m.tan_el.atan().to_degrees(),
                m.azimuth.to_degrees().rem_euclid(360.0),
            );
            if !(5.0..=20.0).contains(&alt) {
                continue;
            }
            for (i, (name, lo, hi)) in bands.iter().enumerate() {
                if !found[i] && (*lo..=*hi).contains(&m.illuminated) {
                    found[i] = true;
                    println!(
                        "PHASE {name} {unix:.0} {az:.1} {:.1} lit {:.3} alt {alt:.1}",
                        (alt - 4.0).max(2.0),
                        m.illuminated
                    );
                }
            }
        }
        assert!(found.iter().all(|&f| f), "found {found:?}");
    }

    /// `cargo test --release --lib moon_probe -- --ignored --nocapture`: where the moon
    /// stands from the reference place, evenings for a month from the reference.
    #[test]
    #[ignore]
    fn moon_probe() {
        let start = parse_iso8601(REFERENCE.1).expect("a valid reference time");
        for night in 0..30 {
            for hours in [-3.0f64, -1.0, 0.0] {
                let unix = start + f64::from(night) * 86_400.0 + hours * 3600.0;
                if let Some(m) = moon_sky(REFERENCE.0, unix) {
                    eprintln!(
                        "MOON night {night} {hours:+} h: alt {:.1} az {:.1} lit {:.2} limb {:?}",
                        m.tan_el.atan().to_degrees(),
                        m.azimuth.to_degrees().rem_euclid(360.0),
                        m.illuminated,
                        m.limb
                    );
                }
            }
        }
    }

    #[test]
    fn the_moons_bright_limb_faces_where_meeus_puts_it() {
        // Meeus: the bright limb's position angle chi (48.5) is from north through east; less
        // the parallactic angle q (14.1), it is from the zenith. Facing the moon with the
        // zenith up, east is to the left, so the limb points (right, up) = (-sin, cos).
        let observer = REFERENCE.0;
        let start = parse_iso8601(REFERENCE.1).expect("a valid reference time");
        let mut checked = 0;
        for hour in (0..24 * 30).step_by(7) {
            let unix = start + f64::from(hour) * 3600.0;
            let Some(seen) = moon_sky(observer, unix) else {
                continue;
            };
            if seen.tan_el < 0.1 || !(0.03..0.97).contains(&seen.illuminated) {
                continue;
            }
            let jd = julian_day(unix);
            let the_moon = moon(jd, &sun(jd));
            let lst = local_sidereal(jd, observer.longitude);
            let h = (lst - the_moon.place.ra).to_radians();
            let (phi, dec) = (
                observer.latitude.to_radians(),
                the_moon.place.dec.to_radians(),
            );
            let q = h.sin().atan2(phi.tan() * dec.cos() - dec.sin() * h.cos());
            let a = the_moon.bright_limb.to_radians() - q;
            let want = [-a.sin() as f32, a.cos() as f32];
            let got = seen.limb;
            let off = (got[0] * want[1] - got[1] * want[0])
                .atan2(got[0] * want[0] + got[1] * want[1])
                .to_degrees();
            assert!(off.abs() < 3.0, "{hour} h: limb {got:?}, Meeus {want:?}");
            checked += 1;
        }
        assert!(checked > 20, "only {checked} moons checked");
    }

    #[test]
    fn the_turn_to_galactic_axes_agrees_with_the_galactic_formulae() {
        // Each star's drawn direction, turned to galactic axes, against its J2000 place through
        // the spherical formulae (precession since 2000 moves it about 0.3 degrees).
        let heavens = Heavens::reference(1);
        let turn = heavens.to_galactic();
        let mut checked = 0;
        for i in (0..STAR_COUNT)
            .filter(|&i| heavens.stars[i].tan_el > 0.1)
            .take(300)
        {
            let s = heavens.stars[i];
            let el = s.tan_el.atan();
            let d = [s.sin_az * el.cos(), s.cos_az * el.cos(), el.sin()];
            let g = turn.map(|r| r[0] * d[0] + r[1] * d[1] + r[2] * d[2]);
            let want = galactic(star(i).place);
            let (l, b) = (want.l.to_radians(), want.b.to_radians());
            let w = [b.cos() * l.cos(), b.cos() * l.sin(), b.sin()];
            let cos = (0..3).map(|k| f64::from(g[k]) * w[k]).sum::<f64>();
            let apart = cos.clamp(-1.0, 1.0).acos().to_degrees();
            assert!(apart < 0.6, "star {i}: {apart} degrees from {want:?}");
            checked += 1;
        }
        assert_eq!(checked, 300);
    }

    #[test]
    fn turning_the_cove_turns_every_bearing_in_the_sky_together() {
        let start = parse_iso8601("2027-07-12T10:00:00Z").expect("a valid time");
        let compass = Heavens::new(1, REFERENCE.0, start);
        let mut turned = Heavens::new(1, REFERENCE.0, start);
        let turn = 1.9f32;
        turned.set_cove_turn(turn);
        turned.update(0.0);
        let off = |a: f32, b: f32| super::super::camera::wrap_angle(a - b).abs();
        // Each star: its bearing less the turn, its height as it was.
        let mut up = 0;
        for (c, t) in compass.stars.iter().zip(&turned.stars) {
            assert_eq!(c.tan_el > 0.0, t.tan_el > 0.0);
            if c.tan_el <= 0.0 {
                continue;
            }
            up += 1;
            assert!(
                off(t.azimuth, c.azimuth - turn) < 1e-4,
                "{} {}",
                c.azimuth,
                t.azimuth
            );
            assert!((t.tan_el - c.tan_el).abs() < 1e-4);
            assert!((t.sin_az - (c.azimuth - turn).sin()).abs() < 1e-4);
        }
        assert!(up > 1000, "{up}");
        // The moon, which is up then, and the sun's setting and rising.
        let (cm, tm) = (compass.moon().expect("up"), turned.moon().expect("up"));
        assert!(off(tm.azimuth, cm.azimuth - turn) < 1e-5 && tm.tan_el == cm.tan_el);
        for rising in [false, true] {
            let (c, t) = (
                compass.sun_azimuth(rising).expect("it sets and rises"),
                turned.sun_azimuth(rising).expect("it sets and rises"),
            );
            assert!(off(t, c - turn) < 1e-5, "{c} {t}");
        }
        // The galactic turn takes a cove direction to the same galactic one as the compass
        // direction it is.
        let (gc, gt) = (compass.to_galactic(), turned.to_galactic());
        for a in [0.3f32, 2.0, -1.2] {
            let v = |az: f32| [az.sin() * 0.8, az.cos() * 0.8, 0.6];
            let apply = |m: [[f32; 3]; 3], v: [f32; 3]| {
                m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
            };
            let (p, q) = (apply(gc, v(a)), apply(gt, v(a - turn)));
            assert!(
                p.iter().zip(q).all(|(p, q)| (p - q).abs() < 1e-5),
                "{p:?} {q:?}"
            );
        }
        // No turn leaves the compass exactly as it was.
        let mut zero = Heavens::new(1, REFERENCE.0, start);
        zero.set_cove_turn(0.0);
        zero.update(0.0);
        assert!(
            zero.stars
                .iter()
                .zip(&compass.stars)
                .all(|(a, b)| a.azimuth == b.azimuth)
        );
        assert_eq!(zero.to_galactic(), compass.to_galactic());
    }

    #[test]
    fn the_reference_sky_puts_the_southern_cross_where_it_stands() {
        // Worked out apart from this code (a Python script with Meeus 12.4 and 13.5, from J2000
        // places, without precession): at the reference instant Acrux stands 20.4 degrees up at
        // bearing 153.7, Sirius 59.7 up at 62.6. Precession since 2000 moves them about 0.3.
        let heavens = Heavens::reference(1);
        let find = |hr: u16| {
            let i = (0..STAR_COUNT)
                .find(|&i| star(i).hr == hr)
                .expect("in the table");
            heavens.stars[i]
        };
        for (hr, altitude, azimuth) in [(4730, 20.4f32, 153.7f32), (2491, 59.7, 62.6)] {
            let s = find(hr);
            let got_alt = s.tan_el.atan().to_degrees();
            let got_az = s.azimuth.to_degrees().rem_euclid(360.0);
            assert!((got_alt - altitude).abs() < 0.5, "HR {hr}: {got_alt} up");
            assert!((got_az - azimuth).abs() < 0.6, "HR {hr}: bearing {got_az}");
        }
        // Acrux is bright enough to glow; Gacrux, the Cross's head, is a cross.
        assert!(find(4730).glow && !find(4730).cross);
        assert!(find(4763).cross && !find(4763).glow);
        // About twenty stars glow, all of them catalogue stars.
        let glowing = heavens.looks[..STAR_COUNT]
            .iter()
            .filter(|l| l.glow)
            .count();
        assert!((18..=24).contains(&glowing), "{glowing}");
        assert!(
            heavens.looks[STAR_COUNT..STAR_COUNT + FAINT]
                .iter()
                .all(|l| !l.glow)
        );
    }

    #[test]
    fn the_faint_field_crowds_the_milky_way() {
        let heavens = Heavens::reference(3);
        let (mut near, mut far) = (0, 0);
        for place in heavens.faint.iter() {
            let b = galactic(*place).b.abs();
            if b < 10.0 {
                near += 1;
            } else if b > 30.0 {
                far += 1;
            }
        }
        // Uniform, |b| < 10 holds 17% of the sphere and |b| > 30 holds 50%.
        let (near, far) = (near as f32 / FAINT as f32, far as f32 / FAINT as f32);
        assert!(near > 0.25 && far < 0.45, "{near} {far}");
    }

    #[test]
    fn the_sun_sets_south_of_west_in_a_sydney_summer() {
        let heavens = Heavens::reference(1);
        // In December at 34 degrees south the sun sets about 28 degrees south of west and
        // rises as far south of east.
        let set = heavens.sun_azimuth(false).expect("it sets").to_degrees();
        let rise = heavens.sun_azimuth(true).expect("it rises").to_degrees();
        assert!((235.0..250.0).contains(&set), "{set}");
        assert!((110.0..125.0).contains(&rise), "{rise}");
        // Midwinter in Tromso: no sunrise at all.
        let polar = Heavens::new(
            1,
            Observer {
                latitude: 69.65,
                longitude: 18.96,
            },
            parse_iso8601("2026-12-18T12:00:00Z").unwrap(),
        );
        assert_eq!(polar.sun_azimuth(false), None);
    }
}
