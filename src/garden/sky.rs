//! The garden's time and light: the real sun from `celestial::sun` at the station, and the
//! palette its altitude sets, from night through nautical and civil twilight and golden hour
//! to day. Daylight is held to about skyfall's gloaming brightness (the user's D1); night
//! stays on the night rule.

use crate::celestial::{
    Horizontal,
    coords::to_horizontal,
    sun::sun,
    time::{julian_day, local_sidereal},
};
use crate::skyfall::palette::cap_luma;

/// Where the sun is, seen from (`lat`, `lon`) degrees at `unix` seconds UTC.
pub fn sun_position(unix: f64, lat: f64, lon: f64) -> Horizontal {
    let jd = julian_day(unix);
    to_horizontal(sun(jd).place, local_sidereal(jd, lon), lat)
}

/// `GARDEN_TIME=HH:MM`: a local time of day to start at, for dumps. `None` when unset; a value
/// that does not parse warns once and is ignored.
pub fn forced_time_from_env() -> Option<(u32, u32)> {
    let text = std::env::var("GARDEN_TIME").ok()?;
    let parsed = parse_hh_mm(&text);
    if parsed.is_none() {
        eprintln!("walled-garden: GARDEN_TIME {text:?} is not HH:MM; using the real time");
    }
    parsed
}

/// `GARDEN_DATE=YYYY-MM-DD`: a local date to start on, for dumps (the moon's phase, the
/// planets). `None` when unset; a value that does not parse warns once and is ignored.
pub fn forced_date_from_env() -> Option<(i64, u32, u32)> {
    let text = std::env::var("GARDEN_DATE").ok()?;
    let parsed = parse_date(&text);
    if parsed.is_none() {
        eprintln!("walled-garden: GARDEN_DATE {text:?} is not YYYY-MM-DD; using today");
    }
    parsed
}

pub fn parse_date(text: &str) -> Option<(i64, u32, u32)> {
    let mut parts = text.trim().splitn(3, '-');
    let year = parts.next()?.parse::<i64>().ok()?;
    let month = parts.next()?.parse::<u32>().ok()?;
    let day = parts.next()?.parse::<u32>().ok()?;
    let days = match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => return None,
    };
    ((1..=9999).contains(&year) && (1..=days).contains(&day)).then_some((year, month, day))
}

/// Unix seconds of local `hour`:`minute` on the local `date`.
pub fn local_at((year, month, day): (i64, u32, u32), hour: u32, minute: u32) -> f64 {
    let naive = crate::celestial::time::unix_from_civil(
        year,
        i64::from(month),
        i64::from(day),
        i64::from(hour),
        i64::from(minute),
        0.0,
    );
    let guess = naive - utc_offset(naive) as f64;
    // Across a daylight-saving change the offset differs at the target; correct once.
    naive - utc_offset(guess) as f64
}

/// The local time of day at `unix`, hours and minutes.
pub fn local_hh_mm(unix: f64) -> (u32, u32) {
    let local = (unix + utc_offset(unix) as f64).rem_euclid(86_400.0);
    ((local / 3600.0) as u32, (local / 60.0) as u32 % 60)
}

pub fn parse_hh_mm(text: &str) -> Option<(u32, u32)> {
    let (h, m) = text.trim().split_once(':')?;
    let (h, m) = (h.parse::<u32>().ok()?, m.parse::<u32>().ok()?);
    (h < 24 && m < 60).then_some((h, m))
}

/// The local time zone's offset from UTC at `unix`, in seconds east.
pub fn utc_offset(unix: f64) -> i64 {
    let now = unix as libc::time_t;
    // SAFETY: localtime_r only reads `now` and writes the `tm` it is given; both live here.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&now, &mut tm) }.is_null() {
        return 0;
    }
    tm.tm_gmtoff
}

/// Unix seconds of today's local `hour`:`minute`, today being the local date at `now`.
pub fn today_at(now: f64, hour: u32, minute: u32) -> f64 {
    let offset = utc_offset(now) as f64;
    let local = now + offset;
    let midnight = (local / 86_400.0).floor() * 86_400.0;
    let target = midnight + f64::from(hour * 3600 + minute * 60) - offset;
    // Across a daylight-saving change the offset differs at the target; correct once.
    target + (offset - utc_offset(target) as f64)
}

/// The light for one frame: every colour is sRGB in 0..=255.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    /// The sun's altitude and azimuth, degrees.
    pub altitude: f32,
    pub azimuth: f32,
    /// Towards the sun, in world axes (x east, y up, z north).
    pub towards_sun: [f32; 3],
    pub zenith: [f32; 3],
    pub horizon: [f32; 3],
    /// The glow round the sun's side of the sky, added on.
    pub glow: [f32; 3],
    /// Light on the ground from the sky, and from the sun on a face square to it.
    pub ambient: [f32; 3],
    pub direct: [f32; 3],
    /// Contour and outline lines, and the clock, before their own caps.
    pub line: [f32; 3],
    /// The brightest a small, bright thing (the sun's disc, the clock) may be, as luma.
    pub peak: f32,
    /// Fog, 0 (clear) to 1 (thick).
    pub fog: f32,
    /// What distant things fade into, how far off (metres) they are most of the way there, and
    /// how much of the way the farthest go.
    pub haze_colour: [f32; 3],
    pub haze: f32,
    pub haze_most: f32,
}

/// In clear air things fade toward the horizon's colour over this many metres.
pub const CLEAR_HAZE: f32 = 420.0;
/// In the thickest fog, over this many.
const THICK_FOG: f32 = 22.0;
/// Fog fills the frame, so it is no brighter than this, as luma, however bright the sky.
const FOG_CEILING: f32 = 0.24;

/// Moonlight at its strongest (a full moon high on a dark night): the cool light it adds to
/// the land from the moon's side and from the sky it lifts, and to the sky and the lines.
const MOON_DIRECT: [f32; 3] = [15.0, 18.0, 24.0];
const MOON_AMBIENT: [f32; 3] = [3.0, 4.0, 5.0];
const MOON_ZENITH: [f32; 3] = [2.0, 3.0, 6.0];
const MOON_HORIZON: [f32; 3] = [4.0, 5.0, 8.0];
const MOON_LINE: [f32; 3] = [6.0, 7.0, 9.0];

impl Light {
    /// This light with the moon at `towards` (world axes) giving `strength` (0 to 1) of its
    /// light: a cool tint on the land and the tops, a little more sky. Moonlight comes in only
    /// once the sun's own direct light is gone (8 degrees down), so the land's light turns to
    /// the moon's side without a jump.
    pub fn moonlit(self, towards: [f32; 3], strength: f32) -> Self {
        let m = strength.clamp(0.0, 1.0);
        if m <= 0.0 || self.altitude > -8.0 {
            return self;
        }
        let add = |a: [f32; 3], b: [f32; 3]| std::array::from_fn(|i| a[i] + b[i] * m);
        let horizon = add(self.horizon, MOON_HORIZON);
        Self {
            towards_sun: towards,
            zenith: add(self.zenith, MOON_ZENITH),
            horizon,
            haze_colour: add(self.haze_colour, MOON_HORIZON),
            ambient: add(self.ambient, MOON_AMBIENT),
            direct: add(self.direct, MOON_DIRECT),
            line: add(self.line, MOON_LINE),
            ..self
        }
    }

    /// This light in `fog` (0 to 1): the sky and the distance go to a grey lit by it, the near
    /// things stay, and the sun's glow thins.
    pub fn fogged(self, fog: f32) -> Self {
        let fog = fog.clamp(0.0, 1.0);
        if fog <= 0.0 {
            return self;
        }
        // The fog's grey: the sky's own brightness, mostly without its colour.
        let sky = mix(self.horizon, self.zenith, 0.35);
        let y = 0.299 * sky[0] + 0.587 * sky[1] + 0.114 * sky[2];
        let grey = mix(sky, [y * 0.97, y, y * 1.02], 0.75);
        let veil = fog.powf(0.6);
        // In the clear the sky keeps its own ceiling; toward thick fog the fog's comes in.
        let ceiling = FOG_CEILING + (1.0 - FOG_CEILING) * (1.0 - veil) * (1.0 - veil);
        let veiled = |c: [f32; 3]| cap_luma(mix(c, grey, veil), ceiling);
        Self {
            zenith: veiled(self.zenith),
            horizon: veiled(self.horizon),
            glow: self.glow.map(|c| c * (1.0 - veil)),
            line: self.line.map(|c| c * (1.0 - 0.5 * veil)),
            fog,
            haze_colour: veiled(self.horizon),
            haze: CLEAR_HAZE * (THICK_FOG / CLEAR_HAZE).powf(fog),
            haze_most: 0.85 + 0.15 * fog,
            ..self
        }
    }
}

/// One stop of the palette, at a sun altitude in degrees.
struct Stop {
    altitude: f32,
    zenith: [f32; 3],
    horizon: [f32; 3],
    glow: [f32; 3],
    ambient: [f32; 3],
    direct: [f32; 3],
    line: [f32; 3],
    peak: f32,
}

/// Night (and astronomical twilight), nautical and civil twilight, the sun on the horizon,
/// golden hour, and day. Day tops out near skyfall's gloaming: mean Y' about 15 %, peaks
/// under 50 %.
const STOPS: [Stop; 6] = [
    Stop {
        altitude: -15.0,
        zenith: [6.0, 8.0, 18.0],
        horizon: [15.0, 17.0, 31.0],
        glow: [0.0, 0.0, 0.0],
        ambient: [17.0, 20.0, 25.0],
        direct: [0.0, 0.0, 0.0],
        line: [28.0, 33.0, 42.0],
        peak: 0.30,
    },
    Stop {
        altitude: -9.0,
        zenith: [8.0, 11.0, 26.0],
        horizon: [26.0, 28.0, 46.0],
        glow: [10.0, 6.0, 8.0],
        ambient: [17.0, 20.0, 24.0],
        direct: [0.0, 0.0, 0.0],
        line: [36.0, 42.0, 56.0],
        peak: 0.32,
    },
    Stop {
        altitude: -4.0,
        zenith: [16.0, 22.0, 48.0],
        horizon: [72.0, 56.0, 66.0],
        glow: [40.0, 18.0, 10.0],
        ambient: [28.0, 30.0, 34.0],
        direct: [6.0, 3.0, 2.0],
        line: [52.0, 52.0, 64.0],
        peak: 0.38,
    },
    Stop {
        altitude: 0.5,
        zenith: [30.0, 42.0, 76.0],
        horizon: [128.0, 86.0, 62.0],
        glow: [70.0, 34.0, 10.0],
        ambient: [32.0, 32.0, 34.0],
        direct: [40.0, 22.0, 10.0],
        line: [70.0, 64.0, 62.0],
        peak: 0.45,
    },
    Stop {
        altitude: 7.0,
        zenith: [40.0, 58.0, 96.0],
        horizon: [130.0, 108.0, 82.0],
        glow: [48.0, 30.0, 10.0],
        ambient: [34.0, 36.0, 36.0],
        direct: [48.0, 36.0, 20.0],
        line: [78.0, 78.0, 72.0],
        peak: 0.48,
    },
    Stop {
        altitude: 22.0,
        zenith: [29.0, 44.0, 75.0],
        horizon: [68.0, 78.0, 88.0],
        glow: [20.0, 18.0, 12.0],
        ambient: [29.0, 33.0, 33.0],
        direct: [34.0, 32.0, 26.0],
        line: [80.0, 86.0, 84.0],
        peak: 0.50,
    },
];

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

/// The light with the sun at `altitude` and `azimuth` degrees: the palette eased between its
/// two neighbouring stops, so it changes smoothly as the sun moves.
pub fn light(altitude: f32, azimuth: f32) -> Light {
    let upper = STOPS
        .iter()
        .position(|s| s.altitude > altitude)
        .unwrap_or(STOPS.len() - 1)
        .max(1);
    let (a, b) = (&STOPS[upper - 1], &STOPS[upper]);
    let t = smooth((altitude - a.altitude) / (b.altitude - a.altitude));
    let (alt, az) = (altitude.to_radians(), azimuth.to_radians());
    Light {
        altitude,
        azimuth,
        towards_sun: [alt.cos() * az.sin(), alt.sin(), alt.cos() * az.cos()],
        zenith: mix(a.zenith, b.zenith, t),
        horizon: mix(a.horizon, b.horizon, t),
        glow: mix(a.glow, b.glow, t),
        ambient: mix(a.ambient, b.ambient, t),
        direct: mix(a.direct, b.direct, t),
        line: mix(a.line, b.line, t),
        peak: a.peak + (b.peak - a.peak) * t,
        fog: 0.0,
        haze_colour: mix(a.horizon, b.horizon, t),
        haze: CLEAR_HAZE,
        haze_most: 0.85,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celestial::time::unix_from_civil;

    #[test]
    fn the_sun_at_ferny_creek_rises_high_in_summer_and_sets_in_the_west() {
        let (lat, lon) = (-37.8748, 145.3497);
        // 2026-12-18 13:00 AEDT is 02:00 UTC: near the summer noon, high in the north.
        let noon = sun_position(unix_from_civil(2026, 12, 18, 2, 0, 0.0), lat, lon);
        assert!(noon.altitude > 70.0, "{noon:?}");
        // 03:00 AEDT (16:00 UTC the day before): well down.
        let night = sun_position(unix_from_civil(2026, 12, 17, 16, 0, 0.0), lat, lon);
        assert!(night.altitude < -20.0, "{night:?}");
        // 20:30 AEDT: low in the west-south-west, just up.
        let evening = sun_position(unix_from_civil(2026, 12, 18, 9, 30, 0.0), lat, lon);
        assert!((0.0..8.0).contains(&evening.altitude), "{evening:?}");
        assert!((230.0..260.0).contains(&evening.azimuth), "{evening:?}");
    }

    #[test]
    fn reads_garden_time() {
        assert_eq!(parse_hh_mm("03:00"), Some((3, 0)));
        assert_eq!(parse_hh_mm(" 21:30 "), Some((21, 30)));
        assert_eq!(parse_hh_mm("6:5"), Some((6, 5)));
        for bad in ["24:00", "12:60", "1200", "", "a:b", "-1:00"] {
            assert_eq!(parse_hh_mm(bad), None, "{bad}");
        }
    }

    #[test]
    fn reads_garden_date_and_starts_at_that_local_time_on_it() {
        assert_eq!(parse_date("2027-07-12"), Some((2027, 7, 12)));
        assert_eq!(parse_date(" 2028-02-29 "), Some((2028, 2, 29)));
        for bad in [
            "2027-02-29",
            "2027-13-01",
            "2027-00-10",
            "2027-07",
            "",
            "x-1-1",
        ] {
            assert_eq!(parse_date(bad), None, "{bad}");
        }
        // Either side of a daylight-saving change, in whatever zone the tests run in.
        for (date, h, m) in [((2027, 7, 12), 0, 30), ((2027, 1, 3), 21, 5)] {
            let at = local_at(date, h, m);
            assert_eq!(local_hh_mm(at), (h, m), "{date:?}");
            let local = at + utc_offset(at) as f64;
            let days = (local / 86_400.0).floor() as i64;
            let midnight = unix_from_civil(date.0, i64::from(date.1), i64::from(date.2), 0, 0, 0.0);
            assert_eq!(days, (midnight / 86_400.0) as i64, "{date:?}");
        }
    }

    #[test]
    fn today_at_is_that_local_time_today() {
        let now = unix_from_civil(2026, 12, 18, 3, 40, 0.0);
        let at = today_at(now, 21, 30);
        let local = at + utc_offset(at) as f64;
        assert_eq!((local / 60.0).round() as i64 % (24 * 60), 21 * 60 + 30);
        // The same local day as `now`.
        let day = |u: f64| ((u + utc_offset(u) as f64) / 86_400.0).floor();
        assert_eq!(day(at), day(now));
    }

    #[test]
    fn the_light_changes_smoothly_with_the_sun() {
        let mut previous = light(-30.0, 90.0);
        // 0.05 degrees is about 12 s of the sun's motion. A step of one level in 12 s is
        // far below anything that reads as a flicker; a wrong stop would jump tens.
        let mut alt = -30.0;
        while alt < 60.0 {
            alt += 0.05;
            let next = light(alt, 90.0);
            for (a, b) in [
                (previous.zenith, next.zenith),
                (previous.horizon, next.horizon),
                (previous.ambient, next.ambient),
                (previous.direct, next.direct),
            ] {
                for i in 0..3 {
                    assert!((a[i] - b[i]).abs() < 1.0, "jump at {alt}: {a:?} {b:?}");
                }
            }
            previous = next;
        }
    }

    #[test]
    fn day_is_capped_and_night_is_dark() {
        use crate::skyfall::palette::luma;
        let day = light(60.0, 0.0);
        let night = light(-40.0, 0.0);
        assert_eq!(day, light(22.0, 0.0).with_sun(60.0, 0.0));
        assert!(luma(day.horizon) < 0.45 && luma(day.zenith) < 0.30);
        assert!(luma(night.horizon) < 0.07 && luma(night.zenith) < 0.04);
        assert!(day.peak <= 0.50 && night.peak <= 0.35);
        // The sun's direction: up at the zenith, north at azimuth 0, east at 90.
        let up = light(90.0, 0.0).towards_sun;
        assert!((up[1] - 1.0).abs() < 1e-6);
        let east = light(0.0, 90.0).towards_sun;
        assert!((east[0] - 1.0).abs() < 1e-6 && east[2].abs() < 1e-6);
    }

    impl Light {
        /// This light with the sun moved: for comparing palettes at different altitudes.
        fn with_sun(self, altitude: f32, azimuth: f32) -> Light {
            let moved = light(altitude, azimuth);
            Light {
                altitude: moved.altitude,
                azimuth: moved.azimuth,
                towards_sun: moved.towards_sun,
                ..self
            }
        }
    }
}
