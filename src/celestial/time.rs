//! Time: Unix seconds to Julian days, centuries from J2000 and sidereal time; and an ISO-8601
//! UTC parser for pinning the instant (`SKYFALL_TIME`).
//!
//! Universal and terrestrial time are taken as one: they differ by about 69 s, in which the
//! moon moves about 0.01 degrees.

use super::wrap360;

/// The Julian day of J2000.0, and of the Unix epoch.
pub const J2000: f64 = 2_451_545.0;
const UNIX_EPOCH_JD: f64 = 2_440_587.5;

/// The Julian day at `unix` seconds.
pub fn julian_day(unix: f64) -> f64 {
    unix / 86_400.0 + UNIX_EPOCH_JD
}

/// Julian centuries since J2000.0.
pub fn centuries(jd: f64) -> f64 {
    (jd - J2000) / 36_525.0
}

/// Greenwich mean sidereal time in degrees (Meeus 12.4).
pub fn gmst(jd: f64) -> f64 {
    let t = centuries(jd);
    wrap360(
        280.460_618_37 + 360.985_647_366_29 * (jd - J2000) + 0.000_387_933 * t * t
            - t * t * t / 38_710_000.0,
    )
}

/// Local sidereal time in degrees at east longitude `longitude` (degrees).
pub fn local_sidereal(jd: f64, longitude: f64) -> f64 {
    wrap360(gmst(jd) + longitude)
}

/// Days from 1970-01-01 to the civil date (proleptic Gregorian).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Unix seconds at a UTC civil date and time.
pub fn unix_from_civil(
    year: i64,
    month: i64,
    day: i64,
    hour: i64,
    minute: i64,
    second: f64,
) -> f64 {
    (days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60) as f64 + second
}

/// Unix seconds from an ISO-8601 UTC time: `YYYY-MM-DDTHH:MM[:SS[.fff]][Z]` (a space may stand
/// for the `T`). None if it does not parse.
pub fn parse_iso8601(text: &str) -> Option<f64> {
    let text = text.trim().trim_end_matches('Z');
    let (date, clock) = text.split_once(['T', ' '])?;
    let mut d = date.split('-');
    let (year, month, day) = (
        d.next()?.parse::<i64>().ok()?,
        d.next()?.parse::<i64>().ok()?,
        d.next()?.parse::<i64>().ok()?,
    );
    let mut c = clock.split(':');
    let hour = c.next()?.parse::<i64>().ok()?;
    let minute = c.next()?.parse::<i64>().ok()?;
    let second = c.next().map_or(Some(0.0), |s| s.parse::<f64>().ok())?;
    let valid = (1..=12).contains(&month)
        && (1..=31).contains(&day)
        && (0..24).contains(&hour)
        && (0..60).contains(&minute)
        && (0.0..61.0).contains(&second);
    valid.then(|| unix_from_civil(year, month, day, hour, minute, second))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn julian_days_and_sidereal_time_match_meeus() {
        // Meeus example 12.a: 1987 April 10, 0h UT: JD 2446895.5, GMST 13h10m46.3668s.
        let jd = julian_day(unix_from_civil(1987, 4, 10, 0, 0, 0.0));
        assert!((jd - 2_446_895.5).abs() < 1e-9, "{jd}");
        let want = (13.0 + 10.0 / 60.0 + 46.3668 / 3600.0) * 15.0;
        assert!((gmst(jd) - want).abs() < 1e-4, "{} {want}", gmst(jd));
        // Example 12.b: 19h21m00s UT that day: 8h34m57.0896s.
        let jd = julian_day(unix_from_civil(1987, 4, 10, 19, 21, 0.0));
        let want = (8.0 + 34.0 / 60.0 + 57.0896 / 3600.0) * 15.0;
        assert!((gmst(jd) - want).abs() < 1e-4, "{} {want}", gmst(jd));
    }

    #[test]
    fn iso_times_parse_and_bad_ones_do_not() {
        assert_eq!(parse_iso8601("1970-01-01T00:00:00Z"), Some(0.0));
        assert_eq!(parse_iso8601("2000-01-01T12:00Z"), Some(946_728_000.0));
        assert_eq!(
            parse_iso8601("2026-12-18 10:30:15.5"),
            Some(1_797_589_815.5)
        );
        for bad in [
            "",
            "2026-13-01T00:00",
            "2026-12-18",
            "2026-12-18T25:00",
            "yesterday",
        ] {
            assert_eq!(parse_iso8601(bad), None, "{bad}");
        }
    }
}
