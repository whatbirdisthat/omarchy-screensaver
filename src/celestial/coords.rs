//! Coordinates: ecliptic to equatorial, equatorial to the observer's horizon, and precession
//! of J2000 places to a date.

use super::{deg, rad, time::centuries, wrap360};

/// Right ascension and declination, in degrees.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Equatorial {
    pub ra: f64,
    pub dec: f64,
}

/// Altitude above the horizon and azimuth clockwise from north, in degrees.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Horizontal {
    pub altitude: f64,
    pub azimuth: f64,
}

/// The mean obliquity of the ecliptic at Julian day `jd`, degrees (Meeus 22.2, truncated).
pub fn obliquity(jd: f64) -> f64 {
    let t = centuries(jd);
    23.439_291_1 - 0.013_004_2 * t - 1.64e-7 * t * t + 5.04e-7 * t * t * t
}

/// Ecliptic longitude and latitude (degrees) to equatorial, at obliquity `eps` (degrees).
pub fn ecliptic_to_equatorial(lambda: f64, beta: f64, eps: f64) -> Equatorial {
    let (l, b, e) = (rad(lambda), rad(beta), rad(eps));
    let ra = (l.sin() * e.cos() - b.tan() * e.sin()).atan2(l.cos());
    let dec = (b.sin() * e.cos() + b.cos() * e.sin() * l.sin()).asin();
    Equatorial {
        ra: wrap360(deg(ra)),
        dec: deg(dec),
    }
}

/// A place on the sky seen from latitude `lat` (degrees) at local sidereal time `lst`
/// (degrees).
pub fn to_horizontal(eq: Equatorial, lst: f64, lat: f64) -> Horizontal {
    let h = rad(lst - eq.ra);
    let (d, p) = (rad(eq.dec), rad(lat));
    let altitude = (p.sin() * d.sin() + p.cos() * d.cos() * h.cos()).asin();
    // Meeus 13.5 measures azimuth from the south, westward; from the north, eastward, it is
    // that plus 180 degrees.
    let azimuth = h.sin().atan2(h.cos() * p.sin() - d.tan() * p.cos());
    Horizontal {
        altitude: deg(altitude),
        azimuth: wrap360(deg(azimuth) + 180.0),
    }
}

/// The precession angles from J2000 to Julian day `jd` (Meeus 21.3, J2000 as the epoch):
/// zeta, z and theta in radians.
pub fn precession_angles(jd: f64) -> (f64, f64, f64) {
    let t = centuries(jd);
    let arcsec = |a: f64, b: f64, c: f64| rad((a * t + b * t * t + c * t * t * t) / 3_600.0);
    (
        arcsec(2306.2181, 0.30188, 0.017998),
        arcsec(2306.2181, 1.09468, 0.018203),
        arcsec(2004.3109, -0.42665, -0.041833),
    )
}

/// A J2000 place precessed to the date of `angles` (from [`precession_angles`]).
pub fn precess(eq: Equatorial, (zeta, z, theta): (f64, f64, f64)) -> Equatorial {
    let (a0, d0) = (rad(eq.ra), rad(eq.dec));
    let a = d0.cos() * (a0 + zeta).sin();
    let b = theta.cos() * d0.cos() * (a0 + zeta).cos() - theta.sin() * d0.sin();
    let c = theta.sin() * d0.cos() * (a0 + zeta).cos() + theta.cos() * d0.sin();
    Equatorial {
        ra: wrap360(deg(a.atan2(b) + z)),
        dec: deg(c.clamp(-1.0, 1.0).asin()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celestial::time::{julian_day, unix_from_civil};

    #[test]
    fn precession_matches_meeus() {
        // Meeus example 21.b: theta Persei at J2000, moved by its proper motion to RA
        // 41.054063, Dec 49.227750, precessed to 2028 Nov 13.19 TD (JD 2462088.69): RA
        // 41.547214, Dec 49.348483.
        let jd = 2_462_088.69;
        let at = precess(
            Equatorial {
                ra: 41.054_063,
                dec: 49.227_750,
            },
            precession_angles(jd),
        );
        assert!((at.ra - 41.547_214).abs() < 1e-3, "{at:?}");
        assert!((at.dec - 49.348_483).abs() < 1e-3, "{at:?}");
    }

    #[test]
    fn the_horizon_turns_as_it_should() {
        // A star on the meridian at the observer's latitude's co-declination stands overhead;
        // the celestial south pole is due south at the latitude's height for a southern
        // observer; north and east azimuths come out as such.
        let lat = -37.8;
        let overhead = to_horizontal(
            Equatorial {
                ra: 100.0,
                dec: lat,
            },
            100.0,
            lat,
        );
        assert!((overhead.altitude - 90.0).abs() < 1e-6, "{overhead:?}");
        let pole = to_horizontal(
            Equatorial {
                ra: 0.0,
                dec: -90.0,
            },
            123.0,
            lat,
        );
        assert!((pole.altitude - 37.8).abs() < 1e-6, "{pole:?}");
        assert!((pole.azimuth - 180.0).abs() < 1e-6, "{pole:?}");
        // On the equator, a star on the celestial equator six hours east of the meridian
        // rises due east.
        let rising = to_horizontal(Equatorial { ra: 90.0, dec: 0.0 }, 0.0, 0.0);
        assert!(
            rising.altitude.abs() < 1e-6 && (rising.azimuth - 90.0).abs() < 1e-6,
            "{rising:?}"
        );
        // Polaris (Dec +89.26) never clears the horizon at 37.8 degrees south.
        let jd = julian_day(unix_from_civil(2026, 12, 18, 0, 0, 0.0));
        for h in 0..24 {
            let lst = f64::from(h) * 15.0;
            let polaris = to_horizontal(
                precess(
                    Equatorial {
                        ra: 37.954_6,
                        dec: 89.264_1,
                    },
                    precession_angles(jd),
                ),
                lst,
                lat,
            );
            assert!(polaris.altitude < -0.5, "{polaris:?}");
        }
    }
}
