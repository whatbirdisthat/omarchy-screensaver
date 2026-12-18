//! The moon: its place (Meeus chapter 47, the largest terms: a few hundredths of a degree),
//! its phase and the position angle of its bright limb (chapter 48), and the parallax that
//! moves it by up to a degree for an observer on the earth's surface.

use super::{
    coords::{Equatorial, Horizontal, ecliptic_to_equatorial, obliquity},
    deg, rad,
    sun::Sun,
    time::centuries,
    wrap360,
};

/// Multiples of D, M, M' and F, and the sine coefficient for longitude (1e-6 degrees) and the
/// cosine coefficient for distance (metres): Meeus table 47.A, the larger terms.
const LONGITUDE: [(i8, i8, i8, i8, f64, f64); 32] = [
    (0, 0, 1, 0, 6_288_774.0, -20_905_355.0),
    (2, 0, -1, 0, 1_274_027.0, -3_699_111.0),
    (2, 0, 0, 0, 658_314.0, -2_955_968.0),
    (0, 0, 2, 0, 213_618.0, -569_925.0),
    (0, 1, 0, 0, -185_116.0, 48_888.0),
    (0, 0, 0, 2, -114_332.0, -3_149.0),
    (2, 0, -2, 0, 58_793.0, 246_158.0),
    (2, -1, -1, 0, 57_066.0, -152_138.0),
    (2, 0, 1, 0, 53_322.0, -170_733.0),
    (2, -1, 0, 0, 45_758.0, -204_586.0),
    (0, 1, -1, 0, -40_923.0, -129_620.0),
    (1, 0, 0, 0, -34_720.0, 108_743.0),
    (0, 1, 1, 0, -30_383.0, 104_755.0),
    (2, 0, 0, -2, 15_327.0, 10_321.0),
    (0, 0, 1, 2, -12_528.0, 0.0),
    (0, 0, 1, -2, 10_980.0, 79_661.0),
    (4, 0, -1, 0, 10_675.0, -34_782.0),
    (0, 0, 3, 0, 10_034.0, -23_210.0),
    (4, 0, -2, 0, 8_548.0, -21_636.0),
    (2, 1, -1, 0, -7_888.0, 24_208.0),
    (2, 1, 0, 0, -6_766.0, 30_824.0),
    (1, 0, -1, 0, -5_163.0, -8_379.0),
    (1, 1, 0, 0, 4_987.0, -16_675.0),
    (2, -1, 1, 0, 4_036.0, -12_831.0),
    (2, 0, 2, 0, 3_994.0, -10_445.0),
    (4, 0, 0, 0, 3_861.0, -11_650.0),
    (2, 0, -3, 0, 3_665.0, 14_403.0),
    (0, 1, -2, 0, -2_689.0, -7_003.0),
    (2, 0, -1, 2, -2_602.0, 0.0),
    (2, -1, -2, 0, 2_390.0, 10_056.0),
    (1, 0, 1, 0, -2_348.0, 6_322.0),
    (2, -2, 0, 0, 2_236.0, -9_884.0),
];

/// Multiples of D, M, M' and F and the sine coefficient for latitude (1e-6 degrees): Meeus
/// table 47.B, the larger terms.
const LATITUDE: [(i8, i8, i8, i8, f64); 20] = [
    (0, 0, 0, 1, 5_128_122.0),
    (0, 0, 1, 1, 280_602.0),
    (0, 0, 1, -1, 277_693.0),
    (2, 0, 0, -1, 173_237.0),
    (2, 0, -1, 1, 55_413.0),
    (2, 0, -1, -1, 46_271.0),
    (2, 0, 0, 1, 32_573.0),
    (0, 0, 2, 1, 17_198.0),
    (2, 0, 1, -1, 9_266.0),
    (0, 0, 2, -1, 8_822.0),
    (2, -1, 0, -1, 8_216.0),
    (2, 0, -2, -1, 4_324.0),
    (2, 0, 1, 1, 4_200.0),
    (2, 1, 0, -1, -3_359.0),
    (2, -1, -1, 1, 2_463.0),
    (2, -1, 0, 1, 2_211.0),
    (2, -1, -1, -1, 2_065.0),
    (0, 1, -1, -1, -1_870.0),
    (4, 0, -1, -1, 1_828.0),
    (0, 1, 0, 1, -1_794.0),
];

/// The earth's equatorial radius, km.
const EARTH_RADIUS: f64 = 6_378.14;
/// One astronomical unit, km.
const AU: f64 = 149_597_870.7;

/// The moon at an instant: its geocentric apparent place, ecliptic longitude and latitude
/// (degrees), distance (km), illuminated fraction (0 to 1), and the position angle of the
/// midpoint of its bright limb (degrees, from north through east).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moon {
    pub place: Equatorial,
    pub longitude: f64,
    pub latitude: f64,
    pub distance: f64,
    pub illuminated: f64,
    pub bright_limb: f64,
}

/// The moon's geocentric place at Julian day `jd`, its phase lit by `sun` at the same instant.
pub fn moon(jd: f64, sun: &Sun) -> Moon {
    let t = centuries(jd);
    let (t2, t3, t4) = (t * t, t * t * t, t * t * t * t);
    let lp = wrap360(
        218.316_447_7 + 481_267.881_234_21 * t - 0.001_578_6 * t2 + t3 / 538_841.0
            - t4 / 65_194_000.0,
    );
    let d = wrap360(
        297.850_192_1 + 445_267.111_403_4 * t - 0.001_881_9 * t2 + t3 / 545_868.0
            - t4 / 113_065_000.0,
    );
    let m = wrap360(357.529_109_2 + 35_999.050_290_9 * t - 0.000_153_6 * t2 + t3 / 24_490_000.0);
    let mp = wrap360(
        134.963_396_4 + 477_198.867_505_5 * t + 0.008_741_4 * t2 + t3 / 69_699.0
            - t4 / 14_712_000.0,
    );
    let f = wrap360(
        93.272_095_0 + 483_202.017_523_3 * t - 0.003_653_9 * t2 - t3 / 3_526_000.0
            + t4 / 863_310_000.0,
    );
    let a1 = rad(119.75 + 131.849 * t);
    let a2 = rad(53.09 + 479_264.290 * t);
    let a3 = rad(313.45 + 481_266.484 * t);
    let e = 1.0 - 0.002_516 * t - 0.000_007_4 * t2;
    let ecc = |mm: i8| match mm.abs() {
        1 => e,
        2 => e * e,
        _ => 1.0,
    };
    let arg = |dd: i8, mm: i8, mpp: i8, ff: i8| {
        rad(f64::from(dd) * d + f64::from(mm) * m + f64::from(mpp) * mp + f64::from(ff) * f)
    };
    let (mut sl, mut sr) = (0.0, 0.0);
    for &(dd, mm, mpp, ff, cl, cr) in &LONGITUDE {
        let a = arg(dd, mm, mpp, ff);
        sl += cl * ecc(mm) * a.sin();
        sr += cr * ecc(mm) * a.cos();
    }
    let mut sb = 0.0;
    for &(dd, mm, mpp, ff, cb) in &LATITUDE {
        sb += cb * ecc(mm) * arg(dd, mm, mpp, ff).sin();
    }
    let (lpr, fr, mpr) = (rad(lp), rad(f), rad(mp));
    sl += 3_958.0 * a1.sin() + 1_962.0 * (lpr - fr).sin() + 318.0 * a2.sin();
    sb += -2_235.0 * lpr.sin()
        + 382.0 * a3.sin()
        + 175.0 * (a1 - fr).sin()
        + 175.0 * (a1 + fr).sin()
        + 127.0 * (lpr - mpr).sin()
        - 115.0 * (lpr + mpr).sin();
    // Apparent: nutation in longitude and obliquity, the larger terms.
    let omega = rad(125.044_52 - 1_934.136_261 * t);
    let (l_sun, l_moon) = (rad(280.466_5 + 36_000.769_8 * t), lpr);
    let dpsi = (-17.20 * omega.sin() - 1.32 * (2.0 * l_sun).sin() - 0.23 * (2.0 * l_moon).sin()
        + 0.21 * (2.0 * omega).sin())
        / 3_600.0;
    let deps = (9.20 * omega.cos() + 0.57 * (2.0 * l_sun).cos() + 0.10 * (2.0 * l_moon).cos()
        - 0.09 * (2.0 * omega).cos())
        / 3_600.0;
    let longitude = wrap360(lp + sl / 1e6 + dpsi);
    let latitude = sb / 1e6;
    let distance = 385_000.56 + sr / 1_000.0;
    let place = ecliptic_to_equatorial(longitude, latitude, obliquity(jd) + deps);
    // Phase (Meeus 48.2, 48.3, 48.1) and the bright limb (48.5).
    let (b, lam, lam0) = (rad(latitude), rad(longitude), rad(sun.longitude));
    let psi = (b.cos() * (lam - lam0).cos()).clamp(-1.0, 1.0).acos();
    let r = sun.distance * AU;
    let i = (r * psi.sin()).atan2(distance - r * psi.cos());
    let illuminated = (1.0 + i.cos()) / 2.0;
    let (a0, d0) = (rad(sun.place.ra), rad(sun.place.dec));
    let (a, dm) = (rad(place.ra), rad(place.dec));
    let chi = (d0.cos() * (a0 - a).sin())
        .atan2(d0.sin() * dm.cos() - d0.cos() * dm.sin() * (a0 - a).cos());
    Moon {
        place,
        longitude,
        latitude,
        distance,
        illuminated,
        bright_limb: wrap360(deg(chi)),
    }
}

/// The moon's altitude seen from the earth's surface rather than its centre: lowered by the
/// horizontal parallax (up to about a degree at the horizon).
pub fn topocentric(geocentric: Horizontal, distance_km: f64) -> Horizontal {
    let parallax = (EARTH_RADIUS / distance_km).asin();
    let alt = rad(geocentric.altitude);
    Horizontal {
        altitude: deg(alt - (parallax * alt.cos()).asin()),
        azimuth: geocentric.azimuth,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celestial::sun::sun;

    #[test]
    fn the_moon_matches_meeus() {
        // Meeus example 47.a: 1992 April 12, 0h TD (JD 2448724.5): apparent longitude
        // 133.167265 (geometric 133.162655 plus nutation), latitude -3.229126, distance
        // 368409.7 km, apparent RA 134.688470, Dec 13.768368.
        let jd = 2_448_724.5;
        let m = moon(jd, &sun(jd));
        eprintln!("MOON {m:?}");
        assert!((m.longitude - 133.167_265).abs() < 0.05, "{m:?}");
        assert!((m.latitude + 3.229_126).abs() < 0.05, "{m:?}");
        assert!((m.distance - 368_409.7).abs() < 300.0, "{m:?}");
        assert!((m.place.ra - 134.688_470).abs() < 0.3, "{m:?}");
        assert!((m.place.dec - 13.768_368).abs() < 0.3, "{m:?}");
        // Meeus example 48.a, the same instant: illuminated fraction 0.6786.
        assert!((m.illuminated - 0.678_6).abs() < 0.03, "{m:?}");
    }

    #[test]
    fn a_full_moon_faces_the_sun_and_a_new_one_is_dark() {
        // Eclipses pin both: the total lunar eclipse of 2000 Jan 21 (greatest 04:44 UTC) is a
        // full moon; the total solar eclipse of 2017 Aug 21 (greatest 18:26 UTC) a new one.
        let at = |y, mo, d, h, mi| {
            let jd = crate::celestial::time::julian_day(crate::celestial::time::unix_from_civil(
                y, mo, d, h, mi, 0.0,
            ));
            moon(jd, &sun(jd))
        };
        let full = at(2000, 1, 21, 4, 44);
        let new = at(2017, 8, 21, 18, 26);
        eprintln!(
            "MOON full {:.3} new {:.3}",
            full.illuminated, new.illuminated
        );
        assert!(full.illuminated > 0.98, "{full:?}");
        assert!(new.illuminated < 0.02, "{new:?}");
    }

    #[test]
    fn parallax_lowers_the_moon_most_at_the_horizon() {
        let low = topocentric(
            Horizontal {
                altitude: 0.0,
                azimuth: 90.0,
            },
            384_400.0,
        );
        let high = topocentric(
            Horizontal {
                altitude: 90.0,
                azimuth: 90.0,
            },
            384_400.0,
        );
        assert!((low.altitude + 0.95).abs() < 0.02, "{low:?}");
        assert!(high.altitude > 89.999, "{high:?}");
    }
}
