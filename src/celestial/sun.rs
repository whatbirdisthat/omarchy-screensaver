//! The sun's apparent place (Meeus chapter 25, the lower-accuracy method: about 0.01 degrees).

use super::{
    coords::{Equatorial, ecliptic_to_equatorial, obliquity},
    rad,
    time::centuries,
    wrap360,
};

/// The sun at Julian day `jd`: its apparent place, its apparent ecliptic longitude (degrees)
/// and its distance (astronomical units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sun {
    pub place: Equatorial,
    pub longitude: f64,
    pub distance: f64,
}

pub fn sun(jd: f64) -> Sun {
    let t = centuries(jd);
    let l0 = wrap360(280.466_46 + 36_000.769_83 * t + 0.000_303_2 * t * t);
    let m = wrap360(357.529_11 + 35_999.050_29 * t - 0.000_153_7 * t * t);
    let e = 0.016_708_634 - 0.000_042_037 * t - 0.000_000_126_7 * t * t;
    let mr = rad(m);
    let c = (1.914_602 - 0.004_817 * t - 0.000_014 * t * t) * mr.sin()
        + (0.019_993 - 0.000_101 * t) * (2.0 * mr).sin()
        + 0.000_289 * (3.0 * mr).sin();
    let true_longitude = l0 + c;
    let nu = rad(m + c);
    let distance = 1.000_001_018 * (1.0 - e * e) / (1.0 + e * nu.cos());
    // Apparent: nutation and aberration.
    let omega = rad(125.04 - 1_934.136 * t);
    let longitude = wrap360(true_longitude - 0.005_69 - 0.004_78 * omega.sin());
    let eps = obliquity(jd) + 0.002_56 * omega.cos();
    Sun {
        place: ecliptic_to_equatorial(longitude, 0.0, eps),
        longitude,
        distance,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sun_matches_meeus() {
        // Meeus example 25.a: 1992 October 13.0 TD (JD 2448908.5): apparent RA 198.38083,
        // Dec -7.78507, distance 0.99766 AU.
        let s = sun(2_448_908.5);
        assert!((s.place.ra - 198.380_83).abs() < 0.01, "{s:?}");
        assert!((s.place.dec + 7.785_07).abs() < 0.01, "{s:?}");
        assert!((s.distance - 0.997_66).abs() < 1e-4, "{s:?}");
    }
}
