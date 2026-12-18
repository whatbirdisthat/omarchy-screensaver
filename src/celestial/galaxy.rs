//! The Milky Way's place on the sky: galactic coordinates from the IAU's J2000 definition
//! (north galactic pole at right ascension 192.85948, declination +27.12825 degrees; the
//! north celestial pole at galactic longitude 122.93192), and a smooth brightness for the band.
//!
//! The brightness is a model for drawing, not survey data: a band about the galactic plane,
//! wider and brighter towards the galactic centre in Sagittarius, split along its middle by a
//! dark lane from Cygnus to Sagittarius, as the Great Rift splits it. An effect adds its own
//! texture on top.

use super::{Equatorial, deg, rad, wrap360};

/// The north galactic pole, J2000.
pub const NORTH_POLE: Equatorial = Equatorial {
    ra: 192.859_48,
    dec: 27.128_25,
};

/// The galactic longitude of the north celestial pole, degrees.
const NCP_LONGITUDE: f64 = 122.931_92;

/// Galactic longitude and latitude, degrees.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Galactic {
    pub l: f64,
    pub b: f64,
}

/// A J2000 place in galactic coordinates.
pub fn galactic(eq: Equatorial) -> Galactic {
    let (a, d) = (rad(eq.ra), rad(eq.dec));
    let (ag, dg) = (rad(NORTH_POLE.ra), rad(NORTH_POLE.dec));
    let sin_b = d.sin() * dg.sin() + d.cos() * dg.cos() * (a - ag).cos();
    let y = d.cos() * (a - ag).sin();
    let x = d.sin() * dg.cos() - d.cos() * dg.sin() * (a - ag).cos();
    Galactic {
        l: wrap360(NCP_LONGITUDE - deg(y.atan2(x))),
        b: deg(sin_b.clamp(-1.0, 1.0).asin()),
    }
}

/// The band's brightness at a galactic place, 0 to 1: 1 at its brightest, in Sagittarius.
pub fn brightness(g: Galactic) -> f32 {
    // Longitude from the centre, -180 to 180.
    let l = ((g.l + 180.0).rem_euclid(360.0) - 180.0) as f32;
    let b = g.b as f32;
    let centre = (-(l / 55.0).powi(2)).exp();
    let width = 7.0 + 7.0 * centre;
    let band = (-(b / width).powi(2)).exp();
    // The rift: a dark lane just north of the plane, from Cygnus (l about 75) to the centre.
    let rift_reach = (-((l - 35.0) / 40.0).powi(2)).exp();
    let rift = 1.0 - 0.55 * rift_reach * (-((b - 1.5) / 2.5).powi(2)).exp();
    band * (0.35 + 0.65 * centre) * rift
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn galactic_coordinates_match_the_iau_frame() {
        // The north galactic pole is at latitude 90.
        assert!((galactic(NORTH_POLE).b - 90.0).abs() < 1e-6);
        // Sagittarius A* (J2000 17h45m40.04s -29 00' 28.2") is at l 359.944, b -0.046.
        let sgr = galactic(Equatorial {
            ra: 266.416_83,
            dec: -29.007_83,
        });
        assert!((sgr.l - 359.944).abs() < 0.01, "{sgr:?}");
        assert!((sgr.b + 0.046).abs() < 0.01, "{sgr:?}");
        // Deneb (20h41m25.9s +45 16' 49") lies near the plane in Cygnus: l 84.28, b 1.99.
        let deneb = galactic(Equatorial {
            ra: 310.357_98,
            dec: 45.280_34,
        });
        assert!((deneb.l - 84.28).abs() < 0.02, "{deneb:?}");
        assert!((deneb.b - 1.99).abs() < 0.02, "{deneb:?}");
    }

    #[test]
    fn the_band_is_brightest_in_sagittarius_and_dark_off_the_plane() {
        let at = |l: f64, b: f64| brightness(Galactic { l, b });
        let centre = at(0.0, -3.0);
        assert!(centre > 0.8, "{centre}");
        assert!(at(180.0, 0.0) < 0.5 * centre, "the anticentre is fainter");
        assert!(
            at(0.0, 40.0) < 0.01 && at(120.0, -30.0) < 0.01,
            "off the plane"
        );
        assert!(
            at(30.0, 1.5) < at(30.0, -4.0),
            "the rift darkens the plane's north edge"
        );
    }
}
