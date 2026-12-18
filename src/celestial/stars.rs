//! The stars to visual magnitude 5.5 (2887 of them) from the Yale Bright Star Catalogue, 5th
//! revised edition, as NASA HEASARC serves it (US Government Works), and our own figures for
//! the twelve zodiac constellations, the Southern Cross and the Pointers.
//!
//! `data/gen_stars.py` writes `data/stars.bin` (8 bytes a star, brightest first) and
//! `data/lines.rs` from the catalogue file; see it for the format and the source's address.
//!
//! Per frame there is no trigonometry per star: [`places`] turns the catalogue's J2000 places
//! into unit vectors at a date (once a day is plenty: precession moves a star about 0.004
//! degrees a day), and a [`Horizon`] then turns each into east, north and up with nine
//! multiplications.

use super::coords::{Equatorial, Horizontal, precess, precession_angles};
use super::{deg, rad, wrap360};

#[path = "data/lines.rs"]
mod lines;

pub use lines::{LINES, STAR_COUNT};

static TABLE: &[u8; STAR_COUNT * 8] = include_bytes!("data/stars.bin");

/// One catalogued star, at its J2000 place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Star {
    /// Right ascension and declination, J2000, degrees.
    pub place: Equatorial,
    /// Visual magnitude.
    pub magnitude: f32,
    /// B-V colour index: about -0.3 for the bluest stars, 2 for the reddest.
    pub colour: f32,
    /// The Harvard Revised (Bright Star) number.
    pub hr: u16,
}

/// Star `i` of the table, brightest first.
pub fn star(i: usize) -> Star {
    let b = &TABLE[i * 8..i * 8 + 8];
    let ra = u16::from_le_bytes([b[0], b[1]]);
    let dec = i16::from_le_bytes([b[2], b[3]]);
    Star {
        place: Equatorial {
            ra: f64::from(ra) / 65_536.0 * 360.0,
            dec: f64::from(dec) / 32_767.0 * 90.0,
        },
        magnitude: f32::from(b[4]) / 20.0 - 2.0,
        colour: f32::from(b[5] as i8) / 50.0,
        hr: u16::from_le_bytes([b[6], b[7]]),
    }
}

/// Every star's place at Julian day `jd`, as a unit vector: x towards the equinox of the date,
/// z towards the celestial pole. `out` holds one per star.
pub fn places(jd: f64, out: &mut [[f32; 3]; STAR_COUNT]) {
    let angles = precession_angles(jd);
    for (i, v) in out.iter_mut().enumerate() {
        let eq = precess(star(i).place, angles);
        *v = unit(eq);
    }
}

/// A place as a unit vector.
pub fn unit(eq: Equatorial) -> [f32; 3] {
    let (a, d) = (rad(eq.ra), rad(eq.dec));
    [
        (d.cos() * a.cos()) as f32,
        (d.cos() * a.sin()) as f32,
        d.sin() as f32,
    ]
}

/// The turn from the sky's unit vectors to an observer's east, north and up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Horizon {
    rows: [[f32; 3]; 3],
}

impl Horizon {
    /// For local sidereal time `lst` and latitude `lat`, in degrees.
    pub fn new(lst: f64, lat: f64) -> Self {
        let (sl, cl) = rad(lst).sin_cos();
        let (sp, cp) = rad(lat).sin_cos();
        let r = |a: f64, b: f64, c: f64| [a as f32, b as f32, c as f32];
        Self {
            rows: [
                r(-sl, cl, 0.0),
                r(-sp * cl, -sp * sl, cp),
                r(cp * cl, cp * sl, sp),
            ],
        }
    }

    /// A unit vector as east, north and up.
    pub fn turn(&self, v: [f32; 3]) -> [f32; 3] {
        self.rows
            .map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
    }

    /// A unit vector as altitude and azimuth, degrees.
    pub fn horizontal(&self, v: [f32; 3]) -> Horizontal {
        let [east, north, up] = self.turn(v);
        Horizontal {
            altitude: deg(f64::from(up.clamp(-1.0, 1.0)).asin()),
            azimuth: wrap360(deg(f64::from(east).atan2(f64::from(north)))),
        }
    }
}

/// A star's colour from its B-V index: a blackbody's hue, normalised to its brightest
/// channel (Ballesteros's temperature from B-V, then a fit to the Planck locus).
pub fn tint(colour: f32) -> [f32; 3] {
    let bv = colour.clamp(-0.4, 2.0);
    let t = 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62));
    // Tanner Helland's fit of the Planck locus, in kelvin / 100.
    let k = t / 100.0;
    let red = if k <= 66.0 {
        1.0
    } else {
        (329.7 * (k - 60.0).powf(-0.133) / 255.0).clamp(0.0, 1.0)
    };
    let green = if k <= 66.0 {
        ((99.47 * k.ln() - 161.12) / 255.0).clamp(0.0, 1.0)
    } else {
        (288.12 * (k - 60.0).powf(-0.0755) / 255.0).clamp(0.0, 1.0)
    };
    let blue = if k >= 66.0 {
        1.0
    } else if k <= 19.0 {
        0.0
    } else {
        ((138.52 * (k - 10.0).ln() - 305.04) / 255.0).clamp(0.0, 1.0)
    };
    let top = red.max(green).max(blue);
    [red / top, green / top, blue / top]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celestial::coords::to_horizontal;
    use crate::celestial::time::{julian_day, local_sidereal, unix_from_civil};

    fn find(hr: u16) -> (usize, Star) {
        (0..STAR_COUNT)
            .map(|i| (i, star(i)))
            .find(|(_, s)| s.hr == hr)
            .expect("in the table")
    }

    #[test]
    fn the_table_holds_the_catalogue_brightest_first() {
        assert_eq!(TABLE.len(), STAR_COUNT * 8);
        // Sirius (HR 2491): V -1.46, 06h45m08.9s -16 42' 58" J2000.
        let sirius = star(0);
        assert_eq!(sirius.hr, 2491);
        assert!((sirius.magnitude + 1.46).abs() < 0.03);
        assert!(
            (sirius.place.ra - 101.287).abs() < 0.01,
            "{:?}",
            sirius.place
        );
        assert!(
            (sirius.place.dec + 16.716).abs() < 0.01,
            "{:?}",
            sirius.place
        );
        // Acrux (HR 4730): 12h26m35.9s -63 05' 56".
        let (_, acrux) = find(4730);
        assert!((acrux.place.ra - 186.650).abs() < 0.01, "{:?}", acrux.place);
        assert!((acrux.place.dec + 63.099).abs() < 0.01, "{:?}", acrux.place);
        assert!(
            (0..STAR_COUNT - 1).all(|i| star(i).magnitude <= star(i + 1).magnitude),
            "brightest first"
        );
        assert!(star(STAR_COUNT - 1).magnitude <= 5.5);
        // Betelgeuse is red, Rigel blue-white.
        let (_, betelgeuse) = find(2061);
        let (_, rigel) = find(1713);
        assert!(betelgeuse.colour > 1.5 && rigel.colour < 0.0);
    }

    #[test]
    fn the_figures_join_their_own_stars() {
        assert!(
            LINES
                .iter()
                .all(|&(a, b)| (a as usize) < STAR_COUNT && (b as usize) < STAR_COUNT && a != b)
        );
        // The Southern Cross: Acrux to Gacrux (HR 4763) and Mimosa (HR 4853) to Delta (4656).
        let hr = |i: u16| star(i as usize).hr;
        let pairs: Vec<(u16, u16)> = LINES.iter().map(|&(a, b)| (hr(a), hr(b))).collect();
        assert!(pairs.contains(&(4730, 4763)), "{pairs:?}");
        assert!(pairs.contains(&(4853, 4656)), "{pairs:?}");
        // The Pointers: Alpha (5459) and Beta Centauri (5267). Antares (6134) is in Scorpius.
        assert!(pairs.contains(&(5459, 5267)));
        assert!(pairs.iter().any(|&(a, b)| a == 6134 || b == 6134));
    }

    #[test]
    fn the_horizon_turn_agrees_with_the_spherical_formulae() {
        // Sydney, 2026-12-18 22:00 AEDT (11:00 UTC).
        let jd = julian_day(unix_from_civil(2026, 12, 18, 11, 0, 0.0));
        let (lat, lon) = (-33.87, 151.21);
        let lst = local_sidereal(jd, lon);
        let horizon = Horizon::new(lst, lat);
        let mut v = Box::new([[0.0f32; 3]; STAR_COUNT]);
        places(jd, &mut v);
        let angles = precession_angles(jd);
        for i in [0, 3, 10, 19, 500, 2000] {
            let want = to_horizontal(precess(star(i).place, angles), lst, lat);
            let got = horizon.horizontal(v[i]);
            let daz = (got.azimuth - want.azimuth + 540.0).rem_euclid(360.0) - 180.0;
            assert!(
                (got.altitude - want.altitude).abs() < 0.01,
                "{i}: {got:?} {want:?}"
            );
            assert!(
                daz.abs() * rad(want.altitude).cos() < 0.01,
                "{i}: {got:?} {want:?}"
            );
        }
        // Sirius is high in the east on a summer evening in Sydney.
        let sirius = horizon.horizontal(v[0]);
        assert!(sirius.altitude > 25.0 && sirius.azimuth > 60.0 && sirius.azimuth < 140.0);
    }

    #[test]
    fn star_tints_run_from_blue_to_orange() {
        let blue = tint(-0.3);
        let sun = tint(0.65);
        let red = tint(1.85);
        assert!(blue[2] >= blue[0], "{blue:?}");
        assert!(sun[0] >= sun[2] && sun[2] > 0.6, "{sun:?}");
        // About 3300 K: blue about half of red.
        assert!(red[0] == 1.0 && red[2] < 0.6 && red[2] < sun[2], "{red:?}");
    }
}
