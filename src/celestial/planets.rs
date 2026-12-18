//! The bright planets, from JPL's "Approximate Positions of the Planets", table 1: Keplerian
//! elements and their rates at J2000, good to a few arcminutes over 1800-2050. Heliocentric
//! ecliptic places, less the earth-moon barycentre's, give geocentric ones; then equatorial
//! (J2000) and precessed to the date. Magnitudes follow a simple phase law.

use super::{
    coords::{Equatorial, precess, precession_angles},
    deg, rad,
    time::centuries,
    wrap360,
};

/// The planets drawn in the sky.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Planet {
    Mercury,
    Venus,
    Mars,
    Jupiter,
    Saturn,
}

pub const PLANETS: [Planet; 5] = [
    Planet::Mercury,
    Planet::Venus,
    Planet::Mars,
    Planet::Jupiter,
    Planet::Saturn,
];

/// a (au), e, I, L, long. perihelion, long. node (degrees), and their rates per century.
type Elements = ([f64; 6], [f64; 6]);

const MERCURY: Elements = (
    [
        0.387_099_27,
        0.205_635_93,
        7.004_979_02,
        252.250_323_50,
        77.457_796_28,
        48.330_765_93,
    ],
    [
        0.000_000_37,
        0.000_019_06,
        -0.005_947_49,
        149_472.674_111_75,
        0.160_476_89,
        -0.125_340_81,
    ],
);
const VENUS: Elements = (
    [
        0.723_335_66,
        0.006_776_72,
        3.394_676_05,
        181.979_099_50,
        131.602_467_18,
        76.679_842_55,
    ],
    [
        0.000_003_90,
        -0.000_041_07,
        -0.000_788_90,
        58_517.815_387_29,
        0.002_683_29,
        -0.277_694_18,
    ],
);
const EARTH: Elements = (
    [
        1.000_002_61,
        0.016_711_23,
        -0.000_015_31,
        100.464_571_66,
        102.937_681_93,
        0.0,
    ],
    [
        0.000_005_62,
        -0.000_043_92,
        -0.012_946_68,
        35_999.372_449_81,
        0.323_273_64,
        0.0,
    ],
);
const MARS: Elements = (
    [
        1.523_710_34,
        0.093_394_10,
        1.849_691_42,
        -4.553_432_05,
        -23.943_629_59,
        49.559_538_91,
    ],
    [
        0.000_018_47,
        0.000_078_82,
        -0.008_131_31,
        19_140.302_684_99,
        0.444_410_88,
        -0.292_573_43,
    ],
);
const JUPITER: Elements = (
    [
        5.202_887_00,
        0.048_386_24,
        1.304_396_95,
        34.396_440_51,
        14.728_479_83,
        100.473_909_09,
    ],
    [
        -0.000_116_07,
        -0.000_132_53,
        -0.001_837_14,
        3_034.746_127_75,
        0.212_526_68,
        0.204_691_06,
    ],
);
const SATURN: Elements = (
    [
        9.536_675_94,
        0.053_861_79,
        2.485_991_87,
        49.954_244_23,
        92.598_878_31,
        113.662_424_48,
    ],
    [
        -0.001_250_60,
        -0.000_509_91,
        0.001_936_09,
        1_222.493_622_01,
        -0.418_972_16,
        -0.288_677_94,
    ],
);

/// The J2000 obliquity, for turning J2000 ecliptic places equatorial.
const EPS_J2000: f64 = 23.439_28;

impl Planet {
    fn elements(self) -> &'static Elements {
        match self {
            Self::Mercury => &MERCURY,
            Self::Venus => &VENUS,
            Self::Mars => &MARS,
            Self::Jupiter => &JUPITER,
            Self::Saturn => &SATURN,
        }
    }

    /// Absolute magnitude, and the phase law's coefficients on the phase angle (degrees) and
    /// its square and cube (Meeus chapter 41; Saturn without its rings).
    fn brightness(self) -> (f64, [f64; 3]) {
        match self {
            Self::Mercury => (-0.42, [0.038_0, -0.000_273, 0.000_002]),
            Self::Venus => (-4.40, [0.000_9, 0.000_239, -0.000_000_65]),
            Self::Mars => (-1.52, [0.016, 0.0, 0.0]),
            Self::Jupiter => (-9.40, [0.005, 0.0, 0.0]),
            Self::Saturn => (-8.88, [0.044, 0.0, 0.0]),
        }
    }

    /// A subtle tint, sRGB 0 to 1: Venus white, Mars ruddy, Jupiter cream, Saturn pale gold.
    pub fn tint(self) -> [f32; 3] {
        match self {
            Self::Mercury => [0.96, 0.94, 0.90],
            Self::Venus => [1.0, 1.0, 0.98],
            Self::Mars => [1.0, 0.78, 0.64],
            Self::Jupiter => [1.0, 0.96, 0.86],
            Self::Saturn => [1.0, 0.93, 0.76],
        }
    }
}

/// Heliocentric ecliptic J2000 position (au) from elements at `t` centuries.
fn heliocentric((base, rate): &Elements, t: f64) -> [f64; 3] {
    let el: [f64; 6] = std::array::from_fn(|i| base[i] + rate[i] * t);
    let [a, e, inc, l, varpi, node] = el;
    let omega = varpi - node;
    let m = wrap360(l - varpi + 180.0) - 180.0;
    // Kepler's equation, by Newton's method from M + e sin M.
    let (mr, mut ea) = (rad(m), rad(m) + e * rad(m).sin());
    for _ in 0..8 {
        ea -= (ea - e * ea.sin() - mr) / (1.0 - e * ea.cos());
    }
    let (xp, yp) = (a * (ea.cos() - e), a * (1.0 - e * e).sqrt() * ea.sin());
    let (w, n, i) = (rad(omega), rad(node), rad(inc));
    [
        (w.cos() * n.cos() - w.sin() * n.sin() * i.cos()) * xp
            + (-w.sin() * n.cos() - w.cos() * n.sin() * i.cos()) * yp,
        (w.cos() * n.sin() + w.sin() * n.cos() * i.cos()) * xp
            + (-w.sin() * n.sin() + w.cos() * n.cos() * i.cos()) * yp,
        (w.sin() * i.sin()) * xp + (w.cos() * i.sin()) * yp,
    ]
}

/// A planet seen from the earth at Julian day `jd`: its place (equatorial, of date) and its
/// visual magnitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub place: Equatorial,
    pub magnitude: f64,
}

pub fn planet(planet: Planet, jd: f64) -> Seen {
    let t = centuries(jd);
    let p = heliocentric(planet.elements(), t);
    let earth = heliocentric(&EARTH, t);
    let g = [p[0] - earth[0], p[1] - earth[1], p[2] - earth[2]];
    let e = rad(EPS_J2000);
    let (x, y, z) = (
        g[0],
        g[1] * e.cos() - g[2] * e.sin(),
        g[1] * e.sin() + g[2] * e.cos(),
    );
    let delta = (x * x + y * y + z * z).sqrt();
    let j2000 = Equatorial {
        ra: wrap360(deg(y.atan2(x))),
        dec: deg((z / delta).asin()),
    };
    let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let re = (earth[0] * earth[0] + earth[1] * earth[1] + earth[2] * earth[2]).sqrt();
    // The phase angle, sun-planet-earth.
    let cos_i = ((r * r + delta * delta - re * re) / (2.0 * r * delta)).clamp(-1.0, 1.0);
    let (h, [k1, k2, k3]) = planet.brightness();
    let i = deg(cos_i.acos());
    Seen {
        place: precess(j2000, precession_angles(jd)),
        magnitude: h + 5.0 * (r * delta).log10() + k1 * i + k2 * i * i + k3 * i * i * i,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn venus_matches_meeus() {
        // Meeus example 33.a: Venus at 1992 December 20, 0h TD (JD 2448976.5): apparent RA
        // 21h04m41.454s (316.172725), Dec -18 53' 16.84" (-18.888011). Light time,
        // aberration and nutation (left out here) move it by under 0.02 degrees.
        let v = planet(Planet::Venus, 2_448_976.5);
        eprintln!("VENUS {v:?}");
        assert!((v.place.ra - 316.172_725).abs() < 0.2, "{v:?}");
        assert!((v.place.dec + 18.888_011).abs() < 0.2, "{v:?}");
        assert!((-4.8..-3.8).contains(&v.magnitude), "{v:?}");
    }

    #[test]
    fn the_planets_keep_near_the_ecliptic_and_shine_about_right() {
        // Over a few years: each stays within its inclination's reach of the ecliptic and its
        // magnitude within its usual range.
        for planet_ in PLANETS {
            let (mut faint, mut bright) = (f64::MIN, f64::MAX);
            for k in 0..120 {
                let jd = 2_460_000.5 + f64::from(k) * 15.0;
                let s = planet(planet_, jd);
                faint = faint.max(s.magnitude);
                bright = bright.min(s.magnitude);
                // Ecliptic latitude from the equatorial place.
                let (a, d, e) = (rad(s.place.ra), rad(s.place.dec), rad(EPS_J2000));
                let beta = deg((d.sin() * e.cos() - d.cos() * e.sin() * a.sin()).asin());
                assert!(beta.abs() < 9.0, "{planet_:?} at {jd}: {beta}");
            }
            eprintln!("PLANET {planet_:?}: magnitude {bright:.1}..{faint:.1}");
            let (lo, hi) = match planet_ {
                Planet::Mercury => (-2.8, 6.0),
                Planet::Venus => (-5.0, -3.4),
                Planet::Mars => (-3.0, 2.0),
                Planet::Jupiter => (-3.0, -1.6),
                Planet::Saturn => (-0.6, 1.6),
            };
            assert!(
                bright >= lo && faint <= hi,
                "{planet_:?}: {bright}..{faint}"
            );
        }
    }
}
