//! The Milky Way's glow: the band's brightness from [`crate::celestial::galaxy`], mottled by a
//! tileable spectral field, baked once into a table over galactic longitude and latitude. The
//! scene looks it up through a turn from its own east, north and up to galactic axes, which
//! the heavens keep current as the sky turns.

use std::f32::consts::{PI, TAU};

use crate::celestial::{
    Equatorial,
    galaxy::{Galactic, brightness, galactic},
};

use super::{
    fft::{Fft2, spectral_pair},
    noise::Rng,
    sky::smoothstep,
};

/// Texels round the galactic equator (half a degree each) and from pole to pole.
const WIDTH: usize = 720;
const HEIGHT: usize = 360;
/// The mottling field: tileable, wrapped once round in longitude, as fine in latitude.
const FIELD: usize = 256;
const MOTTLE_BETA: f32 = 2.4;
/// How much of the band the mottling can take away.
const MOTTLE_DEPTH: f32 = 0.5;

pub struct MilkyWay {
    /// The glow, 0 to 1, by latitude row then longitude.
    table: Box<[f32]>,
}

impl MilkyWay {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x4d57_4159);
        let mut fft = Fft2::new(FIELD);
        let (mottle, _) = spectral_pair(&mut fft, MOTTLE_BETA, &mut rng);
        let mut table = vec![0.0f32; WIDTH * HEIGHT];
        for (j, row) in table.chunks_exact_mut(WIDTH).enumerate() {
            let b = (j as f64 + 0.5) / HEIGHT as f64 * 180.0 - 90.0;
            for (i, texel) in row.iter_mut().enumerate() {
                let l = (i as f64 + 0.5) / WIDTH as f64 * 360.0;
                let band = brightness(Galactic { l, b });
                if band < 1e-3 {
                    continue;
                }
                let (u, v) = (i * FIELD / WIDTH, (j * FIELD / WIDTH) % FIELD);
                let m = smoothstep(-1.5, 1.5, mottle[v * FIELD + u]);
                // The square root keeps the band's shape but lifts it away from the core: to
                // the eye, Carina and the Cross are nearly as bright as Sagittarius, and at
                // under 2% luma at the core the rest would not show.
                *texel = band.sqrt() * (1.0 - MOTTLE_DEPTH + MOTTLE_DEPTH * m);
            }
        }
        Self {
            table: table.into_boxed_slice(),
        }
    }

    /// The glow toward a galactic unit vector, 0 to 1.
    pub fn at(&self, g: [f32; 3]) -> f32 {
        let b = g[2].clamp(-1.0, 1.0).asin();
        let l = g[1].atan2(g[0]);
        let i = ((l / TAU).rem_euclid(1.0) * WIDTH as f32) as usize;
        let j = ((b / PI + 0.5) * HEIGHT as f32) as usize;
        self.table[j.min(HEIGHT - 1) * WIDTH + i.min(WIDTH - 1)]
    }
}

/// The turn from equatorial unit vectors to galactic ones, as rows: its columns are the
/// galactic unit vectors of the equatorial axes, from [`galactic`].
pub fn equatorial_to_galactic() -> [[f32; 3]; 3] {
    let column = |ra: f64, dec: f64| {
        let g = galactic(Equatorial { ra, dec });
        let (l, b) = (g.l.to_radians(), g.b.to_radians());
        [b.cos() * l.cos(), b.cos() * l.sin(), b.sin()].map(|c| c as f32)
    };
    let columns = [column(0.0, 0.0), column(90.0, 0.0), column(0.0, 90.0)];
    std::array::from_fn(|r| std::array::from_fn(|c| columns[c][r]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn towards(l: f32, b: f32) -> [f32; 3] {
        let (l, b) = (l.to_radians(), b.to_radians());
        [b.cos() * l.cos(), b.cos() * l.sin(), b.sin()]
    }

    #[test]
    fn the_glow_lies_along_the_band_mottled_and_never_over_one() {
        let milky = MilkyWay::new(1);
        assert!(milky.table.iter().all(|&v| (0.0..=1.0).contains(&v)));
        // Off the plane, nothing; along it, the most toward the centre.
        for l in [0.0f32, 90.0, 180.0, 270.0] {
            assert_eq!(milky.at(towards(l, 60.0)), 0.0, "l {l}");
            assert_eq!(milky.at(towards(l, -60.0)), 0.0, "l {l}");
        }
        let along = |l0: f32| -> f32 {
            (0..40)
                .map(|k| milky.at(towards(l0 + k as f32 * 0.5, -3.0)))
                .sum::<f32>()
                / 40.0
        };
        assert!(
            along(-10.0) > 1.4 * along(170.0),
            "{} {}",
            along(-10.0),
            along(170.0)
        );
        assert!(along(170.0) > 0.0);
        // Mottled: against the smooth band, the glow along the plane varies.
        let samples: Vec<f32> = (0..200)
            .map(|k| {
                let (l, b) = (-50.0 + k as f32 * 0.25, -3.0f32);
                let band = brightness(Galactic {
                    l: f64::from(l),
                    b: f64::from(b),
                });
                milky.at(towards(l, b)) / band.sqrt()
            })
            .collect();
        let (lo, hi) = samples
            .iter()
            .fold((f32::MAX, 0.0f32), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(hi > 1.3 * lo, "{lo}..{hi}");
    }

    #[test]
    fn the_equatorial_turn_matches_the_galactic_formulae() {
        let turn = equatorial_to_galactic();
        for (ra, dec) in [
            (266.4f64, -29.0f64),
            (310.4, 45.3),
            (83.6, 22.0),
            (187.8, -63.1),
        ] {
            let g = galactic(Equatorial { ra, dec });
            let (a, d) = (ra.to_radians(), dec.to_radians());
            let v = [d.cos() * a.cos(), d.cos() * a.sin(), d.sin()].map(|c| c as f32);
            let t = turn.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
            let b = f64::from(t[2].asin().to_degrees());
            let l = f64::from(t[1].atan2(t[0]).to_degrees()).rem_euclid(360.0);
            assert!((b - g.b).abs() < 0.01, "{ra} {dec}: b {b} not {}", g.b);
            let off = (l - g.l + 540.0).rem_euclid(360.0) - 180.0;
            assert!(off.abs() < 0.02, "{ra} {dec}: l {l} not {}", g.l);
        }
    }
}
