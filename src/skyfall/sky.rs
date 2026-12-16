//! The sky behind the clouds: the dusk gradient, a dim low sun with its halo, and three
//! layers of twinkling stars.

use std::f32::consts::{PI, TAU};

use super::{
    noise::{Perlin, Rng},
    palette::hex,
};

/// The sky from the top of the frame (0) to the horizon (1), as sRGB.
pub const SKY: [(f32, u32); 8] = [
    (0.0, 0x040207),
    (0.30, 0x0a0413),
    (0.55, 0x130822),
    (0.74, 0x1c0c2c),
    (0.86, 0x260e28),
    (0.93, 0x331216),
    (0.975, 0x4a1a0c),
    (1.0, 0x5c220a),
];
/// The sea from the horizon (0) to the bottom of the frame (1), as sRGB, where no terrain
/// face covers it: at the horizon, the far ocean faces' hazed colour, so the sliver beyond the
/// last terrain row meets them without a seam.
pub const OCEAN: [(f32, u32); 2] = [(0.0, 0x090511), (1.0, 0x04080a)];

/// `stops` sampled at `at`, interpolated in sRGB as a CSS gradient is.
pub fn gradient(stops: &[(f32, u32)], at: f32) -> [f32; 3] {
    let at = at.clamp(0.0, 1.0);
    let upper = stops
        .iter()
        .position(|&(pos, _)| pos >= at)
        .unwrap_or(stops.len() - 1);
    if upper == 0 {
        return hex(stops[0].1);
    }
    let (p0, c0) = stops[upper - 1];
    let (p1, c1) = stops[upper];
    let t = if p1 > p0 { (at - p0) / (p1 - p0) } else { 1.0 };
    let (a, b) = (hex(c0), hex(c1));
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The sun: a dim disc just above the horizon, right of centre. Its direction is the scene's
/// light.
pub struct Sun {
    /// World azimuth in radians.
    pub azimuth: f32,
    /// Elevation of the disc's centre in radians.
    pub elevation: f32,
    /// Angular radius in radians.
    pub radius: f32,
}

pub const SUN: Sun = Sun {
    // 17.5% of the width right of centre at a 70-degree field of view and no yaw.
    azimuth: 0.240,
    elevation: 0.040,
    radius: 0.0185,
};
/// The disc deepens from ember gold at its limb to this at its core.
const SUN_CORE: u32 = 0x7a3a12;
const SUN_LIMB: u32 = 0x6a3010;
const HALO: u32 = 0x5a2410;
/// How far the halo reaches, in disc radii.
pub const HALO_REACH: f32 = 14.0;
const HALO_LUT: usize = 1024;

impl Sun {
    /// The unit vector toward the sun: x right, y up, z ahead at zero yaw.
    pub fn light(&self) -> [f32; 3] {
        let (sa, ca) = self.azimuth.sin_cos();
        let (se, ce) = self.elevation.sin_cos();
        [sa * ce, se, ca * ce]
    }

    /// The disc's colour at `r` disc radii from its centre, and its coverage there.
    pub fn disc(&self, r: f32, pixel_radius: f32) -> ([f32; 3], f32) {
        let (core, limb) = (hex(SUN_CORE), hex(SUN_LIMB));
        let t = (r * r).min(1.0);
        let colour = std::array::from_fn(|i| core[i] + (limb[i] - core[i]) * t);
        // Antialias the edge over one pixel.
        let coverage = ((1.0 - r) * pixel_radius + 0.5).clamp(0.0, 1.0);
        (colour, coverage)
    }
}

/// The halo's additive colour by squared distance from the sun's centre, in units of
/// `HALO_REACH` disc radii: index `r² / reach² * (HALO_LUT - 1)`.
pub fn halo_table() -> Vec<[f32; 3]> {
    let halo = hex(HALO);
    (0..HALO_LUT)
        .map(|i| {
            let r = (i as f32 / (HALO_LUT - 1) as f32).sqrt() * HALO_REACH;
            let inner = 0.55 / (1.0 + (r / 1.6).powi(2)).powf(1.5);
            let broad = 0.22 / (1.0 + (r / 5.5).powi(2));
            // Fade to exactly zero at the reach so the halo has no edge.
            let edge = 1.0 - smoothstep(0.7, 1.0, r / HALO_REACH);
            halo.map(|c| c * (inner + broad) * edge)
        })
        .collect()
}

pub fn halo_at(table: &[[f32; 3]], r2_over_reach2: f32) -> [f32; 3] {
    if r2_over_reach2 >= 1.0 {
        return [0.0; 3];
    }
    table[(r2_over_reach2 * (table.len() - 1) as f32) as usize]
}

/// Stars fade out between these positions down the sky gradient (0 top, 1 horizon), before
/// the horizon glow starts.
pub const STAR_FADE: (f32, f32) = (0.48, 0.74);

pub fn star_visibility(sky_pos: f32) -> f32 {
    1.0 - smoothstep(STAR_FADE.0, STAR_FADE.1, sky_pos)
}

pub struct StarLayer {
    pub count: usize,
    /// How much of the camera's yaw and pitch this layer follows.
    pub parallax: f32,
    /// The range of sRGB values a star adds at full twinkle.
    pub value: (f32, f32),
    /// The brightest fraction of the layer drawn as one-pixel crosses.
    pub crosses: f32,
}

pub const STAR_LAYERS: [StarLayer; 3] = [
    // Far: many, tiny, very dim.
    StarLayer {
        count: 5200,
        parallax: 0.92,
        value: (7.0, 17.0),
        crosses: 0.0,
    },
    // Mid.
    StarLayer {
        count: 1300,
        parallax: 1.0,
        value: (15.0, 30.0),
        crosses: 0.0,
    },
    // Near: few, slightly brighter, still well under 25% Y'.
    StarLayer {
        count: 160,
        parallax: 1.08,
        value: (28.0, 46.0),
        crosses: 0.15,
    },
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Star {
    pub layer: usize,
    pub azimuth: f32,
    /// The azimuth's sine and cosine, so projecting needs no trigonometry per frame.
    pub sin_az: f32,
    pub cos_az: f32,
    pub tan_el: f32,
    /// The colour a star adds at full twinkle, as sRGB values.
    pub colour: [f32; 3],
    pub cross: bool,
    pub period: f32,
    pub phase: f32,
    /// How far twinkling dims the star, as a fraction of its brightness.
    pub depth: f32,
}

/// Stars sit between these tangents of elevation; the top of a 70-degree view is about 0.6.
const STAR_TAN_EL: (f32, f32) = (0.0, 0.8);
const TWINKLE_PERIOD: (f32, f32) = (4.0, 11.0);
const TWINKLE_DEPTH: (f32, f32) = (0.10, 0.40);

/// Every star, for a seed: placed all around the sky, clumped by fBm so the field has some
/// structure, brightest stars last within each layer.
pub fn stars(seed: u64) -> Vec<Star> {
    let mut rng = Rng::new(seed ^ 0x5741_5253);
    let clumps = Perlin::new(seed ^ 0x434c_554d);
    let mut stars = Vec::with_capacity(STAR_LAYERS.iter().map(|l| l.count).sum());
    for (layer, spec) in STAR_LAYERS.iter().enumerate() {
        let first = stars.len();
        while stars.len() - first < spec.count {
            let azimuth = rng.range(-PI, PI);
            let tan_el = rng.range(STAR_TAN_EL.0, STAR_TAN_EL.1);
            let density = clumps.fbm2(azimuth * 2.0, tan_el * 6.0, 3, 2.0, 0.5);
            if rng.unit() > 0.35 + 0.65 * smoothstep(-0.3, 0.4, density) {
                continue;
            }
            let brightness = rng.unit();
            let value = spec.value.0 + (spec.value.1 - spec.value.0) * brightness;
            // Slightly blue-white to slightly warm.
            let warmth = rng.range(-1.0, 1.0);
            let tint = [1.0 + 0.10 * warmth, 1.0, 1.0 - 0.12 * warmth];
            stars.push(Star {
                layer,
                azimuth,
                sin_az: azimuth.sin(),
                cos_az: azimuth.cos(),
                tan_el,
                colour: tint.map(|t| t * value),
                cross: brightness >= 1.0 - spec.crosses,
                period: rng.range(TWINKLE_PERIOD.0, TWINKLE_PERIOD.1),
                phase: rng.range(0.0, TAU),
                depth: rng.range(TWINKLE_DEPTH.0, TWINKLE_DEPTH.1),
            });
        }
    }
    stars
}

/// The twinkle factor at `time`: a slow, smooth swing between `1 - depth` and 1.
pub fn twinkle(star: &Star, time: f64) -> f32 {
    let phase = (time % f64::from(star.period)) as f32 / star.period * TAU + star.phase;
    1.0 - star.depth * 0.5 * (1.0 - phase.cos())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skyfall::palette::{LUMA_CAP, luma};

    #[test]
    fn gradient_hits_its_stops() {
        for (pos, rgb) in SKY {
            assert_eq!(gradient(&SKY, pos), hex(rgb), "{pos}");
        }
        assert_eq!(gradient(&SKY, -1.0), hex(0x040207));
        assert_eq!(gradient(&SKY, 2.0), hex(0x5c220a));
    }

    #[test]
    fn stars_are_deterministic_for_a_seed() {
        let a = stars(42);
        assert_eq!(a, stars(42));
        assert_ne!(a, stars(43));
        assert_eq!(a.len(), STAR_LAYERS.iter().map(|l| l.count).sum::<usize>());
        for (layer, spec) in STAR_LAYERS.iter().enumerate() {
            assert_eq!(a.iter().filter(|s| s.layer == layer).count(), spec.count);
        }
        assert!(a.iter().any(|s| s.cross) && a.iter().all(|s| !s.cross || s.layer == 2));
    }

    #[test]
    fn stars_stay_dim() {
        let top = hex(SKY[0].1);
        for star in stars(1) {
            let lit: [f32; 3] = std::array::from_fn(|i| top[i] + star.colour[i]);
            let limit = if star.layer == 2 { 0.25 } else { 0.15 };
            assert!(luma(lit) < limit, "{star:?} is {}", luma(lit));
        }
    }

    #[test]
    fn twinkling_never_steps_fast_enough_to_strobe() {
        // No change between 60 Hz frames exceeds 2% of the star's current brightness.
        for star in stars(7).iter().step_by(13) {
            for i in 0..2000 {
                let t = i as f64 * 0.37;
                let (a, b) = (twinkle(star, t), twinkle(star, t + 1.0 / 60.0));
                assert!((b - a).abs() <= 0.02 * a, "{star:?} at {t}: {a} -> {b}");
                assert!((1.0 - star.depth - 1e-6..=1.0 + 1e-6).contains(&a));
            }
        }
    }

    #[test]
    fn the_sun_is_low_dim_and_lights_from_the_right() {
        let light = SUN.light();
        assert!((light.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(light[0] > 0.0 && light[1] > 0.0 && light[1] < 0.1);
        let (core, _) = SUN.disc(0.0, 10.0);
        assert!(luma(core) <= LUMA_CAP);
        // The disc's bottom clears the horizon.
        const { assert!(SUN.elevation - SUN.radius > 0.0) };
        let table = halo_table();
        assert!(luma(halo_at(&table, 0.0)) < 0.25);
        assert_eq!(halo_at(&table, 1.0), [0.0; 3]);
        assert!(luma(table[HALO_LUT - 1]) < 1e-4);
    }
}
