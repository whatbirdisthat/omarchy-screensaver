//! Moods: every colour the scene draws with, and the sun that lights it, in one palette.
//! Layers read only from the [`Mood`] they are given. `--mood night|dawn|gloaming|auto` picks
//! one; `auto` goes by the local hour.

use anyhow::{Result, bail};

use super::{
    palette::hex,
    sky::{Sun, halo_table, smoothstep},
};

/// One mood's palette. Gradients are `(position, 0xRRGGBB)` stops in sRGB.
#[derive(Debug, PartialEq)]
pub struct Mood {
    pub name: &'static str,
    /// The sky from the top of the frame (0) to the horizon (1).
    pub sky: &'static [(f32, u32)],
    pub sun: Sun,
    /// The disc deepens from its limb to its core.
    pub sun_core: u32,
    pub sun_limb: u32,
    /// The halo's additive colour at full strength.
    pub halo: u32,
    /// How much of a star's value shows, and where stars fade out down the sky (0 top,
    /// 1 horizon).
    pub star_strength: f32,
    pub star_fade: (f32, f32),
    /// How strongly the constellation figures show, as stars fade down the sky.
    pub figures: f32,
    /// How strongly the moon shows against this sky, 0 to 1.
    pub moon: f32,
    /// How strongly the Milky Way's glow shows, as stars fade down the sky.
    pub milky_way: f32,
    /// Clouds: the dark ramp by sky position and density, the lit ramp by light.
    pub cloud_dark: &'static [(f32, u32)],
    pub cloud_lit: &'static [(f32, u32)],
    /// Filled faces, dark to lit in relief, and the haze over distance.
    pub land_dark: u32,
    pub land_lit: u32,
    pub ocean_dark: u32,
    pub ocean_lit: u32,
    pub haze: u32,
    pub haze_strength: f32,
    /// Wireframe lines by brightness, and the shockwave's pulse.
    pub land_lines: &'static [(f32, u32)],
    pub ocean_lines: &'static [(f32, u32)],
    pub pulse: u32,
    /// The most of a pixel the dissolved sea grid's sheen covers, and the sun glint's
    /// strength on sea lines.
    pub sheen: f32,
    pub glint: f32,
    /// No pixel's Y' goes past this.
    pub luma_cap: f32,
    /// Meteors: the head and trail, an impact's flash, a crater's and hot rock's ember, the
    /// dust they raise and the water an ocean strike throws up; and the brightest Y' a flash
    /// may reach, over its small area.
    pub meteor_head: u32,
    pub meteor_trail: u32,
    pub flash: u32,
    pub ember: u32,
    pub dust: u32,
    pub water: u32,
    pub object_cap: f32,
    /// How strongly virga shows under the low clouds, 0 to 1.
    pub virga: f32,
}

/// Today's dusk: deep violet, an ember sun, bottle-green wireframe.
pub static NIGHT: Mood = Mood {
    name: "night",
    sky: &[
        (0.0, 0x040207),
        (0.30, 0x0a0413),
        (0.55, 0x130822),
        (0.74, 0x1c0c2c),
        (0.86, 0x260e28),
        (0.93, 0x331216),
        (0.975, 0x4a1a0c),
        (1.0, 0x5c220a),
    ],
    sun: Sun {
        // 21% of the width right of centre at a 70-degree field of view and no yaw, six
        // degrees up: clear of the far coast, crossed but not buried by the low cloud band.
        azimuth: 0.30,
        elevation: 0.105,
        radius: 0.0185,
    },
    sun_core: 0x7a3a12,
    sun_limb: 0x6a3010,
    halo: 0x5a2410,
    star_strength: 1.0,
    star_fade: (0.48, 0.74),
    figures: 1.0,
    moon: 1.0,
    milky_way: 1.0,
    cloud_dark: &[
        (0.0, 0x030205),
        (0.45, 0x08040c),
        (0.8, 0x0e0610),
        (1.0, 0x14080c),
    ],
    cloud_lit: &[(0.0, 0x2a1424), (0.45, 0x44190f), (1.0, 0x6e2c0c)],
    land_dark: 0x010201,
    land_lit: 0x172206,
    ocean_dark: 0x010406,
    ocean_lit: 0x031014,
    haze: 0x22091a,
    haze_strength: 0.25,
    land_lines: &[
        (0.0, 0x000402),
        (0.30, 0x010b05),
        (0.55, 0x03160a),
        (0.80, 0x072914),
        (1.0, 0x0f4524),
    ],
    ocean_lines: &[(0.0, 0x000303), (0.55, 0x02120f), (1.0, 0x063530)],
    pulse: 0x1a5c34,
    sheen: 0.35,
    glint: 0.3,
    luma_cap: 0.35,
    meteor_head: 0xe8b050,
    meteor_trail: 0xb88438,
    flash: 0xffe8c0,
    ember: 0xd05818,
    dust: 0x5a4a3a,
    water: 0x4a7070,
    object_cap: 0.5,
    virga: 0.3,
};

/// Golden dawn: a low gold sun, apricot and honey fading up into pale clear blue, cool
/// blue-grey ranges rimmed with gold, a sea carrying a gold glint path.
pub static DAWN: Mood = Mood {
    name: "dawn",
    sky: &[
        (0.0, 0x15273d),
        (0.30, 0x1c364c),
        (0.55, 0x2a4156),
        (0.74, 0x455259),
        (0.86, 0x655a4b),
        (0.93, 0x7c623e),
        (0.975, 0x8c663a),
        (1.0, 0x966d3c),
    ],
    sun: Sun {
        azimuth: 0.30,
        elevation: 0.09,
        radius: 0.0185,
    },
    sun_core: 0xfff0c8,
    sun_limb: 0xf8c878,
    halo: 0x7a5220,
    star_strength: 0.12,
    star_fade: (0.0, 0.2),
    figures: 0.0,
    moon: 0.45,
    milky_way: 0.0,
    cloud_dark: &[
        (0.0, 0x3b485b),
        (0.45, 0x4b5565),
        (0.8, 0x625e6a),
        (1.0, 0x736262),
    ],
    cloud_lit: &[(0.0, 0x9a7a88), (0.45, 0xd09a78), (1.0, 0xf8c47c)],
    land_dark: 0x182030,
    land_lit: 0x6a5628,
    ocean_dark: 0x0e1a26,
    ocean_lit: 0x1e2e3c,
    haze: 0x7a6e6a,
    haze_strength: 0.25,
    land_lines: &[
        (0.0, 0x1e2632),
        (0.30, 0x2c3640),
        (0.55, 0x404c54),
        (0.80, 0x5a686c),
        (1.0, 0x768484),
    ],
    ocean_lines: &[(0.0, 0x22344a), (0.55, 0x4a6274), (1.0, 0xb89c60)],
    pulse: 0xc8a060,
    sheen: 0.14,
    glint: 0.7,
    // Half a level under the brief, for the dither.
    luma_cap: 0.645,
    meteor_head: 0xfff0b0,
    meteor_trail: 0xd8b070,
    flash: 0xffffff,
    ember: 0xff7a30,
    dust: 0x8a7a6a,
    water: 0xd8e4e8,
    object_cap: 0.645,
    virga: 1.0,
};

/// Gloaming: deep muted blues, slate and violet, a dim disc on the horizon under a pink and
/// violet afterglow, the first stars high up.
pub static GLOAMING: Mood = Mood {
    name: "gloaming",
    sky: &[
        (0.0, 0x141c32),
        (0.30, 0x1c233f),
        (0.55, 0x2a2c4a),
        (0.74, 0x403453),
        (0.86, 0x5c405a),
        (0.93, 0x764f62),
        (0.975, 0x8a5a65),
        (1.0, 0x956269),
    ],
    sun: Sun {
        azimuth: 0.30,
        elevation: 0.022,
        radius: 0.0185,
    },
    sun_core: 0xd89090,
    sun_limb: 0xb87080,
    halo: 0x4a2a3a,
    star_strength: 0.45,
    star_fade: (0.22, 0.48),
    figures: 0.0,
    moon: 0.7,
    milky_way: 0.0,
    cloud_dark: &[
        (0.0, 0x1a1e30),
        (0.45, 0x242638),
        (0.8, 0x302c42),
        (1.0, 0x3c3046),
    ],
    cloud_lit: &[(0.0, 0x463a56), (0.45, 0x7e5670), (1.0, 0xb47882)],
    land_dark: 0x10141e,
    land_lit: 0x343a50,
    ocean_dark: 0x141c2c,
    ocean_lit: 0x2e3a54,
    haze: 0x584870,
    haze_strength: 0.35,
    land_lines: &[
        (0.0, 0x12161e),
        (0.30, 0x1c2230),
        (0.55, 0x2a3244),
        (0.80, 0x3c465c),
        (1.0, 0x525c76),
    ],
    ocean_lines: &[(0.0, 0x1a2234), (0.55, 0x323c54), (1.0, 0x9a7084)],
    pulse: 0xa88aa0,
    sheen: 0.3,
    glint: 0.5,
    // Half a level under the brief, for the dither.
    luma_cap: 0.545,
    meteor_head: 0xf0c878,
    meteor_trail: 0xa88060,
    flash: 0xfff0e0,
    ember: 0xe86828,
    dust: 0x5a5068,
    water: 0xa8b8d0,
    object_cap: 0.55,
    virga: 1.0,
};

impl Mood {
    /// The disc's colour at `r` disc radii from its centre, and its coverage there.
    pub fn sun_disc(&self, r: f32, pixel_radius: f32) -> ([f32; 3], f32) {
        let (core, limb) = (hex(self.sun_core), hex(self.sun_limb));
        let t = (r * r).min(1.0);
        let colour = std::array::from_fn(|i| core[i] + (limb[i] - core[i]) * t);
        // Antialias the edge over one pixel.
        let coverage = ((1.0 - r) * pixel_radius + 0.5).clamp(0.0, 1.0);
        (colour, coverage)
    }

    /// How much of a star shows at `sky_pos` down the sky (0 top, 1 horizon).
    pub fn star_visibility(&self, sky_pos: f32) -> f32 {
        self.star_strength * (1.0 - smoothstep(self.star_fade.0, self.star_fade.1, sky_pos))
    }

    /// The scale faces are packed at: sRGB values times this, in a byte. The largest power of
    /// two, up to 8, that holds the brightest face this mood can fill, so dark moods keep
    /// eighth-of-a-step precision until the dither.
    pub fn face_scale(&self) -> f32 {
        let top = |c: u32| ((c >> 16) & 0xff).max((c >> 8) & 0xff).max(c & 0xff) as f32;
        let lit = [
            self.land_lit,
            self.ocean_lit,
            self.land_dark,
            self.ocean_dark,
        ]
        .map(top)
        .into_iter()
        .fold(0.0f32, f32::max);
        // The land cover tints (terrain.rs) lift faces up to half again: snow.
        let brightest =
            lit * 1.5 * (1.0 - self.haze_strength) + top(self.haze) * self.haze_strength;
        let mut scale = 8.0;
        while scale > 1.0 && brightest * scale > 255.0 {
            scale /= 2.0;
        }
        scale
    }

    /// The halo's lookup table.
    pub fn halo_table(&self) -> Vec<[f32; 3]> {
        halo_table(self.halo)
    }
}

/// The moods by name.
pub static MOODS: [&Mood; 3] = [&NIGHT, &DAWN, &GLOAMING];

/// The mood for a local hour, 0 to 23: night from 21:00 to 09:00, dawn until noon, then
/// gloaming.
pub fn for_hour(hour: u32) -> &'static Mood {
    match hour {
        9..=11 => &DAWN,
        12..=20 => &GLOAMING,
        _ => &NIGHT,
    }
}

/// `night`, `dawn`, `gloaming`, or `auto` for the mood of the local hour now.
pub fn by_name(name: &str) -> Result<&'static Mood> {
    if name == "auto" {
        return Ok(for_hour(local_hour()));
    }
    match MOODS.iter().find(|mood| mood.name == name) {
        Some(mood) => Ok(mood),
        None => bail!("--mood expects night, dawn, gloaming or auto, got '{name}'"),
    }
}

/// The local hour now, from the C library's view of the time zone; midnight if it has none.
pub fn local_hour() -> u32 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as libc::time_t;
    // SAFETY: localtime_r only reads `now` and writes the `tm` it is given; both live here.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let filled = unsafe { libc::localtime_r(&now, &mut tm) };
    if filled.is_null() {
        return 0;
    }
    tm.tm_hour.clamp(0, 23) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::skyfall::{palette::luma, sky::halo_at};

    #[test]
    fn each_sun_is_up_lights_from_the_right_and_stays_under_its_cap() {
        for mood in MOODS {
            let light = mood.sun.light();
            assert!((light.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(
                light[0] > 0.0 && light[1] > 0.0 && light[1] < 0.15,
                "{}",
                mood.name
            );
            // The disc's bottom clears the horizon.
            assert!(mood.sun.elevation - mood.sun.radius > 0.0, "{}", mood.name);
            let table = mood.halo_table();
            assert!(luma(halo_at(&table, 0.0)) < mood.luma_cap, "{}", mood.name);
            assert_eq!(halo_at(&table, 1.0), [0.0; 3]);
            assert!(luma(table[table.len() - 1]) < 1e-4);
        }
        // Night's sun clears the far coast: five to seven degrees up.
        assert!((0.087..=0.122).contains(&NIGHT.sun.elevation));
    }

    #[test]
    fn the_hours_pick_their_moods_at_the_boundaries() {
        for (hour, name) in [
            (0, "night"),
            (8, "night"),
            (9, "dawn"),
            (11, "dawn"),
            (12, "gloaming"),
            (20, "gloaming"),
            (21, "night"),
            (23, "night"),
        ] {
            assert_eq!(for_hour(hour).name, name, "{hour}:00");
        }
    }

    #[test]
    fn moods_are_found_by_name_and_auto_picks_one() {
        for mood in MOODS {
            assert_eq!(by_name(mood.name).unwrap(), mood);
        }
        assert!(MOODS.contains(&by_name("auto").unwrap()));
        assert!(by_name("noon").is_err());
        assert!(local_hour() < 24);
    }
}
