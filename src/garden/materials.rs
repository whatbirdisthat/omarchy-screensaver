//! The glass plants' materials: parameter sets over the one glass shader. Each says how much
//! of the frame behind shows through and how far it bends, how thin and bright the rim is,
//! how strongly the body, the sap and the glint glow, whether the edge is soft (puffy) and
//! whether bubbles float inside (foamy).

/// The materials a tube can be made of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Material {
    /// Clear glass: a rim, a dim body, the background bent a little.
    #[default]
    Glass,
    /// A thin, bright rim round a dark core.
    Neon,
    /// Faint and clear, bending what is behind it strongly.
    Translucent,
    /// Bubbles floating in a softly glowing body.
    Foamy,
    /// Soft-edged, glowing clusters with no hard rim.
    Puffy,
    /// Saturated and nearly opaque, with a bright glint.
    Candy,
}

/// How a material shades.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// The rim's fresnel power and gain.
    pub rim_power: i32,
    pub rim: f32,
    /// The body's own glow, and the sap's.
    pub body: f32,
    pub sap: f32,
    /// What shows through at the rim, and how much less through the thick middle.
    pub through: f32,
    pub thick: f32,
    /// How far what is behind is bent, in radii at the rim.
    pub refract: f32,
    /// The glint's gain.
    pub glint: f32,
    /// Soft edge: coverage falls off over the whole radius instead of the last half pixel.
    pub soft: bool,
    /// Bubbles inside, 0 none.
    pub foam: f32,
}

impl Material {
    pub const ALL: [Material; 6] = [
        Material::Glass,
        Material::Neon,
        Material::Translucent,
        Material::Foamy,
        Material::Puffy,
        Material::Candy,
    ];

    pub const fn params(self) -> Params {
        match self {
            Material::Glass => Params {
                rim_power: 3,
                rim: 1.3,
                body: 1.0,
                sap: 0.9,
                through: 0.85,
                thick: 0.5,
                refract: 0.6,
                glint: 1.0,
                soft: false,
                foam: 0.0,
            },
            Material::Neon => Params {
                rim_power: 8,
                rim: 2.2,
                body: 0.15,
                sap: 0.5,
                through: 0.45,
                thick: 0.3,
                refract: 0.2,
                glint: 0.5,
                soft: false,
                foam: 0.0,
            },
            Material::Translucent => Params {
                rim_power: 4,
                rim: 0.7,
                body: 0.35,
                sap: 0.6,
                through: 0.97,
                thick: 0.15,
                refract: 1.5,
                glint: 1.2,
                soft: false,
                foam: 0.0,
            },
            Material::Foamy => Params {
                rim_power: 3,
                rim: 0.9,
                body: 1.4,
                sap: 0.5,
                through: 0.7,
                thick: 0.4,
                refract: 0.5,
                glint: 0.6,
                soft: false,
                foam: 1.0,
            },
            Material::Puffy => Params {
                rim_power: 2,
                rim: 0.4,
                body: 2.2,
                sap: 0.3,
                through: 0.6,
                thick: 0.35,
                refract: 0.3,
                glint: 0.3,
                soft: true,
                foam: 0.0,
            },
            Material::Candy => Params {
                rim_power: 3,
                rim: 0.8,
                body: 3.0,
                sap: 0.4,
                through: 0.2,
                thick: 0.15,
                refract: 0.1,
                glint: 3.0,
                soft: false,
                foam: 0.0,
            },
        }
    }
}

/// Bubbles at a point given in tube units: `along` metres along the tube, `across` from -1 at
/// one rim to 1 at the other. Gives a bright ring at each bubble's skin and a faint glow
/// inside, 0..=1. Cells of hashed jittered centres, Worley-like, nine cells looked at.
#[inline]
pub fn bubbles(along: f32, across: f32) -> f32 {
    let (x, y) = (along * 7.0, across * 1.6 + 8.0);
    let (cx, cy) = (x.floor(), y.floor());
    let mut nearest = f32::MAX;
    for j in -1..=1 {
        for i in -1..=1 {
            let (gx, gy) = (cx + i as f32, cy + j as f32);
            let h = hash2(gx as i32, gy as i32);
            let (ox, oy) = (unit(h), unit(h >> 11));
            let (dx, dy) = (gx + ox - x, gy + oy - y);
            nearest = nearest.min(dx * dx + dy * dy);
        }
    }
    let d = nearest.sqrt();
    // The skin at about 0.35 of a cell from the centre; inside, a faint fill.
    let skin = (1.0 - ((d - 0.35) / 0.08).abs()).max(0.0);
    let inside = if d < 0.35 { 0.25 } else { 0.0 };
    (skin * skin + inside).min(1.0)
}

/// Raindrops on wet glass, at a point `along` the tube in tube radii and `across` it from -1
/// to 1, on a tube of `seed`, at `time` seconds, with the glass `wet` (0..=1): up to 1 in
/// each drop's crisp bright core, down to -1 in the dark rim round it, 0 elsewhere. Measured in radii, a bead is a bead on a thin stem or a thick
/// trunk alike. The drops sit in cells, three across the tube and one each 2.2 radii along
/// it, more of them filled the wetter it is; each column of cells slides slowly
/// down the tube at its own pace, and each drop catches the light a little more or less over
/// several seconds.
#[inline]
pub fn droplets(along: f32, across: f32, seed: f32, time: f32, wet: f32) -> f32 {
    const ALONG: f32 = 1.0 / 2.2;
    const ACROSS: f32 = 3.0;
    // Past ±1 on a wide tube measured finer than its radius: more columns, as many drops.
    let x = (across + 1.0) * 0.5 * ACROSS;
    let column = x.floor();
    let h = hash2(column as i32, (seed * 4096.0) as i32);
    // Down the tube, radii a second: along it grows from the root up.
    let slide = 0.3 + 0.7 * unit(h);
    let y = (along + slide * time) * ALONG;
    let cell = y.floor();
    let k = hash2(cell as i32, h as i32);
    if unit(k) >= 0.5 * wet {
        return 0.0;
    }
    let (cx, cy) = (0.4 + 0.2 * unit(k >> 11), 0.35 + 0.3 * unit(k >> 21));
    // Longer down the tube than across it, as a drop clings.
    let (dx, dy) = ((x - column - cx) / 0.4, (y - cell - cy) / 0.32);
    let d2 = dx * dx + dy * dy;
    if d2 >= 1.0 {
        return 0.0;
    }
    let rate = 0.6 + 1.2 * unit(hash2(k as i32, 7));
    let twinkle = 0.7 + 0.3 * (time * rate + std::f32::consts::TAU * unit(k >> 5)).sin();
    // A crisp bright core, and a dark rim round it where the drop bends the light away.
    if d2 < 0.4 {
        ((0.4 - d2) / 0.12).min(1.0) * twinkle
    } else if d2 > 0.6 {
        -(1.0 - ((d2 - 0.8) / 0.2).abs())
    } else {
        0.0
    }
}

#[inline]
fn hash2(x: i32, y: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^ (h >> 15)
}

#[inline]
fn unit(h: u32) -> f32 {
    (h & 0x7ff) as f32 / 2048.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_material_shades_its_own_way() {
        let p = Material::ALL.map(Material::params);
        // Neon's rim is the thinnest and brightest, its core darker than clear glass.
        assert!(
            p.iter()
                .all(|m| m.rim_power <= p[1].rim_power && m.rim <= p[1].rim)
        );
        assert!(p[1].through < p[0].through);
        // Translucent shows the most through and bends it furthest.
        assert!(
            p.iter()
                .all(|m| m.through <= p[2].through && m.refract <= p[2].refract)
        );
        // Only foamy has bubbles, only puffy a soft edge; candy is the most opaque and glints most.
        assert_eq!(p.iter().filter(|m| m.foam > 0.0).count(), 1);
        assert!(p[3].foam > 0.0 && p[4].soft);
        assert_eq!(p.iter().filter(|m| m.soft).count(), 1);
        assert!(
            p.iter()
                .all(|m| m.through >= p[5].through && m.glint <= p[5].glint)
        );
    }

    #[test]
    fn bubbles_have_skins_and_fill_some_of_the_tube() {
        let (mut skins, mut empty, n) = (0, 0, 4000);
        for k in 0..n {
            let b = bubbles(k as f32 * 0.0031, ((k * 37) % 200) as f32 / 100.0 - 1.0);
            assert!((0.0..=1.0).contains(&b));
            skins += usize::from(b > 0.6);
            empty += usize::from(b == 0.0);
        }
        assert!(skins > n / 40, "{skins} skin samples");
        assert!(empty > n / 4, "{empty} empty samples");
    }
}
