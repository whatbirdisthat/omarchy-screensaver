//! The garden's real night sky over the station: the catalogue's stars to magnitude 5.5,
//! the planets, the moon in its phase, the Milky Way and the faint constellation figures,
//! from `crate::celestial` at the garden's instant.
//!
//! The stars, the planets, the moon's disc and the figures are drawn into the full-resolution
//! canvas after it is composed, only where the sky shows (its depth is infinite), so the
//! canopy, the trunks and the ridge hide them; the clouds cover them by their transmittance
//! and fog dims them. The Milky Way's glow and the moon's halo are part of the sky pass
//! (`render::sky`), under the clouds. Twilight brings the stars in by magnitude, the
//! brightest first. Nothing here allocates once made.

use super::{
    clouds,
    render::{Buffers, View},
};
use crate::celestial::{
    Equatorial,
    galaxy::{brightness, galactic},
    moon::{moon, topocentric},
    planets::{PLANETS, planet},
    stars::{Horizon, LINES, STAR_COUNT, places, star, tint, unit},
    sun::sun,
    time::{julian_day, local_sidereal},
};
use crate::skyfall::vector::{Band, End, line};

/// The Milky Way's table: one cell a degree of altitude (0 to 90) and of azimuth.
pub const ALT_CELLS: usize = 91;
pub const AZ_CELLS: usize = 360;
/// Tangent of altitude to an altitude cell: this many steps per unit of tangent.
pub const TAN_STEPS: f32 = 64.0;
pub const TAN_CELLS: usize = 1024;
/// The table's rows refreshed each frame: the sky turns a quarter degree a minute.
const MILKY_ROWS_A_FRAME: usize = 2;
/// The sky pass looks the band up in sixteenths of a cell, dithered between cells, so its
/// degree cells never show as stripes.
pub const SUB_CELLS: f32 = 16.0; // the sky pass shifts by 4
/// The band's brightest, added to the sky as sRGB values, before the night's fade.
const MILKY: [f32; 3] = [13.0, 15.0, 20.0];

/// The moon is drawn this many times its true size, so its phase reads.
pub const MOON_SCALE: f32 = 1.5;
/// Its true radius, radians.
const MOON_RADIUS: f32 = 0.004_52;
/// Its lit face at full value, sRGB: a core under half luma.
const MOON_FACE: [f32; 3] = [100.0, 104.0, 110.0];
/// The halo's colour at its centre, sRGB, at full strength.
const MOON_HALO: [f32; 3] = [20.0, 23.0, 30.0];
/// By day the moon's disc keeps under this luma: the sky's own ceiling.
const DAY_MOON: f32 = 0.34;

/// A star of magnitude 0 adds this much, sRGB, summed over its pixels; each magnitude
/// fainter, `STAR_FALL` times less.
const STAR_ZERO: f32 = 240.0;
const STAR_FALL: f32 = 0.12;
/// No star or planet adds more than this, so its core stays under half luma.
const POINT_MOST: f32 = 120.0;
/// No pixel a star, a planet or the moon lights goes past this, sRGB: under half luma.
const PIXEL_MOST: f32 = 124.0;
/// A point's core over its 2x2 pixels holds this many times its value, so a star between
/// pixels still reads; the brightest add a surround of this much over 4x4.
const CORE_GAIN: f32 = 2.5;
const SURROUND: f32 = 0.6;
/// Stars brighter than this have a small soft core.
const BRIGHT: f32 = 1.5;
/// The constellation figures' colour at full strength: very faint.
const FIGURE: [f32; 3] = [40.0, 48.0, 66.0];

/// The sky's state for one frame, worked out by [`Heavens::update`].
#[derive(Clone, Copy, Debug)]
pub struct Tonight {
    horizon: Horizon,
    /// The faintest magnitude that shows at all, after twilight, moonlight and fog.
    pub limit: f32,
    /// The Milky Way's strength, 0 to 1.
    pub milky: f32,
    /// The moon in world axes (x east, y up, z north), how much of it is lit, and the way
    /// across the sky from it to the sun, in world axes; none while it is far below.
    pub moon: Option<MoonNow>,
    /// Moonlight on the land, 0 (none) to 1 (a full moon high on a dark night).
    pub moonlight: f32,
    /// How dark the sky is, 0 (day) to 1 (night): the moon's halo shows as it darkens.
    pub dark: f32,
    /// Fog's veil, 0 to 1.
    veil: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoonNow {
    pub towards: [f32; 3],
    pub illuminated: f32,
    pub limb: [f32; 3],
    /// How much it is day, 0 at night to 1 with the sun up: by day the disc keeps under the
    /// sky's ceiling, as a pale moon in a bright sky does.
    pub day: f32,
}

/// What the sky pass needs for the Milky Way and the moon's halo.
pub struct SkyGlow<'a> {
    /// Brightness by altitude cell and azimuth cell, and altitude cell by tangent step.
    pub table: &'a [f32],
    pub tan_cells: &'a [u16],
    /// The band's colour at its brightest, already faded for the night.
    pub milky: [f32; 3],
    /// The halo's centre on the half-resolution buffer, its width in pixels, and its colour.
    pub halo: Option<((f32, f32), f32, [f32; 3])>,
}

struct Look {
    /// sRGB added, summed over the star's pixels, before twinkle.
    value: f32,
    tint: [f32; 3],
    /// Twinkle: two slow waves' rates (radians a second) and phases.
    rates: [f32; 2],
    phases: [f32; 2],
}

struct Body {
    /// Equatorial unit vector, of date.
    place: [f32; 3],
    magnitude: f32,
    tint: [f32; 3],
}

/// Where tonight's sights are, each as altitude and azimuth in degrees, for the gaze.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sights {
    /// The moon, and how much of it is lit.
    pub moon: Option<(f32, f32, f32)>,
    /// The middle of the Southern Cross and the Pointers.
    pub cross: (f32, f32),
    /// The Milky Way's brightest part, the galaxy's core in Sagittarius.
    pub core: (f32, f32),
    /// The brightest planet that is up (else the brightest), and its magnitude.
    pub planet: (f32, f32, f32),
}

/// The Southern Cross's four and the Pointers, in the star table.
const CROSS: [usize; 6] = [19, 23, 17, 132, 3, 10];
/// The Southern Cross's five, Alpha to Epsilon, by Harvard number: drawn larger, with a glow.
const CRUX_HR: [u16; 5] = [4730, 4853, 4763, 4656, 4700];
/// A glowing body's core is this much wider than a plain point's, and its soft glow reaches
/// GLOW_REACH canvas pixels at GLOW_SHARE of the core's light.
const GLOW_CORE: f32 = 1.5;
const GLOW_REACH: f32 = 9.5;
const GLOW_SHARE: f32 = 0.35;
/// The galaxy's core, J2000: near enough of date for a place to look.
const CORE: Equatorial = Equatorial {
    ra: 266.405,
    dec: -28.936,
};

pub struct Heavens {
    lat: f64,
    lon: f64,
    /// Every star's place of date, worked out once a day.
    places: Box<[[f32; 3]; STAR_COUNT]>,
    places_day: i64,
    look: Vec<Look>,
    magnitudes: Vec<f32>,
    /// The star table's places of CRUX_HR's stars.
    crux: [usize; 5],
    planets: [Body; 5],
    planets_hour: i64,
    /// The moon's and the sun's equatorial unit vectors, its lit share and distance (km),
    /// refreshed every ten seconds.
    moon: ([f32; 3], [f32; 3], f32, f64),
    moon_step: i64,
    table: Vec<f32>,
    tan_cells: Vec<u16>,
    /// The next table row to refresh, and whether it has been filled once.
    milky_row: usize,
    milky_ready: bool,
    /// The instant last worked out: a jump of more than a minute refills the whole table.
    last_unix: f64,
    pub figures: bool,
    pub now: Tonight,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn hash(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

fn unit_of(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// East, north and up as the garden's world axes: x east, y up, z north.
fn world([east, north, up]: [f32; 3]) -> [f32; 3] {
    [east, up, north]
}

fn normalise(v: [f32; 3]) -> [f32; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
    v.map(|c| c / n)
}

/// The faintest magnitude that shows with the sun at `altitude`: none by day, the brightest
/// planets in bright twilight, everything to 5.5 once it is dark.
pub fn twilight_limit(altitude: f32) -> f32 {
    if altitude > -3.0 {
        -2.0 - (altitude + 3.0) * 2.0
    } else {
        (-2.0 + (-3.0 - altitude) / 15.0 * 9.0).min(7.0)
    }
}

/// How much of a body of `magnitude` shows under `limit`: none at it, all a magnitude and a
/// bit brighter.
pub fn fade(magnitude: f32, limit: f32) -> f32 {
    ((limit - magnitude) / 1.2).clamp(0.0, 1.0)
}

/// A star's twinkle at `t` seconds, as a factor on its light, with its altitude's sine `up`:
/// gentle and slow (two waves of 6 to 25 seconds), deeper low in the sky where the air is
/// thicker, and the brightest a quarter as deep.
fn twinkle(look: &Look, magnitude: f32, up: f32, t: f32) -> f32 {
    let depth =
        (0.04 + 0.18 * (1.0 - up.max(0.0)).powi(3)) * if magnitude < BRIGHT { 0.25 } else { 1.0 };
    let wave = 0.6 * (t * look.rates[0] + look.phases[0]).sin()
        + 0.4 * (t * look.rates[1] + look.phases[1]).sin();
    1.0 + depth * wave
}

/// What a body of `magnitude` adds, sRGB, summed over its pixels.
pub fn point_value(magnitude: f32) -> f32 {
    (STAR_ZERO * 10f32.powf(-STAR_FALL * magnitude)).min(POINT_MOST)
}

impl Heavens {
    pub fn new(lat: f64, lon: f64, figures: bool) -> Self {
        let mut look = Vec::with_capacity(STAR_COUNT);
        let mut magnitudes = Vec::with_capacity(STAR_COUNT);
        for i in 0..STAR_COUNT {
            let s = star(i);
            let seed = hash(i as u32 ^ 0x5354_4152);
            // A slight colour: halfway from white to the star's own.
            let t = tint(s.colour);
            look.push(Look {
                value: point_value(s.magnitude),
                tint: t.map(|c| 0.5 + 0.5 * c),
                rates: [
                    0.6 + 0.8 * unit_of(hash(seed ^ 1)),
                    1.7 + 0.9 * unit_of(hash(seed ^ 2)),
                ],
                phases: [
                    std::f32::consts::TAU * unit_of(hash(seed ^ 3)),
                    std::f32::consts::TAU * unit_of(hash(seed ^ 4)),
                ],
            });
            magnitudes.push(s.magnitude);
        }
        let places = vec![[0.0f32; 3]; STAR_COUNT]
            .into_boxed_slice()
            .try_into()
            .expect("one place a star");
        let body = || Body {
            place: [1.0, 0.0, 0.0],
            magnitude: 99.0,
            tint: [1.0; 3],
        };
        let tan_cells = (0..TAN_CELLS)
            .map(|k| {
                let t = (k as f32 + 0.5) / TAN_STEPS;
                ((t.atan().to_degrees() * SUB_CELLS) as usize)
                    .min((ALT_CELLS - 1) * SUB_CELLS as usize) as u16
            })
            .collect();
        Self {
            lat,
            lon,
            places,
            places_day: i64::MIN,
            look,
            magnitudes,
            crux: CRUX_HR.map(|hr| {
                (0..STAR_COUNT)
                    .find(|&i| star(i).hr == hr)
                    .unwrap_or(STAR_COUNT)
            }),
            planets: std::array::from_fn(|_| body()),
            planets_hour: i64::MIN,
            moon: ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.0, 384_400.0),
            moon_step: i64::MIN,
            table: vec![0.0; ALT_CELLS * AZ_CELLS],
            tan_cells,
            milky_row: 0,
            milky_ready: false,
            last_unix: f64::NEG_INFINITY,
            figures,
            now: Tonight {
                horizon: Horizon::new(0.0, lat),
                limit: -10.0,
                milky: 0.0,
                moon: None,
                moonlight: 0.0,
                dark: 0.0,
                veil: 0.0,
            },
        }
    }

    /// Works out the sky at `unix` seconds with the sun at `sun_altitude` degrees and `fog`
    /// (0 to 1). The stars' places are refreshed once a day, the planets' once an hour, the
    /// moon's every ten seconds, and the Milky Way's table a few rows a frame.
    pub fn update(&mut self, unix: f64, sun_altitude: f32, fog: f32) {
        let jd = julian_day(unix);
        let day = (unix / 86_400.0).floor() as i64;
        if day != self.places_day {
            places(jd, &mut self.places);
            self.places_day = day;
        }
        let hour = (unix / 3_600.0).floor() as i64;
        if hour != self.planets_hour {
            for (body, p) in self.planets.iter_mut().zip(PLANETS) {
                let seen = planet(p, jd);
                *body = Body {
                    place: unit(seen.place),
                    magnitude: seen.magnitude as f32,
                    tint: p.tint(),
                };
            }
            self.planets_hour = hour;
        }
        let step = (unix / 10.0).floor() as i64;
        if step != self.moon_step {
            let s = sun(jd);
            let m = moon(jd, &s);
            self.moon = (
                unit(m.place),
                unit(s.place),
                m.illuminated as f32,
                m.distance,
            );
            self.moon_step = step;
        }
        let horizon = Horizon::new(local_sidereal(jd, self.lon), self.lat);
        // The moon, lowered by its parallax, and the way to the sun across the sky from it.
        let (place, sun_place, lit, distance) = self.moon;
        let seen = topocentric(horizon.horizontal(place), distance);
        let (alt, az) = (
            (seen.altitude as f32).to_radians(),
            (seen.azimuth as f32).to_radians(),
        );
        let towards = [alt.cos() * az.sin(), alt.sin(), alt.cos() * az.cos()];
        let sun_w = world(horizon.turn(sun_place));
        let along = towards[0] * sun_w[0] + towards[1] * sun_w[1] + towards[2] * sun_w[2];
        let limb = normalise(std::array::from_fn(|i| sun_w[i] - along * towards[i]));
        let moon = (seen.altitude > -2.0).then_some(MoonNow {
            towards,
            illuminated: lit,
            limb,
            day: smooth(-6.0, -2.0, sun_altitude),
        });
        let night = smooth(-8.0, -12.0, sun_altitude);
        let moonlight =
            lit.powf(1.3) * smooth(-2.0, 25.0, seen.altitude as f32) * night * (1.0 - fog);
        let veil = fog.clamp(0.0, 1.0).powf(0.6);
        // A moonlit sky hides the faint stars; fog hides them all.
        let limit = twilight_limit(sun_altitude) - 2.0 * moonlight - 12.0 * veil.powf(1.5);
        let milky = smooth(-10.0, -16.0, sun_altitude) * (1.0 - 0.85 * moonlight) * (1.0 - veil);
        self.now = Tonight {
            horizon,
            limit,
            milky,
            moon,
            moonlight,
            dark: smooth(-1.0, -9.0, sun_altitude),
            veil,
        };
        // The Milky Way's table, while it might show soon.
        if (unix - self.last_unix).abs() > 60.0 {
            self.milky_ready = false;
        }
        self.last_unix = unix;
        if sun_altitude < -6.0 {
            let rows = if self.milky_ready {
                MILKY_ROWS_A_FRAME
            } else {
                ALT_CELLS
            };
            for _ in 0..rows {
                self.milky_row_fill(self.milky_row);
                self.milky_row = (self.milky_row + 1) % ALT_CELLS;
            }
            self.milky_ready = true;
        }
    }

    /// Refills the table's altitude row `a`.
    fn milky_row_fill(&mut self, a: usize) {
        let horizon = self.now.horizon;
        // The turn back from east, north and up to the sky's axes: the transpose.
        let columns = [
            horizon.turn([1.0, 0.0, 0.0]),
            horizon.turn([0.0, 1.0, 0.0]),
            horizon.turn([0.0, 0.0, 1.0]),
        ];
        let alt = (a as f32 + 0.5).min(89.9).to_radians();
        for z in 0..AZ_CELLS {
            let az = (z as f32 + 0.5).to_radians();
            let local = [alt.cos() * az.sin(), alt.cos() * az.cos(), alt.sin()];
            let sky: [f32; 3] = std::array::from_fn(|i| {
                columns[i][0] * local[0] + columns[i][1] * local[1] + columns[i][2] * local[2]
            });
            // The place of date stands for J2000's: precession since moves it under half a
            // degree, less than a cell.
            let place = Equatorial {
                ra: f64::from(sky[1].atan2(sky[0]))
                    .to_degrees()
                    .rem_euclid(360.0),
                dec: f64::from(sky[2].clamp(-1.0, 1.0).asin()).to_degrees(),
            };
            // The square root, so the band's long stretch to the Cross shows beside its core.
            self.table[a * AZ_CELLS + z] = brightness(galactic(place)).max(0.0).sqrt();
        }
    }

    /// Where tonight's sights are now.
    pub fn sights(&self) -> Sights {
        let horizon = &self.now.horizon;
        let place = |v: [f32; 3]| {
            let h = horizon.horizontal(normalise(v));
            (h.altitude as f32, h.azimuth as f32)
        };
        let mut cross = [0.0f32; 3];
        for i in CROSS {
            cross = std::array::from_fn(|c| cross[c] + self.places[i][c]);
        }
        // The brightest planet that is up, if any is; else the brightest.
        let (alt, az, magnitude) = self
            .planets
            .iter()
            .map(|p| {
                let (alt, az) = place(p.place);
                (alt, az, p.magnitude)
            })
            .min_by(|a, b| {
                (a.0 < 0.0, a.2)
                    .partial_cmp(&(b.0 < 0.0, b.2))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("five planets");
        Sights {
            moon: self.now.moon.map(|m| {
                let [east, up, north] = m.towards;
                (
                    up.clamp(-1.0, 1.0).asin().to_degrees(),
                    east.atan2(north).to_degrees().rem_euclid(360.0),
                    m.illuminated,
                )
            }),
            cross: place(cross),
            core: place(unit(CORE)),
            planet: (alt, az, magnitude),
        }
    }

    /// The Milky Way and the moon's halo for the sky pass, on a view: none by day.
    pub fn glow(&self, view: &View, haze: f32) -> Option<SkyGlow<'_>> {
        let now = &self.now;
        let halo = now.moon.and_then(|m| {
            let strength = m.illuminated * now.dark * smooth(-2.0, 2.0, m.towards[1] * 57.3);
            let (x, y) = screen(view, m.towards)?;
            let radius = view.focal * MOON_RADIUS * MOON_SCALE;
            let width = radius * 6.0 * (1.0 + 2.5 * haze);
            let lift = 1.0 + 0.6 * haze;
            (strength > 0.01).then_some(((x, y), width, MOON_HALO.map(|c| c * strength * lift)))
        });
        if now.milky <= 0.0 && halo.is_none() {
            return None;
        }
        Some(SkyGlow {
            table: &self.table,
            tan_cells: &self.tan_cells,
            milky: MILKY.map(|c| c * now.milky * f32::from(u8::from(self.milky_ready))),
            halo,
        })
    }

    /// Draws the stars, the planets, the figures and the moon's disc on the `width` x
    /// `height` canvas, where the sky shows, behind `clouds` (and how much of them show).
    pub fn draw(
        &self,
        canvas: &mut [u8],
        (width, height): (usize, usize),
        buffers: &Buffers,
        view: &View,
        clouds: Option<(&clouds::Sky, f32)>,
        time: f64,
    ) {
        let now = &self.now;
        if now.limit < -5.0 && now.moon.is_none() {
            return;
        }
        let hw = buffers.fb.width;
        let depth = &buffers.depth;
        let sky_at = |x: usize, y: usize| {
            depth
                .get((y / 2) * hw + x / 2)
                .is_some_and(|d| d.is_infinite())
        };
        // How much of the sky behind the clouds shows at canvas pixel (x, y).
        let through = |x: usize, y: usize| match clouds {
            Some((sky, clear)) => {
                let (qw, qh) = sky.size();
                let (qx, qy) = (x / 4, y / 4);
                if qx >= qw || qy >= qh {
                    return 1.0;
                }
                1.0 - (1.0 - sky.row(qy)[qx][3]) * clear
            }
            None => 1.0,
        };
        let dim = (1.0 - now.veil) * (1.0 - now.veil);
        let place = |v: [f32; 3]| {
            let w = world(now.horizon.turn(v));
            let (x, y) = screen(view, w)?;
            Some((x * 2.0, y * 2.0, w[1]))
        };
        let (w, h) = (width as f32, height as f32);
        let t = time as f32;
        let mut points = Points {
            canvas,
            width,
            height,
        };
        // The stars, brightest first, until they are too faint to show.
        for (i, look) in self.look.iter().enumerate() {
            let magnitude = self.magnitudes[i];
            let shown = fade(magnitude, now.limit);
            if shown <= 0.0 {
                if magnitude > now.limit {
                    break;
                }
                continue;
            }
            let Some((x, y, up)) = place(self.places[i]) else {
                continue;
            };
            if up < -0.01 || x < 1.0 || y < 1.0 || x >= w - 2.0 || y >= h - 2.0 {
                continue;
            }
            let (px, py) = (x as usize, y as usize);
            if !sky_at(px, py) {
                continue;
            }
            // The thick air low down dims them.
            let low = 0.45 + 0.55 * smooth(0.0, 0.25, up);
            let value =
                look.value * shown * dim * low * through(px, py) * twinkle(look, magnitude, up, t);
            let rgb = look.tint.map(|c| c * value);
            if self.crux.contains(&i) {
                points.glow(x, y, rgb);
            } else {
                points.put(x, y, rgb, magnitude < BRIGHT);
            }
        }
        // The planets: steady, in their tints; Venus, Jupiter, Saturn and a bright Mars glow.
        for (k, body) in self.planets.iter().enumerate() {
            let shown = fade(body.magnitude, now.limit);
            if shown <= 0.0 {
                continue;
            }
            let Some((x, y, up)) = place(body.place) else {
                continue;
            };
            if up < -0.01 || x < 1.0 || y < 1.0 || x >= w - 2.0 || y >= h - 2.0 {
                continue;
            }
            let (px, py) = (x as usize, y as usize);
            if !sky_at(px, py) {
                continue;
            }
            let value = point_value(body.magnitude) * shown * dim * through(px, py);
            let rgb = body.tint.map(|c| c * value);
            if glows(k, body.magnitude) {
                points.glow(x, y, rgb);
            } else {
                points.put(x, y, rgb, body.magnitude < BRIGHT);
            }
        }
        // The figures, faint lines between their stars, fading in with the third magnitude.
        let figures = fade(3.0, now.limit) * dim;
        if self.figures && figures > 0.0 {
            let colour = FIGURE.map(|c| c * figures);
            let visible = |x: usize, y: usize, _d: f32| sky_at(x, y) && through(x, y) > 0.5;
            let mut band = Band {
                pixels: &mut *points.canvas,
                width,
                first_row: 0,
                rows: height,
            };
            for &(a, b) in &LINES {
                let (Some(p), Some(q)) = (
                    place(self.places[a as usize]),
                    place(self.places[b as usize]),
                ) else {
                    continue;
                };
                if p.2 < -0.2 || q.2 < -0.2 {
                    continue;
                }
                // Leave the stars themselves a little room; fade the line by the clouds at
                // its ends.
                let (dx, dy) = (q.0 - p.0, q.1 - p.1);
                let length = dx.hypot(dy);
                if length < 12.0 || length > 2.0 * w {
                    continue;
                }
                let gap = 4.0 / length;
                let shade = 0.5
                    * (through(p.0.max(0.0) as usize, p.1.max(0.0) as usize)
                        + through(q.0.max(0.0) as usize, q.1.max(0.0) as usize));
                let end = |f: f32| End {
                    x: p.0 + dx * f,
                    y: p.1 + dy * f,
                    depth: f32::INFINITY,
                    colour: colour.map(|c| c * shade),
                };
                let (a, b) = (end(gap), end(1.0 - gap));
                line(&mut band, a, b, &visible);
            }
        }
        if let Some(m) = now.moon {
            // Mist dims the moon less than the stars; thick fog hides its disc.
            let veil = now.veil;
            self.draw_moon(&mut points, view, m, &sky_at, &through, 1.0 - veil * veil);
        }
    }

    fn draw_moon(
        &self,
        points: &mut Points,
        view: &View,
        m: MoonNow,
        sky_at: &impl Fn(usize, usize) -> bool,
        through: &impl Fn(usize, usize) -> f32,
        dim: f32,
    ) {
        let Some((x, y)) = screen(view, m.towards) else {
            return;
        };
        let (cx, cy) = (x * 2.0, y * 2.0);
        let radius = 2.0 * view.focal * MOON_RADIUS * MOON_SCALE;
        // The bright limb's way on the screen: the sun's way from the moon, a little along.
        let ahead: [f32; 3] = std::array::from_fn(|i| m.towards[i] + 0.01 * m.limb[i]);
        let Some((ax, ay)) = screen(view, ahead) else {
            return;
        };
        let (lx, ly) = (ax * 2.0 - cx, ay * 2.0 - cy);
        let n = lx.hypot(ly).max(1e-6);
        let (lx, ly) = (lx / n, ly / n);
        // The phase angle from the lit share: the sun's direction seen from the moon's face.
        let cos_i = (2.0 * m.illuminated - 1.0).clamp(-1.0, 1.0);
        let sin_i = (1.0 - cos_i * cos_i).sqrt();
        let sun = [lx * sin_i, -ly * sin_i, cos_i];
        let (cxi, cyi) = (cx.max(0.0) as usize, cy.max(0.0) as usize);
        if cxi >= points.width || cyi >= points.height {
            return;
        }
        let shown = dim * through(cxi, cyi) * smooth(-2.0, 1.0, m.towards[1].asin().to_degrees());
        if shown <= 0.0 {
            return;
        }
        let reach = radius.ceil() as i64 + 1;
        for oy in -reach..=reach {
            for ox in -reach..=reach {
                let (px, py) = (cx as i64 + ox, cy as i64 + oy);
                if px < 0 || py < 0 || px as usize >= points.width || py as usize >= points.height {
                    continue;
                }
                let (px, py) = (px as usize, py as usize);
                let dx = (px as f32 + 0.5 - cx) / radius;
                let dy = (py as f32 + 0.5 - cy) / radius;
                let r2 = dx * dx + dy * dy;
                let cover = ((1.0 - r2.sqrt()) * radius + 0.5).clamp(0.0, 1.0);
                if cover <= 0.0 || !sky_at(px, py) {
                    continue;
                }
                let z = (1.0 - r2).max(0.0).sqrt();
                let facing = dx * sun[0] - dy * sun[1] + z * sun[2];
                let lit = smooth(-0.06, 0.06, facing);
                // A little earthshine on the dark side, and a slightly darker limb.
                let shade = (0.04 + 0.96 * lit) * (0.8 + 0.2 * z);
                let rgb = MOON_FACE.map(|c| c * shade * cover * shown);
                if m.day > 0.0 {
                    points.add_under(px, py, rgb, 1.0 + (DAY_MOON - 1.0) * m.day);
                } else {
                    points.add(px, py, rgb);
                }
            }
        }
    }
}

#[cfg(test)]
impl Heavens {
    /// Star `i`'s altitude and azimuth now, degrees.
    pub fn star_now(&self, i: usize) -> (f32, f32) {
        let h = self.now.horizon.horizontal(self.places[i]);
        (h.altitude as f32, h.azimuth as f32)
    }

    /// The Milky Way's brightness at `altitude` degrees, every 15 degrees of azimuth.
    pub fn milky_row(&self, altitude: usize) -> [f32; 24] {
        std::array::from_fn(|k| self.table[altitude * AZ_CELLS + k * 15])
    }

    /// Star `i`'s place on a full-resolution canvas for `view`, if ahead.
    pub fn star_on(&self, i: usize, view: &View) -> Option<(f32, f32)> {
        let w = world(self.now.horizon.turn(self.places[i]));
        screen(view, w).map(|(x, y)| (x * 2.0, y * 2.0))
    }

    /// The sun's place on a full-resolution canvas for `view`, if ahead.
    pub fn sun_on_screen(&self, view: &View) -> Option<(f32, f32)> {
        let w = world(self.now.horizon.turn(self.moon.1));
        screen(view, w).map(|(x, y)| (x * 2.0, y * 2.0))
    }

    /// Each planet's altitude, azimuth and magnitude now.
    pub fn planets_now(&self) -> [(f32, f32, f32); 5] {
        std::array::from_fn(|k| {
            let h = self.now.horizon.horizontal(self.planets[k].place);
            (
                h.altitude as f32,
                h.azimuth as f32,
                self.planets[k].magnitude,
            )
        })
    }
}

/// Where a world direction lands on the half-resolution buffer, if it is ahead.
fn screen(view: &View, w: [f32; 3]) -> Option<(f32, f32)> {
    let c = [
        w[0] * view.right[0] + w[2] * view.right[2],
        w[1],
        w[0] * view.forward[0] + w[2] * view.forward[2],
    ];
    (c[2] > 0.05).then(|| view.screen(c))
}

/// Adds light into the little-endian ARGB8888 canvas.
struct Points<'a> {
    canvas: &'a mut [u8],
    width: usize,
    height: usize,
}

/// Whether planet `k` of PLANETS (Mercury, Venus, Mars, Jupiter, Saturn), at `magnitude`,
/// is drawn larger with a glow: Venus, Jupiter and Saturn always, Mars when bright.
fn glows(k: usize, magnitude: f32) -> bool {
    match k {
        1 | 3 | 4 => true,
        2 => magnitude < 0.0,
        _ => false,
    }
}

impl Points<'_> {
    /// A glowing body of `rgb` at canvas position (`x`, `y`): a core GLOW_CORE times a plain
    /// point's width, anti-aliased, inside a soft glow fading out to GLOW_REACH. The canvas's
    /// ceiling keeps the core under 50 %.
    fn glow(&mut self, x: f32, y: f32, rgb: [f32; 3]) {
        let core = GLOW_CORE;
        let reach = GLOW_REACH.ceil() as i64;
        let (cx, cy) = (x.floor() as i64, y.floor() as i64);
        for oy in -reach..=reach {
            for ox in -reach..=reach {
                let (px, py) = (cx + ox, cy + oy);
                if px < 0 || py < 0 {
                    continue;
                }
                let d = (px as f32 + 0.5 - x).hypot(py as f32 + 0.5 - y);
                // Brightest at the middle, falling to the core's edge.
                let cover = (core + 0.5 - d).clamp(0.0, 1.0) * (1.0 - d / (core + 0.5)) * 1.4;
                let fall = (1.0 - d / GLOW_REACH).max(0.0);
                let w = cover + GLOW_SHARE * fall * fall;
                if w > 0.0 {
                    self.add(px as usize, py as usize, rgb.map(|c| c * w));
                }
            }
        }
    }

    /// As `add`, but the pixel's luma kept under `ceiling` (0..=1): what it adds is scaled down
    /// to reach it at the most, and a pixel already over it is left alone.
    fn add_under(&mut self, x: usize, y: usize, rgb: [f32; 3], ceiling: f32) {
        if x >= self.width || y >= self.height {
            return;
        }
        let i = (y * self.width + x) * 4;
        let old = [
            f32::from(self.canvas[i + 2]),
            f32::from(self.canvas[i + 1]),
            f32::from(self.canvas[i]),
        ];
        let luma = |c: [f32; 3]| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) / 255.0;
        let (was, adds) = (luma(old), luma(rgb));
        if was >= ceiling || adds <= 0.0 {
            return;
        }
        let k = ((ceiling - was) / adds).min(1.0);
        self.add(x, y, rgb.map(|c| c * k));
    }

    fn add(&mut self, x: usize, y: usize, rgb: [f32; 3]) {
        if x >= self.width || y >= self.height {
            return;
        }
        let i = (y * self.width + x) * 4;
        // The canvas holds blue, green, red.
        for (k, c) in [2usize, 1, 0].into_iter().enumerate() {
            let byte = &mut self.canvas[i + k];
            let old = f32::from(*byte);
            *byte = (old + rgb[c]).min(PIXEL_MOST.max(old)) as u8;
        }
    }

    /// A point of `rgb` at canvas position (`x`, `y`): a core over the 2x2 pixels round it
    /// by where it falls, and for the `bright` a soft surround over 4x4.
    fn put(&mut self, x: f32, y: f32, rgb: [f32; 3], bright: bool) {
        let (x, y) = (x - 0.5, y - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        if bright {
            let spread = |f: f32| {
                [
                    0.25 * (1.0 - f),
                    (1.0 - f) + 0.25 * f,
                    f + 0.25 * (1.0 - f),
                    0.25 * f,
                ]
            };
            let (wx, wy) = (spread(fx), spread(fy));
            for (j, wy) in wy.iter().enumerate() {
                for (i, wx) in wx.iter().enumerate() {
                    let (px, py) = (x0 - 1 + i as i64, y0 - 1 + j as i64);
                    if px >= 0 && py >= 0 {
                        let w = wx * wy * SURROUND;
                        self.add(px as usize, py as usize, rgb.map(|c| c * w));
                    }
                }
            }
        }
        let rgb = rgb.map(|c| c * CORE_GAIN);
        for (j, wy) in [1.0 - fy, fy].iter().enumerate() {
            for (i, wx) in [1.0 - fx, fx].iter().enumerate() {
                let (px, py) = (x0 + i as i64, y0 + j as i64);
                if px >= 0 && py >= 0 {
                    self.add(px as usize, py as usize, rgb.map(|c| c * wx * wy));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::celestial::time::unix_from_civil;
    use crate::garden::camera::Pose;

    const FERNY: (f64, f64) = (-37.8748, 145.3497);

    /// 2027-01-08 00:30 AEDT, a moonless midnight; looking north-north-west, level.
    fn moonless() -> (Heavens, View, Buffers) {
        let mut heavens = Heavens::new(FERNY.0, FERNY.1, true);
        let unix = unix_from_civil(2027, 1, 7, 13, 30, 0.0);
        heavens.update(unix, -28.0, 0.0);
        let mut buffers = Buffers::new();
        buffers.fit(1920, 1080);
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: 356f32.to_radians(),
            pitch: 0.0,
        };
        let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
        (heavens, view, buffers)
    }

    fn lit(canvas: &[u8]) -> usize {
        canvas
            .chunks_exact(4)
            .filter(|p| p[0] > 3 || p[1] > 3 || p[2] > 3)
            .count()
    }

    fn sky_everywhere(buffers: &mut Buffers) {
        buffers.depth.fill(f32::INFINITY);
    }

    #[test]
    fn a_clear_moonless_night_shows_its_stars_and_only_where_the_sky_shows() {
        let (heavens, view, mut buffers) = moonless();
        assert!(heavens.now.moon.is_none(), "{:?}", heavens.now.moon);
        assert!(heavens.now.limit >= 5.5, "limit {}", heavens.now.limit);
        assert!(heavens.now.moonlight == 0.0 && heavens.now.milky > 0.9);
        sky_everywhere(&mut buffers);
        let mut canvas = vec![0u8; 1920 * 1080 * 4];
        heavens.draw(&mut canvas, (1920, 1080), &buffers, &view, None, 10.0);
        let open = lit(&canvas);
        assert!(open > 300, "{open} pixels lit under an open sky");
        // Nothing nearer than the sky lets a star through: the canopy, the trunks, the ridge.
        buffers.depth.fill(40.0);
        let mut hidden = vec![0u8; 1920 * 1080 * 4];
        heavens.draw(&mut hidden, (1920, 1080), &buffers, &view, None, 10.0);
        assert_eq!(lit(&hidden), 0);
        // No pixel is past half luma.
        let most = canvas
            .chunks_exact(4)
            .map(|p| 0.0722 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.2126 * f32::from(p[2]))
            .fold(0.0f32, f32::max);
        assert!(most <= 128.0, "brightest pixel luma {most}");
    }

    #[test]
    fn the_crosss_stars_and_the_bright_planets_glow_larger() {
        let (heavens, _, mut buffers) = moonless();
        // All five of the Cross are in the table, its four the ones the gaze looks to.
        assert!(
            heavens.crux.iter().all(|&i| i < STAR_COUNT),
            "{:?}",
            heavens.crux
        );
        for i in &CROSS[..4] {
            assert!(heavens.crux.contains(i), "{i} is not in {:?}", heavens.crux);
        }
        // Venus, Jupiter and Saturn glow; Mars only when bright; Mercury never.
        assert!(glows(1, -4.0) && glows(3, -2.0) && glows(4, 0.8));
        assert!(glows(2, -1.0) && !glows(2, 1.2) && !glows(0, -1.0));
        // A glow is wider than a point and softly haloed, its core still under half luma.
        let ring = |canvas: &[u8], x: f32, y: f32, from: f32, to: f32| {
            let mut sum = 0u32;
            for py in (y - to) as usize..=(y + to) as usize {
                for px in (x - to) as usize..=(x + to) as usize {
                    let d = (px as f32 + 0.5 - x).hypot(py as f32 + 0.5 - y);
                    if d >= from && d < to {
                        sum += u32::from(canvas[(py * 1920 + px) * 4 + 1]);
                    }
                }
            }
            sum
        };
        let mut plain = vec![0u8; 1920 * 1080 * 4];
        let mut glowing = vec![0u8; 1920 * 1080 * 4];
        for (canvas, glow) in [(&mut plain, false), (&mut glowing, true)] {
            let mut points = Points {
                canvas,
                width: 1920,
                height: 1080,
            };
            if glow {
                points.glow(500.5, 500.5, [400.0; 3]);
            } else {
                points.put(500.5, 500.5, [400.0; 3], true);
            }
        }
        assert!(
            lit(&glowing) > 2 * lit(&plain),
            "{} {}",
            lit(&glowing),
            lit(&plain)
        );
        assert_eq!(ring(&plain, 500.5, 500.5, 3.0, 6.0), 0);
        assert!(ring(&glowing, 500.5, 500.5, 3.0, 6.0) > 0);
        assert!(glowing.iter().all(|&b| f32::from(b) <= PIXEL_MOST));
        // On the night itself, looking at the Cross: Acrux glows, the Pointer beside it does
        // not. Without the figures, whose lines would cross the rings.
        let mut heavens = Heavens::new(FERNY.0, FERNY.1, false);
        heavens.update(unix_from_civil(2027, 1, 7, 13, 30, 0.0), -28.0, 0.0);
        let (_, cross_az) = heavens.sights().cross;
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: cross_az.to_radians(),
            pitch: 0.5,
        };
        let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
        sky_everywhere(&mut buffers);
        let mut canvas = vec![0u8; 1920 * 1080 * 4];
        heavens.draw(&mut canvas, (1920, 1080), &buffers, &view, None, 10.0);
        let halo = |i: usize| {
            let (x, y) = heavens.star_on(i, &view).expect("ahead");
            assert!(
                x > 20.0 && y > 20.0 && x < 1900.0 && y < 1060.0,
                "{i} at {x}, {y}"
            );
            ring(&canvas, x, y, 3.5, 6.0)
        };
        let (acrux, pointer) = (halo(heavens.crux[0]), halo(CROSS[5]));
        assert!(
            acrux > 0 && pointer == 0,
            "Acrux's ring {acrux}, the Pointer's {pointer}"
        );
    }

    #[test]
    fn twilight_brings_the_brightest_in_first_and_fog_hides_the_stars() {
        // By day nothing; in bright twilight only the brightest planets; once dark, all.
        assert!(twilight_limit(5.0) < -4.5);
        assert!(fade(-4.4, twilight_limit(-4.0)) > 0.0);
        assert_eq!(fade(0.0, twilight_limit(-4.0)), 0.0);
        assert!(fade(1.0, twilight_limit(-9.0)) > 0.0);
        assert_eq!(fade(4.0, twilight_limit(-9.0)), 0.0);
        assert_eq!(fade(5.5, twilight_limit(-18.0)), 1.0);
        let mut last = twilight_limit(10.0);
        for k in 0..=300 {
            let now = twilight_limit(10.0 - k as f32 * 0.1);
            assert!(
                now >= last && now - last < 0.25,
                "jump at {k}: {last} to {now}"
            );
            last = now;
        }
        // Thick fog hides every star; a misty night the faint ones.
        let mut heavens = Heavens::new(FERNY.0, FERNY.1, true);
        let unix = unix_from_civil(2027, 1, 7, 13, 30, 0.0);
        heavens.update(unix, -28.0, 1.0);
        assert!(heavens.now.limit < -1.5, "{}", heavens.now.limit);
        assert_eq!(heavens.now.milky, 0.0);
        heavens.update(unix, -28.0, 0.31);
        assert!(
            (1.0..4.5).contains(&heavens.now.limit),
            "{}",
            heavens.now.limit
        );
    }

    #[test]
    fn stars_twinkle_gently_and_slowly() {
        let heavens = Heavens::new(FERNY.0, FERNY.1, true);
        for (i, look) in heavens.look.iter().enumerate().step_by(7) {
            let m = heavens.magnitudes[i];
            for up in [0.0f32, 0.3, 1.0] {
                let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                let mut last = twinkle(look, m, up, 0.0);
                for k in 1..=3600 {
                    // A minute at sixty frames a second.
                    let now = twinkle(look, m, up, k as f32 / 60.0);
                    assert!(
                        (now - last).abs() < 0.01,
                        "star {i} jumps at {k}: {last} {now}"
                    );
                    (lo, hi, last) = (lo.min(now), hi.max(now), now);
                }
                assert!(lo >= 0.77 && hi <= 1.23, "star {i} at {up}: {lo}..{hi}");
                if up >= 1.0 {
                    assert!(hi - lo <= 0.1, "star {i} overhead: {lo}..{hi}");
                }
            }
        }
    }

    #[test]
    fn planets_hold_steady_while_the_stars_twinkle() {
        let (heavens, view, mut buffers) = moonless();
        sky_everywhere(&mut buffers);
        let frame = |h: &Heavens, t: f64| {
            let mut canvas = vec![0u8; 1920 * 1080 * 4];
            h.draw(&mut canvas, (1920, 1080), &buffers, &view, None, t);
            canvas
        };
        // At night the stars change from moment to moment.
        assert!(frame(&heavens, 10.0) != frame(&heavens, 13.0));
        // In bright twilight only the brightest planets show, and they hold still.
        let mut dusk = Heavens::new(FERNY.0, FERNY.1, true);
        // 2027-07-06 17:50 AEST: Jupiter in the west-north-west, the sun just down.
        dusk.update(unix_from_civil(2027, 7, 6, 7, 50, 0.0), -5.0, 0.0);
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: 308f32.to_radians(),
            pitch: 0.2,
        };
        let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
        let draw = |t: f64| {
            let mut canvas = vec![0u8; 1920 * 1080 * 4];
            dusk.draw(&mut canvas, (1920, 1080), &buffers, &view, None, t);
            canvas
        };
        let (a, b) = (draw(10.0), draw(13.0));
        assert!(lit(&a) > 0, "no planet drawn");
        assert!(a == b, "a planet twinkled");
    }

    #[test]
    fn the_moons_bright_limb_faces_the_sun() {
        // 2027-07-06 18:40 AEST: a thin waxing crescent low in the west-north-west, the sun
        // set below it to the west.
        let mut heavens = Heavens::new(FERNY.0, FERNY.1, true);
        heavens.update(unix_from_civil(2027, 7, 6, 8, 40, 0.0), -16.8, 0.0);
        let m = heavens.now.moon.expect("the moon is up");
        assert!(m.illuminated < 0.15, "{}", m.illuminated);
        let mut buffers = Buffers::new();
        buffers.fit(1920, 1080);
        sky_everywhere(&mut buffers);
        let az = m.towards[0].atan2(m.towards[2]);
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: az,
            pitch: m.towards[1].asin(),
        };
        let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
        let (cx, cy) = screen(&view, m.towards).unwrap();
        let (cx, cy) = (cx * 2.0, cy * 2.0);
        let mut canvas = vec![0u8; 1920 * 1080 * 4];
        let mut points = Points {
            canvas: &mut canvas,
            width: 1920,
            height: 1080,
        };
        heavens.draw_moon(&mut points, &view, m, &|_, _| true, &|_, _| 1.0, 1.0);
        // The lit pixels' centre lies off the disc's centre toward the sun.
        let (mut sx, mut sy, mut total) = (0.0f32, 0.0f32, 0.0f32);
        for (i, p) in canvas.chunks_exact(4).enumerate() {
            let v = f32::from(p[1]);
            if v > 0.0 {
                let (x, y) = ((i % 1920) as f32 + 0.5, (i / 1920) as f32 + 0.5);
                (sx, sy, total) = (sx + x * v, sy + y * v, total + v);
            }
        }
        assert!(total > 0.0, "no moon drawn");
        let (ox, oy) = (sx / total - cx, sy / total - cy);
        let sun = heavens.sun_on_screen(&view).expect("the sun is ahead");
        let (tx, ty) = (sun.0 - cx, sun.1 - cy);
        let cos = (ox * tx + oy * ty) / (ox.hypot(oy) * tx.hypot(ty));
        assert!(
            cos > 0.9,
            "lit side ({ox}, {oy}) against the sun's way ({tx}, {ty})"
        );
    }

    #[test]
    fn by_day_the_moon_keeps_under_the_skys_ceiling() {
        // 2027-06-21 08:30 AEST: the full moon low in the west in a bright morning sky. Over
        // a sky at 30 % luma, a night-bright disc would stand over the ceiling; by
        // day it keeps to it, and by night it is drawn as ever.
        let mut heavens = Heavens::new(FERNY.0, FERNY.1, true);
        heavens.update(unix_from_civil(2027, 6, 20, 22, 30, 0.0), 10.0, 0.0);
        let m = heavens.now.moon.expect("the moon is up");
        assert!(m.day > 0.99, "{}", m.day);
        let mut buffers = Buffers::new();
        buffers.fit(1920, 1080);
        sky_everywhere(&mut buffers);
        let az = m.towards[0].atan2(m.towards[2]);
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: az,
            pitch: m.towards[1].asin(),
        };
        let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
        let brightest = |m: MoonNow| {
            let mut canvas: Vec<u8> = [80u8, 76, 70, 255].repeat(1920 * 1080);
            let mut points = Points {
                canvas: &mut canvas,
                width: 1920,
                height: 1080,
            };
            heavens.draw_moon(&mut points, &view, m, &|_, _| true, &|_, _| 1.0, 1.0);
            canvas
                .chunks_exact(4)
                .map(|p| {
                    (0.2126 * f32::from(p[2]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[0]))
                        / 255.0
                })
                .fold(0.0, f32::max)
        };
        let by_day = brightest(m);
        assert!(by_day <= DAY_MOON + 1.5 / 255.0, "{by_day}");
        assert!(by_day > 0.33, "no moon drawn: {by_day}");
        let by_night = brightest(MoonNow { day: 0.0, ..m });
        assert!(by_night > 0.4, "{by_night}");
    }

    #[test]
    fn a_full_moon_high_lights_the_land_and_none_leaves_it_dark() {
        use crate::garden::sky::light;
        let night = light(-30.0, 180.0);
        let up = [0.3, 0.8, 0.52];
        let moonlit = night.moonlit(up, 1.0);
        for i in 0..3 {
            assert!(moonlit.ambient[i] > night.ambient[i] && moonlit.direct[i] > night.direct[i]);
        }
        assert_eq!(moonlit.towards_sun, up);
        // Moonless, the land stays dark: lifted only a little toward the night rule.
        assert!(
            night.ambient.iter().sum::<f32>() < 70.0,
            "{:?}",
            night.ambient
        );
        // In twilight the sun's own light rules: no moonlight yet.
        assert_eq!(light(-6.0, 270.0).moonlit(up, 1.0), light(-6.0, 270.0));
        // A full moon at 30 degrees on a clear dark night gives most of its light.
        let mut heavens = Heavens::new(FERNY.0, FERNY.1, true);
        heavens.update(unix_from_civil(2027, 1, 22, 13, 30, 0.0), -30.8, 0.0);
        assert!(heavens.now.moonlight > 0.7, "{}", heavens.now.moonlight);
        let (heavens, ..) = moonless();
        assert_eq!(heavens.now.moonlight, 0.0);
    }
}
