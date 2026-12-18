//! The garden's clouds: skyfall's cloud field as it is, drawn at quarter resolution and only
//! over the rows where sky shows, a share of them each frame.

use super::{render::View, sky::Light};
use crate::skyfall::{
    camera::Projector,
    clouds::{CloudFrame, Clouds, MAX_LIGHTS},
    mood::{DAWN, GLOAMING, Mood, NIGHT},
};

/// After a size's first frame each frame redraws one cloud row in this many.
const PHASES: usize = 8;

/// The share of the sky skyfall's field covers at each cover shift, measured by
/// `cover_calibration` (a quarter pixel under cloud where it lets less than half the sky
/// through); rising with the shift.
const COVER: [(f32, f32); 15] = [
    (-0.5, 0.210),
    (-0.4, 0.259),
    (-0.3, 0.319),
    (-0.2, 0.380),
    (-0.1, 0.440),
    (0.0, 0.498),
    (0.1, 0.565),
    (0.2, 0.644),
    (0.3, 0.713),
    (0.4, 0.774),
    (0.5, 0.829),
    (0.6, 0.885),
    (0.7, 0.950),
    (1.0, 0.970),
    // Past here the share barely grows (0.981 at 2.0): the field's own gaps.
    (1.5, 0.980),
];

/// The share of the sky `oktas` (0 to 8) should cover: the oktas' own up to half, then
/// rising faster so that seven and eight read as an overcast.
pub fn share_for(oktas: f32) -> f32 {
    let oktas = oktas.clamp(0.0, 8.0);
    if oktas <= 4.0 {
        oktas / 8.0
    } else {
        (0.5 + (oktas - 4.0) / 6.0).min(1.0)
    }
}

/// The cover shift for `oktas` (0 to 8) and how much of the clouds show: the whole field at
/// the share of the sky the oktas say, fading out below the least it can cover.
pub fn cover_for(oktas: f32) -> (f32, f32) {
    let share = share_for(oktas);
    let (least, most) = (COVER[0], COVER[COVER.len() - 1]);
    if share < least.1 {
        return (least.0, share / least.1);
    }
    if share >= most.1 {
        return (most.0, 1.0);
    }
    let upper = COVER
        .iter()
        .position(|c| c.1 > share)
        .unwrap_or(COVER.len() - 1);
    let (a, b) = (COVER[upper - 1], COVER[upper]);
    (a.0 + (b.0 - a.0) * (share - a.1) / (b.1 - a.1), 1.0)
}

/// Moonlit cloud for the garden's night: cool blue-grey, as dim as skyfall's night clouds
/// (each stop at about the luma of the night ramp's).
pub static MOONLIT: Mood = Mood {
    name: "moonlit",
    cloud_dark: &[
        (0.0, 0x020306),
        (0.45, 0x05060b),
        (0.8, 0x08090f),
        (1.0, 0x0a0c12),
    ],
    cloud_lit: &[(0.0, 0x171a22), (0.45, 0x1f222c), (1.0, 0x33384a)],
    ..NIGHT
};

/// Daylight cloud for the garden: soft grey-white, no brighter than the gloaming's (each
/// stop at about the luma of the gloaming ramp's).
pub static GREY_DAY: Mood = Mood {
    name: "grey day",
    cloud_dark: &[
        (0.0, 0x1c1e24),
        (0.45, 0x24262c),
        (0.8, 0x2c2e34),
        (1.0, 0x32343a),
    ],
    cloud_lit: &[(0.0, 0x3c3f45), (0.45, 0x5d6064), (1.0, 0x858688)],
    ..GLOAMING
};

/// The garden's cloud moods, in the order `set` keys them.
const MOODS: [&Mood; 4] = [&MOONLIT, &DAWN, &GLOAMING, &GREY_DAY];

/// The sun's height by which the day's clouds are wholly grey-white, and from which they
/// start to turn: under it, dawn's colours in the morning and the gloaming's in the evening.
pub const GREY_FROM: f32 = 4.0;
pub const GREY_BY: f32 = 24.0;

/// Which two moods' cloud colours the sky is between, and how far from the first: moonlit
/// after dark, dawn's while the sun is low in the morning and the gloaming's in the evening,
/// grey-white once it is high, blended through twilight and as it climbs.
pub fn mood_for(altitude: f32, azimuth: f32) -> (&'static Mood, &'static Mood, f32) {
    let smooth = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // East of the meridian it is morning. The low sun's mood switches only where nothing
    // shows it: at the meridian, where the noon sun is higher than GREY_BY all year at the
    // Dandenongs (28.7 degrees at midwinter), and on the southern side, where the sun is
    // far below the horizon at midnight.
    let low = if azimuth.to_radians().sin() > 0.0 {
        &DAWN
    } else {
        &GLOAMING
    };
    if altitude < 0.0 {
        return (&MOONLIT, low, smooth(-8.0, 0.0, altitude));
    }
    (low, &GREY_DAY, smooth(GREY_FROM, GREY_BY, altitude))
}

pub struct Sky {
    clouds: Clouds,
    /// Premultiplied colour and transmittance, quarter resolution, row-major.
    quarter: Vec<[f32; 4]>,
    size: (usize, usize),
    frames: u64,
    phases: usize,
    pub on: bool,
    /// Each layer's cover threshold shift, and how much of the clouds show, from the oktas.
    pub cover: f32,
    pub showing: f32,
    /// The moods the cloud colours are between now, and how far.
    moods: (usize, usize, f32),
}

impl Sky {
    pub fn new(seed: u64) -> Self {
        let phases = std::env::var("GARDEN_CLOUD_PHASES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(PHASES);
        Self {
            clouds: Clouds::new(seed, &GLOAMING),
            quarter: Vec::new(),
            size: (0, 0),
            frames: 0,
            phases,
            on: std::env::var("GARDEN_CLOUDS").map_or(true, |v| v != "0"),
            cover: 0.0,
            showing: 1.0,
            moods: (usize::MAX, usize::MAX, 0.0),
        }
    }

    /// Takes in the weather and the sun: the cover from `oktas`, and the cloud colours from
    /// the sun, refilled only when they have moved on.
    pub fn set(&mut self, oktas: f32, light: &Light) {
        let (cover, showing) = cover_for(oktas);
        if self.showing <= 0.0 && showing > 0.0 {
            // Nothing has been drawn while clear: the first frame back draws every row.
            self.frames = 0;
        }
        (self.cover, self.showing) = (cover, showing);
        let (a, b, t) = mood_for(light.altitude, light.azimuth);
        let index = |m: &Mood| MOODS.iter().position(|n| std::ptr::eq(*n, m)).unwrap_or(0);
        let key = (index(a), index(b), t);
        let (ka, kb, kt) = self.moods;
        if (ka, kb) != (key.0, key.1) || (kt - t).abs() > 0.01 {
            self.clouds.blend_ramps(a, b, t);
            self.moods = key;
        }
    }

    /// Whether there are clouds to draw.
    pub fn showing(&self) -> bool {
        self.on && self.showing > 0.0
    }

    /// The quarter buffer's size.
    pub fn size(&self) -> (usize, usize) {
        self.size
    }

    /// Quarter row `q`.
    pub fn row(&self, q: usize) -> &[[f32; 4]] {
        let w = self.size.0;
        &self.quarter[q * w..(q + 1) * w]
    }

    /// Draws the clouds a frame redraws, on this thread: for tests and calibration.
    #[cfg(test)]
    pub fn draw(
        &mut self,
        view: &View,
        light: &Light,
        time: f64,
        half: (usize, usize),
        sky_rows: usize,
    ) {
        let work = self.work(view, light, time, half, sky_rows);
        work.clouds
            .render_rows(work.quarter, work.width, 0, work.height, &work.frame);
    }

    /// The clouds a frame redraws for a `half` sized buffer whose sky shows only above
    /// half-resolution row `sky_rows`: for the sky pass to draw, in its own threads, before
    /// it blends them.
    pub fn work(
        &mut self,
        view: &View,
        light: &Light,
        time: f64,
        half: (usize, usize),
        sky_rows: usize,
    ) -> Work<'_> {
        let (qw, qh) = (half.0.div_ceil(2), half.1.div_ceil(2));
        if self.size != (qw, qh) {
            self.quarter = vec![[0.0, 0.0, 0.0, 1.0]; qw * qh];
            self.size = (qw, qh);
            self.frames = 0;
        }
        let (sin_pitch, cos_pitch) = view.pitch.sin_cos();
        let projector = Projector {
            yaw: view.yaw,
            sin_pitch,
            cos_pitch,
            focal: view.focal,
            cx: view.centre_x,
            cy: half.1 as f32 / 2.0,
            horizon: view.horizon,
        }
        .scaled(2.0);
        let az = light.azimuth.to_radians();
        let (sun_sin, sun_cos) = az.sin_cos();
        let towards = light.towards_sun;
        let c = [
            towards[0] * view.right[0] + towards[2] * view.right[2],
            towards[1],
            towards[0] * view.forward[0] + towards[2] * view.forward[2],
        ];
        // Where the light is in the clouds' own projection: turned truly by the pitch.
        let (up, along) = (
            c[1] * cos_pitch - c[2] * sin_pitch,
            c[2] * cos_pitch + c[1] * sin_pitch,
        );
        let sun = if c[2] > 0.05 && along > 0.05 {
            (
                (view.centre_x + view.focal * c[0] / along) / 2.0,
                (view.centre_y - view.focal * up / along) / 2.0,
            )
        } else {
            (-1.0e4, -1.0e4)
        };
        let frame = CloudFrame {
            projector,
            drift: Clouds::drift(time),
            sun,
            sun_radius: (view.focal * 0.0046).max(1.2) / 2.0,
            sun_heading: [sun_sin, sun_cos],
            rows: match self.frames {
                0 => crate::skyfall::clouds::Rows::All,
                n => crate::skyfall::clouds::Rows::Phase {
                    phase: (n % self.phases as u64) as usize,
                    of: self.phases,
                },
            },
            layers: self.clouds.layers(),
            virga: 0.0,
            virga_fall: 0.0,
            lights: [None; MAX_LIGHTS],
            cover: [self.cover; 4],
        };
        self.frames += 1;
        // Quarter rows down to the lowest sky, and one for the bilinear sample under it.
        let rows = (sky_rows.div_ceil(2) + 1).min(qh);
        Work {
            clouds: &self.clouds,
            quarter: &mut self.quarter[..rows * qw],
            width: qw,
            height: qh,
            frame,
            showing: self.showing,
        }
    }
}

/// One frame's clouds to draw: the field, the quarter rows to draw it into (from the top,
/// as many as the sky needs), the quarter buffer's size and the frame. The rows past
/// `quarter` are never read.
pub struct Work<'a> {
    pub clouds: &'a Clouds,
    pub quarter: &'a mut [[f32; 4]],
    pub width: usize,
    pub height: usize,
    pub frame: CloudFrame,
    /// How much of the clouds show, from the oktas.
    pub showing: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{camera::Pose, sky::light};

    #[test]
    fn oktas_set_the_cover_and_a_clear_sky_draws_none() {
        assert_eq!(cover_for(0.0).1, 0.0);
        let (mid, showing) = cover_for(4.0);
        assert!(mid.abs() < 0.01 && showing == 1.0, "{mid}");
        // Seven and eight oktas are an overcast: the most cover the field has.
        let most = COVER[COVER.len() - 1];
        assert!(most.1 > 0.97, "the field covers at most {}", most.1);
        assert_eq!(cover_for(8.0), (most.0, 1.0));
        assert_eq!(cover_for(7.0), (most.0, 1.0));
        assert!(cover_for(6.0).0 < most.0);
        let mut last = (-1.0, 0.0);
        for k in 0..=80 {
            let now = cover_for(k as f32 / 10.0);
            assert!(
                now.0 >= last.0 && now.1 >= last.1,
                "{k}: {now:?} after {last:?}"
            );
            last = now;
        }
    }

    /// As a weight on each of the garden's moods.
    fn weights(alt: f32, az: f32) -> [f32; 4] {
        let (a, b, t) = mood_for(alt, az);
        let mut w = [0.0f32; 4];
        let i = |m: &Mood| MOODS.iter().position(|n| std::ptr::eq(*n, m)).unwrap();
        w[i(a)] += 1.0 - t;
        w[i(b)] += t;
        w
    }

    #[test]
    fn cloud_colours_follow_the_sun_without_a_jump() {
        assert_eq!(weights(-20.0, 180.0), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(weights(2.0, 80.0), [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(weights(2.0, 280.0), [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(weights(40.0, 10.0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(weights(40.0, 350.0), [0.0, 0.0, 0.0, 1.0]);
        // The real sun at Ferny Creek a minute at a time, every fifth day of a year: each
        // step moves the colours only a little, and dawn's and the gloaming's trade places
        // only when neither shows.
        use crate::celestial::time::unix_from_civil;
        use crate::garden::sky::sun_position;
        let (lat, lon) = (-37.8748, 145.3497);
        let start = unix_from_civil(2026, 1, 1, 0, 0, 0.0);
        let at = |minute: i64| {
            let sun = sun_position(start + minute as f64 * 60.0, lat, lon);
            (sun.altitude as f32, sun.azimuth as f32)
        };
        let mut steps = 0;
        for day in (0..365).step_by(5) {
            let first = day * 1440;
            let (alt, az) = at(first);
            let mut last = (weights(alt, az), az.to_radians().sin());
            for minute in first + 1..=first + 1440 {
                let (alt, az) = at(minute);
                let now = (weights(alt, az), az.to_radians().sin());
                let step: f32 = (0..4).map(|i| (now.0[i] - last.0[i]).abs()).sum();
                assert!(
                    step < 0.1,
                    "day {day} alt {alt} az {az}: {:?} after {:?}",
                    now.0,
                    last.0
                );
                if (now.1 > 0.0) != (last.1 > 0.0) {
                    assert!(
                        now.0[1] + now.0[2] == 0.0,
                        "day {day}: the low sun's mood switched in view at alt {alt} az {az}"
                    );
                    steps += 1;
                }
                last = now;
            }
        }
        // The sun crossed the meridian twice a day, so the switch was seen.
        assert!(steps >= 140, "{steps} meridian crossings");
    }

    #[test]
    fn night_and_day_clouds_are_grey_and_no_brighter_than_their_rules() {
        use crate::skyfall::sky::gradient;
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        for (ours, theirs) in [(&MOONLIT, &NIGHT), (&GREY_DAY, &GLOAMING)] {
            for (a, b) in [
                (ours.cloud_dark, theirs.cloud_dark),
                (ours.cloud_lit, theirs.cloud_lit),
            ] {
                for k in 0..=20 {
                    let at = k as f32 / 20.0;
                    let (c, rule) = (gradient(a, at), gradient(b, at));
                    // As bright as the ramp it stands for, near enough, and never brighter.
                    assert!(
                        luma(c) <= luma(rule) + 1.5 && luma(c) >= luma(rule) - 6.0,
                        "{} at {at}: {c:?} against {rule:?}",
                        ours.name
                    );
                    // Grey or cool: blue at least red, and red and green near each other.
                    assert!(
                        c[2] >= c[0] && (c[0] - c[1]).abs() <= 8.0,
                        "{} at {at}: {c:?} is not a cool grey",
                        ours.name
                    );
                }
            }
        }
    }

    /// Prints the share of the sky under cloud at each cover shift, for the oktas table.
    #[test]
    #[ignore = "calibration"]
    fn cover_calibration() {
        let light = light(30.0, 300.0);
        let (w, h) = (480, 270);
        let mut sky = Sky::new(3);
        for k in 0..=25 {
            let shift = -0.5 + k as f32 * 0.1;
            sky.cover = shift;
            let (mut cloudy, mut total) = (0usize, 0usize);
            for (i, yaw) in [0.0f32, 1.3, 2.6, 3.9, 5.2].iter().enumerate() {
                let pose = Pose {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    yaw: *yaw,
                    pitch: 0.25,
                };
                let view = View::new(&pose, w, h);
                sky.frames = 0;
                sky.draw(&view, &light, 100.0 + i as f64 * 900.0, (w, h), h);
                let rows = (view.horizon / 2.0) as usize;
                for q in 0..rows.min(sky.size.1) {
                    for p in sky.row(q) {
                        total += 1;
                        cloudy += usize::from(p[3] < 0.5);
                    }
                }
            }
            eprintln!(
                "COVER shift {shift:+.2} cloudy {:.3}",
                cloudy as f32 / total as f32
            );
        }
    }
}
