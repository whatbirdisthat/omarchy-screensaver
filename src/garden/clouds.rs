//! The garden's clouds: skyfall's cloud field as it is, drawn at quarter resolution and only
//! over the rows where sky shows, a share of them each frame.

use super::{render::View, sky::Light};
use crate::skyfall::{
    camera::Projector,
    clouds::{CloudFrame, Clouds, MAX_LIGHTS},
    fb::{MAX_BANDS, costed_starts},
    mood::{DAWN, GLOAMING, Mood, NIGHT},
};

/// After a size's first frame each frame redraws one cloud row in this many.
const PHASES: usize = 8;

/// The share of the sky skyfall's field covers at no cover shift, and how fast the share
/// grows with the shift below and above it: measured by `cover_calibration` (0.21 at a shift
/// of -0.5, 0.498 at 0, 0.829 at +0.5).
const COVER_MID: f32 = 0.498;
const COVER_SLOPE_DOWN: f32 = 0.576;
const COVER_SLOPE_UP: f32 = 0.662;
/// The least share the field covers, at the largest shift down: less cloud than this fades.
const COVER_LEAST: f32 = COVER_MID - 0.5 * COVER_SLOPE_DOWN;

/// The cover shift for `oktas` (0 to 8) and how much of the clouds show: the whole field at
/// the share of the sky the oktas say, fading out below the least it can cover.
pub fn cover_for(oktas: f32) -> (f32, f32) {
    let share = (oktas / 8.0).clamp(0.0, 1.0);
    if share < COVER_LEAST {
        return (-0.5, share / COVER_LEAST);
    }
    let shift = if share < COVER_MID {
        (share - COVER_MID) / COVER_SLOPE_DOWN
    } else {
        (share - COVER_MID) / COVER_SLOPE_UP
    };
    (shift.clamp(-0.5, 0.5), 1.0)
}

/// Which two moods' cloud colours the sky is between, and how far from the first: night
/// after dark, dawn's while the sun climbs, the gloaming's as it falls, blended through
/// twilight and across midday.
pub fn mood_for(altitude: f32, azimuth: f32) -> (&'static Mood, &'static Mood, f32) {
    let smooth = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    // East of the meridian it is morning: the sun in the eastern half of the sky. Out of the
    // tropics the sun rises and sets well east or west (55 to 125 degrees, 235 to 305 at the
    // Dandenongs), past this blend, so the twilight's single day mood meets the day's blend.
    let morning = smooth(-0.35, 0.35, azimuth.to_radians().sin());
    if altitude < 0.0 {
        let day = if morning > 0.5 { &DAWN } else { &GLOAMING };
        return (&NIGHT, day, smooth(-8.0, 0.0, altitude));
    }
    (&GLOAMING, &DAWN, morning)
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
        let index = |m: &Mood| {
            [&NIGHT, &DAWN, &GLOAMING]
                .iter()
                .position(|n| std::ptr::eq(*n, m))
                .unwrap_or(0)
        };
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

    /// Draws the clouds a frame redraws for a `half` sized buffer whose sky shows only above
    /// half-resolution row `sky_rows`.
    pub fn draw(
        &mut self,
        view: &View,
        light: &Light,
        time: f64,
        half: (usize, usize),
        sky_rows: usize,
        threads: usize,
    ) {
        let (qw, qh) = (half.0.div_ceil(2), half.1.div_ceil(2));
        if self.size != (qw, qh) {
            self.quarter = vec![[0.0, 0.0, 0.0, 1.0]; qw * qh];
            self.size = (qw, qh);
            self.frames = 0;
        }
        let pitch = ((view.horizon - half.1 as f32 / 2.0) / view.focal).atan();
        let (sin_pitch, cos_pitch) = pitch.sin_cos();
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
        let sun = if c[2] > 0.05 {
            (
                (view.centre_x + view.focal * c[0] / c[2]) / 2.0,
                (view.horizon - view.focal * c[1] / c[2]) / 2.0,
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
        let band = &mut self.quarter[..rows * qw];
        let clouds = &self.clouds;
        if threads <= 1 {
            clouds.render_rows(band, qw, 0, qh, &frame);
            return;
        }
        let starts = costed_starts(rows, threads, |y| frame.row_cost(y, qh));
        let frame = &frame;
        std::thread::scope(|scope| {
            let mut rest = band;
            for b in 0..MAX_BANDS {
                let (first, end) = (starts[b], starts[b + 1]);
                if end <= first {
                    continue;
                }
                let (these, after) = std::mem::take(&mut rest).split_at_mut((end - first) * qw);
                rest = after;
                scope.spawn(move || clouds.render_rows(these, qw, first, qh, frame));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{camera::Pose, sky::light};

    #[test]
    fn oktas_set_the_cover_and_a_clear_sky_draws_none() {
        assert_eq!(cover_for(0.0).1, 0.0);
        assert_eq!(cover_for(8.0), (0.5, 1.0));
        let (mid, showing) = cover_for(4.0);
        assert!(mid.abs() < 0.01 && showing == 1.0, "{mid}");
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

    #[test]
    fn cloud_colours_follow_the_sun_without_a_jump() {
        let key = |alt: f32, az: f32| {
            let (a, b, t) = mood_for(alt, az);
            // As a weight on each of night, dawn and the gloaming.
            let mut w = [0.0f32; 3];
            let i = |m: &Mood| {
                [&NIGHT, &DAWN, &GLOAMING]
                    .iter()
                    .position(|n| std::ptr::eq(*n, m))
                    .unwrap()
            };
            w[i(a)] += 1.0 - t;
            w[i(b)] += t;
            w
        };
        assert_eq!(key(-20.0, 180.0), [1.0, 0.0, 0.0]);
        assert_eq!(key(20.0, 80.0), [0.0, 1.0, 0.0]);
        assert_eq!(key(20.0, 280.0), [0.0, 0.0, 1.0]);
        // A day's sun, from before dawn in the east round to after dusk in the west: each
        // small step moves the colours only a little.
        let mut last = key(-20.0, 100.0);
        for k in 0..=2880 {
            let f = k as f32 / 2880.0;
            // Rising in the east-north-east, round through the north, setting west-north-west.
            let az = 100.0 - 200.0 * f;
            let alt = -20.0 + 160.0 * f * (1.0 - f) * 4.0 * 0.5;
            let now = key(alt, az.rem_euclid(360.0));
            let step: f32 = (0..3).map(|i| (now[i] - last[i]).abs()).sum();
            assert!(step < 0.05, "alt {alt} az {az}: {now:?} after {last:?}");
            last = now;
        }
    }

    /// Prints the share of the sky under cloud at each cover shift, for the oktas table.
    #[test]
    #[ignore = "calibration"]
    fn cover_calibration() {
        let light = light(30.0, 300.0);
        let (w, h) = (480, 270);
        let mut sky = Sky::new(3);
        for k in 0..=20 {
            let shift = -0.5 + k as f32 * 0.05;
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
                sky.draw(&view, &light, 100.0 + i as f64 * 900.0, (w, h), h, 1);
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
