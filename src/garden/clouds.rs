//! The garden's clouds: skyfall's cloud field as it is, drawn at quarter resolution and only
//! over the rows where sky shows, a share of them each frame.

use super::{render::View, sky::Light};
use crate::skyfall::{
    camera::Projector,
    clouds::{CloudFrame, Clouds, MAX_LIGHTS},
    fb::{MAX_BANDS, costed_starts},
    mood::GLOAMING,
};

/// After a size's first frame each frame redraws one cloud row in this many.
const PHASES: usize = 8;

pub struct Sky {
    clouds: Clouds,
    /// Premultiplied colour and transmittance, quarter resolution, row-major.
    quarter: Vec<[f32; 4]>,
    size: (usize, usize),
    frames: u64,
    phases: usize,
    pub on: bool,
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
        }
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
