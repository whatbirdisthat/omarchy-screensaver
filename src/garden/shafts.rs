//! Light shafts: now and then, shafts of light toward the moon at night or the low sun at
//! gloaming, a radial blur of the open sky over the occluder mask of trunks, crowns and plants
//! at quarter resolution. They show only where there is fog to catch them (`fog` scales them by
//! its veil), and they fade in and out over tens of seconds, never pulsing.

use std::f32::consts::TAU;

use super::{
    bloom::{Bloom, rows_dealt1, smoothstep},
    pool::Pool,
    render::View,
    sky::Light,
};

/// The shafts are cast on a grid COARSE times coarser than the quarter-resolution mask, and
/// read back between its points: they are soft, and this keeps them cheap.
const COARSE: usize = 2;
/// Samples along each ray toward the light, and how much of the way there they reach.
const SAMPLES: usize = 32;
const REACH: f32 = 0.7;
/// Each sample further from the pixel counts this much less than the one before.
const DECAY: f32 = 0.965;
/// The longest a ray is, in quarter-resolution pixels: off-frame lights do not stretch it.
const LONGEST: f32 = 150.0;
/// The slow swell that brings the shafts now and then: two waves of these periods, seconds.
const PERIODS: (f32, f32) = (173.0, 263.0);

pub struct Shafts {
    /// How much of the light's way each quarter-resolution pixel sees open, 0..1, times the
    /// shafts' strength now. Empty when there are none this frame.
    ray: Vec<f32>,
    /// The coarse grid's size.
    width: usize,
    height: usize,
    /// The shafts' colour at full strength, sRGB, and their strength this frame.
    pub colour: [f32; 3],
    pub strength: f32,
}

impl Default for Shafts {
    fn default() -> Self {
        Self::new()
    }
}

impl Shafts {
    pub fn new() -> Self {
        Self {
            ray: Vec::new(),
            width: 0,
            height: 0,
            colour: [0.0; 3],
            strength: 0.0,
        }
    }

    /// The shafts for this frame over `bloom`'s open-sky mask.
    /// With `parity`, only the coarse rows of that parity are cast this frame.
    pub fn render(
        &mut self,
        (view, light): (&View, &Light),
        time: f64,
        bloom: &Bloom,
        parity: Option<usize>,
        pool: &Pool,
    ) {
        let (w, h) = (bloom.width, bloom.height);
        let (cw, ch) = (w.div_ceil(COARSE), h.div_ceil(COARSE));
        if (cw, ch) != (self.width, self.height) {
            (self.width, self.height) = (cw, ch);
            self.ray = vec![0.0; cw * ch];
        }
        self.strength = strength(light, time);
        self.colour = light.direct.map(|c| c * 1.2);
        if self.strength <= 0.0 {
            return;
        }
        // The light's place on the frame: nothing if it is behind the eye.
        let t = light.towards_sun;
        let c = [
            t[0] * view.right[0] + t[2] * view.right[2],
            t[1],
            t[0] * view.forward[0] + t[2] * view.forward[2],
        ];
        if c[2] < 0.15 {
            self.strength = 0.0;
            return;
        }
        let (sx, sy) = view.screen(c);
        let to = [sx / super::bloom::DIV as f32, sy / super::bloom::DIV as f32];
        let open = &bloom.open;
        let strength = self.strength;
        let c = COARSE as f32;
        rows_dealt1(&mut self.ray, cw, 2, pool, &|first, rows| {
            for (r, row) in rows.chunks_mut(cw).enumerate() {
                if parity.is_some_and(|p| (first + r) & 1 != p) {
                    continue;
                }
                let y = ((first + r) as f32 + 0.5) * c;
                for (x, out) in row.iter_mut().enumerate() {
                    let x = (x as f32 + 0.5) * c;
                    let mut d = [to[0] - x, to[1] - y];
                    let l = d[0].hypot(d[1]);
                    let reach = (REACH * l).min(LONGEST);
                    if l > 1e-3 {
                        d = [d[0] / l * reach, d[1] / l * reach];
                    }
                    let step = [d[0] / SAMPLES as f32, d[1] / SAMPLES as f32];
                    let (mut px, mut py) = (x, y);
                    let (mut sum, mut weight, mut wk) = (0.0f32, 0.0f32, 1.0f32);
                    for _ in 0..SAMPLES {
                        px += step[0];
                        py += step[1];
                        let (ix, iy) = (px as isize, py as isize);
                        // Off the frame the sky is taken as open above, shut below.
                        let o = if ix >= 0 && iy >= 0 && (ix as usize) < w && (iy as usize) < h {
                            open[iy as usize * w + ix as usize]
                        } else if py < 0.0 {
                            1.0
                        } else {
                            0.0
                        };
                        sum += o * wk;
                        weight += wk;
                        wk *= DECAY;
                    }
                    *out = strength * sum / weight.max(1e-6);
                }
            }
        });
    }
}

impl Shafts {
    /// The shafts at quarter-resolution pixel (x, y), between the coarse grid's points.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        let c = COARSE as f32;
        let fx = ((x as f32 + 0.5) / c - 0.5).max(0.0);
        let fy = ((y as f32 + 0.5) / c - 0.5).max(0.0);
        let (x0, y0) = (
            (fx as usize).min(self.width - 1),
            (fy as usize).min(self.height - 1),
        );
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        let r = |x: usize, y: usize| self.ray[y * self.width + x];
        let top = r(x0, y0) + (r(x1, y0) - r(x0, y0)) * tx;
        let bottom = r(x0, y1) + (r(x1, y1) - r(x0, y1)) * tx;
        top + (bottom - top) * ty
    }
}

/// How strong the shafts are at `time` in `light`: a slow swell now and then, times a source
/// to cast them (the moon by night, the low sun at gloaming). Never by day.
pub fn strength(light: &Light, time: f64) -> f32 {
    let t = time.rem_euclid(PERIODS.0 as f64 * PERIODS.1 as f64) as f32;
    let wave = 0.5 * (TAU * t / PERIODS.0).sin() + 0.5 * (TAU * t / PERIODS.1 + 1.3).sin();
    let swell = smoothstep(0.1, 0.95, wave);
    // The moon's light comes in once the sun's direct light is gone; at gloaming the sun's own,
    // low in the sky.
    let direct = super::bloom::luma(light.direct) * 255.0;
    let moon = if light.altitude < -8.0 {
        smoothstep(4.0, 14.0, direct)
    } else {
        0.0
    };
    let sun = smoothstep(14.0, 4.0, light.altitude) * smoothstep(-4.0, 0.0, light.altitude);
    swell * moon.max(sun)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{camera::Pose, render::Buffers, sky};

    #[test]
    fn the_shafts_swell_slowly_now_and_then_and_never_by_day() {
        let gloaming = sky::light(4.0, 30.0);
        let day = sky::light(40.0, 30.0);
        let (mut last, mut rises, mut most, mut none) = (strength(&gloaming, 0.0), 0, 0.0f32, 0);
        // An hour and a half, a frame every tenth of a second.
        for k in 1..54_000 {
            let t = k as f64 * 0.1;
            assert_eq!(strength(&day, t), 0.0);
            let s = strength(&gloaming, t);
            // Smooth: never a jump from one frame to the next.
            assert!((s - last).abs() < 0.006, "a jump of {} at {t}", s - last);
            rises += usize::from(last == 0.0 && s > 0.0);
            none += usize::from(s == 0.0);
            most = most.max(s);
            last = s;
        }
        // Now and then: some swells, some rests, never a pulse.
        assert!(most > 0.5, "{most}");
        assert!((3..=60).contains(&rises), "{rises} swells");
        assert!(none > 54_000 / 5, "{none}");
    }

    #[test]
    fn the_shafts_reach_from_the_light_only_when_it_is_ahead() {
        let light = sky::light(4.0, 30.0);
        let t = light.towards_sun;
        let toward = t[0].atan2(t[2]);
        let time = (0..20_000)
            .map(|k| k as f64)
            .find(|&t| strength(&light, t) > 0.8)
            .unwrap();
        let cast = |yaw: f32| {
            let pose = Pose {
                x: 0.0,
                y: 1.0,
                z: 0.0,
                yaw,
                pitch: 0.0,
            };
            let mut buffers = Buffers::new();
            buffers.fit(480, 270);
            let view = View::new(&pose, buffers.fb.width, buffers.fb.height);
            let mut bloom = Bloom::new();
            bloom.fit((buffers.fb.width, buffers.fb.height));
            // Open sky over the top half, shut below.
            let w = bloom.width;
            for (i, o) in bloom.open.iter_mut().enumerate() {
                *o = if i / w < bloom.height / 2 { 1.0 } else { 0.0 };
            }
            let mut shafts = Shafts::new();
            shafts.render((&view, &light), time, &bloom, None, &Pool::new(2));
            (
                shafts.strength,
                shafts.ray.iter().copied().fold(0.0f32, f32::max),
            )
        };
        let (ahead, ray) = cast(toward);
        assert!(ahead > 0.8 && ray > 0.3, "{ahead} {ray}");
        let (behind, _) = cast(toward + std::f32::consts::PI);
        assert_eq!(behind, 0.0);
    }
}
