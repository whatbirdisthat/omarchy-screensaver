//! skyfall: a CPU-rendered dusk scene, drawn without text into the whole canvas.
//!
//! Scenery is drawn at half resolution into an [`fb::Fb`] and doubled into the canvas. All
//! per-size storage is made the first time a size is rendered, so steady-state frames allocate
//! nothing.

pub mod fb;
pub mod palette;

use std::thread;

use anyhow::{Result, bail};

use self::{
    fb::{Fb, bands},
    palette::{LUMA_CAP, bayer_threshold, cap_luma, dither_pixel, hex, to_linear, to_srgb},
};

/// The name `--effect` and the random rotation know this scene by.
pub const NAME: &str = "skyfall";

/// Seconds from black to full brightness.
const FADE_IN: f64 = 1.5;
/// Where the horizon sits, as a fraction of the height from the top.
const HORIZON: f32 = 0.70;
/// The sky from the top of the frame (0) to the horizon (1), as sRGB.
const SKY: [(f32, u32); 8] = [
    (0.0, 0x040207),
    (0.30, 0x0a0413),
    (0.55, 0x130822),
    (0.74, 0x1c0c2c),
    (0.86, 0x260e28),
    (0.93, 0x331216),
    (0.975, 0x4a1a0c),
    (1.0, 0x5c220a),
];
/// A placeholder ocean from the horizon (0) to the bottom of the frame (1), as sRGB.
const OCEAN: [(f32, u32); 2] = [(0.0, 0x020406), (1.0, 0x04080a)];
const MAX_THREADS: usize = 4;

pub struct Scene {
    seed: u64,
    time: f64,
    threads: usize,
    targets: Vec<Target>,
}

/// Everything rendering one canvas size needs.
struct Target {
    canvas: (usize, usize),
    fb: Fb,
    /// Each scenery row's colour at full brightness, in linear light.
    rows_linear: Vec<[f32; 3]>,
}

impl Scene {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            time: 0.0,
            // Spawning a scope's threads allocates a bounded, constant amount per frame; buffers
            // and data allocate nothing. `make benchmark` measures 1 and 4 threads.
            threads: thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(MAX_THREADS),
            targets: Vec::new(),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    /// How many threads render bands; clamped to 1..=4.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.clamp(1, MAX_THREADS);
    }

    pub fn step(&mut self, dt: f64) {
        self.time += dt.max(0.0);
    }

    /// Draws the current frame over all of `canvas`: `width` x `height` little-endian
    /// ARGB8888 pixels with no row padding. `scale` is the output's buffer scale, which the
    /// scenery does not use: it is drawn at half the physical resolution at any scale.
    pub fn render(
        &mut self,
        canvas: &mut [u8],
        width: i32,
        height: i32,
        _scale: i32,
    ) -> Result<()> {
        if width <= 0 || height <= 0 {
            bail!("skyfall canvas is {width}x{height}");
        }
        let (width, height) = (width as usize, height as usize);
        if canvas.len() < width * height * 4 {
            bail!(
                "skyfall canvas holds {} bytes, {width}x{height} needs {}",
                canvas.len(),
                width * height * 4
            );
        }
        let fade = self.fade();
        let threads = self.threads;
        let target = self.target(width, height);
        let rows_linear = &target.rows_linear;
        let fb_width = target.fb.width;
        bands(
            &mut target.fb.pixels,
            fb_width,
            target.fb.height,
            threads,
            |band, first_row| {
                for (offset, row) in band.chunks_exact_mut(fb_width).enumerate() {
                    let y = first_row + offset;
                    // A row is one colour, so its dithered pixels repeat every 8 columns.
                    let srgb = cap_luma(to_srgb(rows_linear[y].map(|c| c * fade)), LUMA_CAP);
                    let pattern: [u32; 8] =
                        std::array::from_fn(|x| dither_pixel(srgb, bayer_threshold(x, y)));
                    for (x, pixel) in row.iter_mut().enumerate() {
                        *pixel = pattern[x & 7];
                    }
                }
            },
        );
        target.fb.upscale_into(canvas, width, height, threads);
        Ok(())
    }

    /// 0 at the start, rising smoothly to 1 at [`FADE_IN`] seconds.
    fn fade(&self) -> f32 {
        let t = (self.time / FADE_IN).clamp(0.0, 1.0) as f32;
        t * t * (3.0 - 2.0 * t)
    }

    fn target(&mut self, width: usize, height: usize) -> &mut Target {
        let index = match self
            .targets
            .iter()
            .position(|t| t.canvas == (width, height))
        {
            Some(index) => index,
            None => {
                self.targets.push(Target::new(width, height));
                self.targets.len() - 1
            }
        };
        &mut self.targets[index]
    }
}

impl Target {
    fn new(width: usize, height: usize) -> Self {
        let fb = Fb::for_canvas(width, height);
        let rows_linear = (0..fb.height)
            .map(|y| to_linear(scenery_row(y, fb.height)))
            .collect();
        Self {
            canvas: (width, height),
            fb,
            rows_linear,
        }
    }
}

/// The sRGB colour of scenery row `y` of `rows`: sky above the horizon, ocean below.
fn scenery_row(y: usize, rows: usize) -> [f32; 3] {
    let horizon = ((rows as f32 * HORIZON).round() as usize).clamp(1, rows);
    if y < horizon {
        gradient(&SKY, (y as f32 + 0.5) / horizon as f32)
    } else {
        gradient(
            &OCEAN,
            (y - horizon) as f32 / (rows - horizon).max(1) as f32,
        )
    }
}

/// `stops` sampled at `at`, interpolated in sRGB as a CSS gradient is.
fn gradient(stops: &[(f32, u32)], at: f32) -> [f32; 3] {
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

#[cfg(test)]
mod tests {
    use super::{palette::luma_stats, *};

    fn frame(seed: u64, seconds: f64, width: i32, height: i32, threads: usize) -> Vec<u8> {
        let mut scene = Scene::new(seed);
        scene.set_threads(threads);
        let ticks = (seconds * 120.0).round() as usize;
        for _ in 0..ticks {
            scene.step(1.0 / 120.0);
        }
        let mut canvas = vec![0u8; width as usize * height as usize * 4];
        scene.render(&mut canvas, width, height, 1).unwrap();
        canvas
    }

    #[test]
    fn the_same_seed_renders_the_same_bytes() {
        let a = frame(7, 2.0, 320, 180, 4);
        assert_eq!(a, frame(7, 2.0, 320, 180, 4));
        assert_eq!(
            a,
            frame(7, 2.0, 320, 180, 1),
            "thread count changed the frame"
        );
        assert_ne!(a, frame(7, 0.5, 320, 180, 4), "time changed nothing");
    }

    #[test]
    fn the_first_frame_is_black_and_opaque_and_the_fade_brightens() {
        let first = frame(1, 0.0, 64, 36, 2);
        assert!(first.chunks(4).all(|px| px == [0, 0, 0, 255]));
        let half = luma_stats(&frame(1, 0.75, 64, 36, 2)).mean;
        let full = luma_stats(&frame(1, 1.5, 64, 36, 2)).mean;
        assert!(0.0 < half && half < full, "{half} {full}");
        assert_eq!(full, luma_stats(&frame(1, 3.0, 64, 36, 2)).mean);
    }

    #[test]
    fn the_sky_runs_from_the_top_stop_to_the_horizon_stop_then_ocean() {
        let rows = 540;
        let horizon = (rows as f32 * HORIZON).round() as usize;
        let near = |a: [f32; 3], b: u32| a.iter().zip(hex(b)).all(|(x, y)| (x - y).abs() < 1.5);
        assert!(near(scenery_row(0, rows), 0x040207));
        assert!(near(scenery_row(horizon - 1, rows), 0x5c220a));
        assert!(near(scenery_row(horizon, rows), 0x020406));
        assert!(near(scenery_row(rows - 1, rows), 0x04080a));
        // The sky brightens steadily downwards.
        let red: Vec<f32> = (0..horizon).map(|y| scenery_row(y, rows)[0]).collect();
        assert!(red.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn gradient_hits_its_stops() {
        for (pos, rgb) in SKY {
            assert_eq!(gradient(&SKY, pos), hex(rgb), "{pos}");
        }
        assert_eq!(gradient(&SKY, -1.0), hex(0x040207));
        assert_eq!(gradient(&SKY, 2.0), hex(0x5c220a));
    }

    #[test]
    fn render_rejects_a_short_canvas() {
        let mut scene = Scene::new(1);
        let mut canvas = vec![0u8; 10];
        assert!(scene.render(&mut canvas, 4, 4, 1).is_err());
        assert!(scene.render(&mut canvas, 0, 4, 1).is_err());
    }
}
