//! skyfall: a CPU-rendered dusk scene, drawn without text into the whole canvas.
//!
//! Each frame, back to front: the sky gradient, the sun and its halo, three star layers, three
//! cloud layers, and the ocean below the horizon. Scenery is drawn at half resolution into an
//! [`fb::Fb`] and doubled into the canvas; clouds are drawn at quarter resolution and sampled
//! bilinearly. All per-size storage is made the first time a size is rendered, so frame data
//! never allocates.

pub mod camera;
pub mod clouds;
pub mod fb;
pub mod fft;
pub mod noise;
pub mod palette;
pub mod sky;

use std::{
    thread,
    time::{Duration, Instant},
};

use anyhow::{Result, bail};

use self::{
    camera::{Projector, View},
    clouds::{CloudFrame, Clouds, QuarterRow, Rows},
    fb::{Fb, paired_bands, upscale_rows},
    palette::{LUMA_CAP, bayer_threshold, cap_luma, dither_pixel},
    sky::{OCEAN, SKY, STAR_LAYERS, SUN, Star, gradient, halo_at, halo_table, twinkle},
};

/// The name `--effect` and the random rotation know this scene by.
pub const NAME: &str = "skyfall";

/// Seconds from black to full brightness.
const FADE_IN: f64 = 1.5;
const MAX_THREADS: usize = 4;
/// Columns of a row composed at a time, in a buffer on the stack.
const SEGMENT: usize = 256;
/// Each star touches at most this many pixels: a centre and, for crosses, four arms.
const PIXELS_PER_STAR: usize = 5;
const CROSS_ARM: f32 = 0.45;

pub struct Scene {
    seed: u64,
    time: f64,
    threads: usize,
    clouds: Clouds,
    stars: Vec<Star>,
    halo: Vec<[f32; 3]>,
    targets: Vec<Target>,
    precompute: Duration,
}

/// Everything rendering one canvas size needs.
struct Target {
    canvas: (usize, usize),
    fb: Fb,
    /// Each scenery row's sky or ocean colour this frame, as sRGB.
    rows: Vec<[f32; 3]>,
    /// Clouds at quarter resolution: premultiplied colour and transmittance.
    quarter: Vec<[f32; 4]>,
    quarter_size: (usize, usize),
    /// This frame's star pixels, then the same sorted by row with each row's start.
    star_pixels: Vec<StarPixel>,
    star_rows: Vec<StarPixel>,
    star_row_start: Vec<u32>,
    /// Frames drawn at this size: the first draws every cloud row, later ones alternate.
    frames: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct StarPixel {
    x: u32,
    y: u32,
    colour: [f32; 3],
}

/// The sun on one frame, in half-resolution pixels.
#[derive(Clone, Copy)]
struct SunSpot {
    x: f32,
    y: f32,
    radius: f32,
}

impl Scene {
    pub fn new(seed: u64) -> Self {
        let started = Instant::now();
        let clouds = Clouds::new(seed);
        let stars = sky::stars(seed);
        let halo = halo_table();
        Self {
            seed,
            time: 0.0,
            // Spawning a scope's threads allocates a bounded, constant amount per frame; buffers
            // and data allocate nothing. `make benchmark` measures 1 and 4 threads.
            threads: thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(MAX_THREADS),
            clouds,
            stars,
            halo,
            targets: Vec::new(),
            precompute: started.elapsed(),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    /// How long [`Scene::new`] spent synthesising fields and stars.
    pub fn precompute_time(&self) -> Duration {
        self.precompute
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
        let gain = self.fade_gain();
        let threads = self.threads;
        let time = self.time;
        let view = View::provisional(time);
        let index = self.target_index(width, height);
        let (stars, clouds, halo) = (&self.stars, &self.clouds, &self.halo);
        let target = &mut self.targets[index];
        let (fb_width, fb_height) = (target.fb.width, target.fb.height);
        let projector = Projector::new(&view, fb_width, fb_height);
        let sun = sun_spot(&projector);

        sky_rows(&mut target.rows, projector.horizon);
        target.collect_stars(stars, &view, projector.horizon, time);

        let quarter_projector = Projector {
            focal: projector.focal / 2.0,
            cx: projector.cx / 2.0,
            horizon: projector.horizon / 2.0,
            ..projector
        };
        let (sun_sin, sun_cos) = SUN.azimuth.sin_cos();
        let (qw, qh) = target.quarter_size;
        clouds.render(
            &mut target.quarter,
            qw,
            qh,
            &CloudFrame {
                projector: quarter_projector,
                drift: Clouds::drift(time),
                sun: (sun.x / 2.0, sun.y / 2.0),
                sun_radius: sun.radius / 2.0,
                sun_heading: [sun_sin, sun_cos],
                rows: cloud_rows(target.frames),
            },
            threads,
        );

        target.frames += 1;
        let Target {
            fb,
            rows,
            quarter,
            star_rows,
            star_row_start,
            ..
        } = target;
        let compose = Compose {
            rows,
            quarter,
            quarter_size: (qw, qh),
            star_rows,
            star_row_start,
            halo,
            sun,
            horizon: projector.horizon,
            gain,
        };
        // Sky rows cost far more than the flat ocean below them.
        let sky_rows = (projector.horizon.max(0.0).ceil() as usize).min(fb_height);
        // Each band composes its scenery rows, then doubles them into the canvas while they
        // are still in cache.
        paired_bands(
            &mut fb.pixels,
            fb_width,
            canvas,
            width * 4,
            height,
            sky_rows,
            threads,
            |band, canvas_band, first_row| {
                for (offset, row) in band.chunks_exact_mut(fb_width).enumerate() {
                    compose.row(row, first_row + offset);
                }
                upscale_rows(band, fb_width, canvas_band, width, 0);
            },
        );
        Ok(())
    }

    /// The factor on sRGB values that fades the frame in: a smoothstep from 0 to 1 over
    /// [`FADE_IN`] in linear light, carried to sRGB.
    fn fade_gain(&self) -> f32 {
        let t = (self.time / FADE_IN).clamp(0.0, 1.0) as f32;
        let linear = t * t * (3.0 - 2.0 * t);
        linear.powf(1.0 / 2.2)
    }

    fn target_index(&mut self, width: usize, height: usize) -> usize {
        match self
            .targets
            .iter()
            .position(|t| t.canvas == (width, height))
        {
            Some(index) => index,
            None => {
                self.targets
                    .push(Target::new(width, height, self.stars.len()));
                self.targets.len() - 1
            }
        }
    }
}

impl Target {
    fn new(width: usize, height: usize, stars: usize) -> Self {
        let fb = Fb::for_canvas(width, height);
        let quarter_size = (fb.width.div_ceil(2), fb.height.div_ceil(2));
        Self {
            canvas: (width, height),
            rows: vec![[0.0; 3]; fb.height],
            quarter: vec![[0.0, 0.0, 0.0, 1.0]; quarter_size.0 * quarter_size.1],
            quarter_size,
            star_pixels: Vec::with_capacity(stars * PIXELS_PER_STAR),
            star_rows: vec![StarPixel::default(); stars * PIXELS_PER_STAR],
            star_row_start: vec![0; fb.height + 1],
            frames: 0,
            fb,
        }
    }

    /// Projects every star for this frame and sorts the pixels they light by row.
    fn collect_stars(&mut self, stars: &[Star], view: &View, horizon: f32, time: f64) {
        let (width, height) = (self.fb.width, self.fb.height);
        let projectors =
            STAR_LAYERS.map(|layer| Projector::new(&view.parallax(layer.parallax), width, height));
        self.star_pixels.clear();
        for star in stars {
            let Some((x, y)) = projectors[star.layer].project(star.azimuth, star.tan_el) else {
                continue;
            };
            let (x, y) = (x.floor(), y.floor());
            if x < 1.0 || y < 1.0 || x >= (width - 1) as f32 || y >= (height - 1) as f32 {
                continue;
            }
            let visible = sky::star_visibility((y + 0.5) / horizon);
            if visible <= 0.0 {
                continue;
            }
            let strength = visible * twinkle(star, time);
            let (x, y) = (x as u32, y as u32);
            let mut light = |x: u32, y: u32, share: f32| {
                self.star_pixels.push(StarPixel {
                    x,
                    y,
                    colour: star.colour.map(|c| c * strength * share),
                });
            };
            light(x, y, 1.0);
            if star.cross {
                light(x - 1, y, CROSS_ARM);
                light(x + 1, y, CROSS_ARM);
                light(x, y - 1, CROSS_ARM);
                light(x, y + 1, CROSS_ARM);
            }
        }
        // Counting sort by row.
        self.star_row_start.fill(0);
        for pixel in &self.star_pixels {
            self.star_row_start[pixel.y as usize + 1] += 1;
        }
        for y in 0..height {
            self.star_row_start[y + 1] += self.star_row_start[y];
        }
        for pixel in &self.star_pixels {
            let slot = &mut self.star_row_start[pixel.y as usize];
            self.star_rows[*slot as usize] = *pixel;
            *slot += 1;
        }
        // The scatter advanced each start to the next row's; shift them back.
        for y in (1..=height).rev() {
            self.star_row_start[y] = self.star_row_start[y - 1];
        }
        self.star_row_start[0] = 0;
    }
}

/// Every half-resolution row's base colour: sky down to the horizon, ocean below it.
fn sky_rows(rows: &mut [[f32; 3]], horizon: f32) {
    let height = rows.len() as f32;
    for (y, colour) in rows.iter_mut().enumerate() {
        let yc = y as f32 + 0.5;
        *colour = if yc < horizon {
            gradient(&SKY, yc / horizon)
        } else {
            gradient(&OCEAN, (yc - horizon) / (height - horizon).max(1.0))
        };
    }
}

/// The first frame at a size draws every cloud row; later frames alternate.
fn cloud_rows(frames_drawn: u64) -> Rows {
    match frames_drawn {
        0 => Rows::All,
        n => Rows::Alternate((n % 2) as usize),
    }
}

fn sun_spot(projector: &Projector) -> SunSpot {
    let (x, y) = projector
        .project(SUN.azimuth, SUN.elevation.tan())
        .unwrap_or((f32::NAN, f32::NAN));
    SunSpot {
        x,
        y,
        radius: projector.focal * SUN.radius.tan(),
    }
}

/// What composing a scenery row reads.
struct Compose<'a> {
    rows: &'a [[f32; 3]],
    quarter: &'a [[f32; 4]],
    quarter_size: (usize, usize),
    star_rows: &'a [StarPixel],
    star_row_start: &'a [u32],
    halo: &'a [[f32; 3]],
    sun: SunSpot,
    horizon: f32,
    gain: f32,
}

impl Compose<'_> {
    fn row(&self, out: &mut [u32], y: usize) {
        let base = self.rows[y];
        let yc = y as f32 + 0.5;
        if yc >= self.horizon {
            self.finish_flat(out, y, base);
            return;
        }
        let stars =
            &self.star_rows[self.star_row_start[y] as usize..self.star_row_start[y + 1] as usize];
        let reach = self.sun.radius * sky::HALO_REACH;
        let sun_dy = yc - self.sun.y;
        let sun_row = sun_dy.abs() < reach;
        let inv_reach2 = 1.0 / (reach * reach);
        let (qw, qh) = self.quarter_size;
        let clouds_row = QuarterRow::new(self.quarter, qw, qh, y);
        let mut segment = [[0.0f32; 3]; SEGMENT];
        let mut cloud = [[0.0f32; 4]; SEGMENT];
        let thresholds: [f32; 8] = std::array::from_fn(|x| bayer_threshold(x, y));
        for start in (0..out.len()).step_by(SEGMENT) {
            let end = (start + SEGMENT).min(out.len());
            let colours = &mut segment[..end - start];
            colours.fill(base);
            if sun_row {
                let x0 = ((self.sun.x - reach).floor().max(start as f32) as usize).min(end);
                let x1 = ((self.sun.x + reach).ceil().max(0.0) as usize).clamp(x0, end);
                for x in x0..x1 {
                    let dx = x as f32 + 0.5 - self.sun.x;
                    let r2 = dx * dx + sun_dy * sun_dy;
                    let glow = halo_at(self.halo, r2 * inv_reach2);
                    let c = &mut colours[x - start];
                    for (c, g) in c.iter_mut().zip(glow) {
                        *c += g;
                    }
                    let r = r2.sqrt() / self.sun.radius;
                    if r < 1.0 + 1.0 / self.sun.radius {
                        let (disc, cover) = SUN.disc(r, self.sun.radius);
                        for (c, d) in c.iter_mut().zip(disc) {
                            *c += (d - *c) * cover;
                        }
                    }
                }
            }
            for star in stars {
                let x = star.x as usize;
                if (start..end).contains(&x) {
                    let c = &mut colours[x - start];
                    for (c, s) in c.iter_mut().zip(star.colour) {
                        *c += s;
                    }
                }
            }
            let cloud = &mut cloud[..end - start];
            clouds_row.fill(start, cloud);
            // Segments start on a multiple of 8, so in groups of 8 pixels the dither threshold of
            // each lane is a constant, which lets the loop vectorise.
            let finish = |pixel: &mut u32, colour: &[f32; 3], cloud: &[f32; 4], threshold: f32| {
                let [cr, cg, cb, transmit] = *cloud;
                let lit = [
                    (colour[0] * transmit + cr) * self.gain,
                    (colour[1] * transmit + cg) * self.gain,
                    (colour[2] * transmit + cb) * self.gain,
                ];
                *pixel = dither_pixel(cap_luma(lit, LUMA_CAP), threshold);
            };
            let out = &mut out[start..end];
            let whole = out.len() / 8 * 8;
            for ((pixels, colours), clouds) in out[..whole]
                .chunks_exact_mut(8)
                .zip(colours[..whole].chunks_exact(8))
                .zip(cloud[..whole].chunks_exact(8))
            {
                for lane in 0..8 {
                    finish(
                        &mut pixels[lane],
                        &colours[lane],
                        &clouds[lane],
                        thresholds[lane],
                    );
                }
            }
            for lane in whole..out.len() {
                finish(
                    &mut out[lane],
                    &colours[lane],
                    &cloud[lane],
                    thresholds[lane & 7],
                );
            }
        }
    }

    /// A row of one colour: the ocean.
    fn finish_flat(&self, out: &mut [u32], y: usize, colour: [f32; 3]) {
        let lit = cap_luma(colour.map(|c| c * self.gain), LUMA_CAP);
        let pattern: [u32; 8] = std::array::from_fn(|x| dither_pixel(lit, bayer_threshold(x, y)));
        for (x, pixel) in out.iter_mut().enumerate() {
            *pixel = pattern[x & 7];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{palette::luma_stats, *};

    fn scene_at(seed: u64, seconds: f64, threads: usize) -> Scene {
        let mut scene = Scene::new(seed);
        scene.set_threads(threads);
        let ticks = (seconds * 120.0).round() as usize;
        for _ in 0..ticks {
            scene.step(1.0 / 120.0);
        }
        scene
    }

    fn frame(seed: u64, seconds: f64, width: i32, height: i32, threads: usize) -> Vec<u8> {
        let mut scene = scene_at(seed, seconds, threads);
        let mut canvas = vec![0u8; width as usize * height as usize * 4];
        scene.render(&mut canvas, width, height, 1).unwrap();
        canvas
    }

    #[test]
    fn the_same_seed_renders_the_same_bytes() {
        let a = frame(7, 4.0, 320, 180, 4);
        assert_eq!(a, frame(7, 4.0, 320, 180, 4));
        assert_eq!(
            a,
            frame(7, 4.0, 320, 180, 1),
            "thread count changed the frame"
        );
        assert_ne!(a, frame(7, 4.5, 320, 180, 4), "time changed nothing");
        assert_ne!(a, frame(8, 4.0, 320, 180, 4), "the seed changed nothing");
    }

    #[test]
    fn the_first_frame_is_black_and_opaque_and_the_fade_brightens() {
        let first = frame(1, 0.0, 64, 36, 2);
        assert!(first.chunks(4).all(|px| px == [0, 0, 0, 255]));
        let half = luma_stats(&frame(1, 0.75, 64, 36, 2)).mean;
        let full = luma_stats(&frame(1, 1.5, 64, 36, 2)).mean;
        assert!(0.0 < half && half < full, "{half} {full}");
    }

    #[test]
    fn frames_stay_within_the_luma_limits() {
        let mut scene = Scene::new(3);
        let mut canvas = vec![0u8; 480 * 270 * 4];
        let mut last = 0.0;
        for seconds in [2.0, 10.0, 25.0, 40.0, 61.0] {
            scene.step(seconds - last);
            last = seconds;
            scene.render(&mut canvas, 480, 270, 1).unwrap();
            let stats = luma_stats(&canvas);
            assert!(
                stats.mean <= 0.08 && stats.peak <= 0.35 && stats.max <= 0.50,
                "{seconds}s: {stats:?}"
            );
            assert!(stats.mean > 0.01, "{seconds}s is nearly black: {stats:?}");
        }
    }

    #[test]
    fn no_star_sits_below_the_horizon_fade() {
        let scene = Scene::new(5);
        let mut target = Target::new(1920, 1080, scene.stars.len());
        let mut lit = 0;
        for i in 0..40 {
            let time = f64::from(i) * 1.7;
            let view = View::provisional(time);
            let horizon = Projector::new(&view, 960, 540).horizon;
            target.collect_stars(&scene.stars, &view, horizon, time);
            for pixel in &target.star_pixels {
                assert!(
                    (pixel.y as f32 + 0.5) / horizon < sky::STAR_FADE.1 + 0.01,
                    "a star at row {} under a horizon at {horizon}",
                    pixel.y
                );
            }
            lit += target.star_pixels.len();
            // Rows are sorted and complete.
            let start = &target.star_row_start;
            assert_eq!(start[540] as usize, target.star_pixels.len());
            for y in 0..540 {
                for pixel in &target.star_rows[start[y] as usize..start[y + 1] as usize] {
                    assert_eq!(pixel.y as usize, y);
                }
            }
        }
        assert!(lit > 40 * 300, "only {lit} star pixels in 40 frames");
    }

    #[test]
    fn the_star_field_is_the_same_for_a_seed() {
        let collect = |seed| {
            let scene = Scene::new(seed);
            let mut target = Target::new(1920, 1080, scene.stars.len());
            let view = View::provisional(12.0);
            let horizon = Projector::new(&view, 960, 540).horizon;
            target.collect_stars(&scene.stars, &view, horizon, 12.0);
            target.star_pixels.clone()
        };
        assert_eq!(collect(9), collect(9));
        assert_ne!(collect(9), collect(10));
    }

    #[test]
    fn the_first_frame_draws_every_cloud_row_and_later_ones_alternate() {
        assert_eq!(cloud_rows(0), Rows::All);
        assert_eq!(cloud_rows(1), Rows::Alternate(1));
        assert_eq!(cloud_rows(2), Rows::Alternate(0));
        assert_eq!(cloud_rows(3), Rows::Alternate(1));
    }

    #[test]
    fn render_rejects_a_short_canvas() {
        let mut scene = Scene::new(1);
        let mut canvas = vec![0u8; 10];
        assert!(scene.render(&mut canvas, 4, 4, 1).is_err());
        assert!(scene.render(&mut canvas, 0, 4, 1).is_err());
    }
}
