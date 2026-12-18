use std::{
    env, fs,
    io::Write,
    path::Path,
    process::ExitCode,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use omarchy_launch_screensaver::{
    engine::Animation, garden, launch, options, options::Options, skyfall, wayland,
};

fn main() -> ExitCode {
    let parsed = match options::parse() {
        Ok(parsed) => parsed,
        Err(error) => {
            eprintln!("omarchy-launch-screensaver: {error}");
            return ExitCode::from(2);
        }
    };
    let Some(options) = parsed else {
        options::print_help();
        return ExitCode::SUCCESS;
    };
    if options.weather {
        return report(garden::print_weather(&options));
    }
    let input = match options::load_input(&options) {
        Ok(input) => input,
        Err(error) => {
            eprintln!("omarchy-launch-screensaver: {error:#}");
            return ExitCode::FAILURE;
        }
    };
    if options.headless {
        return report(run_headless(options, input));
    }
    report(run_overlay(options, input))
}

fn report(result: Result<i32>) -> ExitCode {
    match result {
        Ok(code) => ExitCode::from(code.clamp(0, 255) as u8),
        Err(error) => {
            eprintln!("omarchy-launch-screensaver: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run_overlay(options: Options, input: String) -> Result<i32> {
    if launch::already_running() {
        return Ok(0);
    }
    let Some(_instance_lock) = launch::acquire_lock() else {
        return Ok(0);
    };
    if launch::toggled_off() && !options.force {
        return Ok(1);
    }
    if launch::session_locked() && !options.force {
        return Ok(0);
    }
    if env::var_os("WAYLAND_DISPLAY").is_none() && env::var_os("WAYLAND_SOCKET").is_none() {
        anyhow::bail!("no WAYLAND_DISPLAY (use --headless on this box)");
    }
    launch::quiet_walker();
    let terminated = wayland::termination_flag()?;
    let _cursor = launch::CursorGuard::hide();
    wayland::run(input, options, terminated).context("screensaver failed")?;
    Ok(0)
}

fn run_headless(options: Options, input: String) -> Result<i32> {
    let cols = if options.cols > 0 { options.cols } else { 80 };
    let rows = if options.rows > 0 { options.rows } else { 24 };
    let frame_count = options.frames;
    let size = options.size;
    let mut animation = Animation::new(input, options, cols, rows)?;
    impact_from_env(&mut animation, frame_count);
    look_from_env(&mut animation);
    event_from_env(&mut animation, frame_count);
    // Adaptive quality: off headless, so a dump is the same on any machine, unless
    // SKYFALL_QUALITY asks (auto, or a level 0 to 3).
    if let Some(scene) = animation.scene_mut() {
        scene.quality = skyfall::quality::Quality::from_env(false);
    }
    if animation.is_scene() {
        if let Some(outputs) = outputs_from_env() {
            return run_headless_outputs(animation, frame_count, &outputs);
        }
        return run_headless_scene(animation, frame_count, size);
    }
    let mut frames = 0;
    while frames < frame_count {
        animation.advance()?;
        frames += 1;
    }
    let mut non_space = 0usize;
    let mut empty_rows = 0usize;
    for row in animation.cells().chunks(animation.cols() as usize) {
        let occupied = row
            .iter()
            .filter(|cell| cell.ch != ' ' && cell.ch != '\0')
            .count();
        non_space += occupied;
        empty_rows += usize::from(occupied == 0);
    }
    println!(
        "frames={frames} cells={}x{} non_space={non_space} empty_rows={empty_rows} effect={} backend=rust",
        animation.cols(),
        animation.rows(),
        animation.effect_name(),
    );
    if env::var_os("SSAVER_DUMP").is_some() {
        for row in animation.cells().chunks(animation.cols() as usize) {
            for cell in row {
                print!("{}", if cell.ch.is_control() { ' ' } else { cell.ch });
            }
            println!();
        }
    }
    Ok(0)
}

/// Steps and renders a scene `frame_count` times at `size`, one render per engine tick, then
/// reports the last frame's luminance and the render times.
/// `SKYFALL_PACE=fps`: a headless run paced like a live one, each frame sleeping out the
/// rest of its slot, so a long run keeps a live run's duty (and heat) rather than drawing
/// back to back; and, as live, the scene runs on wall time: each frame advances it by its
/// slot, in ticks of the engine's frame rate. The slot, and its ticks.
fn pace_from_env() -> Option<(Duration, usize)> {
    let fps: f64 = env::var("SKYFALL_PACE").ok()?.trim().parse().ok()?;
    let rate = f64::from(omarchy_launch_screensaver::engine::FRAME_RATE);
    (fps > 0.0).then(|| {
        (
            Duration::from_secs_f64(1.0 / fps),
            (rate / fps).round().max(1.0) as usize,
        )
    })
}

/// `SKYFALL_OUTPUTS=WxH,WxH,...`: a headless run drawing one scene on several outputs at
/// once, as a desktop with more than one monitor does.
fn outputs_from_env() -> Option<Vec<(i32, i32)>> {
    let spec = env::var("SKYFALL_OUTPUTS").ok()?;
    let outputs: Vec<(i32, i32)> = spec
        .split(',')
        .filter_map(|size| {
            let (w, h) = size.trim().split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?))
        })
        .collect();
    (!outputs.is_empty()).then_some(outputs)
}

/// One scene drawn on every output each frame, each at its own size: each output's luma, the
/// frame's work over all of them, and with `SSAVER_DUMP_PPM=path.ppm` each output's last frame
/// at `path-WxH.ppm`.
fn run_headless_outputs(
    mut animation: Animation,
    frame_count: usize,
    outputs: &[(i32, i32)],
) -> Result<i32> {
    let mut canvases: Vec<Vec<u8>> = outputs
        .iter()
        .map(|&(w, h)| vec![0u8; w as usize * h as usize * 4])
        .collect();
    let mut times = Vec::with_capacity(frame_count);
    let mut works: Vec<f32> = Vec::with_capacity(frame_count);
    let pace = pace_from_env();
    for _ in 0..frame_count.max(1) {
        let slot = Instant::now();
        for _ in 0..pace.map_or(1, |(_, ticks)| ticks) {
            animation.advance()?;
        }
        let scene = animation
            .scene_mut()
            .context("the animation stopped being a scene")?;
        let started = Instant::now();
        let mut work = 0.0;
        for (canvas, &(w, h)) in canvases.iter_mut().zip(outputs) {
            scene.render(canvas, w, h, 1)?;
            work += scene.last_frame_ms();
        }
        times.push(started.elapsed());
        works.push(work);
        if let Some((frame, _)) = pace {
            std::thread::sleep(frame.saturating_sub(slot.elapsed()));
        }
    }
    // Overruns by the frame's own work, as quality judges it: not the profiler's re-timings.
    let budget = skyfall::quality::BUDGET_MS;
    let overruns = works.iter().filter(|w| **w > budget).count();
    let (avg_ms, p99_ms) = render_times(&mut times);
    println!(
        "frames={frame_count} outputs={} avg_ms={avg_ms:.3} p99_ms={p99_ms:.3} overruns={overruns} effect={} backend=skyfall",
        outputs.len(),
        animation.effect_name(),
    );
    for (canvas, &(w, h)) in canvases.iter().zip(outputs) {
        let luma = skyfall::palette::luma_stats(canvas);
        println!(
            "output={w}x{h} mean_luma={:.3}% peak_luma={:.3}% max_luma={:.3}%",
            luma.mean * 100.0,
            luma.peak * 100.0,
            luma.max * 100.0,
        );
        if let Some(path) = env::var_os("SSAVER_DUMP_PPM") {
            let path = Path::new(&path);
            let stem = path.with_extension("");
            let out = format!("{}-{w}x{h}.ppm", stem.display());
            write_ppm(Path::new(&out), canvas, w, h)?;
        }
    }
    if let Some(profile) = animation.scene_mut().and_then(|scene| scene.profile()) {
        print!("{}", profile.report());
    }
    Ok(0)
}

fn run_headless_scene(
    mut animation: Animation,
    frame_count: usize,
    (width, height): (i32, i32),
) -> Result<i32> {
    let mut canvas = vec![0u8; width as usize * height as usize * 4];
    let mut times = Vec::with_capacity(frame_count);
    let mut works: Vec<f32> = Vec::with_capacity(frame_count);
    let pace = pace_from_env();
    for _ in 0..frame_count {
        let slot = Instant::now();
        for _ in 0..pace.map_or(1, |(_, ticks)| ticks) {
            animation.advance()?;
        }
        let scene = animation
            .pixels_mut()
            .context("the animation stopped being a scene")?;
        let started = Instant::now();
        scene.render(&mut canvas, width, height, 1)?;
        times.push(started.elapsed());
        works.push(scene.last_frame_ms());
        if let Some((frame, _)) = pace {
            std::thread::sleep(frame.saturating_sub(slot.elapsed()));
        }
    }
    if frame_count == 0 {
        let scene = animation
            .pixels_mut()
            .context("the animation stopped being a scene")?;
        scene.render(&mut canvas, width, height, 1)?;
    }
    // Luma is Y': Rec. 709 weights on the sRGB values, unlinearised. The peak is the 99.99th
    // percentile, the max the brightest pixel.
    let luma = skyfall::palette::luma_stats(&canvas);
    let (avg_ms, p99_ms) = render_times(&mut times);
    let precompute_ms = animation
        .pixels_mut()
        .map_or(0.0, |scene| scene.precompute_time().as_secs_f64() * 1000.0);
    println!(
        "frames={frame_count} size={width}x{height} mean_luma={:.3}% peak_luma={:.3}% max_luma={:.3}% avg_ms={avg_ms:.3} p99_ms={p99_ms:.3} precompute_ms={precompute_ms:.1} effect={} backend=skyfall",
        luma.mean * 100.0,
        luma.peak * 100.0,
        luma.max * 100.0,
        animation.effect_name(),
    );
    if let Some(profile) = animation.pixels_mut().and_then(|scene| scene.profile()) {
        print!("{}", profile.report());
    }
    // Frames whose own work missed a 30 fps frame (not the profiler's re-timings), and where
    // adaptive quality got to.
    let budget = skyfall::quality::BUDGET_MS;
    let overruns = works.iter().filter(|w| **w > budget).count();
    if let Some(scene) = animation.scene_mut() {
        println!(
            "overruns={overruns} of {frame_count} (over {:.1} ms) quality={:?} level={} changes={} refused={} void={} cuts={} measured={}",
            skyfall::quality::BUDGET_MS,
            scene.quality.mode,
            scene.quality.level(),
            scene.quality.changes,
            scene.quality.refused,
            scene.quality.void,
            scene.quality.describe(),
            scene.quality.measured(),
        );
    }
    if let Some(path) = env::var_os("SSAVER_DUMP_PPM") {
        write_ppm(Path::new(&path), &canvas, width, height)?;
    }
    Ok(0)
}

/// The mean and 99th-percentile render time in milliseconds; zero for no frames.
fn render_times(times: &mut [Duration]) -> (f64, f64) {
    if times.is_empty() {
        return (0.0, 0.0);
    }
    times.sort_unstable();
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    let avg = times.iter().copied().map(ms).sum::<f64>() / times.len() as f64;
    let p99 = times[(times.len() * 99).div_ceil(100) - 1];
    (avg, ms(p99))
}

/// `SKYFALL_EVENT=kind,azimuth,distance,age`: a development hook showing one meteor event in a
/// headless dump: `kind` is burnup, airburst, mountain, prairie, ocean, coast, earthgrazer,
/// lowgrazer (`distance` its nearest point), skip (`distance` how far off it passes) or breakup
/// (`distance` the water its fragments aim at; zero or less finds open water), struck `age` seconds before the last frame, `azimuth` degrees off the eye's
/// resting direction (a world bearing towards the cove's land, about 25 degrees east of north
/// at the start) and `distance` metres out (zero or negative lets the shower choose). A
/// negative `age` shows the meteor still on its way: an ocean meteor's approach starts 11 s
/// before it strikes. An ocean or coast strike's distance is held short of the shore along its
/// bearing; a bearing with no shore within 4 km is open sea. `burnups` fills the sky with streaks
/// caught mid-flight. The shower's own schedule stops. `SKYFALL_RINGS=0` leaves ring waves off
/// the picture (the ship still rides them), to compare a frame with and without them.
fn event_from_env(animation: &mut Animation, frame_count: usize) {
    let Some(spec) = env::var_os("SKYFALL_EVENT") else {
        return;
    };
    let spec = spec.to_string_lossy().into_owned();
    let mut parts = spec.split(',');
    let name = parts.next().unwrap_or_default().trim().to_owned();
    let numbers: Vec<f64> = parts.filter_map(|part| part.trim().parse().ok()).collect();
    let Some(scene) = animation.scene_mut() else {
        return;
    };
    let last = frame_count as f64 / f64::from(omarchy_launch_screensaver::engine::FRAME_RATE);
    if name == "burnups" {
        for i in 0..14 {
            scene.inject(
                skyfall::meteors::Kind::BurnUp,
                None,
                last + 0.4 - i as f64 * 0.07,
            );
        }
        return;
    }
    let (Some(kind), &[azimuth, distance, age]) =
        (skyfall::meteors::Kind::parse(&name), &numbers[..])
    else {
        eprintln!("SKYFALL_EVENT wants kind,azimuth,distance,age");
        return;
    };
    let place = (distance >= 0.0).then_some((azimuth.to_radians() as f32, distance as f32));
    scene.inject(kind, place, last - age);
}

/// `SKYFALL_LOOK=bearing,elevation,until`: a development hook until meteors draw the eye,
/// turning it from the start of a headless run to the cove's `bearing` in degrees (0 north, 90
/// east; the cove's land lies from 300 round through north to 130, open sea from 130 round to
/// 300) and `elevation` degrees up, held until `until` seconds, so a profile or dump shows a
/// chosen view. The cove's bearings are the compass's, except on dawn and gloaming runs that
/// turn the cove to face the low sun.
fn look_from_env(animation: &mut Animation) {
    let Some(spec) = env::var_os("SKYFALL_LOOK") else {
        return;
    };
    let parts: Vec<f64> = spec
        .to_string_lossy()
        .split(',')
        .filter_map(|part| part.trim().parse().ok())
        .collect();
    let (Some(scene), &[bearing, elevation, until]) = (animation.scene_mut(), &parts[..]) else {
        eprintln!("SKYFALL_LOOK wants bearing,elevation,until");
        return;
    };
    scene.look(
        bearing.to_radians() as f32,
        elevation.to_radians() as f32,
        until,
    );
}

/// `SKYFALL_IMPACT=x,ahead,age`: a development hook until meteors land, a skyfall impact `x`
/// metres right of and `ahead` metres beyond where the ship is on the last frame, along the
/// world's axes (the view's resting direction is ahead), `age` seconds before it, so a
/// headless dump shows the shockwave through the wireframe.
fn impact_from_env(animation: &mut Animation, frame_count: usize) {
    let Some(spec) = env::var_os("SKYFALL_IMPACT") else {
        return;
    };
    let parts: Vec<f64> = spec
        .to_string_lossy()
        .split(',')
        .filter_map(|part| part.trim().parse().ok())
        .collect();
    let (Some(scene), &[x, ahead, age]) = (animation.scene_mut(), &parts[..]) else {
        eprintln!("SKYFALL_IMPACT wants x,ahead,age");
        return;
    };
    let last = frame_count as f64 / f64::from(omarchy_launch_screensaver::engine::FRAME_RATE);
    let (ship_x, ship_z) = scene.sea().ship_position(last);
    scene.add_impact(skyfall::terrain::Impact {
        x: ship_x + x,
        z: ship_z + ahead,
        time: last - age,
    });
}

/// A little-endian ARGB8888 canvas as a binary PPM (P6).
fn write_ppm(path: &Path, canvas: &[u8], width: i32, height: i32) -> Result<()> {
    let mut out = Vec::with_capacity(32 + canvas.len() / 4 * 3);
    write!(out, "P6\n{width} {height}\n255\n")?;
    for pixel in canvas.chunks_exact(4) {
        out.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
    }
    fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}
