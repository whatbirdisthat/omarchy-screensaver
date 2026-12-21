use anyhow::{Context, Result, anyhow, bail};
use clap::{CommandFactory, Parser};
use ttfx::{
    cli::Cli,
    engine::{
        canvas::Anchor,
        ctx::{Clock, EngineCtx},
        effect::Effect,
        terminal::TerminalConfig,
    },
    utils::rng::Rng,
};

use crate::{
    garden::{self, Garden},
    options::Options,
    skyfall::{self, Scene, profile::Profile},
    vt::{self, Cell},
};

/// A scene that draws its own pixels, as the overlay and headless runs need it.
pub trait PixelScene {
    /// Draws the current frame over all of `canvas`: `width` x `height` little-endian
    /// ARGB8888 pixels with no row padding, at the output's buffer `scale`.
    fn render(&mut self, canvas: &mut [u8], width: i32, height: i32, scale: i32) -> Result<()>;
    /// How long making the scene took.
    fn precompute_time(&self) -> std::time::Duration;
    /// Per-stage timings, when `SKYFALL_PROFILE` was set.
    fn profile(&self) -> Option<&Profile>;
    /// The last render's own frame work, milliseconds.
    fn last_frame_ms(&self) -> f32;
}

impl PixelScene for Scene {
    fn render(&mut self, canvas: &mut [u8], width: i32, height: i32, scale: i32) -> Result<()> {
        Scene::render(self, canvas, width, height, scale)
    }

    fn precompute_time(&self) -> std::time::Duration {
        Scene::precompute_time(self)
    }

    fn profile(&self) -> Option<&Profile> {
        Scene::profile(self)
    }

    fn last_frame_ms(&self) -> f32 {
        Scene::last_frame_ms(self)
    }
}

impl PixelScene for Garden {
    fn render(&mut self, canvas: &mut [u8], width: i32, height: i32, scale: i32) -> Result<()> {
        Garden::render(self, canvas, width, height, scale)
    }

    fn precompute_time(&self) -> std::time::Duration {
        Garden::precompute_time(self)
    }

    fn profile(&self) -> Option<&Profile> {
        Garden::profile(self)
    }

    fn last_frame_ms(&self) -> f32 {
        Garden::last_frame_ms(self)
    }
}

struct RunningEffect {
    ctx: EngineCtx,
    effect: Box<dyn Effect>,
    name: String,
}

/// What is on screen: a ttfx text effect drawn as a cell grid, or a scene drawn as pixels.
enum Running {
    Text(Box<RunningEffect>),
    Scene(Box<Scene>),
    Garden(Box<Garden>),
}

/// Which animation `pick_effect` chose.
enum Pick {
    Text(String, Box<ttfx::effects::EffectCommand>),
    Scene,
    Garden,
}

pub struct Animation {
    input: String,
    options: Options,
    running: Running,
    cells: Vec<Cell>,
    pending_frame: Option<String>,
    cols: i32,
    rows: i32,
}

impl Animation {
    pub fn new(input: String, options: Options, cols: i32, rows: i32) -> Result<Self> {
        let cols = cols.max(1);
        let rows = rows.max(1);
        let running = build(&input, &options, cols, rows)?;
        Ok(Self {
            input,
            options,
            running,
            cells: vec![Cell::default(); cols as usize * rows as usize],
            pending_frame: None,
            cols,
            rows,
        })
    }

    pub fn resize(&mut self, cols: i32, rows: i32) -> Result<()> {
        let (cols, rows) = (cols.max(1), rows.max(1));
        if (cols, rows) == (self.cols, self.rows) {
            return Ok(());
        }
        self.cols = cols;
        self.rows = rows;
        self.cells
            .resize(cols as usize * rows as usize, Cell::default());
        self.pending_frame = None;
        // A scene draws at whatever size it is given, so a new grid does not restart it.
        if matches!(self.running, Running::Text(_)) {
            self.running = build(&self.input, &self.options, cols, rows)?;
        }
        Ok(())
    }

    /// Advances and rasterizes exactly one ttfx simulation frame.
    /// Returns whether the resulting cell grid changed.
    pub fn advance(&mut self) -> Result<bool> {
        self.advance_deferred()?;
        self.rasterize_pending()
    }

    /// Advances the simulation while deferring VT parsing until presentation.
    /// A scene steps by one tick of [`FRAME_RATE`].
    pub fn advance_deferred(&mut self) -> Result<()> {
        let dt = 1.0 / f64::from(FRAME_RATE);
        let scene_time = match &mut self.running {
            Running::Scene(scene) => {
                scene.step(dt);
                Some(scene.time())
            }
            Running::Garden(garden) => {
                garden.step(dt);
                Some(garden.time())
            }
            Running::Text(_) => None,
        };
        if let Some(time) = scene_time {
            let pinned = self.options.effect.as_deref() == Some(self.effect_name());
            if pinned || time < SCENE_SECONDS {
                return Ok(());
            }
            // A scene the rotation picked ends like a text effect does, and the rotation picks again.
            if let Running::Scene(scene) = &self.running {
                scene.report_quality();
            }
            self.running = build(&self.input, &self.options, self.cols, self.rows)?;
            if self.is_scene() {
                return Ok(());
            }
        }
        self.pending_frame = Some(self.next_frame()?);
        Ok(())
    }

    /// Rasterizes the latest deferred frame, if any. A scene is always reported changed: it
    /// draws its pixels when presented.
    pub fn rasterize_pending(&mut self) -> Result<bool> {
        if self.is_scene() {
            return Ok(true);
        }
        let Some(frame) = self.pending_frame.take() else {
            return Ok(false);
        };
        vt::raster(frame.as_bytes(), &mut self.cells, self.cols, self.rows)
            .map_err(anyhow::Error::msg)
    }

    fn next_frame(&mut self) -> Result<String> {
        let Running::Text(running) = &mut self.running else {
            bail!("a scene has no text frames");
        };
        if let Some(frame) = running.effect.next_frame(&mut running.ctx) {
            return Ok(frame);
        }
        // The effect finished: pick again, which may land on a scene.
        self.running = build(&self.input, &self.options, self.cols, self.rows)?;
        match &mut self.running {
            Running::Text(running) => running
                .effect
                .next_frame(&mut running.ctx)
                .ok_or_else(|| anyhow!("ttfx effect '{}' produced no frame", running.name)),
            Running::Scene(_) | Running::Garden(_) => Ok(String::new()),
        }
    }

    /// Whether the animation draws its own pixels: skyfall or walled-garden.
    pub fn is_scene(&self) -> bool {
        !matches!(self.running, Running::Text(_))
    }

    /// The skyfall scene, when the animation is one.
    pub fn scene_mut(&mut self) -> Option<&mut Scene> {
        match &mut self.running {
            Running::Scene(scene) => Some(scene),
            Running::Garden(_) | Running::Text(_) => None,
        }
    }

    /// The scene that draws its own pixels, when the animation is one.
    pub fn pixels_mut(&mut self) -> Option<&mut dyn PixelScene> {
        match &mut self.running {
            Running::Scene(scene) => Some(scene.as_mut()),
            Running::Garden(garden) => Some(garden.as_mut()),
            Running::Text(_) => None,
        }
    }

    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    pub fn cols(&self) -> i32 {
        self.cols
    }

    pub fn rows(&self) -> i32 {
        self.rows
    }

    pub fn effect_name(&self) -> &str {
        match &self.running {
            Running::Text(running) => &running.name,
            Running::Scene(_) => skyfall::NAME,
            Running::Garden(_) => garden::NAME,
        }
    }
}

fn build(input: &str, options: &Options, cols: i32, rows: i32) -> Result<Running> {
    let mut rng = options
        .seed
        .map(Rng::seeded)
        .unwrap_or_else(Rng::from_entropy);
    let pick = pick_effect(
        options.effect.as_deref(),
        &options.include_effects,
        &options.exclude_effects,
        &mut rng,
    )?;
    Ok(match pick {
        Pick::Scene => {
            let mut scene = Scene::with_mood(
                options.seed.unwrap_or(rng.state()[0]),
                crate::skyfall::mood::by_name(&options.mood)?,
            );
            if let Some((observer, start)) =
                crate::skyfall::heavens::sky_for(options.location, options.headless)
            {
                scene.set_sky(observer, start);
            }
            // Adaptive quality: off unless SKYFALL_QUALITY asks (auto, or a level 0 to 3), for
            // every scene, the first and any the rotation picks later.
            scene.quality = crate::skyfall::quality::Quality::from_env(!options.headless);
            Running::Scene(Box::new(scene))
        }
        Pick::Garden => Running::Garden(Box::new(Garden::new(options))),
        Pick::Text(name, command) => Running::Text(Box::new(build_effect(
            input, options, cols, rows, rng, name, *command,
        )?)),
    })
}

fn build_effect(
    input: &str,
    options: &Options,
    cols: i32,
    rows: i32,
    rng: Rng,
    name: String,
    command: ttfx::effects::EffectCommand,
) -> Result<RunningEffect> {
    let config = terminal_config(options, cols, rows);
    let clock = Clock::virtual_with_frame_rate(config.frame_rate);
    let mut ctx = EngineCtx::new(input, config, rng, clock)
        .map_err(|error| anyhow!("EngineCtx::new: {error}"))?;
    let mut effect = command.build_effect();
    effect
        .build(&mut ctx)
        .map_err(|error| anyhow!("effect.build: {error}"))?;
    Ok(RunningEffect { ctx, effect, name })
}

/// Every name `--effect` takes: the ttfx effects, then the scenes.
pub fn effect_names() -> Vec<String> {
    Cli::command()
        .get_subcommands()
        .map(|command| command.get_name().to_owned())
        .chain([skyfall::NAME.to_owned(), garden::NAME.to_owned()])
        .collect()
}

fn effect_by_name(name: &str) -> Result<ttfx::effects::EffectCommand> {
    match Cli::try_parse_from(["ttfx", name]) {
        Ok(Cli {
            effect: Some(effect),
            ..
        }) => Ok(effect),
        Ok(_) => bail!("no effect in parse of '{name}'"),
        Err(error) => bail!("unknown effect '{name}': {error}"),
    }
}

fn pick_effect(
    requested: Option<&str>,
    include: &[String],
    exclude: &[String],
    rng: &mut Rng,
) -> Result<Pick> {
    let all = effect_names();
    if all.is_empty() {
        bail!("ttfx has no effects");
    }
    let name = match requested {
        None | Some("") | Some("random") => {
            for item in include {
                if !all.contains(item) {
                    bail!("unknown effect in --include-effects: '{item}'");
                }
            }
            for item in exclude {
                if !all.contains(item) {
                    bail!("unknown effect in --exclude-effects: '{item}'");
                }
            }
            let mut names = all;
            if include.is_empty() {
                // walled-garden joins the rotation at W7, when it is installed; until then
                // only --effect or --include-effects picks it.
                names.retain(|name| name != garden::NAME);
            } else {
                names.retain(|name| include.contains(name));
            }
            names.retain(|name| !exclude.contains(name));
            if names.is_empty() {
                bail!("no effects left after include/exclude");
            }
            // Skyfall weighs 1:1 against the text effects together: while it is in the
            // rotation with others, half the picks are skyfall and the text effects share
            // the other half evenly.
            match names.iter().position(|name| name == skyfall::NAME) {
                Some(sky) if names.len() > 1 => {
                    if rng.random() < SKYFALL_SHARE {
                        names.swap_remove(sky)
                    } else {
                        names.remove(sky);
                        names[rng.choice_index(names.len())].clone()
                    }
                }
                _ => names[rng.choice_index(names.len())].clone(),
            }
        }
        Some(name) => {
            if !all.iter().any(|available| available == name) {
                bail!("unknown effect '{name}' (have: {})", all.join(", "));
            }
            name.to_owned()
        }
    };
    if name == skyfall::NAME {
        return Ok(Pick::Scene);
    }
    if name == garden::NAME {
        return Ok(Pick::Garden);
    }
    let command = effect_by_name(&name).with_context(|| format!("selecting effect '{name}'"))?;
    Ok(Pick::Text(name, Box::new(command)))
}

/// The share of random picks that are skyfall, while it is in the rotation with others.
const SKYFALL_SHARE: f64 = 0.5;

/// ttfx steps and the overlay redraws at this rate.
pub const FRAME_RATE: u32 = 120;

/// How long a scene the random rotation picked runs before it picks again. A pinned scene runs
/// until dismissed.
const SCENE_SECONDS: f64 = 90.0;

fn terminal_config(options: &Options, cols: i32, rows: i32) -> TerminalConfig {
    TerminalConfig {
        frame_rate: i64::from(FRAME_RATE),
        canvas_width: i64::from(if options.canvas_width > 0 {
            options.canvas_width
        } else {
            cols
        }),
        canvas_height: i64::from(if options.canvas_height > 0 {
            options.canvas_height
        } else {
            rows
        }),
        ignore_terminal_dimensions: true,
        reuse_canvas: options.reuse_canvas,
        no_eol: options.no_eol,
        no_restore_cursor: options.no_restore_cursor,
        anchor_canvas: Anchor::parse(&options.anchor_canvas).unwrap_or(Anchor::C),
        anchor_text: Anchor::parse(&options.anchor_text).unwrap_or(Anchor::C),
        ..TerminalConfig::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picks(requested: Option<&str>, include: &[&str], exclude: &[&str]) -> Result<Pick> {
        let include: Vec<String> = include.iter().map(|s| s.to_string()).collect();
        let exclude: Vec<String> = exclude.iter().map(|s| s.to_string()).collect();
        pick_effect(requested, &include, &exclude, &mut Rng::seeded(1))
    }

    #[test]
    fn skyfall_is_an_effect_name() {
        let names = effect_names();
        assert!(names.iter().any(|name| name == "skyfall"), "{names:?}");
        assert!(names.iter().any(|name| name == "matrix"), "{names:?}");
        assert_eq!(names.iter().filter(|name| *name == "skyfall").count(), 1);
    }

    #[test]
    fn skyfall_can_be_pinned_included_and_excluded() {
        assert!(matches!(picks(Some("skyfall"), &[], &[]), Ok(Pick::Scene)));
        assert!(matches!(picks(None, &["skyfall"], &[]), Ok(Pick::Scene)));
        assert!(matches!(
            picks(None, &["skyfall", "print"], &["skyfall"]),
            Ok(Pick::Text(name, _)) if name == "print"
        ));
        assert!(picks(None, &["skyfall"], &["skyfall"]).is_err());
        assert!(matches!(
            picks(Some("print"), &[], &[]),
            Ok(Pick::Text(name, _)) if name == "print"
        ));
    }

    /// How often each name comes up in `n` random picks from one stream.
    fn shares(include: &[&str], exclude: &[&str], n: usize) -> Vec<(String, f64)> {
        let include: Vec<String> = include.iter().map(|s| s.to_string()).collect();
        let exclude: Vec<String> = exclude.iter().map(|s| s.to_string()).collect();
        let mut rng = Rng::seeded(7);
        let mut counts: Vec<(String, usize)> = Vec::new();
        for _ in 0..n {
            let name = match pick_effect(None, &include, &exclude, &mut rng).unwrap() {
                Pick::Scene => skyfall::NAME.to_owned(),
                Pick::Garden => garden::NAME.to_owned(),
                Pick::Text(name, _) => name,
            };
            match counts.iter_mut().find(|(seen, _)| *seen == name) {
                Some((_, count)) => *count += 1,
                None => counts.push((name, 1)),
            }
        }
        counts
            .into_iter()
            .map(|(name, count)| (name, count as f64 / n as f64))
            .collect()
    }

    fn share(shares: &[(String, f64)], name: &str) -> f64 {
        shares
            .iter()
            .find(|(seen, _)| seen == name)
            .map_or(0.0, |(_, share)| *share)
    }

    #[test]
    fn a_random_pick_is_skyfall_half_the_time_and_the_text_effects_share_the_rest() {
        // Every effect in the rotation: skyfall half, each text effect an even part of the rest.
        let all = shares(&[], &[], 6000);
        // Less skyfall, and less walled-garden, which joins the default rotation only once
        // it is installed.
        let texts = effect_names().len() - 2;
        assert!((0.47..0.53).contains(&share(&all, "skyfall")), "{all:?}");
        let even = 0.5 / texts as f64;
        for (name, part) in all.iter().filter(|(name, _)| name != "skyfall") {
            assert!((part - even).abs() < 0.5 * even, "{name}: {part} vs {even}");
        }
        assert_eq!(all.len(), texts + 1, "every effect comes up: {all:?}");
        // Included with three others: still half, and a sixth each.
        let some = shares(&["skyfall", "print", "matrix", "rain"], &[], 6000);
        assert!((0.47..0.53).contains(&share(&some, "skyfall")), "{some:?}");
        for name in ["print", "matrix", "rain"] {
            let part = share(&some, name);
            assert!((0.14..0.195).contains(&part), "{name}: {part}");
        }
        // Left out: the others share it all, evenly.
        let without = shares(&["skyfall", "print", "matrix"], &["skyfall"], 4000);
        assert_eq!(share(&without, "skyfall"), 0.0);
        assert!(
            (0.46..0.54).contains(&share(&without, "print")),
            "{without:?}"
        );
        // Alone: always skyfall.
        assert_eq!(share(&shares(&["skyfall"], &[], 200), "skyfall"), 1.0);
    }

    #[test]
    fn a_scene_steps_without_text_and_keeps_running_through_a_resize() {
        let options = Options {
            effect: Some("skyfall".into()),
            seed: Some(3),
            ..Options::default()
        };
        let mut animation = Animation::new("x".into(), options, 10, 5).unwrap();
        assert!(animation.is_scene());
        assert_eq!(animation.effect_name(), "skyfall");
        for _ in 0..120 {
            assert!(animation.advance().unwrap());
        }
        animation.resize(20, 8).unwrap();
        let scene = animation.scene_mut().unwrap();
        assert_eq!(scene.seed(), 3);
        assert!((scene.time() - 1.0).abs() < 1e-9, "{}", scene.time());
    }

    #[test]
    fn walled_garden_is_pinned_or_included_but_not_yet_in_the_rotation() {
        let names = effect_names();
        assert_eq!(names.iter().filter(|n| *n == "walled-garden").count(), 1);
        assert!(matches!(
            picks(Some("walled-garden"), &[], &[]),
            Ok(Pick::Garden)
        ));
        assert!(matches!(
            picks(None, &["walled-garden"], &[]),
            Ok(Pick::Garden)
        ));
        // Many random picks never land on it; the same picks with it included do.
        let mut rng = Rng::seeded(9);
        let mut picked = (0, 0);
        for _ in 0..2000 {
            if matches!(pick_effect(None, &[], &[], &mut rng), Ok(Pick::Garden)) {
                picked.0 += 1;
            }
            let both = ["walled-garden".to_owned(), "print".to_owned()];
            if matches!(pick_effect(None, &both, &[], &mut rng), Ok(Pick::Garden)) {
                picked.1 += 1;
            }
        }
        assert_eq!(picked.0, 0);
        assert!(picked.1 > 500, "{picked:?}");
    }

    #[test]
    fn a_pinned_garden_steps_and_draws_pixels() {
        let options = Options {
            effect: Some("walled-garden".into()),
            seed: Some(3),
            headless: true,
            ..Options::default()
        };
        let mut animation = Animation::new("x".into(), options, 10, 5).unwrap();
        assert!(animation.is_scene());
        assert!(animation.scene_mut().is_none());
        assert_eq!(animation.effect_name(), "walled-garden");
        for _ in 0..(95 * FRAME_RATE) {
            animation.advance_deferred().unwrap();
        }
        assert_eq!(animation.effect_name(), "walled-garden");
        let mut canvas = vec![0u8; 8 * 4 * 4];
        animation
            .pixels_mut()
            .unwrap()
            .render(&mut canvas, 8, 4, 1)
            .unwrap();
        assert!(canvas.chunks_exact(4).all(|p| p[3] == 0xff));
    }

    fn scene_time_after(options: Options, seconds: f64) -> f64 {
        let mut animation = Animation::new("x".into(), options, 10, 5).unwrap();
        for _ in 0..(seconds * f64::from(FRAME_RATE)).round() as usize {
            animation.advance_deferred().unwrap();
        }
        animation.scene_mut().expect("still a scene").time()
    }

    #[test]
    fn a_pinned_scene_runs_on_and_a_rotated_one_picks_again_after_90_s() {
        let pinned = Options {
            effect: Some("skyfall".into()),
            seed: Some(3),
            ..Options::default()
        };
        assert!(scene_time_after(pinned, 95.0) > 94.0);
        // Only skyfall is in the rotation, so the new pick is a fresh skyfall.
        let rotated = Options {
            include_effects: vec!["skyfall".into()],
            seed: Some(3),
            ..Options::default()
        };
        let time = scene_time_after(rotated, 95.0);
        assert!((4.0..6.0).contains(&time), "{time}");
    }
}
