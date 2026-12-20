//! skyfall: a CPU-rendered dusk scene, drawn without text into the whole canvas.
//!
//! Each frame, back to front: the sky gradient, the sun and its halo, three star layers, three
//! cloud layers, and the ocean below the horizon. Scenery is drawn at half resolution into an
//! [`fb::Fb`] and doubled into the canvas; clouds are drawn at quarter resolution and sampled
//! bilinearly. All per-size storage is made the first time a size is rendered, so frame data
//! never allocates.

pub mod breakup;
pub mod camera;
pub mod clouds;
pub mod fb;
pub mod fft;
pub mod heavens;
pub mod king;
pub mod meteors;
pub mod milkyway;
pub mod mood;
pub mod noise;
pub mod palette;
pub mod profile;
pub mod quality;
pub mod ship;
pub mod sky;
pub mod splash;
pub mod surf;
pub mod terrain;
pub mod vector;
pub mod world;

use std::{
    sync::{
        Barrier, RwLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use std::f32::consts::FRAC_PI_2;

use anyhow::{Result, bail};

use crate::celestial::stars::LINES;

use self::{
    camera::{Projector, Roll, View},
    clouds::{CloudFrame, Clouds, QuarterRow, Rows},
    fb::{Fb, MAX_BANDS, Starts, costed_starts, gather_rows, split_bands, upscale_rows},
    meteors::{Draw, Kind, MAX_DRAW, Shower},
    mood::{Mood, NIGHT},
    palette::{bayer_threshold, cap_luma, dither_pixel},
    profile::{BandClock, Profile, STAGES, Stage, ms},
    ship::{Gaze, Ship},
    sky::{STAR_LAYERS, Star, Sun, gradient, halo_at, smoothstep, twinkle},
    terrain::{FillBand, Glade, Impact, LEVELS, LevelData, MAX_IMPACTS, Terrain, TerrainFrame},
    vector::Band,
};

/// The name `--effect` and the random rotation know this scene by.
pub const NAME: &str = "skyfall";

/// Seconds from black to full brightness.
const FADE_IN: f64 = 1.5;
const MAX_THREADS: usize = 4;
/// Columns of a row composed at a time, in a buffer on the stack.
const SEGMENT: usize = 256;
/// Each star touches at most this many pixels: a centre, four arms and, for the soft
/// points of the brightest stars, four corners.
const PIXELS_PER_STAR: usize = 9;
const CROSS_ARM: f32 = 0.45;
const GLOW_ARM: f32 = 0.6;
const GLOW_CORNER: f32 = 0.28;
/// The moon's angular radius as drawn: two and a half times the real one, as the sun is
/// drawn large, so its phase reads.
const MOON_RADIUS: f32 = 0.012;
/// The sRGB values the lit moon adds at its centre: about 30% luma over the night sky, so
/// with its halo and the Milky Way behind it, it stays under the night's 35% cap rather than
/// flattened against it.
const MOON_VALUE: [f32; 3] = [68.0, 70.0, 74.0];
/// The dark side's share of the light, from the earth.
const EARTHSHINE: f32 = 0.07;
const MOON_LIMB_DARK: f32 = 0.2;
/// The halo's reach in moon radii, and the sRGB value it adds at the limb at full moon.
const MOON_HALO: f32 = 3.0;
const MOON_GLOW: f32 = 9.0;
/// The Milky Way's glow is worked out every this many pixels and blended between: about the
/// glow table's own half degree at 1080p.
const GLOW_CELL: usize = 16;
/// After a target's first frame, each frame works out one grid row in this many, and only
/// while the sky has moved on the frame since the grid was last begun.
const GLOW_PHASES: u64 = 4;
/// How far (px) the view or the sky may move on the frame before the grid is worked out again.
const GLOW_STILL: f32 = 0.5;
/// The sRGB values the glow adds at its brightest: about 4% luma, seen but faint.
const GLOW_TINT: [f32; 3] = [10.0, 10.75, 13.0];
/// The showcase reel's opening: the eye holds on the sky this long (s), the clouds come
/// back between these times, and the meteor reel starts this much later than it would.
const SKY_HOLD: f64 = 16.0;
const CLEAR_UNTIL: (f32, f32) = (14.0, 24.0);
const SKY_OPENING: f64 = 20.0;
/// The Cross's brightest star, the reel's mark; the moon shares the frame with it when
/// within this angle; the eye looks this far below them, so the land shows.
const ACRUX_HR: u16 = 4730;
const SHARE_FRAME: f32 = 1.0;
const OPENING_DROP: f32 = 0.09;
/// Room for the constellation figures' pixels, past the stars'.
const FIGURE_PIXELS: usize = 1 << 15;
/// The sRGB values a figure's line adds at full strength: about 7% luma.
const FIGURE_VALUE: [f32; 3] = [15.0, 17.0, 22.0];
/// Lines stop this many half-resolution pixels short of their stars.
const FIGURE_GAP: f32 = 3.0;
/// After a size's first frame each frame redraws one cloud row in this many.
const CLOUD_PHASES: usize = 4;
/// While the view turns faster than this, in quarter-resolution pixels a frame, cloud rows
/// take turns in two phases instead, so the oldest lag one frame rather than three.
const CLOUD_TURNING: f32 = 0.15;
const CLOUD_TURN_PHASES: usize = 2;
/// How fast a row's cost estimate follows the latest frame's measurement.
const ROW_COST_SMOOTHING: f32 = 0.3;
/// The tallest half-resolution frame a turned view gathers from: rows past it draw unturned.
const MAX_HALF_ROWS: usize = 2048;
/// The least of the light behind the clouds that shows through them over the sun's disc.
const SUN_THROUGH: f32 = 0.45;

pub struct Scene {
    seed: u64,
    time: f64,
    threads: usize,
    clouds: Clouds,
    /// The real sky: the stars where they stand, and the sun's bearing.
    heavens: heavens::Heavens,
    milky: milkyway::MilkyWay,
    /// The mood's sun at the real sunset's (or, at dawn, sunrise's) bearing.
    sun: Sun,
    halo: Vec<[f32; 3]>,
    terrain: Terrain,
    impacts: [Option<Impact>; MAX_IMPACTS],
    targets: Vec<Target>,
    precompute: Duration,
    profile: Option<Profile>,
    /// Adaptive quality (quality.rs): off unless live or asked for; and where its
    /// levels have got to: the deck's cover offset as it dissolves.
    pub quality: quality::Quality,
    deck_shift: f32,
    /// This tick's render work so far, over every output it was drawn on (ms): what quality
    /// judges, once a step, as one frame's.
    frame_work: f32,
    /// This tick's optional work's own costs, over every output, for quality; the last
    /// render's frame work (ms, the profiler's extras apart); and the deck probe's next
    /// sliver of rows.
    frame_costs: quality::Costs,
    last_frame_ms: f32,
    deck_phase: usize,
    /// Renders so far, to tell which size targets an output still uses.
    renders: u64,
    /// A view to draw instead of the provisional camera's: tests sweep the horizon with it.
    fixed_view: Option<View>,
    /// Whether to draw the terrain; tests measure the sky's own horizon with it off.
    terrain_on: bool,
    /// Each terrain level's recent preparation time, in nanoseconds, smoothed: the costliest
    /// are handed out first.
    level_cost: [f32; LEVELS],
    /// Every colour, and the sun.
    mood: &'static Mood,
    /// The hull's motion and where the eye looks.
    ship: Ship,
    gaze: Gaze,
    /// Playing the showcase reel: its sky opening and clear clouds.
    showcase: bool,
    /// Where the low sun stands in the cove, on runs whose cove faces it (radians, a cove
    /// bearing over the coastal plain); None where the cove keeps the compass.
    facing: Option<f32>,
    /// The meteor shower, and this frame's list of what it draws.
    shower: Shower,
    draws: Vec<Draw>,
    /// Tests: only the draws this keeps are drawn, to see what each kind does to a frame.
    #[cfg(test)]
    draw_filter: Option<fn(&Draw) -> bool>,
    /// Tests: this frame's whole list, before `draw_filter`.
    #[cfg(test)]
    drawn_all: Vec<Draw>,
    /// `SKYFALL_ROLL=0` draws the frame unturned, for measuring what the roll costs.
    roll_on: bool,
    /// Milliseconds spent stepping the shower since the last frame, when profiling.
    shower_ms: f32,
    /// `SKYFALL_VIRGA=0` draws no virga, for A/B dumps and profiles.
    virga_on: bool,
    /// How much of the moon's light the clouds let through to the sea, followed over
    /// `GLADE_CLEARING` seconds; None until first worked out.
    glade_clear: Option<f32>,
}

/// The stars' pixels and the Milky Way's glow on one frame size: worked out as the first job
/// of a frame's first phase, on whichever band takes it, and read by every band composing.
struct Lights {
    /// The frame's size in pixels, and the canvas and margin it is drawn for.
    size: (usize, usize),
    canvas: (usize, usize),
    margin: (usize, usize),
    /// This frame's star pixels, then the same sorted by row and segment with each bucket's
    /// start.
    star_pixels: Vec<StarPixel>,
    star_rows: Vec<StarPixel>,
    star_row_start: Vec<u32>,
    /// The Milky Way's glow on a grid of every `GLOW_CELL`-th pixel, `glow_width` across,
    /// and each grid row's most.
    glow: Vec<f32>,
    glow_rows: Vec<f32>,
    glow_width: usize,
    /// What the glow grid was last begun from, and how many phased frames it still needs.
    glow_from: Option<GlowFrom>,
    glow_due: u64,
}

/// Everything rendering one canvas size needs.
/// A size's target is let go after this many renders at other sizes: a few seconds of every
/// output drawing, so an output that is still there never loses its own.
const TARGET_IDLE: u64 = 600;
/// The deck probe draws the clouds over one row in `DECK_PROBE`, with the deck and without, every
/// `DECK_EVERY` frames (see `render`).
const DECK_PROBE: usize = 32;
const DECK_EVERY: usize = 4;

struct Target {
    canvas: (usize, usize),
    /// The frame's margin each side, in canvas pixels, for a turned view.
    margin: (usize, usize),
    fb: Fb,
    /// Each scenery row's sky or ocean colour this frame, as sRGB.
    rows: Vec<[f32; 3]>,
    /// Clouds at quarter resolution: premultiplied colour and transmittance.
    quarter: Vec<[f32; 4]>,
    quarter_size: (usize, usize),
    /// The stars' pixels and the Milky Way's glow.
    lights: Lights,
    /// Frames drawn at this size: the first draws every cloud row, later ones alternate.
    frames: u64,
    /// The view's yaw and pitch at the last frame, to tell how fast the view is turning.
    last_view: Option<(f32, f32)>,
    /// The terrain at half resolution: depth codes and packed face colours.
    terrain_depth: Vec<u16>,
    terrain_colour: Vec<u32>,
    /// Each scenery row's measured compose cost, smoothed over frames, in microseconds. Bands
    /// are cut by it, so the threads finish together however the work moves on screen.
    row_cost: Vec<f32>,
    /// For a turned frame, each canvas row's measured cost to gather and line, smoothed: the
    /// second phase's bands are cut by it, apart from the first's.
    turn_cost: Vec<f32>,
    /// Scratch for timing cloud layers alone; made on the first profiled frame.
    profile_quarter: Option<Vec<[f32; 4]>>,
    /// The scene's render count when this target was last drawn into.
    used: u64,
}

/// What the Milky Way's glow grid depends on: the view through the projector, the sky's turn
/// and the mood.
#[derive(Clone, Copy, Debug)]
struct GlowFrom {
    yaw: f32,
    horizon: f32,
    cx: f32,
    focal: f32,
    turn: [[f32; 3]; 3],
    mood: usize,
}

impl GlowFrom {
    fn new(projector: &Projector, turn: [[f32; 3]; 3], mood: &Mood) -> Self {
        Self {
            yaw: projector.yaw,
            horizon: projector.horizon,
            cx: projector.cx,
            focal: projector.focal,
            turn,
            mood: std::ptr::from_ref(mood) as usize,
        }
    }

    /// Whether the glow has moved on the frame from `other` by more than `GLOW_STILL`.
    fn moved(&self, other: &Self) -> bool {
        let turned = self
            .turn
            .iter()
            .flatten()
            .zip(other.turn.iter().flatten())
            .fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        let yawed = camera::wrap_angle(self.yaw - other.yaw).abs();
        self.mood != other.mood
            || self.focal != other.focal
            || self.cx != other.cx
            || (self.horizon - other.horizon).abs() > GLOW_STILL
            || (yawed + turned) * self.focal > GLOW_STILL
    }
}

/// The bucket of a frame `width` wide that a star pixel at (x, y) sorts into: its row, then its
/// compose segment.
fn star_bucket(width: usize) -> impl Fn(u32, u32) -> usize {
    let segments = width.div_ceil(SEGMENT);
    move |x, y| y as usize * segments + x as usize / SEGMENT
}

/// Adds the Milky Way's glow to `colours`, the row segment starting at column `start`, from
/// the glow grid's rows `r0` and `r1`, `ty` of the way down: bilinear between cells.
fn blend_glow(r0: &[f32], r1: &[f32], ty: f32, colours: &mut [[f32; 3]], start: usize) {
    let w = r0.len();
    // The two rows blended once for the cells this segment spans.
    let cell = |x: usize| (((x as f32 + 0.5) / GLOW_CELL as f32) as usize).min(w - 2);
    let (c0, c1) = (cell(start), cell(start + colours.len() - 1) + 1);
    let mut column = [0.0f32; SEGMENT / GLOW_CELL + 3];
    for (k, c) in (c0..=c1).enumerate() {
        column[k] = r0[c] + (r1[c] - r0[c]) * ty;
    }
    if column[..=c1 - c0].iter().all(|&v| v == 0.0) {
        return;
    }
    // Cell by cell: cell k spans pixels k * GLOW_CELL onward, and across it the glow
    // steps evenly from one grid value to the next.
    let end = start + colours.len();
    for k in c0..c1 {
        let (a, b) = (column[k - c0], column[k - c0 + 1]);
        if a == 0.0 && b == 0.0 {
            continue;
        }
        let (x0, x1) = ((k * GLOW_CELL).max(start), ((k + 1) * GLOW_CELL).min(end));
        let step = (b - a) / GLOW_CELL as f32;
        let mut v = a + step * ((x0 - k * GLOW_CELL) as f32 + 0.5);
        for c in &mut colours[x0 - start..x1 - start] {
            for (c, t) in c.iter_mut().zip(GLOW_TINT) {
                *c += t * v;
            }
            v += step;
        }
    }
}

/// Adds the Milky Way's glow in `lights` to `colours`, the row segment starting at column
/// `start`, from the grid rows `g0` and the one below, `ty` of the way down.
fn add_glow(lights: &Lights, colours: &mut [[f32; 3]], start: usize, g0: usize, ty: f32) {
    let w = lights.glow_width;
    blend_glow(
        &lights.glow[g0 * w..(g0 + 1) * w],
        &lights.glow[(g0 + 1) * w..(g0 + 2) * w],
        ty,
        colours,
        start,
    );
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct StarPixel {
    x: u32,
    y: u32,
    colour: [f32; 3],
}

/// The moon on one frame, in half-resolution pixels: off every frame, or at zero strength,
/// when it is down.
#[derive(Clone, Copy)]
struct MoonSpot {
    x: f32,
    y: f32,
    radius: f32,
    /// The bright limb's direction on the frame: right and down.
    limb: [f32; 2],
    /// Where the terminator crosses the limb's axis, as a share of the half-chord: 1 - 2k
    /// for an illuminated fraction k (-1 full, 1 new).
    terminator: f32,
    /// The halo's strength, by how much of the moon is lit.
    lit: f32,
    strength: f32,
}

impl MoonSpot {
    const DOWN: Self = Self {
        x: SUN_AWAY,
        y: SUN_AWAY,
        radius: 1.0,
        limb: [0.0, -1.0],
        terminator: 1.0,
        lit: 0.0,
        strength: 0.0,
    };
}

fn moon_spot(projector: &Projector, moon: Option<heavens::MoonSky>, mood: &Mood) -> MoonSpot {
    let Some(moon) = moon.filter(|_| mood.moon > 0.0) else {
        return MoonSpot::DOWN;
    };
    let Some((x, y)) = projector.project(moon.azimuth, moon.tan_el) else {
        return MoonSpot::DOWN;
    };
    MoonSpot {
        x,
        y,
        radius: projector.focal * MOON_RADIUS.tan(),
        limb: [moon.limb[0], -moon.limb[1]],
        terminator: 1.0 - 2.0 * moon.illuminated,
        lit: moon.illuminated,
        strength: mood.moon,
    }
}

/// How lit the moon's face is at (u, v), in radii from its centre on the frame: 1 on its
/// bright side of the terminator, `EARTHSHINE` on the dark side, softened over about a pixel
/// at `radius` pixels. The terminator is an ellipse across the limb's axis: at distance
/// `across` from the axis it sits `terminator` of the half-chord along it.
fn moon_light(u: f32, v: f32, spot: &MoonSpot) -> f32 {
    let along = u * spot.limb[0] + v * spot.limb[1];
    let across = v * spot.limb[0] - u * spot.limb[1];
    let half = (1.0 - across * across).max(0.0).sqrt();
    let lit = smoothstep(-0.5, 0.5, (along - spot.terminator * half) * spot.radius);
    EARTHSHINE + (1.0 - EARTHSHINE) * lit
}

/// The sun on one frame, in half-resolution pixels.
#[derive(Clone, Copy)]
struct SunSpot {
    x: f32,
    y: f32,
    radius: f32,
}

impl Scene {
    /// A night scene: today's look.
    pub fn new(seed: u64) -> Self {
        Self::with_mood(seed, &NIGHT)
    }

    pub fn with_mood(seed: u64, mood: &'static Mood) -> Self {
        let mut scene = Self::plain(seed, mood, facing(seed, mood, heavens::sun_reel_on()));
        // A development hook: `SKYFALL_SHOWCASE=1` plays the reel of what the shower can do
        // (meteors.rs), timed from the first frame, then the shower takes over.
        if heavens::showcase_on() {
            scene.showcase();
        }
        if heavens::moon_reel_on() {
            scene.moon_reel();
        }
        if std::env::var_os("SKYFALL_SHOWCASE").is_some_and(|v| v == "sea") {
            scene.sea_reel();
        }
        // `SKYFALL_KINGWAVE=bearing,delay`: a king wave from `bearing` (degrees, from the open
        // sea) whose leading crest passes the ship `delay` seconds in.
        if let Some(spec) = std::env::var_os("SKYFALL_KINGWAVE") {
            let mut parts = spec
                .to_string_lossy()
                .split(',')
                .filter_map(|p| p.trim().parse::<f32>().ok())
                .collect::<Vec<_>>()
                .into_iter();
            match (parts.next(), parts.next()) {
                (Some(from), Some(delay)) => {
                    let sea = scene.sea();
                    let now = scene.time;
                    scene
                        .shower
                        .kings
                        .send(&sea, now, from.to_radians(), f64::from(delay));
                }
                _ => eprintln!("SKYFALL_KINGWAVE wants bearing,delay"),
            }
        }
        scene
    }

    fn plain(seed: u64, mood: &'static Mood, facing: Option<f32>) -> Self {
        let started = Instant::now();
        let clouds = Clouds::new(seed, mood);
        let mut heavens = heavens::Heavens::reference(seed);
        face_sun(&mut heavens, mood, facing, 0.0);
        let sun = real_sun(&heavens, mood);
        let halo = mood.halo_table();
        // The run's wind, swell and course (`SKYFALL_WIND` can set them).
        let sea = world::Sea::chosen(seed);
        let terrain = Terrain::with_plain(seed, facing.is_some()).with_sea(sea);
        terrain.warm(0.0);
        let mut shower = Shower::new(seed);
        shower.set_sea(sea);
        Self {
            seed,
            time: 0.0,
            // Spawning a scope's threads allocates a bounded, constant amount per frame; buffers
            // and data allocate nothing. `make benchmark` measures 1 and 4 threads.
            threads: thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(MAX_THREADS),
            clouds,
            heavens,
            milky: milkyway::MilkyWay::new(seed),
            sun,
            halo,
            terrain,
            impacts: [None; MAX_IMPACTS],
            targets: Vec::new(),
            precompute: started.elapsed(),
            profile: Profile::from_env(),
            quality: quality::Quality::new(quality::Mode::Off),
            deck_shift: 0.0,
            frame_work: 0.0,
            frame_costs: quality::Costs::default(),
            last_frame_ms: 0.0,
            deck_phase: 0,
            renders: 0,
            fixed_view: None,
            terrain_on: true,
            level_cost: [0.0; LEVELS],
            mood,
            ship: Ship::on(sea),
            gaze: Gaze::on(sea.round),
            showcase: false,
            facing,
            shower,
            draws: Vec::with_capacity(MAX_DRAW),
            #[cfg(test)]
            draw_filter: None,
            #[cfg(test)]
            drawn_all: Vec::new(),
            roll_on: std::env::var_os("SKYFALL_ROLL").is_none_or(|v| v != "0"),
            shower_ms: 0.0,
            virga_on: std::env::var_os("SKYFALL_VIRGA").is_none_or(|v| v != "0"),
            glade_clear: None,
        }
    }

    /// Puts the sky over `observer` with scene time 0 at Unix second `start`: live runs
    /// pass the real place and time, headless runs and tests keep the fixed reference.
    pub fn set_sky(&mut self, observer: crate::celestial::Observer, start: f64) {
        self.heavens = heavens::Heavens::new(self.seed, observer, start);
        face_sun(&mut self.heavens, self.mood, self.facing, self.time);
        self.sun = real_sun(&self.heavens, self.mood);
        // Star buffers are sized by the sky's capacity, which this may change.
        self.targets.clear();
        if self.showcase {
            self.aim_opening();
        }
    }

    /// Plays the sea reel (`SKYFALL_SHOWCASE=sea`): the run's swell and round in a fresh
    /// breeze, and a king wave from the south whose leading crest lifts the ship a few seconds
    /// in, then runs on to break on the cliffs the eye rests on. Nothing turns the eye: the
    /// shower's meteors, which take the eye where they strike, stay away.
    pub fn sea_reel(&mut self) {
        let sea =
            world::Sea::for_run(self.seed).with_wind(SEA_REEL_WIND.0.to_radians(), SEA_REEL_WIND.1);
        self.set_sea(sea);
        self.shower.scheduled = false;
        let now = self.time;
        let (from, delay) = sea_reel_aim(&sea, now);
        self.shower
            .kings
            .send_set(&sea, now, from, delay, SEA_REEL_CRESTS);
    }

    /// Plays the moon reel (`SKYFALL_SHOWCASE=moon`): the sky of [`heavens::MOON_REEL_TIME`],
    /// the full moon low over the eye's resting swing, its glade on the water ahead. Nothing
    /// else changes: the eye swings as on any run.
    pub fn moon_reel(&mut self) {
        let start = crate::celestial::time::parse_iso8601(heavens::MOON_REEL_TIME)
            .expect("a valid moon reel time");
        self.set_sky(heavens::REFERENCE.0, start);
    }

    /// Plays the showcase reel: the sky of [`heavens::SHOWCASE_TIME`] with the eye on it
    /// and the clouds cleared, then the meteor reel from `SKY_OPENING` s.
    pub fn showcase(&mut self) {
        self.showcase = true;
        self.set_sea(world::TODAY);
        self.shower.showcase(SKY_OPENING);
        let start = crate::celestial::time::parse_iso8601(heavens::SHOWCASE_TIME)
            .expect("a valid showcase time");
        self.set_sky(heavens::REFERENCE.0, start);
    }

    /// Opens the showcase reel on the real sky: the eye already on the Cross and the moon (the
    /// midpoint, when they are close enough to share the frame), or whichever is up, a little
    /// above the horizon so the land stays in view; held for `SKY_HOLD`, then back to rest.
    fn aim_opening(&mut self) {
        let catalogue = self.heavens.catalogue();
        let up = |azimuth: f32, tan_el: f32| (tan_el > 0.1).then(|| (azimuth, tan_el.atan()));
        let cross = (0..catalogue.len())
            .find(|&i| crate::celestial::stars::star(i).hr == ACRUX_HR)
            .and_then(|i| up(catalogue[i].azimuth, catalogue[i].tan_el));
        let moon = self.heavens.moon().and_then(|m| up(m.azimuth, m.tan_el));
        let (azimuth, elevation) = match (cross, moon) {
            (Some(c), Some(m)) if apart(c, m) < SHARE_FRAME => {
                (c.0 + camera::wrap_angle(m.0 - c.0) / 2.0, (c.1 + m.1) / 2.0)
            }
            (Some(c), _) => c,
            (None, Some(m)) => m,
            (None, None) => return,
        };
        let elevation = (elevation - OPENING_DROP).max(0.05);
        let heading = self.terrain.sea.ship_heading(self.time) as f32;
        self.gaze.yaw = camera::wrap_angle(azimuth - heading);
        self.gaze.pitch = elevation;
        self.gaze.look(azimuth, elevation, self.time + SKY_HOLD);
    }

    /// Carries quality's cuts to the work they lighten, gently: the deck dissolves
    /// and comes back over `DECK_RAMP` seconds, whitecaps thin over `CAP_RAMP`, and the king
    /// breaks' cap and spray apply to breaks yet to come.
    fn apply_quality(&mut self, dt: f32) {
        // Last tick's work, every output's together, as one frame's.
        if self.frame_work > 0.0 {
            self.quality.observe(
                self.time,
                std::mem::take(&mut self.frame_work),
                std::mem::take(&mut self.frame_costs),
            );
        }
        let cut = |c: quality::Cut| self.quality.cut(c);
        let (deck, caps, kings) = (
            cut(quality::Cut::Deck),
            cut(quality::Cut::Caps),
            cut(quality::Cut::Kings),
        );
        let clear = -clouds::MAX_COVER_SHIFT;
        self.deck_shift = quality::ramp(
            self.deck_shift,
            if deck { clear } else { 0.0 },
            clouds::MAX_COVER_SHIFT / quality::DECK_RAMP,
            dt,
        );
        self.shower.cap_scale = quality::ramp(
            self.shower.cap_scale,
            if caps { quality::CAP_LOW } else { 1.0 },
            (1.0 - quality::CAP_LOW) / quality::CAP_RAMP,
            dt,
        );
        self.shower.splash.king_most = if kings {
            quality::KING_MOST_LOW
        } else {
            splash::MAX_KING_BREAKS
        };
        self.shower.splash.king_drops_half = kings;
    }

    /// Each cloud layer's cover offset: the reel's, and the deck's as quality dissolves it.
    fn covers(&self, time: f64) -> [f32; 4] {
        let base = self.cover_shift(time);
        let mut covers = [base; 4];
        covers[clouds::DECK] = (base + self.deck_shift).max(-clouds::MAX_COVER_SHIFT);
        covers
    }

    /// The cloud layers drawn: the run's, less the deck once quality has cleared it.
    fn cloud_layers(&self) -> u8 {
        let layers = self.clouds.layers();
        if self.deck_shift <= -clouds::MAX_COVER_SHIFT {
            layers & !(1 << clouds::DECK)
        } else {
            layers
        }
    }

    /// The clouds' cover offset: the reel clears them, then lets them back from
    /// `CLEAR_UNTIL.0` to `CLEAR_UNTIL.1`; otherwise none.
    fn cover_shift(&self, time: f64) -> f32 {
        if self.showcase {
            -clouds::MAX_COVER_SHIFT * (1.0 - smoothstep(CLEAR_UNTIL.0, CLEAR_UNTIL.1, time as f32))
        } else {
            0.0
        }
    }

    /// The run's sea: its wind, waves and the ship's round.
    pub fn sea(&self) -> world::Sea {
        self.terrain.sea
    }

    /// Puts the scene on `sea`: the land's waves, the hull, the gaze's round and the shower's
    /// eye, spray and whitecaps all take it, and the land is made again round the ship's new
    /// place. The scripted reels play on [`world::TODAY`]'s, which their events are set for.
    pub fn set_sea(&mut self, sea: world::Sea) {
        self.terrain.sea = sea;
        self.terrain.warm(self.time);
        self.ship = Ship::on(sea);
        self.gaze = Gaze::on(sea.round);
        self.shower.set_sea(sea);
    }

    /// The sun as drawn: the mood's, at the day's real bearing.
    pub fn sun(&self) -> Sun {
        self.sun
    }

    pub fn mood(&self) -> &'static Mood {
        self.mood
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

    /// Per-stage timings so far, when `SKYFALL_PROFILE` was set as the scene was made.
    pub fn profile(&self) -> Option<&Profile> {
        self.profile.as_ref()
    }

    /// Adds a meteor impact for the shockwave through the wireframe, replacing the oldest
    /// when all slots are full.
    pub fn add_impact(&mut self, impact: Impact) {
        let slot = self
            .impacts
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| {
                (0..MAX_IMPACTS)
                    .min_by(|&a, &b| {
                        let time = |i: usize| self.impacts[i].map_or(f64::MAX, |m| m.time);
                        time(a).total_cmp(&time(b))
                    })
                    .unwrap_or(0)
            });
        self.impacts[slot] = Some(impact);
    }

    /// How many threads render bands; clamped to 1..=4.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.clamp(1, MAX_THREADS);
    }

    pub fn step(&mut self, dt: f64) {
        let dt = dt.max(0.0);
        self.apply_quality(dt as f32);
        let slams = self.ship.slams;
        self.ship.kings = self.shower.kings.waves;
        self.ship.step(self.time, dt, &self.shower.rings);
        // A slam throws spray from the bow.
        if self.ship.slams != slams
            && let Some((_, strength)) = self.ship.slam
        {
            let (x, z) = self.terrain.sea.ship_position(self.time + dt);
            let (s, c) = self.terrain.sea.ship_heading(self.time + dt).sin_cos();
            let half = ship::LENGTH / 2.0;
            let bow = meteors::Point {
                x: x + s * half,
                y: 0.0,
                z: z + c * half,
            };
            self.shower
                .splash
                .bow_spray(bow, [s as f32, c as f32], strength, world::SPEED as f32);
        }
        self.gaze.step(self.time, dt);
        let stepping = Instant::now();
        self.shower.step(
            self.time,
            dt,
            &self.terrain,
            self.ship.heave,
            self.ship.motion(),
        );
        if self.profile.is_some() {
            self.shower_ms += ms(stepping);
        }
        if let Some((azimuth, elevation, until)) = self.shower.look {
            self.gaze.look(azimuth, elevation, until);
        }
        self.time += dt;
        self.heavens.update(self.time);
        self.follow_glade_clear(dt);
        // Strikes on the ground send a shockwave through the wireframe.
        for (kind, at) in self.shower.strikes.into_iter().flatten() {
            if kind != Kind::Airburst {
                self.add_impact(Impact {
                    x: at.x,
                    z: at.z,
                    time: self.time,
                });
            }
        }
    }

    /// How much of the moon's light the clouds let through at `time`, 0 to 1: 1 with no moon
    /// up on a night run, where there is no glade to dim.
    fn moon_clear(&self, time: f64) -> f32 {
        match self.heavens.moon() {
            Some(m) if self.mood.name == "night" => self.clouds.clear_toward(
                m.azimuth,
                m.tan_el,
                &Clouds::drift(time),
                self.covers(time),
                self.cloud_layers(),
            ),
            _ => 1.0,
        }
    }

    /// Follows the clouds in front of the moon over `GLADE_CLEARING` seconds, so a passing
    /// cloud dims the glade and lets it back gradually.
    fn follow_glade_clear(&mut self, dt: f64) {
        let now = self.moon_clear(self.time);
        let keep = (-dt / GLADE_CLEARING).exp() as f32;
        self.glade_clear = Some(self.glade_clear.map_or(now, |was| now + (was - now) * keep));
    }

    /// Asks for a meteor event of `kind` striking at `strike` scene seconds, at `place`
    /// (azimuth off the eye's rest in radians, distance in metres), and stops the shower's own
    /// schedule: a development hook for showing one event.
    pub fn inject(&mut self, kind: Kind, place: Option<(f32, f32)>, strike: f64) {
        self.shower.inject(kind, place, strike);
    }

    /// Turns the eye, eased, to a world direction (azimuth and elevation, radians) until
    /// `until`, in scene seconds, then back to the horizon.
    pub fn look(&mut self, azimuth: f32, elevation: f32, until: f64) {
        self.gaze.look(azimuth, elevation, until);
    }

    /// The view from the bridge now.
    pub fn view(&self) -> View {
        ship::view(&self.ship, &self.gaze, self.time, &View::provisional(0.0))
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
        let frame_started = Instant::now();
        let profiling = self.profile.is_some();
        // Quality's measuring: the objects' drawing timed, and the cuts' own costs.
        let watching = self.quality.watching();
        let mut sample = [0.0f32; STAGES];
        let gain = self.fade_gain();
        let threads = self.threads;
        let time = self.time;
        let view = self.fixed_view.unwrap_or_else(|| self.view());
        // The ship's view turns with its roll: the frame is drawn unturned with a margin
        // round it, and each band gathers its canvas rows through the turn. Fixed views, which
        // tests use, draw straight into the canvas.
        let margin = camera::roll_margin(width, height);
        let rolled = self.roll_on
            && self.fixed_view.is_none()
            && (height + 2 * margin.1) / 2 < MAX_HALF_ROWS;
        let margin = if rolled { margin } else { (0, 0) };
        let roll = Roll::new(view.roll, width, height, margin);
        let terrain_on = self.terrain_on;
        let level_cost = self.level_cost;
        let mood = self.mood;
        let index = self.target_index(width, height, margin);
        let (heavens, clouds, halo) = (&self.heavens, &self.clouds, &self.halo);
        let real_sun = self.sun;
        let (covers, cloud_layers) = (self.covers(time), self.cloud_layers());
        let terrain_store = &self.terrain;
        // Canvas-resolution projection onto the frame, margin and all.
        let full = Projector::new(&view, width, height).shifted(margin.0 as f32, margin.1 as f32);
        let (sin_yaw, cos_yaw) = view.yaw.sin_cos();
        let (camera_x, camera_z) = self.terrain.sea.ship_position(time);
        let glade = glade(
            heavens.moon(),
            mood,
            self.glade_clear.unwrap_or_else(|| self.moon_clear(time)),
        );
        let terrain_frame = TerrainFrame {
            camera_x,
            camera_z,
            camera_height: terrain::CAMERA_HEIGHT + self.ship.heave + self.ship.jolt.1,
            time,
            sin_yaw,
            cos_yaw,
            focal: full.focal,
            cx: full.cx,
            cy: full.cy,
            sin_pitch: full.sin_pitch,
            cos_pitch: full.cos_pitch,
            wedge_tan: full.half_width_tan((height + 2 * margin.1) as f32),
            impacts: self.impacts,
            mood,
            sun: land_sun(mood, real_sun),
            sun_glint: sun_glint(mood),
            glade,
            kings: self.shower.kings.waves,
            rings: if self.shower.rings_drawn {
                self.shower.rings
            } else {
                [None; meteors::MAX_RINGS]
            },
        };
        let listing = Instant::now();
        {
            let (cam_y, (sin_yaw, cos_yaw)) = (
                terrain::CAMERA_HEIGHT + self.ship.heave + self.ship.jolt.1,
                view.yaw.sin_cos(),
            );
            let place = |p: meteors::Point| -> Option<(f32, f32, f32)> {
                let (rx, ry, rz) = (
                    (p.x - camera_x) as f32,
                    p.y - cam_y,
                    (p.z - camera_z) as f32,
                );
                let right = rx * cos_yaw - rz * sin_yaw;
                let forward = rx * sin_yaw + rz * cos_yaw;
                let (sx, sy, depth) = full.project_local(right, ry, forward)?;
                if depth < 1.0 {
                    return None;
                }
                let (x, y) = if rolled {
                    roll.to_canvas(sx, sy)
                } else {
                    (sx, sy)
                };
                Some((x, y, depth))
            };
            self.shower.draw_list(
                time,
                mood,
                height as f32 / 1080.0,
                gain,
                &place,
                &mut self.draws,
            );
        }
        #[cfg(test)]
        {
            self.drawn_all.clone_from(&self.draws);
            if let Some(keep) = self.draw_filter {
                self.draws.retain(keep);
            }
        }
        sample[Stage::ObjectsStep as usize] = ms(listing) + std::mem::take(&mut self.shower_ms);
        let (caps_ms, kings_standing) = (
            self.shower.surf.caps_ms(),
            self.shower.splash.kings_standing(),
        );
        let draws = &self.draws;
        let object_cap = mood.object_cap;
        let target = &mut self.targets[index];
        let (fb_width, fb_height) = (target.fb.width, target.fb.height);
        let projector = full.scaled(2.0);
        let sun = sun_spot(&projector, &real_sun);
        let moon = moon_spot(&projector, heavens.moon(), mood);

        let started = Instant::now();
        sky_rows(&mut target.rows, projector.horizon, projector.focal, mood);
        sample[Stage::Gradient as usize] = ms(started);
        // Only the stars in compass sectors the view can reach; worked out, with the glow, as
        // phase 1's first job.
        let star_projector = Projector::new(&view, target.canvas.0, target.canvas.1)
            .shifted(target.margin.0 as f32, target.margin.1 as f32)
            .scaled(2.0);
        let reach = azimuth_reach(&star_projector, (target.fb.width, target.fb.height));
        let (glow_turn, glow_frames, milky) = (heavens.to_galactic(), target.frames, &self.milky);

        let quarter_projector = projector.scaled(2.0);
        // Interlaced cloud rows are a few frames old: while the view turns, fewer phases.
        let (dx, dy) = target
            .last_view
            .map_or((f32::MAX, f32::MAX), |(yaw, pitch)| {
                (
                    -camera::wrap_angle(view.yaw - yaw) * quarter_projector.focal,
                    (view.pitch - pitch) * quarter_projector.focal,
                )
            });
        target.last_view = Some((view.yaw, view.pitch));
        let turning = dx.abs().max(dy.abs()) > CLOUD_TURNING;
        // Meteors in the clouds light them.
        let cloud_lights = self.shower.cloud_lights(
            time,
            meteors::Point {
                x: camera_x,
                y: terrain_frame.camera_height,
                z: camera_z,
            },
            palette::hex(mood.meteor_head),
        );
        let (sun_sin, sun_cos) = real_sun.azimuth.sin_cos();
        let (qw, qh) = target.quarter_size;
        let cloud_frame = CloudFrame {
            cover: covers,
            projector: quarter_projector,
            drift: Clouds::drift(time),
            sun: (sun.x / 2.0, sun.y / 2.0),
            sun_radius: sun.radius / 2.0,
            sun_heading: [sun_sin, sun_cos],
            rows: cloud_rows(target.frames, turning),
            layers: cloud_layers,
            virga: if self.virga_on { mood.virga } else { 0.0 },
            virga_fall: clouds::virga_fall(time),
            lights: cloud_lights,
        };
        target.frames += 1;
        let Target {
            fb,
            rows,
            quarter,
            lights,
            profile_quarter,
            terrain_depth,
            terrain_colour,
            row_cost,
            turn_cost,
            ..
        } = target;
        let compose = Compose {
            width: fb_width,
            rows,
            quarter_height: qh,
            halo,
            sun,
            moon,
            horizon: projector.horizon,
            focal: projector.focal,
            gain,
            mood,
        };
        // One scope for the frame. Each band draws its share of cloud rows, cut by cost, into
        // its own band of the quarter buffer; once every band is done, each composes its share
        // of scenery rows, sky rows shared evenly, and doubles them into the canvas while they
        // are still in cache.
        let bands = threads.clamp(1, MAX_BANDS);
        // Phase 1 is a queue every band takes from: the terrain levels, costliest first, then
        // the cloud rows in MAX_BANDS chunks of equal cost.
        let cloud_starts = costed_starts(qh, MAX_BANDS, |y| cloud_frame.row_cost(y, qh));
        let mut level_order: [usize; LEVELS] = std::array::from_fn(|l| l);
        level_order.sort_by(|&a, &b| level_cost[b].total_cmp(&level_cost[a]));
        let level_ns: [AtomicU64; LEVELS] = std::array::from_fn(|_| AtomicU64::new(0));
        let next_task = AtomicUsize::new(0);
        let tasks = 1 + (if terrain_on { LEVELS } else { 0 }) + MAX_BANDS;
        let lights = RwLock::new(lights);
        let stars_ns = AtomicU64::new(0);
        let half_starts = costed_starts(fb_height, bands, |y| row_cost[y].max(1e-3));
        let band_ns: [AtomicU64; MAX_BANDS] = std::array::from_fn(|_| AtomicU64::new(0));
        // Canvas rows by band: the frame's rows less its margin, doubled.
        // Canvas rows by band: unturned, each band doubles its own frame rows; turned, the
        // gathering and lines are cut by their own cost.
        let canvas_starts = if rolled {
            costed_starts(height, bands, |y| turn_cost[y].max(1e-3))
        } else {
            half_starts.map(|row| (row * 2).min(height))
        };
        let turn_ns: [AtomicU64; MAX_BANDS] = std::array::from_fn(|_| AtomicU64::new(0));
        let cloud_bands = split_bands(quarter, qw, &cloud_starts).map(RwLock::new);
        let half_bands = split_bands(&mut fb.pixels, fb_width, &half_starts).map(RwLock::new);
        let canvas_bands =
            split_bands(&mut canvas[..width * 4 * height], width * 4, &canvas_starts);
        let depth_bands = split_bands(terrain_depth, fb_width, &half_starts).map(RwLock::new);
        let roll_barrier = Barrier::new(bands);
        let colour_bands = split_bands(terrain_colour, fb_width, &half_starts);
        let barrier = Barrier::new(bands);
        let objects_clock = BandClock::new(profiling || watching);
        let (vertex_clock, fill_clock, line_clock) = (
            BandClock::new(profiling),
            BandClock::new(profiling),
            BandClock::new(profiling),
        );
        let (cloud_clock, compose_clock) = (BandClock::new(profiling), BandClock::new(profiling));
        let band_work = |band: usize, half: BandSlices| -> Instant {
            let BandSlices { canvas, colour } = half;
            let (mut vertex_ns, mut cloud_ns) = (0u64, 0u64);
            let levels_queued = if terrain_on { LEVELS } else { 0 };
            loop {
                let task = next_task.fetch_add(1, Ordering::Relaxed);
                if task >= tasks {
                    break;
                }
                let started = Instant::now();
                if task == 0 {
                    let mut lights = lights.write().expect("lights lock");
                    lights.collect_stars(
                        heavens.visible(view.yaw, reach),
                        Some(heavens.catalogue()),
                        &view,
                        projector.horizon,
                        time,
                        mood,
                    );
                    lights.refresh_glow(&projector, glow_turn, milky, mood, glow_frames);
                    stars_ns.store(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    continue;
                }
                let task = task - 1;
                if task < levels_queued {
                    let l = level_order[task];
                    terrain_store.prepare(l, &terrain_frame);
                    let ns = started.elapsed().as_nanos() as u64;
                    level_ns[l].store(ns, Ordering::Relaxed);
                    vertex_ns += ns;
                } else {
                    let chunk = task - levels_queued;
                    let mut cloud_band = cloud_bands[chunk].write().expect("cloud band lock");
                    clouds.render_rows(&mut cloud_band, qw, cloud_starts[chunk], qh, &cloud_frame);
                    cloud_ns += started.elapsed().as_nanos() as u64;
                }
            }
            vertex_clock.record(vertex_ns);
            cloud_clock.record(cloud_ns);
            barrier.wait();
            let clouds_done = Instant::now();
            let composing = Instant::now();
            let mut waited = std::time::Duration::ZERO;
            compose_clock.band(|| {
                let guards: [_; MAX_BANDS] =
                    std::array::from_fn(|b| cloud_bands[b].read().expect("cloud band lock"));
                let view = BandedRows {
                    bands: std::array::from_fn(|b| &**guards[b]),
                    starts: &cloud_starts,
                    width: qw,
                };
                let first = half_starts[band];
                let level_guards: [_; LEVELS] = std::array::from_fn(|l| {
                    terrain_store.levels[l].read().expect("terrain level lock")
                });
                let levels: [&LevelData; LEVELS] = std::array::from_fn(|l| &*level_guards[l]);
                let lights = lights.read().expect("lights lock");
                {
                    let mut half = half_bands[band].write().expect("half band lock");
                    let mut depth = depth_bands[band].write().expect("depth band lock");
                    let (half, depth): (&mut [u32], &mut [u16]) = (&mut half, &mut depth);
                    let rows = half.len() / fb_width.max(1);
                    fill_clock.band(|| {
                        if !terrain_on {
                            depth.fill(terrain::SKY);
                            return;
                        }
                        terrain::fill(
                            &levels,
                            &mut FillBand {
                                depth: &mut *depth,
                                colour: &mut *colour,
                                width: fb_width,
                                first_row: first,
                                rows,
                            },
                        );
                    });
                    for (offset, row) in half.chunks_exact_mut(fb_width).enumerate() {
                        let span = offset * fb_width..(offset + 1) * fb_width;
                        compose.row(
                            &lights,
                            row,
                            first + offset,
                            &view,
                            &depth[span.clone()],
                            &colour[span],
                        );
                    }
                    if !rolled {
                        // Unturned: double this band's rows while they are still in cache.
                        upscale_rows(half, fb_width, canvas, width, 0);
                        line_clock.band(|| {
                            if !terrain_on {
                                return;
                            }
                            let depth: &[u16] = depth;
                            let visible = |x: usize, y: usize, d: f32| {
                                terrain::line_shows(depth[(y / 2 - first) * fb_width + x / 2], d)
                            };
                            let canvas_rows = canvas.len() / (width * 4).max(1);
                            terrain::draw_lines(
                                &levels,
                                &mut Band {
                                    pixels: &mut *canvas,
                                    width,
                                    first_row: first * 2,
                                    rows: canvas_rows,
                                },
                                &visible,
                                &|x, y| (x, y),
                                (
                                    (first * 2) as f32 - 3.0,
                                    (first * 2 + canvas_rows) as f32 + 3.0,
                                ),
                                gain,
                            );
                        });
                        objects_clock.band(|| {
                            let depth: &[u16] = depth;
                            let visible = |x: usize, y: usize, d: f32| {
                                terrain::line_shows(depth[(y / 2 - first) * fb_width + x / 2], d)
                            };
                            let canvas_rows = canvas.len() / (width * 4).max(1);
                            meteors::draw(
                                draws,
                                &mut Band {
                                    pixels: &mut *canvas,
                                    width,
                                    first_row: first * 2,
                                    rows: canvas_rows,
                                },
                                &visible,
                                object_cap,
                            );
                        });
                    }
                }
                if rolled {
                    // Turned: every band's rows are needed, so wait for all of them.
                    let wait = Instant::now();
                    band_ns[band].store(
                        wait.duration_since(composing).as_nanos() as u64,
                        Ordering::Relaxed,
                    );
                    roll_barrier.wait();
                    let turned = Instant::now();
                    waited = turned - wait;
                    let halves: [_; MAX_BANDS] =
                        std::array::from_fn(|b| half_bands[b].read().expect("half band lock"));
                    let depths: [_; MAX_BANDS] =
                        std::array::from_fn(|b| depth_bands[b].read().expect("depth band lock"));
                    let mut half_rows: [&[u32]; MAX_HALF_ROWS] = [&[]; MAX_HALF_ROWS];
                    let mut depth_rows: [&[u16]; MAX_HALF_ROWS] = [&[]; MAX_HALF_ROWS];
                    for b in 0..bands {
                        let at = half_starts[b];
                        for (k, row) in halves[b].chunks_exact(fb_width).enumerate() {
                            half_rows[at + k] = row;
                        }
                        for (k, row) in depths[b].chunks_exact(fb_width).enumerate() {
                            depth_rows[at + k] = row;
                        }
                    }
                    gather_rows(
                        &half_rows[..fb_height],
                        fb_width,
                        canvas,
                        width,
                        canvas_starts[band],
                        &roll,
                    );
                    line_clock.band(|| {
                        if !terrain_on {
                            return;
                        }
                        let (last_x, last_y) = (fb_width - 1, fb_height - 1);
                        let visible = |x: usize, y: usize, d: f32| {
                            let (fx, fy) = roll.to_frame(x as f32 + 0.5, y as f32 + 0.5);
                            let (u, v) = (
                                ((fx * 0.5) as usize).min(last_x),
                                ((fy * 0.5) as usize).min(last_y),
                            );
                            terrain::line_shows(depth_rows[v][u], d)
                        };
                        let canvas_rows = canvas.len() / (width * 4).max(1);
                        // The band's canvas rows, two over either end, turned back into the
                        // frame: the turn is affine, so the corners bound it.
                        let (top, bottom) = (
                            canvas_starts[band] as f32 - 3.0,
                            (canvas_starts[band] + canvas_rows) as f32 + 3.0,
                        );
                        let frame_rows = [
                            (0.0, top),
                            (0.0, bottom),
                            (width as f32, top),
                            (width as f32, bottom),
                        ]
                        .into_iter()
                        .map(|(x, y)| roll.to_frame(x, y).1)
                        .fold((f32::MAX, f32::MIN), |(lo, hi), y| {
                            (lo.min(y - 1.0), hi.max(y + 1.0))
                        });
                        terrain::draw_lines(
                            &levels,
                            &mut Band {
                                pixels: &mut *canvas,
                                width,
                                first_row: canvas_starts[band],
                                rows: canvas_rows,
                            },
                            &visible,
                            &|x, y| roll.to_canvas(x, y),
                            frame_rows,
                            gain,
                        );
                    });
                    objects_clock.band(|| {
                        let (last_x, last_y) = (fb_width - 1, fb_height - 1);
                        let visible = |x: usize, y: usize, d: f32| {
                            let (fx, fy) = roll.to_frame(x as f32 + 0.5, y as f32 + 0.5);
                            let (u, v) = (
                                ((fx * 0.5) as usize).min(last_x),
                                ((fy * 0.5) as usize).min(last_y),
                            );
                            terrain::line_shows(depth_rows[v][u], d)
                        };
                        let canvas_rows = canvas.len() / (width * 4).max(1);
                        meteors::draw(
                            draws,
                            &mut Band {
                                pixels: &mut *canvas,
                                width,
                                first_row: canvas_starts[band],
                                rows: canvas_rows,
                            },
                            &visible,
                            object_cap,
                        );
                    });
                    turn_ns[band].store(turned.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            });
            if !rolled {
                band_ns[band].store(composing.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let _ = waited;
            clouds_done
        };
        let started = Instant::now();
        let mut slices = {
            let mut canvases = canvas_bands.into_iter();
            let mut colours = colour_bands.into_iter();
            std::array::from_fn::<_, MAX_BANDS, _>(|_| BandSlices {
                canvas: canvases.next().unwrap_or_default(),
                colour: colours.next().unwrap_or_default(),
            })
        };
        // One band runs here: a scope allocates even when it spawns nothing.
        let clouds_done = if bands == 1 {
            band_work(0, std::mem::take(&mut slices[0]))
        } else {
            thread::scope(|scope| {
                let mut all = slices.into_iter();
                let first = all.next().expect("a first band");
                for (band, slices) in all.enumerate().take(bands - 1) {
                    let band_work = &band_work;
                    scope.spawn(move || {
                        band_work(band + 1, slices);
                    });
                }
                band_work(0, first)
            })
        };
        for (cost, ns) in self.level_cost.iter_mut().zip(&level_ns) {
            *cost += (ns.load(Ordering::Relaxed) as f32 - *cost) * ROW_COST_SMOOTHING;
        }
        // Each band's time, spread over its rows, nudges those rows' costs for the next cut.
        let nudge = |costs: &mut [f32], starts: &Starts, ns: &[AtomicU64; MAX_BANDS]| {
            for band in 0..bands {
                let (first, end) = (starts[band], starts[band + 1]);
                if end > first {
                    let per_row =
                        ns[band].load(Ordering::Relaxed) as f32 / 1000.0 / (end - first) as f32;
                    for cost in &mut costs[first..end] {
                        *cost += (per_row - *cost) * ROW_COST_SMOOTHING;
                    }
                }
            }
        };
        nudge(row_cost, &half_starts, &band_ns);
        if rolled {
            nudge(turn_cost, &canvas_starts, &turn_ns);
        }
        sample[Stage::Stars as usize] = stars_ns.load(Ordering::Relaxed) as f32 / 1e6;
        sample[Stage::Clouds as usize] = (clouds_done - started).as_secs_f32() * 1000.0;
        sample[Stage::CloudThreads as usize] =
            (sample[Stage::Clouds as usize] - cloud_clock.longest_ms()).max(0.0);
        sample[Stage::Compose as usize] = ms(clouds_done);
        sample[Stage::ComposeThreads as usize] =
            (sample[Stage::Compose as usize] - compose_clock.longest_ms()).max(0.0);
        // The frame's own work: what quality judges and a headless run counts overruns by,
        // never the profiler's re-timings below.
        let frame_ms = ms(frame_started);
        sample[Stage::Frame as usize] = frame_ms;
        sample[Stage::TerrainVertices as usize] = vertex_clock.longest_ms();
        sample[Stage::TerrainFills as usize] = fill_clock.longest_ms();
        sample[Stage::TerrainLines as usize] = line_clock.longest_ms();
        sample[Stage::Objects as usize] = objects_clock.longest_ms();
        if profiling {
            sample[Stage::Sun as usize] = compose.time_sun();
        }
        if profiling {
            // Each layer alone over the same rows, into a scratch buffer, outside the frame.
            let scratch =
                profile_quarter.get_or_insert_with(|| vec![[0.0, 0.0, 0.0, 1.0]; qw * qh]);
            for (bit, stage) in [Stage::LayerLow, Stage::LayerMid, Stage::LayerHigh]
                .into_iter()
                .enumerate()
            {
                let alone = CloudFrame {
                    layers: 1 << bit,
                    ..cloud_frame
                };
                let started = Instant::now();
                clouds.render(scratch, qw, qh, &alone, threads, &BandClock::new(false));
                sample[stage as usize] = ms(started);
            }
        }
        // The deck's own cost, for quality: every `DECK_EVERY` frames, the clouds over one row in
        // `DECK_PROBE` (a different one each time) on one thread, with the deck and without:
        // the difference, scaled to the rows this frame drew, its threads and the frames
        // between probes, is the deck's share of the clouds. Its marginal cost, not the deck
        // alone's (the nearer layers hide much of it).
        let mut deck_ms = 0.0;
        if watching
            && cloud_layers & (1 << clouds::DECK) != 0
            && self.deck_phase.is_multiple_of(DECK_EVERY)
        {
            let scratch =
                profile_quarter.get_or_insert_with(|| vec![[0.0, 0.0, 0.0, 1.0]; qw * qh]);
            let drawn = match cloud_frame.rows {
                Rows::All => 1,
                Rows::Phase { of, .. } => of.max(1),
            };
            let rows = Rows::Phase {
                phase: (self.deck_phase / DECK_EVERY) % DECK_PROBE,
                of: DECK_PROBE,
            };
            let mut time = |layers: u8| {
                let probe = CloudFrame {
                    layers,
                    rows,
                    ..cloud_frame
                };
                let started = Instant::now();
                clouds.render(scratch, qw, qh, &probe, 1, &BandClock::new(false));
                ms(started)
            };
            let with = time(cloud_layers);
            let without = time(cloud_layers & !(1 << clouds::DECK));
            deck_ms = (with - without) * (DECK_PROBE * DECK_EVERY) as f32
                / drawn as f32
                / threads.max(1) as f32;
        }
        if let Some(profile) = &mut self.profile {
            profile.record(sample);
        }
        self.frame_work += frame_ms;
        self.last_frame_ms = frame_ms;
        if watching {
            let costs = &mut self.frame_costs;
            costs.deck += deck_ms;
            costs.caps += caps_ms;
            costs.objects_draw += objects_clock.longest_ms();
            costs.kings_standing |= kings_standing;
        }
        self.deck_phase = self.deck_phase.wrapping_add(1);
        Ok(())
    }

    /// The last render's own frame work (ms), the profiler's extras apart.
    pub fn last_frame_ms(&self) -> f32 {
        self.last_frame_ms
    }

    /// When adaptive quality is on (auto or fixed), its summary on stderr: for the end of a live
    /// run or of a scene the rotation picked. Nothing when it is off.
    pub fn report_quality(&self) {
        if self.quality.mode != quality::Mode::Off {
            let (frames, over) = self.quality.watched();
            eprintln!(
                "skyfall quality end t={:.1}s: overruns={over} of {frames} watched (over {:.1} ms) {}",
                self.time,
                quality::BUDGET_MS,
                self.quality.summary()
            );
        }
    }

    /// The factor on sRGB values that fades the frame in: a smoothstep from 0 to 1 over
    /// [`FADE_IN`] in linear light, carried to sRGB.
    fn fade_gain(&self) -> f32 {
        let t = (self.time / FADE_IN).clamp(0.0, 1.0) as f32;
        let linear = t * t * (3.0 - 2.0 * t);
        linear.powf(1.0 / 2.2)
    }

    fn target_index(&mut self, width: usize, height: usize, margin: (usize, usize)) -> usize {
        // A size no output has drawn at for a while (an output gone, or resized) is let go.
        self.renders += 1;
        let renders = self.renders;
        self.targets
            .retain(|t| renders - t.used <= TARGET_IDLE || t.canvas == (width, height));
        let index = match self
            .targets
            .iter()
            .position(|t| t.canvas == (width, height) && t.margin == margin)
        {
            Some(index) => index,
            None => {
                self.targets
                    .push(Target::new(width, height, self.heavens.capacity(), margin));
                self.targets.len() - 1
            }
        };
        self.targets[index].used = renders;
        index
    }
}

impl Target {
    fn new(width: usize, height: usize, stars: usize, margin: (usize, usize)) -> Self {
        let fb = Fb::with_margin(width, height, margin);
        let quarter_size = (fb.width.div_ceil(2), fb.height.div_ceil(2));
        Self {
            canvas: (width, height),
            margin,
            rows: vec![[0.0; 3]; fb.height],
            quarter: vec![[0.0, 0.0, 0.0, 1.0]; quarter_size.0 * quarter_size.1],
            quarter_size,
            lights: Lights {
                size: (fb.width, fb.height),
                canvas: (width, height),
                margin,
                star_pixels: Vec::with_capacity(stars * PIXELS_PER_STAR + FIGURE_PIXELS),
                star_rows: vec![StarPixel::default(); stars * PIXELS_PER_STAR + FIGURE_PIXELS],
                star_row_start: vec![0; fb.height * fb.width.div_ceil(SEGMENT) + 1],
                glow: vec![0.0; (fb.width / GLOW_CELL + 2) * (fb.height / GLOW_CELL + 2)],
                glow_rows: vec![0.0; fb.height / GLOW_CELL + 2],
                glow_width: fb.width / GLOW_CELL + 2,
                glow_from: None,
                glow_due: 0,
            },
            row_cost: vec![1.0; fb.height],
            turn_cost: vec![1.0; height],
            frames: 0,
            last_view: None,
            used: 0,
            terrain_depth: vec![terrain::SKY; fb.width * fb.height],
            terrain_colour: vec![0; fb.width * fb.height],
            profile_quarter: None,
            fb,
        }
    }
}

impl Lights {
    /// Projects every star for this frame and sorts the pixels they light by row.
    fn collect_stars<'a>(
        &mut self,
        stars: impl IntoIterator<Item = &'a Star>,
        figures: Option<&[Star]>,
        view: &View,
        horizon: f32,
        time: f64,
        mood: &Mood,
    ) {
        let (width, height) = self.size;
        let (canvas, margin) = (self.canvas, self.margin);
        let layers = STAR_LAYERS
            .map(|layer| StarView::new(view, layer.parallax, canvas, margin, (width, height)));
        self.star_pixels.clear();
        for star in stars {
            // The real sky's stars below the horizon.
            if star.tan_el < 0.0 {
                continue;
            }
            let Some((x, y)) = layers[star.layer].project(star) else {
                continue;
            };
            // Checked positive first, so truncating is the floor.
            if !(x >= 1.0 && y >= 1.0 && x < (width - 1) as f32 && y < (height - 1) as f32) {
                continue;
            }
            let (x, y) = ((x as u32) as f32, (y as u32) as f32);
            let visible = mood.star_visibility((y + 0.5) / horizon);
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
            if star.cross || star.glow {
                let arm = if star.glow { GLOW_ARM } else { CROSS_ARM };
                light(x - 1, y, arm);
                light(x + 1, y, arm);
                light(x, y - 1, arm);
                light(x, y + 1, arm);
            }
            if star.glow {
                light(x - 1, y - 1, GLOW_CORNER);
                light(x + 1, y - 1, GLOW_CORNER);
                light(x - 1, y + 1, GLOW_CORNER);
                light(x + 1, y + 1, GLOW_CORNER);
            }
        }
        if let Some(catalogue) = figures.filter(|_| mood.figures > 0.0) {
            self.collect_figures(catalogue, &layers[1], horizon, mood);
        }
        // Counting sort by row, and within a row by compose segment, so composing a segment
        // walks only its own stars.
        let bucket = star_bucket(width);
        let buckets = height * width.div_ceil(SEGMENT);
        self.star_row_start.fill(0);
        for pixel in &self.star_pixels {
            self.star_row_start[bucket(pixel.x, pixel.y) + 1] += 1;
        }
        for b in 0..buckets {
            self.star_row_start[b + 1] += self.star_row_start[b];
        }
        for pixel in &self.star_pixels {
            let slot = &mut self.star_row_start[bucket(pixel.x, pixel.y)];
            self.star_rows[*slot as usize] = *pixel;
            *slot += 1;
        }
        // The scatter advanced each start to the next bucket's; shift them back.
        for b in (1..=buckets).rev() {
            self.star_row_start[b] = self.star_row_start[b - 1];
        }
        self.star_row_start[0] = 0;
    }

    /// Brings the glow grid up to date for this frame: all of it on a target's first frame;
    /// then, once the view or the sky has moved on the frame, one row in `GLOW_PHASES` a frame
    /// until every row has been worked out again; nothing while they hold still.
    fn refresh_glow(
        &mut self,
        projector: &Projector,
        turn: [[f32; 3]; 3],
        milky: &milkyway::MilkyWay,
        mood: &Mood,
        frames: u64,
    ) {
        let now = GlowFrom::new(projector, turn, mood);
        match self.glow_from {
            None => {
                self.fill_glow(projector, turn, milky, mood, None);
                self.glow_from = Some(now);
                return;
            }
            Some(from) if from.moved(&now) => {
                self.glow_from = Some(now);
                self.glow_due = GLOW_PHASES;
            }
            Some(_) => {}
        }
        if self.glow_due > 0 {
            self.glow_due -= 1;
            let phase = (frames % GLOW_PHASES) as usize;
            self.fill_glow(projector, turn, milky, mood, Some(phase));
        }
    }

    /// The Milky Way's glow at every `GLOW_CELL`-th pixel of the frame through `projector`,
    /// faded down the sky as the stars are, and each grid row's most.
    fn fill_glow(
        &mut self,
        projector: &Projector,
        turn: [[f32; 3]; 3],
        milky: &milkyway::MilkyWay,
        mood: &Mood,
        phase: Option<usize>,
    ) {
        let width = self.glow_width;
        let (sin_yaw, cos_yaw) = projector.yaw.sin_cos();
        for (gy, row) in self.glow.chunks_exact_mut(width).enumerate() {
            // Only this frame's share of rows, if a share: the rest keep a recent frame's.
            if phase.is_some_and(|p| gy % GLOW_PHASES as usize != p) {
                continue;
            }
            let y = (gy * GLOW_CELL) as f32;
            let visible = mood.milky_way * mood.star_visibility(y / projector.horizon);
            if visible <= 0.0 || y > projector.horizon + GLOW_CELL as f32 {
                row.fill(0.0);
                self.glow_rows[gy] = 0.0;
                continue;
            }
            let (up, forward) = projector.row_ray(y);
            let mut most = 0.0f32;
            for (gx, v) in row.iter_mut().enumerate() {
                let dx = ((gx * GLOW_CELL) as f32 - projector.cx) / projector.focal;
                let east = dx * cos_yaw + forward * sin_yaw;
                let north = forward * cos_yaw - dx * sin_yaw;
                let inv = 1.0 / (east * east + north * north + up * up).sqrt();
                let d = [east * inv, north * inv, up * inv];
                let g = turn.map(|r| r[0] * d[0] + r[1] * d[1] + r[2] * d[2]);
                *v = visible * milky.at(g);
                most = most.max(*v);
            }
            self.glow_rows[gy] = most;
        }
    }

    /// The constellation figures among the catalogue's `stars`: faint antialiased lines
    /// (Wu's), stopping a few pixels short of each star, faded down the sky as the stars are.
    /// They add no more than the room left after the stars, so a frame never allocates.
    fn collect_figures(&mut self, stars: &[Star], view: &StarView, horizon: f32, mood: &Mood) {
        let (width, height) = (self.size.0 as f32, self.size.1 as f32);
        let room = self.star_pixels.capacity();
        for &(a, b) in LINES.iter() {
            let (a, b) = (&stars[a as usize], &stars[b as usize]);
            if a.tan_el < 0.0 || b.tan_el < 0.0 {
                continue;
            }
            let (Some(p), Some(q)) = (view.project_any(a), view.project_any(b)) else {
                continue;
            };
            // Both ends past one edge of the frame: none of the line shows.
            if (p.0 < 0.0 && q.0 < 0.0)
                || (p.0 >= width && q.0 >= width)
                || (p.1 < 0.0 && q.1 < 0.0)
                || (p.1 >= height && q.1 >= height)
            {
                continue;
            }
            let (dx, dy) = (q.0 - p.0, q.1 - p.1);
            let length = dx.hypot(dy);
            if length <= 2.0 * FIGURE_GAP || length > 2.0 * (width + height) {
                continue;
            }
            let steps = dx.abs().max(dy.abs());
            let (sx, sy) = (dx / steps, dy / steps);
            let gap = (FIGURE_GAP * steps / length).ceil() as usize;
            let rows_major = dx.abs() < dy.abs();
            for s in gap..=(steps as usize).saturating_sub(gap) {
                let (x, y) = (p.0 + sx * s as f32, p.1 + sy * s as f32);
                // Each step split between the two pixels whose centres straddle the line.
                let across = if rows_major { x } else { y } - 0.5;
                let base = across.floor();
                let frac = across - base;
                for (offset, share) in [(0.0, 1.0 - frac), (1.0, frac)] {
                    let (px, py) = if rows_major {
                        (base + offset, y.floor())
                    } else {
                        (x.floor(), base + offset)
                    };
                    if share <= 0.0
                        || !(px >= 1.0 && py >= 1.0 && px < width - 1.0 && py < height - 1.0)
                    {
                        continue;
                    }
                    let visible = mood.figures * mood.star_visibility((py + 0.5) / horizon);
                    if visible <= 0.0 {
                        continue;
                    }
                    if self.star_pixels.len() == room {
                        return;
                    }
                    self.star_pixels.push(StarPixel {
                        x: px as u32,
                        y: py as u32,
                        colour: FIGURE_VALUE.map(|c| c * visible * share),
                    });
                }
            }
        }
    }
}

/// The widest angle any pixel's ray on a `frame` makes with the projector's axis: to the
/// frame corner farthest from the principal point, and a hundredth of a radian more.
fn widest_angle(projector: &Projector, frame: (usize, usize)) -> f32 {
    let dx = projector
        .cx
        .abs()
        .max((frame.0 as f32 - projector.cx).abs());
    let dy = projector
        .cy
        .abs()
        .max((frame.1 as f32 - projector.cy).abs());
    (dx.hypot(dy) / projector.focal).atan() + 0.01
}

/// How far either side of the view's bearing a star on the frame can be, in radians: a
/// circle of radius `widest` about the axis at pitch `p` spans asin(sin widest / cos p) of
/// azimuth, or all of it once it takes in the pole.
fn azimuth_reach(projector: &Projector, frame: (usize, usize)) -> f32 {
    let widest = widest_angle(projector, frame);
    let pitch = projector.sin_pitch.atan2(projector.cos_pitch).abs();
    if pitch + widest >= FRAC_PI_2 {
        std::f32::consts::PI
    } else {
        (widest.sin() / pitch.cos()).min(1.0).asin()
    }
}

/// One star layer's view this frame: [`Projector::project`] for a star, without trigonometry.
struct StarView {
    sin_yaw: f32,
    cos_yaw: f32,
    projector: Projector,
    /// The squared cosine of the widest angle any pixel's ray makes with the view axis: a star
    /// farther off the axis cannot land on the frame, and is passed over unprojected.
    reach: f32,
}

impl StarView {
    /// A star layer's view onto the half-resolution frame of a `canvas` with `margin`.
    fn new(
        view: &View,
        parallax: f32,
        canvas: (usize, usize),
        margin: (usize, usize),
        frame: (usize, usize),
    ) -> Self {
        let projector = Projector::new(&view.parallax(parallax), canvas.0, canvas.1)
            .shifted(margin.0 as f32, margin.1 as f32)
            .scaled(2.0);
        let (sin_yaw, cos_yaw) = projector.yaw.sin_cos();
        let widest = widest_angle(&projector, frame);
        let reach = if widest < FRAC_PI_2 {
            widest.cos().powi(2)
        } else {
            0.0
        };
        Self {
            sin_yaw,
            cos_yaw,
            projector,
            reach,
        }
    }

    /// Where a star lands, if it is in front of the camera, as [`Projector::project`] does:
    /// its direction off the yaw is `(sin a, tan_el, cos a)`, from the star's own sin and cos.
    fn project(&self, star: &Star) -> Option<(f32, f32)> {
        let cos_a = star.cos_az * self.cos_yaw + star.sin_az * self.sin_yaw;
        // The cosine of the star's angle off the view axis is depth / |(sin a, tan_el, cos a)|.
        let depth = star.tan_el * self.projector.sin_pitch + cos_a * self.projector.cos_pitch;
        if depth <= 0.0 || depth * depth < self.reach * (1.0 + star.tan_el * star.tan_el) {
            return None;
        }
        self.project_any(star)
    }

    /// Where a star lands if it is in front of the camera, on the frame or off it.
    fn project_any(&self, star: &Star) -> Option<(f32, f32)> {
        let cos_a = star.cos_az * self.cos_yaw + star.sin_az * self.sin_yaw;
        let sin_a = star.sin_az * self.cos_yaw - star.cos_az * self.sin_yaw;
        self.projector
            .project_local(sin_a, star.tan_el, cos_a)
            .filter(|&(_, _, depth)| depth > camera::NEAR_DEPTH)
            .map(|(x, y, _)| (x, y))
    }
}

/// Every half-resolution row's base colour: sky down to the horizon, ocean below it.
fn sky_rows(rows: &mut [[f32; 3]], horizon: f32, focal: f32, mood: &Mood) {
    for (y, colour) in rows.iter_mut().enumerate() {
        let yc = y as f32 + 0.5;
        *colour = if (y as f32) < horizon {
            gradient(mood.sky, yc / horizon)
        } else {
            terrain::sea_colour(yc, horizon, focal, 2.0, mood)
        };
    }
}

/// The first frame at a size draws every cloud row; later frames take turns, in fewer phases
/// while the view is `turning`.
fn cloud_rows(frames_drawn: u64, turning: bool) -> Rows {
    let of = if turning {
        CLOUD_TURN_PHASES
    } else {
        CLOUD_PHASES
    };
    match frames_drawn {
        0 => Rows::All,
        n => Rows::Phase {
            phase: (n % of as u64) as usize,
            of,
        },
    }
}

/// How much of scenery row `y` lies above the horizon, 0 to 1: the boundary row is drawn as
/// that much sky over ocean, so the horizon moves smoothly rather than a whole row at a time.
fn sky_cover(y: usize, horizon: f32) -> f32 {
    (horizon - y as f32).clamp(0.0, 1.0)
}

/// Where a sun behind the eye is placed, in pixels: far off any frame, squared still finite.
const SUN_AWAY: f32 = -1.0e5;

fn sun_spot(projector: &Projector, the_sun: &Sun) -> SunSpot {
    // A sun behind the eye sits far off the frame, finite: the cloud pass does arithmetic with
    // its position, and NaN there turned every cloudy pixel, and then the sky, black.
    let (x, y) = projector
        .project(the_sun.azimuth, the_sun.elevation.tan())
        .unwrap_or((SUN_AWAY, SUN_AWAY));
    SunSpot {
        x,
        y,
        radius: projector.focal * the_sun.radius.tan(),
    }
}

/// Of the dawn and gloaming runs, the share whose cove faces the low sun.
const FACING_SHARE: f32 = 0.75;
/// On those runs the sun stands over the coastal plain at a cove bearing in this range,
/// degrees: just past the right-hand reach of the eye's resting swing, so the swing carries it
/// into view now and then and out again.
const FACING_BEARING: (f32, f32) = (80.0, 100.0);
/// The sun reel's (`SKYFALL_SHOWCASE=sun`) bearing: the swing brings it in about 20 s in.
const REEL_BEARING: f32 = 85.0;

/// Where the low sun stands in the cove for the run with `seed`: on most dawn and gloaming
/// runs a bearing over the coastal plain, the cove turned to put it there; otherwise None.
/// The night has no sun to face. `reel` always faces it, at [`REEL_BEARING`].
fn facing(seed: u64, mood: &Mood, reel: bool) -> Option<f32> {
    if mood.name == "night" {
        return None;
    }
    if reel {
        return Some(REEL_BEARING.to_radians());
    }
    let mut rng = noise::Rng::new(seed ^ 0x434f_5645);
    (rng.unit() < FACING_SHARE).then(|| rng.range(FACING_BEARING.0, FACING_BEARING.1).to_radians())
}

/// Turns the cove against the compass so the day's low sun stands at cove bearing `facing`,
/// then brings the heavens to `time`. Where the sun neither rises nor sets, or the run does
/// not face it, the cove keeps the compass.
fn face_sun(heavens: &mut heavens::Heavens, mood: &Mood, facing: Option<f32>, time: f64) {
    if let Some(target) = facing
        && let Some(compass) = heavens.sun_azimuth(mood.name == "dawn")
    {
        heavens.set_cove_turn(camera::wrap_angle(compass - target));
    }
    heavens.update(time);
}

/// The mood's sun at the real day's bearing, in the cove's frame: where it sets, or for dawn
/// where it rises. Where it does neither that day, the mood's own bearing.
fn real_sun(heavens: &heavens::Heavens, mood: &Mood) -> Sun {
    Sun {
        azimuth: heavens
            .sun_azimuth(mood.name == "dawn")
            .unwrap_or(mood.sun.azimuth),
        ..mood.sun
    }
}

/// The angle between two directions given as (azimuth, elevation), radians.
fn apart(a: (f32, f32), b: (f32, f32)) -> f32 {
    let v = |(az, el): (f32, f32)| [el.cos() * az.sin(), el.cos() * az.cos(), el.sin()];
    let (p, q) = (v(a), v(b));
    (p[0] * q[0] + p[1] * q[1] + p[2] * q[2])
        .clamp(-1.0, 1.0)
        .acos()
}

/// The light the land is shaded by. At night the sun is well down wherever it set, so the
/// land keeps the mood's own faint sky light, from ahead, and its faces toward the eye stay
/// dark; dawn and gloaming light it from the real bearing.
fn land_sun(mood: &Mood, real: Sun) -> Sun {
    if mood.name == "night" { mood.sun } else { real }
}

/// How strongly the sea catches the sun's glint: the mood's at dawn and gloaming; none at
/// night, when the sun is well down and only the moon lays a path on the sea.
fn sun_glint(mood: &Mood) -> f32 {
    if mood.name == "night" {
        0.0
    } else {
        mood.glint
    }
}

/// The sea reel: the wind (degrees it blows towards, m/s); when its king wave should break
/// on a cliff in view (s), the earliest its crest may pass the ship (s, before the reel's
/// start: the hull is still riding it as the picture comes up), and the bearings it may come
/// from (degrees, open sea) in steps.
const SEA_REEL_WIND: (f32, f32) = (20.0, 9.0);
const SEA_REEL_HIT: f64 = 20.0;
/// The reel's set has three crests: the first breaks on the cliff at `SEA_REEL_HIT`, the last
/// passes the ship no later than `SEA_REEL_LAST_PASS` s in, so its lift is in the reel too.
const SEA_REEL_CRESTS: u8 = 2;
const SEA_REEL_LAST_PASS: f64 = 3.0;
const SEA_REEL_FROM: (f32, f32, f32) = (150.0, 280.0, 5.0);

/// Where the sea reel's king wave comes from (radians) and how long after `now` its leading
/// crest passes the ship (negative: before the reel starts). The set is timed so its last
/// crest passes the ship `SEA_REEL_LAST_PASS` s in; of the open-sea bearings, the one whose
/// crests first reach a cliff in view (within 30 degrees of the eye's rest) closest to
/// `SEA_REEL_HIT` s in. The cove's shore is taken as the coast's plan, without its noise.
fn sea_reel_aim(sea: &world::Sea, now: f64) -> (f32, f64) {
    let speed = f64::from(king::KING_SPEED);
    let gap = f64::from(king::KING_GAP);
    let delay = SEA_REEL_LAST_PASS - f64::from(SEA_REEL_CRESTS - 1) * gap / speed;
    let pass_time = now + delay;
    let pass = sea.ship_position(pass_time);
    let mut best: Option<(f64, f32)> = None;
    let mut from = SEA_REEL_FROM.0;
    while from <= SEA_REEL_FROM.1 {
        let (s, c) = from.to_radians().sin_cos();
        let (dx, dz) = (-f64::from(s), -f64::from(c));
        let mut first = f64::INFINITY;
        for step in 0..=95 {
            let a = world::LAND_FROM + world::LAND_SPAN * f64::from(step) / 95.0;
            let coast = world::coast(a);
            if coast.cliff < 0.5 {
                continue;
            }
            let (px, pz) = (a.sin() * coast.radius, a.cos() * coast.radius);
            let along = (px - pass.0) * dx + (pz - pass.1) * dz;
            for j in 0..SEA_REEL_CRESTS {
                let t = pass_time + (along + f64::from(j) * gap) / speed;
                if t <= now || t >= first {
                    continue;
                }
                let (sx, sz) = sea.ship_position(t);
                let bearing = world::azimuth(px - sx, pz - sz) as f32;
                if camera::wrap_angle(bearing - world::rest_azimuth(t)).abs() < 30f32.to_radians() {
                    first = t;
                }
            }
        }
        let miss = (first - now - SEA_REEL_HIT).abs();
        if first.is_finite() && best.is_none_or(|(b, _)| miss < b) {
            best = Some((miss, from));
        }
        from += SEA_REEL_FROM.2;
    }
    (best.map_or(200.0, |(_, f)| f).to_radians(), delay)
}

/// The glade fades in as the moon's centre climbs to this tangent of elevation (3 degrees).
const GLADE_RISE: f32 = 0.0524;
/// Seconds over which the glade follows the clouds passing in front of the moon.
const GLADE_CLEARING: f64 = 2.0;
/// What a full moon in a clear sky adds to the brightness of sea lines that mirror it
/// squarely (line brightness runs 0 to 1).
const GLADE_BRIGHT: f32 = 1.0;

/// The moon's glade on a night run: toward the real moon, `GLADE_BRIGHT` at full moon and
/// falling with the square of the lit share (a half moon is much fainter than half a full
/// one), fading in as the moon clears the horizon, and dimmed by `clear`, the share of its
/// light the clouds let through. None by day, or with no moon up.
fn glade(moon: Option<heavens::MoonSky>, mood: &Mood, clear: f32) -> Option<Glade> {
    if mood.name != "night" {
        return None;
    }
    let moon = moon?;
    let lit = moon.illuminated.clamp(0.0, 1.0);
    let strength =
        GLADE_BRIGHT * lit * lit * smoothstep(0.0, GLADE_RISE, moon.tan_el) * clear.clamp(0.0, 1.0);
    (strength > 0.0).then(|| {
        let (sa, ca) = moon.azimuth.sin_cos();
        let (se, ce) = moon.tan_el.atan().sin_cos();
        Glade {
            light: [sa * ce, se, ca * ce],
            strength,
        }
    })
}

/// One band's slices of the frame's buffers: scenery pixels, canvas rows, terrain depth and
/// colour.
#[derive(Default)]
struct BandSlices<'a> {
    canvas: &'a mut [u8],
    colour: &'a mut [u32],
}

/// A buffer cut into bands, read row by row.
struct BandedRows<'a> {
    bands: [&'a [[f32; 4]]; MAX_BANDS],
    starts: &'a Starts,
    width: usize,
}

impl<'a> BandedRows<'a> {
    fn row(&self, y: usize) -> &'a [[f32; 4]] {
        let band = (1..MAX_BANDS)
            .take_while(|&b| self.starts[b] <= y)
            .last()
            .unwrap_or(0);
        let offset = (y - self.starts[band]) * self.width;
        &self.bands[band][offset..offset + self.width]
    }
}

/// What composing a scenery row reads.
struct Compose<'a> {
    /// Scenery row width in pixels.
    width: usize,
    rows: &'a [[f32; 3]],
    /// Rows in the quarter-resolution cloud buffer.
    quarter_height: usize,
    halo: &'a [[f32; 3]],
    sun: SunSpot,
    moon: MoonSpot,
    horizon: f32,
    /// The scenery's focal length, for the sea's distance at each row.
    focal: f32,
    gain: f32,
    mood: &'static Mood,
}

impl Compose<'_> {
    fn row(
        &self,
        lights: &Lights,
        out: &mut [u32],
        y: usize,
        clouds: &BandedRows,
        terrain_depth: &[u16],
        terrain_colour: &[u32],
    ) {
        let base = self.rows[y];
        let yc = y as f32 + 0.5;
        let cover = sky_cover(y, self.horizon);
        if cover <= 0.0 {
            self.finish_ground(out, y, base, terrain_depth, terrain_colour);
            return;
        }
        let ocean = terrain::sea_colour(yc, self.horizon, self.focal, 2.0, self.mood);
        let (face_scale, luma_cap) = (self.mood.face_scale(), self.mood.luma_cap);
        let bucket = star_bucket(self.width);
        let sun_dy = yc - self.sun.y;
        let sun_row = sun_dy.abs() < self.sun.radius * sky::HALO_REACH;
        let glow_y = yc / GLOW_CELL as f32;
        let glow_row = (glow_y as usize).min(lights.glow_rows.len() - 2);
        let glow_on = lights.glow_rows[glow_row].max(lights.glow_rows[glow_row + 1]) > 0.0;
        let moon_dy = yc - self.moon.y;
        let moon_row = self.moon.strength > 0.0 && moon_dy.abs() < self.moon.radius * MOON_HALO;
        let clouds_row = QuarterRow::new(|q| clouds.row(q), self.quarter_height, y);
        let mut segment = [[0.0f32; 3]; SEGMENT];
        let mut cloud = [[0.0f32; 4]; SEGMENT];
        let thresholds: [f32; 8] = std::array::from_fn(|x| bayer_threshold(x, y));
        for start in (0..out.len()).step_by(SEGMENT) {
            let end = (start + SEGMENT).min(out.len());
            let b = bucket(start as u32, y as u32);
            let stars = &lights.star_rows
                [lights.star_row_start[b] as usize..lights.star_row_start[b + 1] as usize];
            // Solid terrain at either end of the segment hides the sky behind it: those pixels
            // take the ground's colour straight, and sky, stars, sun and clouds are worked out
            // only between, from a multiple of 8 so the lanes keep their dither thresholds.
            let solid = |packed: &u32| packed >> 24 == 255;
            let packs = &terrain_colour[start..end];
            let first = packs.iter().position(|p| !solid(p)).unwrap_or(packs.len());
            let last = packs
                .iter()
                .rposition(|p| !solid(p))
                .map_or(first, |i| i + 1);
            let (inner_start, inner_end) = (
                start + first / 8 * 8,
                (start + last.div_ceil(8) * 8).min(end),
            );
            for x in (start..inner_start).chain(inner_end.max(inner_start)..end) {
                let ground = terrain::unpack(terrain_colour[x], face_scale);
                out[x] = dither_pixel(
                    cap_luma(ground.map(|c| c * self.gain), luma_cap),
                    thresholds[x & 7],
                );
            }
            if inner_end <= inner_start {
                continue;
            }
            let (start, end) = (inner_start, inner_end);
            let colours = &mut segment[..end - start];
            colours.fill(base);
            if glow_on {
                add_glow(lights, colours, start, glow_row, glow_y - glow_row as f32);
            }
            if sun_row {
                self.add_sun(colours, start, sun_dy);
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
            if moon_row {
                self.add_moon(colours, start, moon_dy, base);
            }
            let cloud = &mut cloud[..end - start];
            clouds_row.fill(start, cloud);
            if sun_row {
                self.sun_through(cloud, start, sun_dy);
            }
            // Segments start on a multiple of 8, so in groups of 8 pixels the dither threshold of
            // each lane is a constant, which lets the loop vectorise.
            // Terrain in front replaces sky and cloud; a multiply, not a branch, so the loop
            // still vectorises.
            let finish = |pixel: &mut u32,
                          colour: &[f32; 3],
                          cloud: &[f32; 4],
                          threshold: f32,
                          depth: u16,
                          packed: u32| {
                let [cr, cg, cb, transmit] = *cloud;
                // Sky over the part of the row above the horizon, ocean under the rest.
                let sky = [
                    ocean[0] + (colour[0] * transmit + cr - ocean[0]) * cover,
                    ocean[1] + (colour[1] * transmit + cg - ocean[1]) * cover,
                    ocean[2] + (colour[2] * transmit + cb - ocean[2]) * cover,
                ];
                let ground = terrain::unpack(packed, face_scale);
                let on = terrain::coverage(packed);
                let _ = depth;
                let lit: [f32; 3] =
                    std::array::from_fn(|i| (sky[i] + (ground[i] - sky[i]) * on) * self.gain);
                *pixel = dither_pixel(cap_luma(lit, luma_cap), threshold);
            };
            let (depths, packs) = (&terrain_depth[start..end], &terrain_colour[start..end]);
            let out = &mut out[start..end];
            let whole = out.len() / 8 * 8;
            for ((((pixels, colours), clouds), depths), packs) in out[..whole]
                .chunks_exact_mut(8)
                .zip(colours[..whole].chunks_exact(8))
                .zip(cloud[..whole].chunks_exact(8))
                .zip(depths[..whole].chunks_exact(8))
                .zip(packs[..whole].chunks_exact(8))
            {
                for lane in 0..8 {
                    finish(
                        &mut pixels[lane],
                        &colours[lane],
                        &clouds[lane],
                        thresholds[lane],
                        depths[lane],
                        packs[lane],
                    );
                }
            }
            for lane in whole..out.len() {
                finish(
                    &mut out[lane],
                    &colours[lane],
                    &cloud[lane],
                    thresholds[lane & 7],
                    depths[lane],
                    packs[lane],
                );
            }
        }
    }

    /// Adds the halo and lays the disc over `colours`, the row segment starting at column
    /// `start`, on a row `dy` pixels below the sun's centre.
    fn add_sun(&self, colours: &mut [[f32; 3]], start: usize, dy: f32) {
        let reach = self.sun.radius * sky::HALO_REACH;
        let inv_reach2 = 1.0 / (reach * reach);
        let end = start + colours.len();
        let x0 = ((self.sun.x - reach).floor().max(start as f32) as usize).min(end);
        let x1 = ((self.sun.x + reach).ceil().max(0.0) as usize).clamp(x0, end);
        for x in x0..x1 {
            let dx = x as f32 + 0.5 - self.sun.x;
            let r2 = dx * dx + dy * dy;
            let glow = halo_at(self.halo, r2 * inv_reach2);
            let c = &mut colours[x - start];
            for (c, g) in c.iter_mut().zip(glow) {
                *c += g;
            }
            let r = r2.sqrt() / self.sun.radius;
            if r < 1.0 + 1.0 / self.sun.radius {
                let (disc, cover) = self.mood.sun_disc(r, self.sun.radius);
                for (c, d) in c.iter_mut().zip(disc) {
                    *c += (d - *c) * cover;
                }
            }
        }
    }

    /// Lays the moon over `colours`, the row segment starting at column `start`, on a row `dy`
    /// pixels below its centre: a faint halo, then the disc, which hides the stars behind it
    /// (the sky's own colour, `base`, and the moon's light over it).
    fn add_moon(&self, colours: &mut [[f32; 3]], start: usize, dy: f32, base: [f32; 3]) {
        let moon = &self.moon;
        let reach = moon.radius * MOON_HALO;
        let end = start + colours.len();
        let x0 = ((moon.x - reach).floor().max(start as f32) as usize).min(end);
        let x1 = ((moon.x + reach).ceil().max(0.0) as usize).clamp(x0, end);
        for x in x0..x1 {
            let dx = x as f32 + 0.5 - moon.x;
            let r = (dx * dx + dy * dy).sqrt() / moon.radius;
            let c = &mut colours[x - start];
            let fall = 1.0 - smoothstep(1.0, MOON_HALO, r);
            let glow = MOON_GLOW * moon.lit * moon.strength * fall * fall;
            for c in c.iter_mut() {
                *c += glow;
            }
            let cover = ((1.0 - r) * moon.radius + 0.5).clamp(0.0, 1.0);
            if cover > 0.0 {
                let light = moon_light(dx / moon.radius, dy / moon.radius, moon);
                // A little darker toward the limb.
                let limb = 1.0 - MOON_LIMB_DARK * (1.0 - (1.0 - r * r).max(0.0).sqrt());
                let shade = light * limb * moon.strength;
                for ((c, m), b) in c.iter_mut().zip(MOON_VALUE).zip(base) {
                    *c += (b + glow + m * shade - *c) * cover;
                }
            }
        }
    }

    /// Lets the sun's disc show through cloud: over the disc, cloud keeps at least
    /// `SUN_THROUGH` of the light behind it, so the low band can cross the sun without burying
    /// it.
    fn sun_through(&self, cloud: &mut [[f32; 4]], start: usize, dy: f32) {
        let radius = self.sun.radius;
        if dy.abs() >= radius + 1.0 {
            return;
        }
        let half = (radius * radius - dy * dy).max(0.0).sqrt() + 1.0;
        let end = start + cloud.len();
        let x0 = ((self.sun.x - half).max(start as f32) as usize).min(end);
        let x1 = ((self.sun.x + half + 1.0).max(0.0) as usize).clamp(x0, end);
        for x in x0..x1 {
            let dx = x as f32 + 0.5 - self.sun.x;
            let r = (dx * dx + dy * dy).sqrt() / radius;
            let (_, cover) = self.mood.sun_disc(r, radius);
            let least = SUN_THROUGH * cover;
            let c = &mut cloud[x - start];
            if c[3] < least {
                // Thin the cloud's own light by as much as its cover drops.
                let keep = (1.0 - least) / (1.0 - c[3]).max(1e-6);
                for v in &mut c[..3] {
                    *v *= keep;
                }
                c[3] = least;
            }
        }
    }

    /// Milliseconds the sun alone takes on one thread over every sky row it touches.
    fn time_sun(&self) -> f32 {
        let started = Instant::now();
        let reach = self.sun.radius * sky::HALO_REACH;
        let mut segment = [[0.0f32; 3]; SEGMENT];
        let width = self.width;
        let top = (self.sun.y - reach).max(0.0) as usize;
        let bottom = (self.sun.y + reach).min(self.horizon).max(0.0) as usize;
        for y in top..bottom {
            let dy = y as f32 + 0.5 - self.sun.y;
            for start in (0..width).step_by(SEGMENT) {
                let end = (start + SEGMENT).min(width);
                self.add_sun(&mut segment[..end - start], start, dy);
            }
        }
        std::hint::black_box(&segment);
        ms(started)
    }

    /// A row below the horizon: terrain where it was drawn, the ocean colour elsewhere.
    fn finish_ground(
        &self,
        out: &mut [u32],
        y: usize,
        colour: [f32; 3],
        terrain_depth: &[u16],
        terrain_colour: &[u32],
    ) {
        let thresholds: [f32; 8] = std::array::from_fn(|x| bayer_threshold(x, y));
        let (face_scale, luma_cap) = (self.mood.face_scale(), self.mood.luma_cap);
        let finish = |pixel: &mut u32, threshold: f32, depth: u16, packed: u32| {
            let ground = terrain::unpack(packed, face_scale);
            let on = terrain::coverage(packed);
            let _ = depth;
            let lit: [f32; 3] =
                std::array::from_fn(|i| (colour[i] + (ground[i] - colour[i]) * on) * self.gain);
            *pixel = dither_pixel(cap_luma(lit, luma_cap), threshold);
        };
        // Open sea, with no face on it, is the row's colour: one value per dither lane.
        let sea: [u32; 8] = std::array::from_fn(|lane| {
            let lit = colour.map(|c| c * self.gain);
            dither_pixel(cap_luma(lit, luma_cap), thresholds[lane])
        });
        let whole = out.len() / 8 * 8;
        for ((pixels, depths), packs) in out[..whole]
            .chunks_exact_mut(8)
            .zip(terrain_depth[..whole].chunks_exact(8))
            .zip(terrain_colour[..whole].chunks_exact(8))
        {
            if packs.iter().all(|&p| p >> 24 == 0) {
                pixels.copy_from_slice(&sea);
                continue;
            }
            for lane in 0..8 {
                finish(
                    &mut pixels[lane],
                    thresholds[lane],
                    depths[lane],
                    packs[lane],
                );
            }
        }
        for x in whole..out.len() {
            finish(
                &mut out[x],
                thresholds[x & 7],
                terrain_depth[x],
                terrain_colour[x],
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{palette::luma_stats, *};

    #[test]
    fn the_night_land_keeps_the_moods_light_and_twilight_takes_the_real_bearing() {
        for mood in [&mood::NIGHT, &mood::DAWN, &mood::GLOAMING] {
            let real = Sun {
                azimuth: mood.sun.azimuth + 2.5,
                ..mood.sun
            };
            let got = land_sun(mood, real).azimuth;
            let want = if mood.name == "night" {
                mood.sun.azimuth
            } else {
                real.azimuth
            };
            assert_eq!(got, want, "{}", mood.name);
        }
    }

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
    fn a_band_starting_just_above_a_cliff_draws_what_one_band_draws() {
        // The cut that once changed a pixel: the turned view at tick 520, a band starting at
        // half row 199, just above terrain a farther face showed through below a nearer one.
        // Each band now replays the faces above it for occlusion, so it draws what one band
        // does (it had the nearer face hide pixels in one cut and not in another).
        let (width, height) = (960usize, 540usize);
        let run = |threads: usize, cut: Option<usize>| {
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            scene.set_threads(threads);
            scene.roll_on = true;
            scene.shower.scheduled = false;
            let mut canvas = vec![0u8; width * height * 4];
            for tick in 0..521 {
                scene.step(1.0 / 120.0);
                if tick >= 480 {
                    for t in &mut scene.targets {
                        let rows = t.row_cost.len();
                        for (y, c) in t.row_cost.iter_mut().enumerate() {
                            *c = match cut {
                                Some(at) if tick == 520 && y < at => {
                                    (rows - at) as f32 / (3.0 * at as f32)
                                }
                                _ => 1.0,
                            };
                        }
                        t.turn_cost.fill(1.0);
                    }
                    scene
                        .render(&mut canvas, width as i32, height as i32, 1)
                        .unwrap();
                }
            }
            canvas
        };
        let (one, four) = (run(1, None), run(4, Some(199)));
        let differ = one
            .chunks(4)
            .zip(four.chunks(4))
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(differ, 0, "{differ} pixels differ with the cut at 199");
    }

    #[test]
    fn band_cuts_never_change_a_frame() {
        // Four threads cut their bands by measured cost, which moves every frame; one thread
        // draws everything in one band. Rendered every tick over the mountains, the frames
        // must be identical byte for byte, flat and turned.
        for rolled in [false, true] {
            let run = |threads: usize| {
                let (width, height) = (960usize, 540usize);
                let mut scene = Scene::with_mood(1, &mood::GLOAMING);
                scene.set_threads(threads);
                scene.roll_on = rolled;
                scene.shower.scheduled = false;
                let mut canvas = vec![0u8; width * height * 4];
                let mut frames = Vec::new();
                for tick in 0..(5 * 120) {
                    scene.step(1.0 / 120.0);
                    if tick >= 4 * 120 {
                        scene
                            .render(&mut canvas, width as i32, height as i32, 1)
                            .unwrap();
                        if tick % 20 == 0 {
                            frames.push(canvas.clone());
                        }
                    }
                }
                frames
            };
            let (one, four) = (run(1), run(4));
            for (i, (a, b)) in one.iter().zip(&four).enumerate() {
                assert!(
                    a == b,
                    "rolled {rolled}: frame {i} differs between 1 and 4 threads"
                );
            }
        }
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
    fn a_skip_and_a_breakup_stay_within_the_luma_limits() {
        // Night: the brightest 0.01% under 35%, every pixel under 50%; gloaming under 55%.
        for (mood, peak, max) in [(&NIGHT, 0.35, 0.50), (&mood::GLOAMING, 0.55, 0.55)] {
            for (kind, ages) in [
                (Kind::Skip, [-4.5, -3.6, -3.0, -2.4, -1.2, 1.0]),
                (Kind::Breakup, [-1.0, -0.1, 0.3, 1.0, 2.4, 3.6]),
            ] {
                let mut scene = Scene::with_mood(4, mood);
                let strike = 20.0;
                scene.inject(kind, Some((0.0, -1.0)), strike);
                let mut canvas = vec![0u8; 1920 * 1080 * 4];
                for age in ages {
                    while scene.time < strike + age {
                        scene.step(1.0 / 30.0);
                    }
                    scene.render(&mut canvas, 1920, 1080, 1).unwrap();
                    let stats = luma_stats(&canvas);
                    assert!(
                        stats.peak <= peak && stats.max <= max,
                        "{kind:?} {age}: {stats:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn adaptive_quality_is_off_unless_live_or_asked_and_level_0_changes_nothing() {
        let scene = Scene::new(3);
        assert_eq!(scene.quality.mode, quality::Mode::Off);
        // Level 0 asks for nothing: the deck as it is, every whitecap, every king break.
        let mut fixed = Scene::new(3);
        fixed.quality = quality::Quality::new(quality::Mode::Fixed(0));
        for _ in 0..(20 * 30) {
            fixed.step(1.0 / 30.0);
        }
        assert_eq!(fixed.covers(fixed.time), [0.0; 4]);
        assert_eq!(fixed.cloud_layers(), fixed.clouds.layers());
        assert_eq!(fixed.shower.cap_scale, 1.0);
        assert_eq!(fixed.shower.splash.king_most, splash::MAX_KING_BREAKS);
    }

    #[test]
    fn at_its_lowest_level_the_deck_dissolves_gradually_then_is_not_drawn() {
        let seed = (1..).find(|&s| Clouds::has_deck(s)).unwrap();
        let mut scene = Scene::with_mood(seed, &mood::GLOAMING);
        assert!(scene.clouds.deck, "seed {seed} has a deck");
        scene.quality = quality::Quality::new(quality::Mode::Fixed(3));
        let dt = 1.0 / 30.0;
        let mut last = 0.0f32;
        for i in 1..=(20 * 30) {
            scene.step(dt);
            let deck = scene.covers(scene.time)[clouds::DECK];
            // Never faster than clear in `DECK_RAMP` seconds: no pop.
            assert!(
                last - deck <= clouds::MAX_COVER_SHIFT / quality::DECK_RAMP * dt as f32 * 1.01,
                "{i}: {last} -> {deck}"
            );
            last = deck;
            let t = i as f32 * dt as f32;
            if t < quality::DECK_RAMP - 0.5 {
                assert!(
                    scene.cloud_layers() & (1 << clouds::DECK) != 0,
                    "{t}: dropped early"
                );
            }
        }
        // Clear, and no longer drawn at all; the other layers as they were.
        assert_eq!(last, -clouds::MAX_COVER_SHIFT);
        assert_eq!(scene.cloud_layers(), 0b111);
        assert_eq!(scene.covers(scene.time)[0], 0.0);
        // Back at full quality, it comes back the same way.
        scene.quality = quality::Quality::new(quality::Mode::Fixed(0));
        scene.step(dt);
        assert!(scene.cloud_layers() & (1 << clouds::DECK) != 0);
        assert!(scene.covers(scene.time)[clouds::DECK] < -clouds::MAX_COVER_SHIFT * 0.95);
    }

    #[test]
    fn at_level_two_the_whitecaps_thin_over_their_ramp() {
        let mut scene = Scene::new(3);
        scene.quality = quality::Quality::new(quality::Mode::Fixed(2));
        let dt = 1.0 / 30.0;
        for _ in 0..(10 * 30) {
            scene.step(dt);
        }
        let half = scene.shower.cap_scale;
        assert!((half - 0.8).abs() < 0.01, "{half}");
        for _ in 0..(15 * 30) {
            scene.step(dt);
        }
        assert_eq!(scene.shower.cap_scale, quality::CAP_LOW);
        assert_eq!(scene.shower.splash.king_most, quality::KING_MOST_LOW);
    }

    #[test]
    fn one_scene_on_two_outputs_of_different_sizes_draws_each_as_if_it_were_alone() {
        // Two monitors, a wide one and a squarer one: one scene drawn on both each frame, and
        // two scenes each drawing one of them. Byte for byte the same, frame after frame.
        let (a, b) = ((480usize, 270usize), (320usize, 256usize));
        let mut both = Scene::new(4);
        let mut alone_a = Scene::new(4);
        let mut alone_b = Scene::new(4);
        let canvas = |(w, h): (usize, usize)| vec![0u8; w * h * 4];
        let (mut both_a, mut both_b, mut only_a, mut only_b) =
            (canvas(a), canvas(b), canvas(a), canvas(b));
        for step in 0..90 {
            for scene in [&mut both, &mut alone_a, &mut alone_b] {
                scene.step(1.0 / 30.0);
            }
            both.render(&mut both_a, a.0 as i32, a.1 as i32, 1).unwrap();
            both.render(&mut both_b, b.0 as i32, b.1 as i32, 1).unwrap();
            alone_a
                .render(&mut only_a, a.0 as i32, a.1 as i32, 1)
                .unwrap();
            alone_b
                .render(&mut only_b, b.0 as i32, b.1 as i32, 1)
                .unwrap();
            assert!(both_a == only_a, "the wide output differs at step {step}");
            assert!(
                both_b == only_b,
                "the squarer output differs at step {step}"
            );
        }
        assert_eq!(both.targets.len(), 2);
    }

    #[test]
    fn two_outputs_of_the_same_size_show_the_same_frame() {
        let mut scene = Scene::new(4);
        let (mut left, mut right) = (vec![0u8; 480 * 270 * 4], vec![0u8; 480 * 270 * 4]);
        for step in 0..60 {
            scene.step(1.0 / 30.0);
            scene.render(&mut left, 480, 270, 1).unwrap();
            scene.render(&mut right, 480, 270, 1).unwrap();
            // The second draws the cloud rows the first left: they may refresh more, never
            // show a different sky from each other within a frame by more than that.
            if step > 2 {
                let differ = left.iter().zip(&right).filter(|(l, r)| l != r).count();
                assert!(
                    differ * 50 < left.len(),
                    "step {step}: {differ} bytes differ"
                );
            }
        }
        assert_eq!(scene.targets.len(), 1);
    }

    #[test]
    fn quality_judges_a_ticks_work_over_every_output_as_one_frame() {
        let mut scene = Scene::new(4);
        scene.quality = quality::Quality::new(quality::Mode::Auto);
        let mut canvas = vec![0u8; 480 * 270 * 4];
        scene.step(1.0 / 30.0);
        scene.render(&mut canvas, 480, 270, 1).unwrap();
        let one = scene.frame_work;
        scene.render(&mut canvas, 320, 180, 1).unwrap();
        assert!(
            one > 0.0 && scene.frame_work > one,
            "{one} {}",
            scene.frame_work
        );
        // The step judges it, once, and starts the next tick's at nothing.
        scene.step(1.0 / 30.0);
        assert_eq!(scene.frame_work, 0.0);
    }

    #[test]
    fn a_size_no_output_draws_at_any_more_is_let_go() {
        let mut scene = Scene::new(4);
        let (mut a, mut b) = (vec![0u8; 64 * 36 * 4], vec![0u8; 48 * 36 * 4]);
        scene.step(1.0 / 30.0);
        // Two outputs drawing in turn keep both.
        for _ in 0..(2 * TARGET_IDLE) {
            scene.render(&mut a, 64, 36, 1).unwrap();
            scene.render(&mut b, 48, 36, 1).unwrap();
        }
        assert_eq!(scene.targets.len(), 2);
        // One output gone: its size goes once the other has drawn a few seconds alone.
        for _ in 0..TARGET_IDLE {
            scene.render(&mut a, 64, 36, 1).unwrap();
        }
        assert_eq!(scene.targets.len(), 2);
        scene.render(&mut a, 64, 36, 1).unwrap();
        assert_eq!(scene.targets.len(), 1);
        assert_eq!(scene.targets[0].canvas, (64, 36));
    }

    #[test]
    fn the_frame_work_judged_leaves_the_profilers_re_timings_out() {
        // With the profiler on, each render re-times each cloud layer alone after the frame;
        // the frame's own work, what quality and a headless run's overruns go by, leaves them
        // out. Without it the render is the frame.
        let gap = |profiled: bool| {
            let mut scene = Scene::new(3);
            if profiled {
                scene.profile = Some(Profile::new());
            }
            let mut canvas = vec![0u8; 960 * 540 * 4];
            let (mut wall, mut work) = (0.0, 0.0);
            for _ in 0..30 {
                scene.step(1.0 / 30.0);
                let started = Instant::now();
                scene.render(&mut canvas, 960, 540, 1).unwrap();
                wall += ms(started);
                work += scene.last_frame_ms();
            }
            (wall - work) / wall
        };
        let (with, without) = (gap(true), gap(false));
        assert!(
            with > 0.1,
            "profiled: the re-timings are {with} of the render"
        );
        assert!(
            without < 0.02,
            "unprofiled: {without} of the render is not the frame"
        );
    }

    #[test]
    fn frames_stay_within_the_luma_limits() {
        // The scenery's own limits. Meteors are off: a flash at this small size covers far
        // more than the brightest 0.01% of pixels, and objects are held to their own cap
        // (max 50% over a small area) by `meteors::blend`.
        let mut scene = Scene::new(3);
        scene.shower.scheduled = false;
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
    fn the_figures_join_the_southern_cross_faintly_and_only_at_night() {
        let scene = Scene::new(5);
        let catalogue = scene.heavens.catalogue();
        let mut target = Target::new(1920, 1080, scene.heavens.capacity(), (0, 0));
        // Toward the Cross: about 20 degrees up at bearing 154 in the reference sky.
        let view = View {
            yaw: 155f32.to_radians(),
            pitch: 12f32.to_radians(),
            ..View::provisional(0.0)
        };
        let horizon = Projector::new(&view, 960, 540).horizon;
        let star_view = StarView::new(&view, 1.0, (1920, 1080), (0, 0), (960, 540));
        let at = |hr: u16| {
            let i = (0..catalogue.len())
                .find(|&i| crate::celestial::stars::star(i).hr == hr)
                .expect("in the table");
            star_view.project_any(&catalogue[i]).expect("in front")
        };
        let (acrux, gacrux) = (at(4730), at(4763));
        target.lights.collect_stars(
            std::iter::empty(),
            Some(catalogue),
            &view,
            horizon,
            0.0,
            &NIGHT,
        );
        let pixels = &target.lights.star_pixels;
        assert!(!pixels.is_empty());
        let near = |p: (f32, f32), d: f32| {
            pixels
                .iter()
                .any(|q| (q.x as f32 + 0.5 - p.0).abs() <= d && (q.y as f32 + 0.5 - p.1).abs() <= d)
        };
        let mid = ((acrux.0 + gacrux.0) / 2.0, (acrux.1 + gacrux.1) / 2.0);
        assert!(
            near(mid, 1.0),
            "no line between Acrux {acrux:?} and Gacrux {gacrux:?}"
        );
        assert!(!near(acrux, FIGURE_GAP - 1.5), "the line runs into Acrux");
        // Faint: about 7% luma at most, and never more than the line's full value.
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!((0.06..=0.08).contains(&(luma(FIGURE_VALUE) / 255.0)));
        for p in pixels {
            assert!(
                p.colour
                    .iter()
                    .zip(FIGURE_VALUE)
                    .all(|(&c, f)| c <= f + 1e-3)
            );
        }
        // Rows sorted and complete, figures and all.
        assert_eq!(target.lights.star_row_start[540 * 4] as usize, pixels.len());
        // A mood without figures draws none, though its stars show; dawn and gloaming have none.
        let dark = Mood {
            figures: 0.0,
            ..NIGHT
        };
        target.lights.collect_stars(
            std::iter::empty(),
            Some(catalogue),
            &view,
            horizon,
            0.0,
            &dark,
        );
        assert!(
            target.lights.star_pixels.is_empty(),
            "figures with figures 0"
        );
        assert_eq!((mood::DAWN.figures, mood::GLOAMING.figures), (0.0, 0.0));
    }

    #[test]
    fn the_moon_is_lit_on_its_bright_limbs_side_by_its_phase() {
        let spot = |k: f32| MoonSpot {
            x: 0.0,
            y: 0.0,
            radius: 8.0,
            limb: [1.0, 0.0],
            terminator: 1.0 - 2.0 * k,
            lit: k,
            strength: 1.0,
        };
        let dark = EARTHSHINE + 0.01;
        // Full, all lit; new, earthshine only.
        for (u, v) in [(0.0, 0.0), (0.6, 0.3), (-0.6, -0.3), (0.0, 0.9)] {
            assert!(moon_light(u, v, &spot(1.0)) > 0.99, "full at {u} {v}");
            let new = moon_light(u, v, &spot(0.0));
            assert!((new - EARTHSHINE).abs() < 0.01, "new at {u} {v}: {new}");
        }
        // Half: lit toward the limb only. A crescent: only near the limb. Gibbous: past the
        // centre.
        let half = spot(0.5);
        assert!(moon_light(0.5, 0.0, &half) > 0.99 && moon_light(-0.5, 0.0, &half) < dark);
        let crescent = spot(0.15);
        assert!(moon_light(0.9, 0.0, &crescent) > 0.99);
        assert!(moon_light(0.4, 0.0, &crescent) < dark);
        let gibbous = spot(0.85);
        assert!(moon_light(-0.4, 0.0, &gibbous) > 0.99);
        assert!(moon_light(-0.9, 0.0, &gibbous) < dark);
        // The limb straight up the frame (y grows down).
        let up = MoonSpot {
            limb: [0.0, -1.0],
            ..half
        };
        assert!(moon_light(0.0, -0.5, &up) > 0.99 && moon_light(0.0, 0.5, &up) < dark);
    }

    #[test]
    fn the_milky_ways_glow_lies_on_the_cross_at_night_and_not_at_dawn() {
        let scene = Scene::new(5);
        let mut target = Target::new(1920, 1080, scene.heavens.capacity(), (0, 0));
        // Toward the Cross, which lies in the band.
        let view = View {
            yaw: 155f32.to_radians(),
            pitch: 25f32.to_radians(),
            ..View::provisional(0.0)
        };
        let projector = Projector::new(&view, 960, 540);
        let turn = scene.heavens.to_galactic();
        target
            .lights
            .fill_glow(&projector, turn, &scene.milky, &NIGHT, None);
        let w = target.lights.glow_width;
        let most = target.lights.glow.iter().fold(0.0f32, |a, &b| a.max(b));
        assert!(most > 0.2, "most {most}");
        assert_eq!(
            target
                .lights
                .glow_rows
                .iter()
                .fold(0.0f32, |a, &b| a.max(b)),
            most
        );
        // Brighter round Acrux than over the frame as a whole.
        let star_view = StarView::new(&view, 1.0, (1920, 1080), (0, 0), (960, 540));
        let acrux = (0..crate::celestial::stars::STAR_COUNT)
            .find(|&i| crate::celestial::stars::star(i).hr == 4730)
            .expect("in the table");
        let (x, y) = star_view
            .project_any(&scene.heavens.catalogue()[acrux])
            .expect("in front");
        let (gx, gy) = (
            (x / GLOW_CELL as f32) as usize,
            (y / GLOW_CELL as f32) as usize,
        );
        let near = (0..2)
            .flat_map(|j| (0..2).map(move |i| (i, j)))
            .map(|(i, j)| target.lights.glow[(gy + j) * w + gx + i])
            .fold(0.0f32, f32::max);
        let mean = target.lights.glow.iter().sum::<f32>() / target.lights.glow.len() as f32;
        assert!(near > 2.0 * mean, "near Acrux {near}, mean {mean}");
        // Seen but faint: 3 to 5% luma at its brightest.
        let luma = 0.2126 * GLOW_TINT[0] + 0.7152 * GLOW_TINT[1] + 0.0722 * GLOW_TINT[2];
        assert!((0.03..0.05).contains(&(luma / 255.0)), "luma {luma}");
        target
            .lights
            .fill_glow(&projector, turn, &scene.milky, &mood::DAWN, None);
        assert!(
            target.lights.glow.iter().all(|&v| v == 0.0),
            "a glow at dawn"
        );
        assert!(target.lights.glow_rows.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn the_glow_grid_is_worked_out_again_only_once_the_sky_moves_on_the_frame() {
        let scene = Scene::new(5);
        let mut target = Target::new(1920, 1080, scene.heavens.capacity(), (0, 0));
        let at = |yaw: f32| View {
            yaw: (155f32 + yaw).to_radians(),
            pitch: 25f32.to_radians(),
            ..View::provisional(0.0)
        };
        let turn = scene.heavens.to_galactic();
        let refresh = |target: &mut Target, yaw: f32, turn: [[f32; 3]; 3]| {
            let projector = Projector::new(&at(yaw), 960, 540);
            target
                .lights
                .refresh_glow(&projector, turn, &scene.milky, &NIGHT, target.frames);
            target.frames += 1;
        };
        // The first frame works out the whole grid.
        refresh(&mut target, 0.0, turn);
        let full = target.lights.glow.clone();
        assert!(full.iter().any(|&v| v > 0.0));
        // Held still, nothing is worked out again: a mark left in the grid stays.
        target.lights.glow.fill(-1.0);
        for _ in 0..8 {
            refresh(&mut target, 0.0, turn);
        }
        assert!(
            target.lights.glow.iter().all(|&v| v == -1.0),
            "refilled while still"
        );
        // Turned a degree, the whole grid is worked out again over GLOW_PHASES frames, and
        // only then.
        for frame in 0..GLOW_PHASES {
            assert!(
                target.lights.glow.iter().any(|&v| v == -1.0),
                "done by frame {frame}"
            );
            refresh(&mut target, 1.0, turn);
        }
        assert!(
            target.lights.glow.iter().all(|&v| v != -1.0),
            "rows left stale"
        );
        let mut still = Target::new(1920, 1080, scene.heavens.capacity(), (0, 0));
        still.lights.fill_glow(
            &Projector::new(&at(1.0), 960, 540),
            turn,
            &scene.milky,
            &NIGHT,
            None,
        );
        assert_eq!(target.lights.glow, still.lights.glow);
        // The sky's own turn moves it too.
        target.lights.glow.fill(-1.0);
        let mut turned = turn;
        turned[0][0] += 0.01;
        refresh(&mut target, 1.0, turned);
        assert!(
            target.lights.glow.iter().any(|&v| v != -1.0),
            "the sky's turn ignored"
        );
    }

    #[test]
    fn the_glow_blends_bilinearly_between_its_cells_in_every_segment() {
        // Two grid rows 960 px across, some cells dark; every segment of a row, as compose
        // cuts them (whole and trimmed to a multiple of 8 either end).
        let w = 960 / GLOW_CELL + 2;
        let mut rng = noise::Rng::new(3);
        let mut row = || -> Vec<f32> {
            (0..w)
                .map(|i| if i % 7 < 2 { 0.0 } else { rng.unit() })
                .collect()
        };
        let (r0, r1) = (row(), row());
        let ty = 0.3;
        for (start, end) in [
            (0, 256),
            (256, 512),
            (512, 768),
            (768, 960),
            (40, 216),
            (520, 528),
        ] {
            let mut colours = vec![[1.0f32; 3]; end - start];
            blend_glow(&r0, &r1, ty, &mut colours, start);
            for (i, c) in colours.iter().enumerate() {
                // The reference: each pixel's centre between its two grid columns.
                let xf = ((start + i) as f32 + 0.5) / GLOW_CELL as f32;
                let x0 = xf as usize;
                let at = |c: usize| r0[c] + (r1[c] - r0[c]) * ty;
                let v = at(x0) + (at(x0 + 1) - at(x0)) * (xf - x0 as f32);
                for (k, t) in GLOW_TINT.iter().enumerate() {
                    assert!(
                        (c[k] - (1.0 + t * v)).abs() < 1e-3,
                        "pixel {} channel {k}: {} against {}",
                        start + i,
                        c[k],
                        1.0 + t * v
                    );
                }
            }
        }
    }

    #[test]
    fn no_star_sits_below_the_horizon_fade() {
        let scene = Scene::new(5);
        let mut target = Target::new(1920, 1080, scene.heavens.capacity(), (0, 0));
        let mut lit = 0;
        for i in 0..40 {
            let time = f64::from(i) * 1.7;
            let view = View::provisional(time);
            let horizon = Projector::new(&view, 960, 540).horizon;
            target
                .lights
                .collect_stars(&scene.heavens.stars, None, &view, horizon, time, &NIGHT);
            for pixel in &target.lights.star_pixels {
                assert!(
                    (pixel.y as f32 + 0.5) / horizon < NIGHT.star_fade.1 + 0.01,
                    "a star at row {} under a horizon at {horizon}",
                    pixel.y
                );
            }
            lit += target.lights.star_pixels.len();
            // Sorted by row and, within a row, by compose segment (four across 960), and
            // complete.
            let start = &target.lights.star_row_start;
            assert_eq!(start.len(), 540 * 4 + 1);
            assert_eq!(start[540 * 4] as usize, target.lights.star_pixels.len());
            for y in 0..540 {
                for s in 0..4 {
                    let b = y * 4 + s;
                    for pixel in &target.lights.star_rows[start[b] as usize..start[b + 1] as usize]
                    {
                        assert_eq!(pixel.y as usize, y);
                        assert_eq!(pixel.x as usize / SEGMENT, s);
                    }
                }
            }
        }
        assert!(lit > 40 * 300, "only {lit} star pixels in 40 frames");
    }

    #[test]
    fn stars_passed_over_for_the_view_cone_could_not_land_on_the_frame() {
        let mut rng = noise::Rng::new(77);
        let (mut landed, mut culled) = (0, 0);
        for _ in 0..60 {
            let mut view = View::provisional(f64::from(rng.range(0.0, 500.0)));
            view.yaw = rng.range(-3.1, 3.1);
            view.pitch = rng.range(-0.3, 0.9);
            let (canvas, margin) = if rng.unit() < 0.5 {
                ((1920, 1080), (0, 0))
            } else {
                ((1280, 1024), (64, 48))
            };
            let frame = ((canvas.0 + 2 * margin.0) / 2, (canvas.1 + 2 * margin.1) / 2);
            let star_view = StarView::new(&view, 1.0, canvas, margin, frame);
            for _ in 0..2000 {
                let a = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
                let star = Star {
                    layer: 1,
                    azimuth: a,
                    sin_az: a.sin(),
                    cos_az: a.cos(),
                    tan_el: rng.range(0.0, 3.0),
                    colour: [1.0; 3],
                    cross: false,
                    glow: false,
                    period: 5.0,
                    phase: 0.0,
                    depth: 0.1,
                };
                let full = star_view
                    .projector
                    .project(star.azimuth, star.tan_el)
                    .filter(|&(x, y)| {
                        x >= 0.0 && y >= 0.0 && x < frame.0 as f32 && y < frame.1 as f32
                    });
                let culled_view = star_view.project(&star);
                if let Some(at) = full {
                    landed += 1;
                    assert!(
                        culled_view.is_some(),
                        "{star:?} lands at {at:?} but was culled"
                    );
                } else if culled_view.is_none() {
                    culled += 1;
                }
            }
        }
        // Controls: stars did land, and most of those that could not were passed over.
        assert!(landed > 1000 && culled > 60 * 2000 / 2, "{landed} {culled}");
    }

    /// `cargo test --release --lib star_count_probe -- --ignored --nocapture`: how many stars
    /// each step of collecting them handles, and its time, the old random field against the sky.
    #[test]
    #[ignore]
    fn star_count_probe() {
        let scene = Scene::new(1);
        let random = sky::stars(1);
        let view = View::provisional(12.0);
        let horizon = Projector::new(&view, 960, 540).horizon;
        let projector = Projector::new(&view, 1920, 1080).scaled(2.0);
        let reach = azimuth_reach(&projector, (960, 540));
        let visible: Vec<Star> = scene.heavens.visible(view.yaw, reach).copied().collect();
        for (name, stars) in [
            ("random", &random[..]),
            ("real", &scene.heavens.stars[..]),
            ("real, by sector", &visible[..]),
        ] {
            let star_view = StarView::new(&view, 1.0, (1920, 1080), (0, 0), (960, 540));
            let up = stars.iter().filter(|s| s.tan_el >= 0.0).count();
            let near = stars
                .iter()
                .filter(|s| s.tan_el >= 0.0 && star_view.project(s).is_some())
                .count();
            let mut target = Target::new(1920, 1080, stars.len(), (0, 0));
            let started = Instant::now();
            for _ in 0..200 {
                target
                    .lights
                    .collect_stars(stars, None, &view, horizon, 12.0, &NIGHT);
            }
            let ms = started.elapsed().as_secs_f64() * 1e3 / 200.0;
            println!(
                "STARS {name}: {} slots, {up} up, {near} in the cone, {} pixels, {ms:.3} ms",
                stars.len(),
                target.lights.star_pixels.len()
            );
        }
    }

    #[test]
    fn the_sectors_a_frame_visits_hold_every_star_that_lands_on_it() {
        let mut scene = Scene::new(2);
        let mut rng = noise::Rng::new(91);
        let (mut landed, mut skipped_most) = (0, 0);
        for round in 0..40 {
            scene.heavens.update(f64::from(round) * 900.0);
            let mut view = View::provisional(f64::from(rng.range(0.0, 500.0)));
            view.yaw = rng.range(-3.1, 3.1);
            view.pitch = rng.range(-0.3, 1.2);
            let (canvas, margin) = if rng.unit() < 0.5 {
                ((1920, 1080), (0, 0))
            } else {
                ((1280, 1024), (64, 48))
            };
            let frame = ((canvas.0 + 2 * margin.0) / 2, (canvas.1 + 2 * margin.1) / 2);
            let projector = Projector::new(&view, canvas.0, canvas.1)
                .shifted(margin.0 as f32, margin.1 as f32)
                .scaled(2.0);
            let reach = azimuth_reach(&projector, frame);
            let visited: std::collections::HashSet<*const Star> = scene
                .heavens
                .visible(view.yaw, reach)
                .map(|s| s as *const Star)
                .collect();
            let up = scene
                .heavens
                .stars
                .iter()
                .filter(|s| s.tan_el >= 0.0)
                .count();
            if view.pitch < 0.4 && visited.len() * 2 < up {
                skipped_most += 1;
            }
            for star in scene.heavens.stars.iter().filter(|s| s.tan_el >= 0.0) {
                let lands = projector
                    .project(star.azimuth, star.tan_el)
                    .is_some_and(|(x, y)| {
                        x >= 0.0 && y >= 0.0 && x < frame.0 as f32 && y < frame.1 as f32
                    });
                if lands {
                    landed += 1;
                    assert!(
                        visited.contains(&(star as *const Star)),
                        "{star:?} lands on the frame at yaw {} pitch {} but its sector was not visited",
                        view.yaw,
                        view.pitch
                    );
                }
            }
        }
        // Controls: stars landed, and low views visited under half the sky.
        assert!(
            landed > 10_000 && skipped_most > 5,
            "{landed} {skipped_most}"
        );
    }

    #[test]
    fn the_star_field_is_the_same_for_a_seed() {
        let collect = |seed| {
            let scene = Scene::new(seed);
            let mut target = Target::new(1920, 1080, scene.heavens.capacity(), (0, 0));
            let view = View::provisional(12.0);
            let horizon = Projector::new(&view, 960, 540).horizon;
            target
                .lights
                .collect_stars(&scene.heavens.stars, None, &view, horizon, 12.0, &NIGHT);
            target.lights.star_pixels.clone()
        };
        assert_eq!(collect(9), collect(9));
        assert_ne!(collect(9), collect(10));
    }

    #[test]
    fn the_first_frame_draws_every_cloud_row_and_later_ones_alternate() {
        assert_eq!(cloud_rows(0, false), Rows::All);
        assert_eq!(cloud_rows(0, true), Rows::All);
        assert_eq!(
            cloud_rows(5, true),
            Rows::Phase {
                phase: 1,
                of: CLOUD_TURN_PHASES
            }
        );
        let phase = |phase| Rows::Phase {
            phase,
            of: CLOUD_PHASES,
        };
        assert_eq!(cloud_rows(1, false), phase(1));
        assert_eq!(cloud_rows(CLOUD_PHASES as u64, false), phase(0));
        assert_eq!(cloud_rows(CLOUD_PHASES as u64 + 1, false), phase(1));
    }

    #[test]
    fn star_views_project_like_the_projector() {
        let stars = sky::stars(4);
        for time in [0.0, 7.5, 21.0, 44.0] {
            let view = View::provisional(time);
            for (layer, spec) in STAR_LAYERS.iter().enumerate() {
                let fast = StarView::new(&view, spec.parallax, (1920, 1080), (0, 0), (960, 540));
                let slow = Projector::new(&view.parallax(spec.parallax), 960, 540);
                let mut compared = 0;
                for star in stars.iter().filter(|s| s.layer == layer) {
                    match (fast.project(star), slow.project(star.azimuth, star.tan_el)) {
                        (Some(a), Some(b)) => {
                            assert!(
                                (a.0 - b.0).abs() < 0.05 && (a.1 - b.1).abs() < 0.05,
                                "{star:?} at {time}: {a:?} vs {b:?}"
                            );
                            compared += 1;
                        }
                        (None, None) => {}
                        // The view cone passes over stars that land off the frame.
                        (None, Some(b))
                            if !(0.0..960.0).contains(&b.0) || !(0.0..540.0).contains(&b.1) => {}
                        (a, b) => {
                            // Only right at the 1.5-radian cut may they disagree.
                            let off = camera::wrap_angle(star.azimuth - slow.yaw).abs();
                            assert!((off - 1.5).abs() < 1e-3, "{star:?}: {a:?} vs {b:?}");
                        }
                    }
                }
                // Stars on the frame, about a fifth of the sky's, are compared.
                assert!(compared > spec.count / 10, "only {compared} stars compared");
            }
        }
    }

    /// Where the sky meets the ground on a canvas, in canvas rows, to a fraction of a pixel:
    /// the centroid of the brightness drop down rows `top..bottom`, over many columns.
    fn boundary(canvas: &[u8], width: usize, (top, bottom): (usize, usize)) -> f64 {
        let luma = |x: usize, y: usize| {
            let i = (y * width + x) * 4;
            0.0722 * f64::from(canvas[i])
                + 0.7152 * f64::from(canvas[i + 1])
                + 0.2126 * f64::from(canvas[i + 2])
        };
        // Per column, the centroid of the drop in brightness from each row to the next: the
        // bright sky meets the dark ground there. A drop between rows y and y + 1 sits at y + 1.
        let (mut moment, mut weight) = (0.0, 0.0);
        for x in (200..width - 200).step_by(7) {
            for y in top..bottom {
                let drop = (luma(x, y) - luma(x, y + 1)).max(0.0);
                moment += (y + 1) as f64 * drop;
                weight += drop;
            }
        }
        moment / weight.max(1e-9)
    }

    /// Renders a sky-only 1080p frame with the horizon at each row of `horizons` and returns
    /// where the drawn sky-to-ground edge sat.
    fn sweep(horizons: impl Iterator<Item = f32>) -> Vec<(f32, f64)> {
        let (w, h) = (1920usize, 1080usize);
        let mut scene = scene_at(4, 30.0, 4);
        scene.terrain_on = false;
        let mut canvas = vec![0u8; w * h * 4];
        let base = View::provisional(30.0);
        let focal = Projector::new(&base, w, h).focal;
        horizons
            .map(|horizon| {
                let pitch = ((horizon - h as f32 * base.horizon_y) / focal).atan();
                scene.fixed_view = Some(View { pitch, ..base });
                scene.render(&mut canvas, w as i32, h as i32, 1).unwrap();
                (horizon, boundary(&canvas, w, (740, 776)))
            })
            .collect()
    }

    #[test]
    fn the_horizon_moves_smoothly_with_the_pitch() {
        // Three pixels in tenths: the drawn edge must follow with no backward steps and no
        // jumps, where whole half-resolution rows made it hold still, then leap two pixels.
        let trace = sweep((0..=30).map(|step| 756.0 + step as f32 * 0.1));
        for pair in trace.windows(2) {
            let ((h0, d0), (h1, d1)) = (pair[0], pair[1]);
            let step = d1 - d0;
            assert!(
                (-0.05..0.5).contains(&step),
                "horizon {h0} -> {h1}: edge {d0:.3} -> {d1:.3}"
            );
        }
        let moved = trace[30].1 - trace[0].1;
        assert!(
            (2.4..3.6).contains(&moved),
            "the edge moved {moved:.3} for 3 px of horizon"
        );
    }

    /// The horizon traced across a sweep of 0.1-pixel steps, sky only: the horizon's row and
    /// where the drawn boundary sat. Run with --ignored --nocapture.
    #[test]
    #[ignore]
    fn horizon_trace_probe() {
        let (w, h) = (1920usize, 1080usize);
        let mut scene = scene_at(4, 30.0, 4);
        scene.terrain_on = false;
        let mut canvas = vec![0u8; w * h * 4];
        let base = View::provisional(30.0);
        let focal = Projector::new(&base, w, h).focal;
        for step in 0..=30 {
            let horizon = 756.0 + step as f32 * 0.1;
            let pitch = ((horizon - h as f32 * base.horizon_y) / focal).atan();
            scene.fixed_view = Some(View { pitch, ..base });
            scene.render(&mut canvas, w as i32, h as i32, 1).unwrap();
            let drawn = boundary(&canvas, w, (740, 776));
            println!("TRACE horizon={horizon:.1} drawn={drawn:.3}");
        }
    }

    #[test]
    fn after_an_ocean_strike_the_eye_follows_the_crest_in_and_waits_for_the_ship() {
        let mut scene = Scene::with_mood(1, &mood::NIGHT);
        // The strike's geometry is set for today's course and sea.
        scene.set_sea(world::TODAY);
        scene.set_threads(1);
        let strike = 12.0;
        scene.inject(Kind::Ocean, Some((75f32.to_radians(), 700.0)), strike);
        let dt = 1.0 / 120.0;
        let (mut tracked, mut checked, mut worst) = (0, 0, (0.0f32, 0.0f32));
        let (mut arrived, mut ended, mut origin) = (None::<f64>, None::<f64>, None);
        let mut roll_peak = (0.0f32, 0.0f64);
        let mut rest_off = None;
        let (mut to_shore, mut then) = (None::<f64>, None);
        for tick in 0..(110 * 120) {
            scene.step(dt);
            let now = scene.time;
            if let Some(watch) = scene.shower.watch {
                origin = Some(watch.origin);
                then = then.or(watch.then);
                if watch.toward.is_some() {
                    to_shore.get_or_insert(now);
                }
                if let Some(a) = watch.arrived {
                    arrived.get_or_insert(a);
                }
            } else if origin.is_some() && ended.is_none() {
                ended = Some(now);
            }
            // The ship's answer, watched or not: its largest roll in the 40 s after the crest.
            if arrived.is_some_and(|a| now - a < 40.0) && scene.ship.roll.abs() > roll_peak.0 {
                roll_peak = (scene.ship.roll.abs(), now);
            }
            if ended.is_some_and(|e| (now - e - 15.0).abs() < dt / 2.0) {
                rest_off = Some(
                    camera::wrap_angle(
                        scene.gaze.yaw - ship::rest_yaw(&scene.terrain.sea.round, now),
                    )
                    .abs(),
                );
            }
            // While the crest is still well out, the eye holds the strike's bearing (the
            // crest crosses the line to the ship there) and pitches down to the crest.
            let (Some(watch), true) = (scene.shower.watch, tick % 12 == 0) else {
                continue;
            };
            if now < strike + 8.0 || watch.arrived.is_some() {
                continue;
            }
            let (x, z) = scene.terrain.sea.ship_position(now);
            let (dx, dz) = ((watch.origin.x - x) as f32, (watch.origin.z - z) as f32);
            let remaining = dx.hypot(dz) - meteors::leading_crest(now - watch.strike);
            if remaining < 150.0 {
                continue;
            }
            let bearing = dx.atan2(dz);
            let crest_el = (-(terrain::CAMERA_HEIGHT + scene.ship.heave)).atan2(remaining);
            let heading = scene.terrain.sea.ship_heading(now) as f32;
            let yaw_off = camera::wrap_angle(heading + scene.gaze.yaw - bearing).abs();
            let pitch_off = (scene.gaze.pitch - crest_el).abs();
            worst = (worst.0.max(yaw_off), worst.1.max(pitch_off));
            checked += 1;
            tracked += usize::from(yaw_off < 0.1 && pitch_off < 0.08);
        }
        eprintln!(
            "WATCH shore {then:?} looked at from {to_shore:?}; tracked {tracked}/{checked}, worst yaw {:.1} pitch {:.1} deg; arrived {arrived:?}, roll peak {:.2} deg at {:.1}, ended {ended:?}, rest off {rest_off:?}",
            worst.0.to_degrees(),
            worst.1.to_degrees(),
            roll_peak.0.to_degrees(),
            roll_peak.1
        );
        assert!(checked >= 30, "{checked}");
        assert!(tracked * 10 >= checked * 9, "{tracked} of {checked}");
        let (arrived, ended) = (arrived.expect("the crest arrived"), ended.expect("ended"));
        // It waits for the ship: past the roll's peak, and some seconds of its decay.
        assert!(
            ended > roll_peak.1 + 2.0,
            "ended {ended} roll peak {}",
            roll_peak.1
        );
        assert!(
            ended > arrived && ended - strike <= 80.5,
            "{arrived} {ended}"
        );
        // In the cove, once the ship has answered, it goes on to the shore where the ring's
        // waves are breaking.
        assert!(then.is_some(), "no shore beyond the ship");
        assert!(
            to_shore.is_some_and(|t| t > arrived && t < ended),
            "shore watched from {to_shore:?}, arrived {arrived}, ended {ended}"
        );
        // Then it looks away, back to rest.
        assert!(rest_off.is_some_and(|off| off < 0.3), "{rest_off:?}");
    }

    #[test]
    fn looking_away_from_the_sun_keeps_the_sky_and_clouds() {
        // Every mood, the eye turned straight away from the sun and a little down, as the
        // crest watch can turn it: the clouds stay finite and the sky keeps its colour.
        for mood in [&mood::NIGHT, &mood::DAWN, &mood::GLOAMING] {
            let (width, height) = (480usize, 270usize);
            let mut scene = Scene::with_mood(1, mood);
            scene.set_threads(2);
            scene.shower.scheduled = false;
            scene.look(mood.sun.azimuth + std::f32::consts::PI, -0.25, 999.0);
            let mut canvas = vec![0u8; width * height * 4];
            for _ in 0..(20 * 120) {
                scene.step(1.0 / 120.0);
            }
            for _ in 0..3 {
                scene
                    .render(&mut canvas, width as i32, height as i32, 1)
                    .unwrap();
            }
            let broken = scene.targets[0]
                .quarter
                .iter()
                .filter(|q| q.iter().any(|v| !v.is_finite()))
                .count();
            // The top rows are sky, whatever the pitch: compare them with the frame below.
            let top = luma_stats(&canvas[..width * 20 * 4]).mean;
            eprintln!("AWAY broken {broken} top luma {top:.3}");
            assert_eq!(broken, 0, "non-finite cloud pixels");
            assert!(top > 0.01, "the sky went black: {top}");
        }
    }

    /// Renders the same moment with the bands cut evenly, then cut skewed, and lists where the
    /// two frames differ: band edges must not change a pixel.
    fn band_cut_diff(rolled: bool) -> Vec<(usize, usize, u8)> {
        let (width, height) = (1920usize, 1080usize);
        let mut scene = Scene::with_mood(1, &mood::GLOAMING);
        scene.set_threads(4);
        scene.roll_on = rolled;
        scene.shower.scheduled = false;
        for _ in 0..(20 * 120) {
            scene.step(1.0 / 120.0);
        }
        let mut canvas = vec![0u8; width * height * 4];
        // Two frames first, so every cloud row is drawn and the buffers exist.
        for _ in 0..2 {
            scene
                .render(&mut canvas, width as i32, height as i32, 1)
                .unwrap();
        }
        let frame = |skew: bool, scene: &mut Scene| {
            for t in &mut scene.targets {
                let n = t.row_cost.len();
                for (y, c) in t.row_cost.iter_mut().enumerate() {
                    *c = if skew && y < n / 3 { 7.0 } else { 1.0 };
                }
                let n = t.turn_cost.len();
                for (y, c) in t.turn_cost.iter_mut().enumerate() {
                    *c = if skew && y > n / 2 { 5.0 } else { 1.0 };
                }
            }
            let mut out = vec![0u8; width * height * 4];
            // Two frames, so both interlace phases are drawn at this same moment.
            for _ in 0..2 {
                for t in &mut scene.targets {
                    let n = t.row_cost.len();
                    for (y, c) in t.row_cost.iter_mut().enumerate() {
                        *c = if skew && y < n / 3 { 7.0 } else { 1.0 };
                    }
                    let n = t.turn_cost.len();
                    for (y, c) in t.turn_cost.iter_mut().enumerate() {
                        *c = if skew && y > n / 2 { 5.0 } else { 1.0 };
                    }
                }
                scene
                    .render(&mut out, width as i32, height as i32, 1)
                    .unwrap();
            }
            out
        };
        let buffers = |scene: &Scene| {
            let t = scene
                .targets
                .iter()
                .max_by_key(|t| t.frames)
                .expect("a target");
            (
                t.terrain_colour.clone(),
                t.terrain_depth.clone(),
                t.fb.width,
                t.quarter.clone(),
                t.fb.pixels.clone(),
                t.quarter_size.0,
            )
        };
        let even = frame(false, &mut scene);
        let (even_colour, even_depth, fb_width, even_quarter, even_half, qw) = buffers(&scene);
        let skewed = frame(true, &mut scene);
        let (skewed_colour, skewed_depth, _, skewed_quarter, skewed_half, _) = buffers(&scene);
        let quarter_rows: Vec<usize> = (0..even_quarter.len() / qw)
            .filter(|&y| even_quarter[y * qw..(y + 1) * qw] != skewed_quarter[y * qw..(y + 1) * qw])
            .collect();
        let half_rows: Vec<usize> = (0..even_half.len() / fb_width)
            .filter(|&y| {
                even_half[y * fb_width..(y + 1) * fb_width]
                    != skewed_half[y * fb_width..(y + 1) * fb_width]
            })
            .collect();
        eprintln!("BANDCUT rolled {rolled} quarter rows {quarter_rows:?}, half rows {half_rows:?}");
        let mut rows: Vec<(usize, usize, usize)> = Vec::new();
        for (i, ((a, b), (c, d))) in even_colour
            .iter()
            .zip(&skewed_colour)
            .zip(even_depth.iter().zip(&skewed_depth))
            .enumerate()
        {
            if a != b || c != d {
                let y = i / fb_width;
                match rows.last_mut() {
                    Some(r) if r.0 == y => {
                        r.1 += usize::from(a != b);
                        r.2 += usize::from(c != d);
                    }
                    _ => rows.push((y, usize::from(a != b), usize::from(c != d))),
                }
            }
        }
        eprintln!("BANDCUT rolled {rolled} terrain rows (half row, colour, depth): {rows:?}");
        let mut diffs = Vec::new();
        for (i, (a, b)) in even.chunks(4).zip(skewed.chunks(4)).enumerate() {
            let d = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
            if d > 0 {
                diffs.push((i % width, i / width, d));
            }
        }
        diffs
    }

    #[test]
    #[ignore]
    fn repeat_probe() {
        let (width, height) = (1920usize, 1080usize);
        for threads in [1usize, 4] {
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            scene.set_threads(threads);
            scene.shower.scheduled = false;
            scene.roll_on = false;
            for _ in 0..(20 * 120) {
                scene.step(1.0 / 120.0);
            }
            let mut canvas = vec![0u8; width * height * 4];
            let mut last: Option<Vec<[f32; 4]>> = None;
            for f in 0..8 {
                scene
                    .render(&mut canvas, width as i32, height as i32, 1)
                    .unwrap();
                let t = scene.targets.iter().max_by_key(|t| t.frames).unwrap();
                let qw = t.quarter_size.0;
                let q = t.quarter.clone();
                if let Some(prev) = &last {
                    let rows: Vec<usize> = (0..q.len() / qw)
                        .filter(|&y| q[y * qw..(y + 1) * qw] != prev[y * qw..(y + 1) * qw])
                        .collect();
                    let horizon = t.frames;
                    if let Some(&y) = rows.first() {
                        let x = (0..qw)
                            .find(|&x| q[y * qw + x] != prev[y * qw + x])
                            .unwrap();
                        let n = (0..qw)
                            .filter(|&x| q[y * qw + x] != prev[y * qw + x])
                            .count();
                        eprintln!(
                            "REPEAT row {y}: {n} px differ, first x {x}: {:?} -> {:?}",
                            prev[y * qw + x],
                            q[y * qw + x]
                        );
                    }
                    eprintln!(
                        "REPEAT threads {threads} frame {f} (target frame {horizon}): quarter rows changed {:?}",
                        &rows[..rows.len().min(12)]
                    );
                }
                last = Some(q);
            }
        }
    }

    /// `cargo test --release --lib cut_sweep_probe -- --ignored --nocapture`: band cuts forced
    /// at random on a four-thread frame, against one thread: which canvas rows differ.
    #[test]
    #[ignore]
    fn cut_sweep_probe() {
        let (width, height) = (960usize, 540usize);
        let rolled = std::env::var_os("SWEEP_ROLL").is_some();
        let run = |threads: usize, pattern: Option<u64>| {
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            scene.set_threads(threads);
            scene.roll_on = rolled;
            scene.shower.scheduled = false;
            let mut canvas = vec![0u8; width * height * 4];
            for tick in 0..521 {
                scene.step(1.0 / 120.0);
                if tick >= 480 {
                    if let Some(seed) = pattern {
                        let mut rng = crate::skyfall::noise::Rng::new(seed * 1000 + tick as u64);
                        for c in scene.level_cost.iter_mut() {
                            *c = rng.range(0.0, 1.0e6);
                        }
                        for t in &mut scene.targets {
                            for c in t.row_cost.iter_mut().chain(t.turn_cost.iter_mut()) {
                                *c = if rng.unit() < 0.01 {
                                    1.0e6
                                } else {
                                    rng.range(0.001, 1.0)
                                };
                            }
                        }
                    }
                    scene
                        .render(&mut canvas, width as i32, height as i32, 1)
                        .unwrap();
                }
            }
            canvas
        };
        let one = run(1, None);
        for pattern in 0..24u64 {
            let four = run(4, Some(pattern));
            let rows: Vec<usize> = (0..height)
                .filter(|&y| {
                    one[y * width * 4..(y + 1) * width * 4]
                        != four[y * width * 4..(y + 1) * width * 4]
                })
                .collect();
            eprintln!(
                "SWEEP rolled {rolled} pattern {pattern}: {} rows differ {:?}",
                rows.len(),
                &rows[..rows.len().min(10)]
            );
        }
    }

    /// `cargo test --release --lib boundary_sweep_probe -- --ignored --nocapture`: band
    /// boundaries placed on each row near where a debug run once differed (turned view, tick
    /// 520, canvas rows 373-374), the half-row cut and then the canvas cut, against one thread.
    #[test]
    #[ignore]
    fn boundary_sweep_probe() {
        let (width, height) = (960usize, 540usize);
        // Costs that put the first boundary at row `at` of `rows`, the rest even.
        let first_cut = |costs: &mut [f32], at: usize| {
            let rows = costs.len();
            let low = (rows - at) as f32 / (3.0 * at as f32);
            for (y, c) in costs.iter_mut().enumerate() {
                *c = if y < at { low } else { 1.0 };
            }
        };
        let run = |threads: usize, cut: Option<(bool, usize)>| {
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            scene.set_threads(threads);
            scene.roll_on = true;
            scene.shower.scheduled = false;
            let mut canvas = vec![0u8; width * height * 4];
            for tick in 0..521 {
                scene.step(1.0 / 120.0);
                if tick >= 480 {
                    if tick == 520
                        && let Some((half, at)) = cut
                    {
                        for t in &mut scene.targets {
                            if half {
                                first_cut(&mut t.row_cost, at);
                            } else {
                                first_cut(&mut t.turn_cost, at);
                            }
                        }
                    }
                    scene
                        .render(&mut canvas, width as i32, height as i32, 1)
                        .unwrap();
                }
            }
            canvas
        };
        let one = run(1, None);
        let mut bad = Vec::new();
        for (half, range) in [(true, 160usize..220), (false, 330..420)] {
            for at in range {
                let four = run(4, Some((half, at)));
                let rows: Vec<usize> = (0..height)
                    .filter(|&y| {
                        one[y * width * 4..(y + 1) * width * 4]
                            != four[y * width * 4..(y + 1) * width * 4]
                    })
                    .collect();
                if !rows.is_empty() {
                    bad.push((half, at, rows));
                }
            }
        }
        eprintln!(
            "BOUNDARY {} cuts differ: {:?}",
            bad.len(),
            &bad[..bad.len().min(8)]
        );
    }

    #[test]
    #[ignore]
    fn buffer_cut_probe() {
        let (width, height) = (960usize, 540usize);
        let run = |threads: usize, cut: Option<usize>| {
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            scene.set_threads(threads);
            scene.roll_on = true;
            scene.shower.scheduled = false;
            let mut canvas = vec![0u8; width * height * 4];
            for tick in 0..521 {
                scene.step(1.0 / 120.0);
                if tick >= 480 {
                    for t in &mut scene.targets {
                        let rows = t.row_cost.len();
                        for (y, c) in t.row_cost.iter_mut().enumerate() {
                            *c = match cut {
                                Some(at) if tick == 520 && y < at => {
                                    (rows - at) as f32 / (3.0 * at as f32)
                                }
                                _ => 1.0,
                            };
                        }
                        for c in t.turn_cost.iter_mut() {
                            *c = 1.0;
                        }
                    }
                    scene
                        .render(&mut canvas, width as i32, height as i32, 1)
                        .unwrap();
                }
            }
            let t = scene.targets.iter().max_by_key(|t| t.frames).unwrap();
            (
                t.terrain_colour.clone(),
                t.terrain_depth.clone(),
                t.fb.pixels.clone(),
                t.quarter.clone(),
                t.fb.width,
                t.quarter_size.0,
                canvas,
            )
        };
        let a = run(1, None);
        let b = run(4, Some(199));
        let rows_u32 = |x: &[u32], y: &[u32], w: usize| -> Vec<(usize, usize)> {
            (0..x.len())
                .filter(|&i| x[i] != y[i])
                .map(|i| (i % w, i / w))
                .take(6)
                .collect()
        };
        let depth: Vec<(usize, usize)> = (0..a.1.len())
            .filter(|&i| a.1[i] != b.1[i])
            .map(|i| (i % a.4, i / a.4))
            .take(6)
            .collect();
        let quarter: Vec<(usize, usize)> = (0..a.3.len())
            .filter(|&i| a.3[i] != b.3[i])
            .map(|i| (i % a.5, i / a.5))
            .take(6)
            .collect();
        let canvas: Vec<(usize, usize)> = (0..a.6.len() / 4)
            .filter(|&i| a.6[i * 4..i * 4 + 4] != b.6[i * 4..i * 4 + 4])
            .map(|i| (i % width, i / width))
            .take(6)
            .collect();
        eprintln!(
            "BUFCUT colour {:?} depth {depth:?} half {:?} quarter {quarter:?} canvas {canvas:?}",
            rows_u32(&a.0, &b.0, a.4),
            rows_u32(&a.2, &b.2, a.4)
        );
        if let Some(&(x, y)) = canvas.first() {
            let i = (y * width + x) * 4;
            eprintln!(
                "BUFCUT canvas px one {:?} four {:?}",
                &a.6[i..i + 4],
                &b.6[i..i + 4]
            );
        }
    }

    /// The same 1080p gloaming moment rendered by fresh scenes, every tick as headless does:
    /// how many distinct frames come out, at one thread and at four.
    #[test]
    #[ignore]
    fn race_probe() {
        for threads in [1usize, 4] {
            let mut frames: Vec<Vec<u8>> = Vec::new();
            for _ in 0..5 {
                let (width, height) = (960usize, 540usize);
                let mut scene = Scene::with_mood(1, &mood::GLOAMING);
                scene.set_threads(threads);
                scene.shower.scheduled = false;
                scene.roll_on = std::env::var_os("RACE_ROLL").is_some();
                scene.terrain_on = std::env::var_os("RACE_NOTERRAIN").is_none();
                let mut canvas = vec![0u8; width * height * 4];
                for _ in 0..(8 * 120) {
                    scene.step(1.0 / 120.0);
                    if std::env::var_os("RACE_ZERO").is_some() {
                        canvas.fill(0);
                    }
                    scene
                        .render(&mut canvas, width as i32, height as i32, 1)
                        .unwrap();
                }
                for (l, level) in scene.terrain.levels.iter().enumerate() {
                    let h = level.read().expect("lock").vertex_hash();
                    eprintln!("RACE level {l} hash {h:016x}");
                }
                let t = &scene.targets[0];
                let mut keys = canvas;
                keys.extend(t.terrain_colour.iter().flat_map(|c| c.to_le_bytes()));
                let canvas_len = width * height * 4;
                let colour_len = t.terrain_colour.len() * 4;
                keys.extend(t.terrain_depth.iter().flat_map(|d| d.to_le_bytes()));
                keys.extend(
                    t.quarter
                        .iter()
                        .flat_map(|q| q.iter().flat_map(|v| v.to_le_bytes())),
                );
                let depth_len = t.terrain_depth.len() * 2;
                if frames.is_empty() {
                    eprintln!(
                        "RACE parts: canvas 0..{canvas_len}, colour ..{}, depth ..{}, quarter ..",
                        canvas_len + colour_len,
                        canvas_len + colour_len + depth_len
                    );
                }
                frames.push(keys);
            }
            let distinct = (0..frames.len())
                .filter(|&i| (0..i).all(|j| frames[j] != frames[i]))
                .count();
            let worst = frames[1..]
                .iter()
                .map(|f| {
                    f.iter()
                        .zip(&frames[0])
                        .map(|(a, b)| a.abs_diff(*b))
                        .max()
                        .unwrap_or(0)
                })
                .max()
                .unwrap_or(0);
            eprintln!("RACE threads {threads}: {distinct} distinct of 5, worst {worst}");
            for f in &frames[1..] {
                let spots: Vec<usize> = f
                    .iter()
                    .zip(&frames[0])
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .map(|(i, _)| i)
                    .step_by(4)
                    .take(16)
                    .collect();
                eprintln!("RACE   at {spots:?}");
            }
        }
    }

    #[test]
    #[ignore]
    fn band_cut_probe() {
        for rolled in [false, true] {
            let diffs = band_cut_diff(rolled);
            let rows: std::collections::BTreeMap<usize, usize> =
                diffs.iter().fold(Default::default(), |mut m, &(_, y, _)| {
                    *m.entry(y).or_default() += 1;
                    m
                });
            eprintln!(
                "BANDCUT rolled {rolled}: {} pixels, max {}, rows {:?}",
                diffs.len(),
                diffs.iter().map(|d| d.2).max().unwrap_or(0),
                rows.iter().take(20).collect::<Vec<_>>()
            );
        }
    }

    /// What the scene lists to draw out to sea with no events: whitecaps should be there.
    #[test]
    #[ignore]
    fn surf_probe() {
        let mut scene = Scene::with_mood(1, &mood::GLOAMING);
        scene.shower.scheduled = false;
        let heading = scene.terrain.sea.ship_heading(0.0) as f32;
        scene.look(heading + 0.44, 0.0, 999.0);
        let mut canvas = vec![0u8; 960 * 540 * 4];
        for _ in 0..(20 * 120) {
            scene.step(1.0 / 120.0);
        }
        scene.render(&mut canvas, 960, 540, 1).unwrap();
        let lines = scene
            .draws
            .iter()
            .filter(|d| matches!(d, Draw::Line(..)))
            .count();
        eprintln!(
            "SURF draws {} lines {lines}, eye {:?}",
            scene.draws.len(),
            scene.shower.splash.eye()
        );
    }

    /// When a strike 350 m nearly dead ahead slams the bow, for dumps: each slam's time after
    /// the strike and strength.
    #[test]
    #[ignore]
    fn slam_probe() {
        let mut scene = Scene::with_mood(1, &mood::GLOAMING);
        scene.inject(Kind::Ocean, Some((40f32.to_radians(), 350.0)), 12.0);
        let mut slams = 0;
        for _ in 0..(90 * 120) {
            scene.step(1.0 / 120.0);
            if scene.ship.slams != slams {
                slams = scene.ship.slams;
                eprintln!(
                    "SLAMAT {:.2} s after the strike: {:?}",
                    scene.time - 12.0,
                    scene.ship.slam
                );
            }
        }
    }

    /// How much of the sky above the horizon solid terrain hides, at rest and out to sea, at
    /// half resolution (what the cloud and sky work could skip behind a silhouette).
    #[test]
    #[ignore]
    fn silhouette_probe() {
        for (name, yaw) in [("rest", -50.0f32), ("sea", 25.0)] {
            let (width, height) = (1920usize, 1080usize);
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            scene.set_threads(4);
            scene.shower.scheduled = false;
            let heading = scene.terrain.sea.ship_heading(0.0) as f32;
            scene.look(heading + yaw.to_radians(), 0.017, 999.0);
            let mut canvas = vec![0u8; width * height * 4];
            for _ in 0..(20 * 120) {
                scene.step(1.0 / 120.0);
            }
            for _ in 0..2 {
                scene
                    .render(&mut canvas, width as i32, height as i32, 1)
                    .unwrap();
            }
            let view = scene.view();
            let t = &scene.targets[0];
            let (fw, fh) = (t.fb.width, t.fb.height);
            let horizon = Projector::new(&view, width, height)
                .shifted(t.margin.0 as f32, t.margin.1 as f32)
                .scaled(2.0)
                .horizon;
            let sky_rows = (horizon.max(0.0) as usize).min(fh);
            let (mut sky, mut hidden, mut low_band, mut low_hidden) = (0usize, 0usize, 0, 0);
            for y in 0..sky_rows {
                // The low cloud layer shows up to about 10 degrees: the costliest rows.
                let low = (horizon - y as f32)
                    / Projector::new(&view, width, height).scaled(2.0).focal
                    < 0.17;
                for x in 0..fw {
                    let solid = t.terrain_colour[y * fw + x] >> 24 == 255;
                    sky += 1;
                    hidden += usize::from(solid);
                    if low {
                        low_band += 1;
                        low_hidden += usize::from(solid);
                    }
                }
            }
            eprintln!(
                "SILHOUETTE {name}: {:.1}% of sky pixels hidden ({hidden}/{sky}); low-layer band {:.1}% hidden",
                100.0 * hidden as f32 / sky.max(1) as f32,
                100.0 * low_hidden as f32 / low_band.max(1) as f32
            );
        }
    }

    /// The black sky after an ocean strike's watch: sky luma and the view and ship, per second
    /// around its onset, rendering every tick as the headless run does.
    #[test]
    #[ignore]
    fn black_sky_probe() {
        let (width, height) = (480usize, 270usize);
        let mut scene = Scene::with_mood(1, &mood::GLOAMING);
        scene.set_threads(4);
        scene.inject(Kind::Ocean, Some((75f32.to_radians(), 700.0)), 12.0);
        let mut canvas = vec![0u8; width * height * 4];
        for tick in 0..(56 * 120) {
            scene.step(1.0 / 120.0);
            scene
                .render(&mut canvas, width as i32, height as i32, 1)
                .unwrap();
            if tick % 60 == 0 && scene.time > 44.0 {
                let top = luma_stats(&canvas[..width * 20 * 4]).mean;
                let view = scene.view();
                eprintln!(
                    "BLACK t={:.1} top-luma {top:.3} yaw {:.3} pitch {:.3} roll {:.4} heave {:.2} gaze ({:.3},{:.3}) targets {} quarter-nan {}",
                    scene.time,
                    view.yaw,
                    view.pitch,
                    view.roll,
                    scene.ship.heave,
                    scene.gaze.yaw,
                    scene.gaze.pitch,
                    scene.targets.len(),
                    scene.targets[0]
                        .quarter
                        .iter()
                        .filter(|q| q.iter().any(|v| !v.is_finite()))
                        .count()
                );
            }
        }
    }

    #[test]
    fn a_cove_strikes_ring_breaks_on_cliff_and_beach_while_the_eye_watches() {
        // A coast strike in the cove's north-east, between the north cliffs and the east
        // beaches: its ring, watched to the shore, breaks on both.
        let mut scene = Scene::with_mood(1, &mood::NIGHT);
        // The strike's geometry is set for today's course and sea.
        scene.set_sea(world::TODAY);
        scene.set_threads(1);
        let strike = 12.0;
        let rest = ship::rest_azimuth(strike - meteors::APPROACH);
        scene.inject(Kind::Coast, Some((50f32.to_radians() - rest, 1.0)), strike);
        let dt = 1.0 / 120.0;
        let (mut toward, mut arrived, mut ended, mut first_break) = (None, None, None, None);
        for _ in 0..(180 * 120) {
            scene.step(dt);
            let now = scene.time;
            match scene.shower.watch {
                Some(w) => {
                    toward = toward.or(w.toward);
                    arrived = arrived.or(w.arrived);
                }
                None if toward.is_some() && ended.is_none() => ended = Some(now),
                None => {}
            }
            if first_break.is_none() && scene.shower.surf.breaks > 0 {
                first_break = Some(now);
            }
        }
        let surf = &scene.shower.surf;
        eprintln!(
            "COAST toward {toward:?} arrived {arrived:?} first break {first_break:?} ended {ended:?} breaks {} (cliff {}, beach {})",
            surf.breaks, surf.cliff_breaks, surf.beach_breaks
        );
        // Each of the strike's two rings breaks once at each place along the shore, at most;
        // on the cliffs and on the beaches both.
        assert!((1..=128).contains(&surf.breaks), "{} breaks", surf.breaks);
        assert!(
            surf.cliff_breaks >= 1 && surf.beach_breaks >= 1,
            "cliff {} beach {}",
            surf.cliff_breaks,
            surf.beach_breaks
        );
        let shore = toward.expect("the watch looked to the shore");
        let (x, z) = scene.terrain.sea.ship_position(strike);
        let off = (shore.x - x).hypot(shore.z - z);
        assert!((600.0..1600.0).contains(&off), "shore {off} m off");
        let (arrived, broke, ended) = (
            arrived.expect("the crest reached the shore"),
            first_break.expect("the ring broke on the shore"),
            ended.expect("the watch ended"),
        );
        // In the cove the ring reaches the shore within a minute, breaks as the crest arrives,
        // and the eye lingers on it, within the cap.
        assert!(broke - strike < 60.0, "broke {broke}");
        assert!(
            (broke - arrived).abs() < 10.0,
            "broke {broke} arrived {arrived}"
        );
        assert!(
            ended > arrived + 5.0 && ended - strike <= 150.5,
            "{arrived} {ended}"
        );
    }

    #[test]
    fn virga_shows_under_the_low_clouds() {
        // Gloaming frames with and without virga, the eye on several bearings: some show it,
        // faintly, low over the horizon.
        let (width, height) = (960usize, 540usize);
        let mut shown = 0;
        for (i, yaw) in [-0.9f32, -0.3, 0.3, 0.9, 1.6].into_iter().enumerate() {
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            scene.set_threads(2);
            scene.shower.scheduled = false;
            let heading = scene.terrain.sea.ship_heading(0.0) as f32;
            scene.look(heading + yaw, 0.02, 999.0);
            for _ in 0..(20 * 120) {
                scene.step(1.0 / 120.0);
            }
            // Cloud rows are interlaced: three frames each so every row is drawn either way.
            let mut on = vec![0u8; width * height * 4];
            for _ in 0..3 {
                scene
                    .render(&mut on, width as i32, height as i32, 1)
                    .unwrap();
            }
            let quarter_on = scene.targets[0].quarter.clone();
            scene.virga_on = false;
            let mut off = vec![0u8; width * height * 4];
            for _ in 0..3 {
                scene
                    .render(&mut off, width as i32, height as i32, 1)
                    .unwrap();
            }
            let alpha = quarter_on
                .iter()
                .zip(&scene.targets[0].quarter)
                .map(|(a, b)| (a[3] - b[3]).abs())
                .fold(0.0f32, f32::max);
            eprintln!("VIRGASCENE {i}: largest quarter alpha change {alpha:.3}");
            let (mut changed, mut most) = (0usize, 0u8);
            for (a, b) in on.chunks(4).zip(off.chunks(4)) {
                let d = (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
                most = most.max(d);
                changed += usize::from(d > 2);
            }
            eprintln!("VIRGASCENE {i} yaw {yaw}: changed {changed}, max {most}");
            shown += usize::from(changed > 200);
            // Faint: it covers no more than 18% of the sky behind it. (Measured on the cloud
            // buffer: a frame's largest pixel change here includes a few levels of band noise.)
            assert!(alpha <= 0.181, "yaw {yaw}: virga covers {alpha}");
        }
        assert!(shown >= 2, "virga showed on {shown} of 5 bearings");
    }

    #[test]
    fn an_ocean_strikes_ring_waves_show_on_the_sea() {
        // The same gloaming frame ten seconds after a strike 400 m out towards the cliffs,
        // rings drawn and not
        // (the ship rides them either way): pixels in the sea must change, and by enough to see.
        let (width, height) = (960usize, 540usize);
        let mut scene = Scene::with_mood(1, &mood::GLOAMING);
        // The strike's geometry is set for today's course and sea.
        scene.set_sea(world::TODAY);
        scene.set_threads(2);
        scene.inject(Kind::Ocean, Some((0f32.to_radians(), 400.0)), 12.0);
        for _ in 0..(22 * 120) {
            scene.step(1.0 / 120.0);
        }
        let mut on = vec![0u8; width * height * 4];
        scene
            .render(&mut on, width as i32, height as i32, 1)
            .unwrap();
        scene.shower.rings_drawn = false;
        let mut off = vec![0u8; width * height * 4];
        scene
            .render(&mut off, width as i32, height as i32, 1)
            .unwrap();
        let (mut changed, mut most) = (0usize, 0u8);
        for (a, b) in on.chunks(4).zip(off.chunks(4)) {
            let d = (0..3).map(|i| a[i].abs_diff(b[i])).max().unwrap_or(0);
            most = most.max(d);
            changed += usize::from(d > 3);
        }
        let share = changed as f32 / (width * height) as f32;
        eprintln!(
            "RINGVIS changed {changed} ({:.2}%), max diff {most}",
            share * 100.0
        );
        assert!(
            share > RING_SHOWS.0 && most >= RING_SHOWS.1,
            "{share} {most}"
        );
    }

    /// How much of the frame, and by how many levels of 255 at most, a ring must change: set
    /// between the 1.1% that crest lines over unfilled sea change and the 2.2% that shaded
    /// ring faces change (measured in the cove, M5.6).
    const RING_SHOWS: (f32, u8) = (0.015, 40);

    /// `cargo test --release --lib open_sea_share_probe -- --ignored --nocapture`: over four
    /// seeds of 15 minutes each with the shower running, the share of time the view's centre
    /// looks out on open sea (no land within 20 km along it), and the share in which the
    /// whole frame does (no land along any of seven bearings across the field of view).
    #[test]
    #[ignore]
    fn open_sea_share_probe() {
        let half_fov = (960.0f32 / 1371.0).atan();
        let sees_land = |scene: &Scene, azimuth: f32| {
            let (x, z) = scene.terrain.sea.ship_position(scene.time);
            let (s, c) = azimuth.sin_cos();
            (2..=200).any(|k| {
                let d = f64::from(k) * 100.0;
                let (px, pz) = (x + f64::from(s) * d, z + f64::from(c) * d);
                scene.terrain.ground_at(px, pz)[1] >= 0.5
            })
        };
        let (mut centre, mut whole, mut samples) = (0usize, 0usize, 0usize);
        for seed in 1..=4u64 {
            let mut scene = Scene::with_mood(seed, &mood::GLOAMING);
            for tick in 0..(15 * 60 * 30) {
                scene.step(1.0 / 30.0);
                if tick % 15 != 0 {
                    continue;
                }
                let yaw = scene.view().yaw;
                samples += 1;
                centre += usize::from(!sees_land(&scene, yaw));
                whole += usize::from(
                    (0..7).all(|i| !sees_land(&scene, yaw + half_fov * (i as f32 / 3.0 - 1.0))),
                );
            }
        }
        eprintln!(
            "OPEN SEA: centre {:.1}% of the time, whole frame {:.1}% ({samples} samples)",
            100.0 * centre as f64 / samples as f64,
            100.0 * whole as f64 / samples as f64
        );
    }

    /// The luma (Y') of the pixels an ocean strike's drops and splats change, 1 s and 3 s after
    /// it, from frames with them drawn and not: a dim grey, still seen. They were 53-55% (at
    /// the gloaming cap), as near-white blue blocks; now about 31-34%. `DROP_CROP=dir` writes
    /// crops round the splash.
    #[test]
    fn spray_blocks_are_a_dim_grey_and_still_seen() {
        let (width, height) = (1920usize, 1080usize);
        for (label, after) in [("1 s", 1.0), ("3 s", 3.0)] {
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            // The strike's geometry is set for today's course and sea.
            scene.set_sea(world::TODAY);
            scene.set_threads(4);
            scene.inject(Kind::Ocean, Some((0.0, 450.0)), 12.0);
            for _ in 0..((12.0 + after) * 120.0) as usize {
                scene.step(1.0 / 120.0);
            }
            let mut on = vec![0u8; width * height * 4];
            scene
                .render(&mut on, width as i32, height as i32, 1)
                .unwrap();
            scene.shower.splash.blocks_drawn = false;
            let mut off = vec![0u8; width * height * 4];
            scene
                .render(&mut off, width as i32, height as i32, 1)
                .unwrap();
            let luma = |p: &[u8]| {
                (0.2126 * f32::from(p[2]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[0]))
                    / 255.0
            };
            let (mut n, mut sum, mut most) = (0usize, 0.0f32, 0.0f32);
            let (mut x0, mut y0, mut x1, mut y1) = (width, height, 0, 0);
            for (i, (a, b)) in on.chunks(4).zip(off.chunks(4)).enumerate() {
                if (0..3).any(|c| a[c].abs_diff(b[c]) > 2) {
                    let y = luma(a);
                    n += 1;
                    sum += y;
                    most = most.max(y);
                    let (x, row) = (i % width, i / width);
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(row), x1.max(x), y1.max(row));
                }
            }
            eprintln!(
                "DROPS {label}: {n} pixels, luma mean {:.1}% max {:.1}%, box {x0},{y0}..{x1},{y1}",
                100.0 * sum / n.max(1) as f32,
                100.0 * most
            );
            let mean = sum / n.max(1) as f32;
            assert!(n > 2000, "{label}: only {n} drop pixels");
            assert!((0.2..0.4).contains(&mean), "{label}: drop luma {mean}");
            if let Ok(dir) = std::env::var("DROP_CROP") {
                let (w, h) = ((x1 + 1).saturating_sub(x0), (y1 + 1).saturating_sub(y0));
                let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                for y in y0..y0 + h {
                    for x in x0..x0 + w {
                        let p = &on[(y * width + x) * 4..(y * width + x) * 4 + 4];
                        ppm.extend_from_slice(&[p[2], p[1], p[0]]);
                    }
                }
                std::fs::write(format!("{dir}/drops-{}.ppm", after as u32), ppm).unwrap();
            }
        }
    }

    /// The moon reel's sky over the reference place.
    fn moon_reel_start() -> f64 {
        crate::celestial::time::parse_iso8601(heavens::MOON_REEL_TIME).expect("a valid time")
    }

    /// Whether the moon's glade shows on the frame: strong enough to see, the moon's bearing
    /// within 30 degrees of the view's centre, and its mirror point near the frame. That
    /// stands as far below the horizon as the moon is above it. Past the frame's lower edge,
    /// about 9 degrees down at rest, the glade fades by the tilt it takes to reach the edge.
    fn glade_on_screen(scene: &Scene) -> bool {
        let Some(moon) = scene.heavens.moon() else {
            return false;
        };
        let Some(g) = glade(Some(moon), scene.mood, scene.glade_clear.unwrap_or(1.0)) else {
            return false;
        };
        let off = camera::wrap_angle(moon.azimuth - scene.view().yaw).abs();
        let past = (moon.tan_el.atan() - 0.16).max(0.0) / 2.0 / terrain::GLADE_SPREAD;
        off < 30f32.to_radians() && g.strength * (-past * past).exp() >= 0.1
    }

    #[test]
    fn the_glade_follows_the_real_moon_by_phase_height_and_cloud() {
        let moon = |el: f32, lit: f32| heavens::MoonSky {
            azimuth: 0.8,
            tan_el: el.to_radians().tan(),
            illuminated: lit,
            limb: [1.0, 0.0],
        };
        let strength = |el: f32, lit: f32, clear: f32| {
            glade(Some(moon(el, lit)), &NIGHT, clear).map_or(0.0, |g| g.strength)
        };
        // Toward the moon, at full strength when full, high enough and clear.
        let full = glade(Some(moon(10.0, 1.0)), &NIGHT, 1.0).expect("a full moon's glade");
        assert!((full.strength - GLADE_BRIGHT).abs() < 1e-6, "{full:?}");
        assert!(
            (full.light[0].atan2(full.light[2]) - 0.8).abs() < 1e-5,
            "{full:?}"
        );
        assert!(
            (full.light[1].asin().to_degrees() - 10.0).abs() < 1e-3,
            "{full:?}"
        );
        // By the square of the lit share, and by the light the clouds let through.
        assert!((strength(10.0, 0.5, 1.0) - 0.25 * GLADE_BRIGHT).abs() < 1e-6);
        assert!((strength(10.0, 1.0, 0.3) - 0.3 * GLADE_BRIGHT).abs() < 1e-6);
        // Fading in as the moon clears the horizon.
        assert_eq!(strength(-0.5, 1.0, 1.0), 0.0);
        let rising = strength(1.5, 1.0, 1.0);
        assert!(
            rising > 0.2 * GLADE_BRIGHT && rising < 0.8 * GLADE_BRIGHT,
            "{rising}"
        );
        // None with no moon, a new moon, or a sky that hides it.
        assert!(glade(None, &NIGHT, 1.0).is_none());
        assert!(glade(Some(moon(10.0, 0.0)), &NIGHT, 1.0).is_none());
        assert!(glade(Some(moon(10.0, 1.0)), &NIGHT, 0.0).is_none());
        // Only at night; dawn and gloaming keep the sun's glint, and night has none.
        for mood in [&mood::DAWN, &mood::GLOAMING] {
            assert!(
                glade(Some(moon(10.0, 1.0)), mood, 1.0).is_none(),
                "{}",
                mood.name
            );
            assert_eq!(sun_glint(mood), mood.glint, "{}", mood.name);
        }
        assert_eq!(sun_glint(&NIGHT), 0.0);
    }

    #[test]
    fn the_glade_follows_a_passing_cloud_over_two_seconds() {
        let mut scene = Scene::with_mood(4, &NIGHT);
        scene.set_sky(heavens::REFERENCE.0, moon_reel_start());
        // The reel's cleared sky lets all the moon's light through.
        scene.showcase = true;
        assert!((scene.moon_clear(0.0) - 1.0).abs() < 1e-6);
        // From dark, two seconds later it has come most of the way: 1 - 1/e.
        scene.glade_clear = Some(0.0);
        for _ in 0..60 {
            scene.step(1.0 / 30.0);
        }
        let clear = scene.glade_clear.expect("followed");
        assert!((clear - (1.0 - (-1.0f32).exp())).abs() < 0.02, "{clear}");
    }

    #[test]
    fn the_glade_lights_the_sea_under_the_moon_within_the_night_caps() {
        let (w, h) = (960usize, 540usize);
        let mut scene = Scene::with_mood(4, &NIGHT);
        scene.shower.scheduled = false;
        scene.set_sky(heavens::REFERENCE.0, moon_reel_start());
        scene.step(5.0);
        let moon = scene.heavens.moon().expect("up");
        let view = View {
            yaw: moon.azimuth,
            pitch: 0.0,
            ..View::provisional(0.0)
        };
        scene.fixed_view = Some(view);
        let render = |scene: &mut Scene| {
            let mut canvas = vec![0u8; w * h * 4];
            scene.render(&mut canvas, w as i32, h as i32, 1).unwrap();
            canvas
        };
        let lit = render(&mut scene);
        let clear = scene.glade_clear;
        scene.glade_clear = Some(0.0);
        let dark = render(&mut scene);
        scene.glade_clear = clear;
        let luma = |c: &[u8], x: usize, y: usize| {
            let i = (y * w + x) * 4;
            (0.2126 * f32::from(c[i + 2]) + 0.7152 * f32::from(c[i + 1]) + 0.0722 * f32::from(c[i]))
                / 255.0
        };
        let horizon = (h as f32 * view.horizon_y) as usize;
        let block = |x0: usize, x1: usize| {
            let (mut sum, mut most, mut n) = (0.0f32, 0.0f32, 0usize);
            for y in horizon + 2..h {
                for x in x0..x1 {
                    sum += luma(&lit, x, y) - luma(&dark, x, y);
                    if lit[(y * w + x) * 4..][..3] != dark[(y * w + x) * 4..][..3] {
                        most = most.max(luma(&lit, x, y));
                    }
                    n += 1;
                }
            }
            (sum / n as f32, most)
        };
        let (under, brightest) = block(w / 2 - 40, w / 2 + 40);
        let (aside, _) = block(0, 120);
        eprintln!("GLADE under {under:.4} aside {aside:.4} brightest {brightest:.3}");
        // Seen under the moon, not off to the side, and fainter than the moon itself
        // (measured: a third of a point over the block, brightest 23%).
        assert!(under > 0.002, "under the moon {under}");
        assert!(aside.abs() < under / 10.0, "aside {aside} under {under}");
        assert!(brightest <= 0.30, "{brightest}");
        // Nothing above the horizon changes, and the frame keeps the night's caps.
        assert_eq!(lit[..(horizon - 2) * w * 4], dark[..(horizon - 2) * w * 4]);
        let stats = luma_stats(&lit);
        assert!(stats.peak <= 0.35 && stats.max <= 0.50, "{stats:?}");
    }

    #[test]
    fn the_moon_reel_shows_the_glade_without_turning_the_eye() {
        let mut reel = Scene::with_mood(4, &NIGHT);
        reel.moon_reel();
        let mut plain = Scene::with_mood(4, &NIGHT);
        let (mut shown, mut first) = (0usize, None);
        let frames = 120 * 30;
        for i in 0..frames {
            reel.step(1.0 / 30.0);
            plain.step(1.0 / 30.0);
            // The eye goes where it would under any sky.
            assert_eq!(reel.view(), plain.view(), "at {}", reel.time);
            if glade_on_screen(&reel) {
                shown += 1;
                first.get_or_insert(i);
            }
        }
        let share = shown as f32 / frames as f32;
        eprintln!("MOONREEL glade on screen {share:.3}, first at frame {first:?}");
        assert!(first.is_some_and(|f| f < 10 * 30), "first {first:?}");
        assert!(share > 0.1, "{share}");
    }

    /// `cargo test --release --lib sun_share_probe -- --ignored --nocapture`: on the first
    /// eight gloaming runs that face the low sun, ten minutes each, meteors off, the share of
    /// time the sun is on screen on each run's own sea and course and on today's.
    #[test]
    #[ignore]
    fn sun_share_probe() {
        let seeds: Vec<u64> = (1..)
            .filter(|&s| facing(s, &mood::GLOAMING, false).is_some())
            .take(8)
            .collect();
        let (mut own, mut today) = (0.0, 0.0);
        for &seed in &seeds {
            let share = |pin: bool| {
                let mut scene = Scene::with_mood(seed, &mood::GLOAMING);
                scene.shower.scheduled = false;
                scene.shower.kings_scheduled = false;
                if pin {
                    scene.set_sea(world::TODAY);
                }
                sun_on_screen(&mut scene, 600.0).0
            };
            let (a, b) = (share(false), share(true));
            eprintln!("SUNSHARE seed {seed}: own sea {a:.3}, today's {b:.3}");
            own += a;
            today += b;
        }
        let n = seeds.len() as f64;
        eprintln!(
            "SUNSHARE mean: own sea {:.3}, today's {:.3}",
            own / n,
            today / n
        );
    }

    /// `cargo test --release --lib glade_share_probe -- --ignored --nocapture`: over a lunar
    /// month of nights from the reference, Sydney and Melbourne, at 22:00, midnight and 02:00
    /// local (11:00, 13:00 and 15:00 UTC), seeds 1 to 4, five minutes each: the share of
    /// night frames with the glade on screen, and of those with the moon up.
    #[test]
    #[ignore]
    fn glade_share_probe() {
        let places = [
            ("Sydney", heavens::REFERENCE.0),
            (
                "Melbourne",
                crate::celestial::Observer {
                    latitude: -37.81,
                    longitude: 144.96,
                },
            ),
        ];
        let base = crate::celestial::time::parse_iso8601(heavens::REFERENCE.1).expect("valid");
        for (name, observer) in places {
            let (mut frames, mut up, mut shown) = (0usize, 0usize, 0usize);
            let mut nights_shown = 0usize;
            for night in 0..30 {
                let mut any = false;
                for hours in [-2.0f64, 0.0, 2.0] {
                    for seed in 1..=4 {
                        let mut scene = Scene::with_mood(seed, &NIGHT);
                        scene.shower.scheduled = false;
                        scene.set_sky(
                            observer,
                            base + f64::from(night) * 86_400.0 + hours * 3600.0,
                        );
                        for _ in 0..(300 * 5) {
                            scene.step(0.2);
                            frames += 1;
                            up += usize::from(scene.heavens.moon().is_some_and(|m| m.tan_el > 0.0));
                            if glade_on_screen(&scene) {
                                shown += 1;
                                any = true;
                            }
                        }
                    }
                }
                nights_shown += usize::from(any);
            }
            eprintln!(
                "SHARE {name}: glade on screen {:.3} of night frames, {:.3} of moon-up frames; on {nights_shown} of 30 nights",
                shown as f32 / frames as f32,
                shown as f32 / up.max(1) as f32
            );
        }
    }

    #[test]
    fn on_every_runs_course_the_eye_rests_on_its_world_bearing_and_the_shower_rides_along() {
        // A run sailing clockwise, the other way from today's.
        let seed = (0u64..)
            .find(|&s| world::Sea::for_run(s).round.sense < 0.0)
            .expect("a clockwise run");
        let mut scene = Scene::with_mood(seed, &mood::GLOAMING);
        scene.shower.scheduled = false;
        scene.shower.kings_scheduled = false;
        assert_eq!(scene.shower.sea, scene.sea());
        assert_eq!(scene.ship.sea, scene.sea());
        assert_eq!(scene.shower.splash.wind, scene.sea().wind);
        // Every second from 10 s on, all the way round a quarter of its round.
        let mut worst = 0.0f32;
        for k in 0..(200 * 30) {
            scene.step(1.0 / 30.0);
            if k >= 300 && k % 30 == 0 {
                let off = camera::wrap_angle(scene.view().yaw - world::rest_azimuth(scene.time));
                worst = worst.max(off.abs());
            }
        }
        assert!(worst < 0.2, "{} off the rest", worst.to_degrees());
    }

    #[test]
    fn the_hull_rides_every_runs_sea_sanely_and_more_as_the_wind_freshens() {
        // Measured (ship_motion_probe): today 1.9 deg roll, calm runs 1.3-1.6, fresh 6-8.
        let largest = |sea: world::Sea| {
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            scene.shower.scheduled = false;
            scene.set_sea(sea);
            let (mut roll, mut pitch, mut heave) = (0.0f32, 0.0f32, 0.0f32);
            for _ in 0..(90 * 30) {
                scene.step(1.0 / 30.0);
                roll = roll.max(scene.ship.roll.abs());
                pitch = pitch.max(scene.ship.pitch.abs());
                heave = heave.max(scene.ship.heave.abs());
            }
            (roll.to_degrees(), pitch.to_degrees(), heave)
        };
        let calm = [0u64, 47].map(|s| largest(world::Sea::for_run(s)));
        let fresh = [22u64, 41, 3].map(|s| largest(world::Sea::for_run(s)));
        eprintln!("HULL calm {calm:?} fresh {fresh:?}");
        for (roll, pitch, heave) in calm.iter().chain(&fresh) {
            assert!(
                *roll < 10.0 && *pitch < 6.0 && *heave < 4.0,
                "{roll} {pitch} {heave}"
            );
        }
        let most = |runs: &[(f32, f32, f32)]| runs.iter().map(|r| r.0 + r.1).fold(0.0f32, f32::max);
        let least =
            |runs: &[(f32, f32, f32)]| runs.iter().map(|r| r.0 + r.1).fold(f32::MAX, f32::min);
        assert!(
            least(&fresh) > 2.0 * most(&calm),
            "calm {calm:?} fresh {fresh:?}"
        );
    }

    /// A gloaming scene on run `seed`'s sea in a fresh breeze, meteors off, with a king wave
    /// from the south passing the ship at 5 s, or none.
    fn king_scene(seed: u64, king: bool) -> Scene {
        let mut scene = Scene::with_mood(seed, &mood::GLOAMING);
        scene.shower.scheduled = false;
        scene.shower.kings_scheduled = false;
        let sea = world::Sea::for_run(seed).with_wind(20f32.to_radians(), 9.0);
        scene.set_sea(sea);
        if king {
            scene.shower.kings.send(&sea, 0.0, 200f32.to_radians(), 5.0);
        }
        scene
    }

    #[test]
    fn a_king_wave_lifts_the_ship_as_it_passes_and_breaks_tall_on_cliff_and_beach() {
        for seed in [1u64, 3] {
            let (mut with, mut without) = (king_scene(seed, true), king_scene(seed, false));
            let (mut lift, mut roll, mut highest_spray) = (0.0f32, 0.0f32, 0.0f32);
            for k in 0..(90 * 30) {
                with.step(1.0 / 30.0);
                without.step(1.0 / 30.0);
                // Round the pass: the hull rides higher than on the same sea without it.
                if (3.0..9.0).contains(&with.time) {
                    lift = lift.max(with.ship.heave - without.ship.heave);
                }
                roll = roll.max(with.ship.roll.abs());
                if k % 10 == 0 {
                    highest_spray = highest_spray.max(with.shower.splash.highest());
                }
            }
            let surf = &with.shower.surf;
            eprintln!(
                "KINGWAVE seed {seed}: lift {lift:.2} m, roll {:.2} deg, {} breaks ({} cliff, {} beach), spray up {highest_spray:.0} m",
                roll.to_degrees(),
                surf.king_breaks,
                surf.king_cliff_breaks,
                surf.king_breaks - surf.king_cliff_breaks
            );
            assert!(lift > 1.5, "seed {seed}: lift {lift}");
            assert!(
                surf.king_cliff_breaks >= 1 && surf.king_breaks > surf.king_cliff_breaks,
                "seed {seed}: {} of {} on cliffs",
                surf.king_cliff_breaks,
                surf.king_breaks
            );
            assert!(
                roll.to_degrees() < 10.0,
                "seed {seed}: roll {}",
                roll.to_degrees()
            );
            assert!(
                surf.king_breaks >= 10,
                "seed {seed}: {} breaks",
                surf.king_breaks
            );
            // Tall: storm spray at a cliff, 150-200 m (measured 180-184), held at 190 m.
            assert!(
                (150.0..=200.0).contains(&highest_spray),
                "seed {seed}: spray {highest_spray}"
            );
            // Without it: no king breaks at all.
            assert_eq!(without.shower.surf.king_breaks, 0);
        }
    }

    #[test]
    fn an_ocean_strike_still_rings_and_breaks_while_a_king_wave_runs() {
        let mut scene = king_scene(1, true);
        // Today's course, where the strike test's geometry holds; the king wave on top.
        scene.set_sea(world::Sea {
            king_every: f32::INFINITY,
            ..world::TODAY.with_wind(20f32.to_radians(), 9.0)
        });
        let sea = scene.sea();
        scene
            .shower
            .kings
            .send(&sea, 0.0, 200f32.to_radians(), 12.0);
        scene.inject(Kind::Ocean, Some((0.0, 400.0)), 10.0);
        let (mut rings, mut kings_with_rings) = (0usize, 0usize);
        for _ in 0..(80 * 30) {
            scene.step(1.0 / 30.0);
            let r = scene.shower.rings.iter().flatten().count();
            rings = rings.max(r);
            if r > 0 && scene.shower.kings.iter().count() > 0 {
                kings_with_rings += 1;
            }
        }
        let surf = &scene.shower.surf;
        eprintln!(
            "KINGRING rings {rings}, steps with both {kings_with_rings}, ring breaks {}, king breaks {}",
            surf.breaks, surf.king_breaks
        );
        assert!(
            rings >= 1 && kings_with_rings > 30,
            "{rings} {kings_with_rings}"
        );
        assert!(
            surf.breaks >= 1 && surf.king_breaks >= 10,
            "{} {}",
            surf.breaks,
            surf.king_breaks
        );
    }

    #[test]
    fn a_king_wave_shows_on_the_water_and_keeps_the_caps() {
        let (w, h) = (960usize, 540usize);
        let mut scene = king_scene(3, true);
        for _ in 0..(6 * 30) {
            scene.step(1.0 / 30.0);
        }
        // Looking along its way, just past the ship.
        scene.fixed_view = Some(View {
            yaw: 20f32.to_radians(),
            pitch: -0.02,
            ..View::provisional(0.0)
        });
        let render = |scene: &mut Scene| {
            let mut canvas = vec![0u8; w * h * 4];
            scene.render(&mut canvas, w as i32, h as i32, 1).unwrap();
            canvas
        };
        let on = render(&mut scene);
        // The same moment with the wave hidden from the drawing only: the hull and the spray
        // are as they were, so what changes is the water and the crest's line.
        let waves = scene.shower.kings.waves;
        scene.shower.kings.waves = [None; king::MAX_KINGS];
        let off = render(&mut scene);
        scene.shower.kings.waves = waves;
        let horizon = (h as f32 * View::provisional(0.0).horizon_y) as usize;
        let changed = |rows: std::ops::Range<usize>| {
            rows.flat_map(|y| (0..w).map(move |x| (y * w + x) * 4))
                .filter(|&i| on[i..i + 3] != off[i..i + 3])
                .count()
        };
        // The sky well above the land (whose outline moves with the hull's heave).
        let (sea, sky) = (changed(horizon + 4..h), changed(0..h / 5));
        let stats = luma_stats(&on);
        eprintln!("KINGVIS sea pixels changed {sea}, sky {sky}, {stats:?}");
        // Measured: the water's lift and fill change 33 thousand pixels here; the crest's line,
        // just past the bow and below the frame, none.
        assert!(sea > w * 20, "{sea}");
        assert_eq!(sky, 0);
        assert!(stats.peak <= 0.55 && stats.max <= 0.55, "{stats:?}");
    }

    #[test]
    fn the_sea_reel_lifts_the_ship_then_breaks_in_view_without_turning_the_eye() {
        for seed in [1u64, 3] {
            let mut scene = Scene::with_mood(seed, &mood::GLOAMING);
            scene.sea_reel();
            let (mut heave, mut worst_off, mut highest) = (0.0f32, 0.0f32, 0.0f32);
            let mut in_view: Option<f64> = None;
            for _ in 0..(60 * 30) {
                let before = scene.shower.surf.king_breaks;
                scene.step(1.0 / 30.0);
                let view = scene.view();
                if scene.time < 8.0 {
                    heave = heave.max(scene.ship.heave);
                }
                worst_off = worst_off
                    .max(camera::wrap_angle(view.yaw - world::rest_azimuth(scene.time)).abs());
                highest = highest.max(view.pitch);
                if scene.shower.surf.king_breaks > before && in_view.is_none() {
                    let (sx, sz) = scene.sea().ship_position(scene.time);
                    if scene.shower.surf.surges(scene.time).any(|p| {
                        let bearing = ((p.x - sx) as f32).atan2((p.z - sz) as f32);
                        camera::wrap_angle(bearing - view.yaw).abs() < 0.55
                    }) {
                        in_view = Some(scene.time);
                    }
                }
            }
            eprintln!(
                "SEAREEL seed {seed}: heave {heave:.2} m by 8 s, eye at most {:.1} deg off its rest and {:.1} up, first break in view {in_view:?}",
                worst_off.to_degrees(),
                highest.to_degrees()
            );
            assert!(heave > 2.0, "seed {seed}: {heave}");
            assert!(
                worst_off < 0.25 && highest < 0.2,
                "seed {seed}: {worst_off} {highest}"
            );
            assert!(
                in_view.is_some_and(|t| t < 45.0),
                "seed {seed}: {in_view:?}"
            );
        }
    }

    /// `cargo test --release --lib king_hit_timing_probe -- --ignored --nocapture`: for seed 4
    /// at night, a king wave from 200 degrees passing the ship at each delay listed: how many of
    /// its breaks fall in the first 5 s, and when the first and last do.
    #[test]
    #[ignore]
    fn king_hit_timing_probe() {
        for delay in [-75.0, -70.0, -65.0, -60.0, -55.0, -50.0, -45.0, -40.0] {
            let mut scene = Scene::with_mood(4, &mood::NIGHT);
            scene.shower.scheduled = false;
            scene.shower.kings_scheduled = false;
            let sea = scene.sea();
            scene
                .shower
                .kings
                .send_set(&sea, 0.0, 200f32.to_radians(), delay, 2);
            let (mut first, mut last) = (None, 0.0);
            for _ in 0..(5 * 30) {
                let before = scene.shower.surf.king_breaks;
                scene.step(1.0 / 30.0);
                if scene.shower.surf.king_breaks > before {
                    first.get_or_insert(scene.time);
                    last = scene.time;
                }
            }
            eprintln!(
                "HITTIME delay {delay}: {} breaks in 5 s, first {first:?}, last {last:.1}",
                scene.shower.surf.king_breaks
            );
        }
    }

    /// `cargo test --release --lib sea_reel_aim_probe -- --ignored --nocapture`: what the sea
    /// reel's aim picks per seed.
    #[test]
    #[ignore]
    fn sea_reel_aim_probe() {
        for seed in 1..=4u64 {
            let sea =
                world::Sea::for_run(seed).with_wind(SEA_REEL_WIND.0.to_radians(), SEA_REEL_WIND.1);
            let (from, delay) = sea_reel_aim(&sea, 0.0);
            eprintln!(
                "AIM seed {seed}: from {:.0} deg, crest passes the ship at {delay:.1} s; rest at the hit {:.0} deg",
                from.to_degrees(),
                world::rest_azimuth(SEA_REEL_HIT).to_degrees()
            );
        }
    }

    /// `cargo test --release --lib sea_reel_probe -- --ignored --nocapture`: the sea reel's
    /// king wave: the hull's motion as it passes, and its breaks on the shore (time, bearing
    /// from the ship, cliff share, height, and whether in view), for seeds 1 to 3.
    #[test]
    #[ignore]
    fn sea_reel_probe() {
        for seed in 1..=3u64 {
            let mut scene = Scene::with_mood(seed, &mood::GLOAMING);
            scene.shower.scheduled = false;
            scene.sea_reel();
            let (mut roll, mut heave, mut breaks) = ((0.0f32, 0.0), (0.0f32, 0.0), 0u32);
            let mut first_view: Option<f64> = None;
            let mut seen = 0u32;
            for _ in 0..(120 * 30) {
                let before = scene.shower.surf.king_breaks;
                scene.step(1.0 / 30.0);
                if scene.ship.roll.abs() > roll.0 {
                    roll = (scene.ship.roll.abs(), scene.time);
                }
                if scene.ship.heave.abs() > heave.0 {
                    heave = (scene.ship.heave.abs(), scene.time);
                }
                let broke = scene.shower.surf.king_breaks - before;
                if broke > 0 {
                    breaks += broke;
                    // Where the newest surge is, against the view.
                    let view = scene.view();
                    let (sx, sz) = scene.sea().ship_position(scene.time);
                    for shore in scene.shower.surf.surges(scene.time) {
                        let bearing = ((shore.x - sx) as f32).atan2((shore.z - sz) as f32);
                        if camera::wrap_angle(bearing - view.yaw).abs() < 0.55 {
                            seen += 1;
                            first_view.get_or_insert(scene.time);
                        }
                    }
                }
            }
            let king = scene.shower.kings.iter().next().copied();
            eprintln!(
                "SEAREEL seed {seed}: roll peak {:.2} deg at {:.1} s, heave peak {:.2} m at {:.1} s; {breaks} king breaks, {seen} in view, first in view at {first_view:?}; wave {king:?}",
                roll.0.to_degrees(),
                roll.1,
                heave.0,
                heave.1
            );
        }
    }

    /// `cargo test --release --lib ship_motion_probe -- --ignored --nocapture`: the hull's
    /// largest roll, pitch and heave over two minutes, meteors off, on today's sea and on the
    /// sheet's twelve runs from calm to fresh.
    #[test]
    #[ignore]
    fn ship_motion_probe() {
        let mut runs: Vec<(String, world::Sea)> = vec![("today".into(), world::TODAY)];
        for seed in [0u64, 47, 5, 15, 35, 14, 1, 21, 33, 22, 41, 3] {
            runs.push((format!("seed {seed}"), world::Sea::for_run(seed)));
        }
        for (name, sea) in runs {
            let mut scene = Scene::with_mood(1, &mood::GLOAMING);
            scene.shower.scheduled = false;
            scene.set_sea(sea);
            let (mut roll, mut pitch, mut heave) = (0.0f32, 0.0f32, 0.0f32);
            for _ in 0..(120 * 30) {
                scene.step(1.0 / 30.0);
                roll = roll.max(scene.ship.roll.abs());
                pitch = pitch.max(scene.ship.pitch.abs());
                heave = heave.max(scene.ship.heave.abs());
            }
            eprintln!(
                "MOTION {name}: wind {:.1} m/s: roll {:.2} deg, pitch {:.2} deg, heave {:.2} m",
                sea.strength,
                roll.to_degrees(),
                pitch.to_degrees(),
                heave
            );
        }
    }

    /// `cargo test --release --lib glade_probe -- --ignored --nocapture`: the moon reel's
    /// moon, the clouds in front of it, the glade's strength and the eye's bearing, every 5 s
    /// for two minutes, on seeds 1 to 4.
    #[test]
    #[ignore]
    fn glade_probe() {
        let start = crate::celestial::time::parse_iso8601(heavens::MOON_REEL_TIME).expect("valid");
        for seed in 1..=4 {
            let mut scene = Scene::with_mood(seed, &NIGHT);
            scene.set_sky(heavens::REFERENCE.0, start);
            for tick in 0..(120 * 30) {
                scene.step(1.0 / 30.0);
                if tick % 150 == 149 {
                    let m = scene.heavens.moon().expect("up");
                    let clear = scene.glade_clear.unwrap_or(f32::NAN);
                    let g = glade(Some(m), scene.mood, clear).map_or(0.0, |g| g.strength);
                    eprintln!(
                        "GLADE seed {seed} t {:.0}: moon az {:.1} el {:.1} lit {:.3} clear {clear:.3} strength {g:.3} eye yaw {:.1} pitch {:.1}",
                        scene.time,
                        m.azimuth.to_degrees(),
                        m.tan_el.atan().to_degrees(),
                        m.illuminated,
                        scene.view().yaw.to_degrees(),
                        scene.view().pitch.to_degrees()
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "probe"]
    fn reel_rest_probe() {
        let mut scene = Scene::with_mood(1, &NIGHT);
        scene.showcase();
        let mut line = String::new();
        for i in 0..(50 * 30) {
            scene.step(1.0 / 30.0);
            if i % 15 == 0 {
                let off = camera::wrap_angle(
                    scene.gaze.yaw - ship::rest_yaw(&scene.terrain.sea.round, scene.time),
                );
                line += &format!(
                    " {:.1}:{:.0}/{:.0}",
                    scene.time,
                    off.to_degrees(),
                    scene.gaze.pitch.to_degrees()
                );
            }
        }
        eprintln!("REELREST{line}");
    }

    /// Pixels the frame's lines and streaks leave darker (by 2 levels or more in a channel)
    /// than the frame without them: drawn onto the bare frame, seen everywhere.
    fn darkened_by_lines(scene: &mut Scene, base: &mut [u8], with: &mut [u8], w: usize) -> usize {
        let h = base.len() / (w * 4);
        scene.draw_filter = Some(|_| false);
        scene.render(base, w as i32, h as i32, 1).unwrap();
        let lines: Vec<Draw> = scene
            .drawn_all
            .iter()
            .copied()
            .filter(|d| matches!(d, Draw::Line(..) | Draw::Streak(..)))
            .collect();
        with.copy_from_slice(base);
        meteors::draw(
            &lines,
            &mut Band {
                pixels: with,
                width: w,
                first_row: 0,
                rows: h,
            },
            &|_, _, _| true,
            scene.mood.object_cap,
        );
        base.chunks_exact(4)
            .zip(with.chunks_exact(4))
            .filter(|(b, o)| (0..3).any(|i| b[i].saturating_sub(o[i]) >= 2))
            .count()
    }

    #[test]
    fn an_ocean_strikes_rings_glints_and_wake_never_draw_darker_than_the_water() {
        // The reel's ocean strikes land at 40, 110 and 118 s (its meteors start after the
        // 20 s sky opening). Before the glint, wake and ring crests were drawn lighten-only,
        // their faint parts drew dark over the water. What lines still darken here are the
        // surf's whitecaps and shore foam: the bounds sit between the two, as measured.
        let (w, h) = (960usize, 540usize);
        let (mut base, mut with) = (vec![0u8; w * h * 4], vec![0u8; w * h * 4]);
        let mut scene = Scene::with_mood(1, &mood::GLOAMING);
        scene.showcase();
        // The first strike's approach: the glint's 16 dashes (the only streaks level and at
        // one depth) are drawn lighten-only from 37 s.
        while scene.time < 38.0 {
            scene.step(1.0 / 30.0);
        }
        darkened_by_lines(&mut scene, &mut base, &mut with, w);
        let dashes = scene
            .drawn_all
            .iter()
            .filter(|d| matches!(d, Draw::Streak(a, b) if a.y == b.y && a.depth == b.depth))
            .count();
        assert_eq!(dashes, 16, "the glint's dashes as streaks");
        // Its last 0.4 s, close in: the glint's dashes under the meteor and the pressure wake.
        // The lines' darkening summed over the frames: measured 3494 lighten-only, 6690 when
        // both were plain lines (the dark dashes were the glint's; far out it never darkened).
        while scene.time < 39.59 {
            scene.step(1.0 / 30.0);
        }
        let mut wake = 0;
        while scene.time < 39.98 {
            wake += darkened_by_lines(&mut scene, &mut base, &mut with, w);
            scene.step(1.0 / 30.0);
        }
        eprintln!("WAKEDARK {wake}");
        assert!(wake < 5000, "{wake} pixels darker under the glint and wake");
        // The double strike's rings spread wide: measured 173-476 a frame lighten-only,
        // 8812-13158 when the crests were plain lines.
        let mut most = 0;
        for t in [96.0, 100.0, 104.0, 108.0, 112.0] {
            while scene.time < t {
                scene.step(1.0 / 30.0);
            }
            let darker = darkened_by_lines(&mut scene, &mut base, &mut with, w);
            eprintln!("RINGDARK t {t}: {darker}");
            most = most.max(darker);
        }
        assert!(most < 2000, "{most} pixels darker than the water");
    }

    #[test]
    #[ignore = "probe"]
    fn approach_probe() {
        let (w, h) = (960usize, 540usize);
        let (mut base, mut with) = (vec![0u8; w * h * 4], vec![0u8; w * h * 4]);
        let mood = std::env::var("PROBE_MOOD").unwrap_or_else(|_| "gloaming".into());
        let place = std::env::var("PROBE_PLACE").unwrap_or_else(|_| "0,450".into());
        let (az, dist) = place.split_once(',').unwrap();
        let (az, dist): (f32, f32) = (az.parse().unwrap(), dist.parse().unwrap());
        let mut scene = Scene::with_mood(1, mood::by_name(&mood).unwrap());
        // PROBE_REEL=t: the reel's strike at t s (40, 110 or 118) instead of an injected one
        // (12 s).
        let reel: Option<f64> = std::env::var("PROBE_REEL").ok().map(|t| t.parse().unwrap());
        let strike = reel.unwrap_or(12.0);
        let reel = reel.is_some();
        if reel {
            scene.showcase();
        } else {
            scene.inject(Kind::Ocean, Some((az.to_radians(), dist)), strike);
        }
        let mut line = String::new();
        while scene.time < strike + 0.5 {
            scene.step(1.0 / 30.0);
            if scene.time >= strike - 11.0 {
                let darker = darkened_by_lines(&mut scene, &mut base, &mut with, w);
                // The glint's dashes: the only streaks level and at one depth.
                let dashes = scene
                    .drawn_all
                    .iter()
                    .filter(|d| matches!(d, Draw::Streak(a, b) if a.y == b.y && a.depth == b.depth))
                    .count();
                let squares = scene
                    .drawn_all
                    .iter()
                    .filter(|d| matches!(d, Draw::Square { .. }))
                    .count();
                let events = scene.shower.events().count();
                line += &format!(
                    " {:.2}:{darker}/{dashes}/sq{squares}/ev{events}",
                    scene.time
                );
            }
        }
        eprintln!("APPROACH {mood} {place} strike {strike}:{line}");
    }

    /// What each kind of draw darkens over the reel's ocean strikes (40, 110 and 118 s), in each
    /// mood: the frame is rendered bare, then each kind of the frame's own list is drawn onto a
    /// copy of it (seen everywhere: the scenery's hiding is left out), and the pixels left
    /// darker (by 2 levels or more in a channel) are counted, with their mean and worst.
    /// `PROBE_EVERY` is the step between frames looked at (s, default 1).
    #[test]
    #[ignore = "probe"]
    fn darkening_probe() {
        fn none(_: &Draw) -> bool {
            false
        }
        type Picker = (&'static str, fn(&Draw) -> bool);
        let kinds: [Picker; 6] = [
            ("line", |d| matches!(d, Draw::Line(..))),
            ("streak", |d| matches!(d, Draw::Streak(..))),
            ("square", |d| matches!(d, Draw::Square { .. })),
            ("tri", |d| matches!(d, Draw::Tri { .. })),
            ("puff", |d| matches!(d, Draw::Puff { .. })),
            ("glow", |d| matches!(d, Draw::Glow { .. })),
        ];
        let plain = std::env::var_os("PROBE_PLAIN").is_some();
        let end = if plain { 300.0 } else { 125.0 };
        let every: f64 = std::env::var("PROBE_EVERY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0);
        let (w, h) = (1920usize, 1080usize);
        let mut base = vec![0u8; w * h * 4];
        let mut with = base.clone();
        let mut list = Vec::new();
        for (name, mood) in [
            ("night", &NIGHT),
            ("dawn", &mood::DAWN),
            ("gloaming", &mood::GLOAMING),
        ] {
            let mut scene = Scene::with_mood(1, mood);
            if !plain {
                scene.showcase();
            }
            scene.draw_filter = Some(none);
            // Per kind: pixels darkened, their levels summed, the worst; and per window.
            let mut totals = [(0usize, 0u64, 0u8); 6];
            let mut by_window = [[0usize; 6]; 4];
            let mut t = 8.0;
            while t <= end {
                while scene.time < t {
                    scene.step(1.0 / 30.0);
                }
                scene.render(&mut base, w as i32, h as i32, 1).unwrap();
                list.clone_from(&scene.drawn_all);
                for (k, (_, keep)) in kinds.iter().enumerate() {
                    let mine: Vec<Draw> = list.iter().copied().filter(keep).collect();
                    with.copy_from_slice(&base);
                    meteors::draw(
                        &mine,
                        &mut Band {
                            pixels: &mut with,
                            width: w,
                            first_row: 0,
                            rows: h,
                        },
                        &|_, _, _| true,
                        mood.object_cap,
                    );
                    let mut n = 0;
                    for (b, o) in base.chunks_exact(4).zip(with.chunks_exact(4)) {
                        let d = (0..3).map(|i| b[i].saturating_sub(o[i])).max().unwrap();
                        if d >= 2 {
                            n += 1;
                            totals[k].1 += u64::from(d);
                            totals[k].2 = totals[k].2.max(d);
                        }
                    }
                    totals[k].0 += n;
                    if k == 0 && n > 0 && std::env::var_os("PROBE_VERBOSE").is_some() {
                        eprintln!("LINEDARK {name} t {t}: {n}");
                    }
                    let window = match t {
                        t if t < 40.0 => 0,
                        t if t < 80.0 => 1,
                        t if t < 110.0 => 2,
                        _ => 3,
                    };
                    by_window[window][k] += n;
                }
                t += every;
            }
            let report: Vec<String> = kinds
                .iter()
                .zip(totals)
                .map(|((kind, _), (n, sum, worst))| {
                    format!(
                        "{kind}={n}px mean {:.1} worst {worst}",
                        sum as f64 / n.max(1) as f64
                    )
                })
                .collect();
            eprintln!(
                "DARKEN {name}: {} | by window <40 / 40-80 / 80-110 / 110+ (line,streak,square,tri,puff,glow): {by_window:?}",
                report.join(" ")
            );
        }
    }

    /// Writes the reel's frames at `PROBE_TIMES` (s, comma separated) in each of
    /// `PROBE_MOODS` (night, dawn, gloaming) to `PROBE_SHEET_DIR/<mood>-<t>.ppm`, at 1920x1080.
    #[test]
    #[ignore = "probe"]
    fn reel_sheet_probe() {
        let dir = std::env::var("PROBE_SHEET_DIR").expect("PROBE_SHEET_DIR");
        let times: Vec<f64> = std::env::var("PROBE_TIMES")
            .expect("PROBE_TIMES")
            .split(',')
            .map(|t| t.parse().expect("a time"))
            .collect();
        let moods = std::env::var("PROBE_MOODS").unwrap_or_else(|_| "gloaming".into());
        let (w, h) = (1920usize, 1080usize);
        let mut canvas = vec![0u8; w * h * 4];
        for name in moods.split(',') {
            let mut scene = Scene::with_mood(1, mood::by_name(name).unwrap());
            scene.showcase();
            for &t in &times {
                while scene.time < t {
                    scene.step(1.0 / 30.0);
                }
                // Two renders bring the clouds' interlace up to this time.
                scene.render(&mut canvas, w as i32, h as i32, 1).unwrap();
                scene.render(&mut canvas, w as i32, h as i32, 1).unwrap();
                let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
                for px in canvas.chunks_exact(4) {
                    out.extend_from_slice(&[px[2], px[1], px[0]]);
                }
                std::fs::write(format!("{dir}/{name}-{t}.ppm"), out).unwrap();
            }
        }
    }

    #[test]
    fn the_reel_opens_on_the_cross_and_the_moon_under_a_clear_sky() {
        let mut scene = Scene::with_mood(1, &NIGHT);
        scene.showcase();
        let catalogue = scene.heavens.catalogue();
        let acrux = (0..catalogue.len())
            .find(|&i| crate::celestial::stars::star(i).hr == ACRUX_HR)
            .expect("in the table");
        let on_frame = |scene: &Scene, azimuth: f32, tan_el: f32| {
            Projector::new(&scene.view(), 1920, 1080)
                .project(azimuth, tan_el)
                .is_some_and(|(x, y)| (40.0..1880.0).contains(&x) && (40.0..1000.0).contains(&y))
        };
        // From the first frame to the end of the hold, both in view, and no cloud.
        for _ in 0..(14 * 30) {
            scene.step(1.0 / 30.0);
            let star = scene.heavens.catalogue()[acrux];
            let moon = scene.heavens.moon().expect("the moon is up");
            assert!(
                on_frame(&scene, star.azimuth, star.tan_el),
                "Acrux at {}",
                scene.time
            );
            assert!(
                on_frame(&scene, moon.azimuth, moon.tan_el),
                "moon at {}",
                scene.time
            );
            assert_eq!(scene.cover_shift(scene.time), -clouds::MAX_COVER_SHIFT);
            // The meteor reel waits: only burn-ups while the eye is on the sky.
            assert!(
                scene.shower.events().all(|e| e.kind == Kind::BurnUp),
                "a notable meteor at {}",
                scene.time
            );
        }
        // Then the clouds come back and the eye goes home.
        for _ in 0..(26 * 30) {
            scene.step(1.0 / 30.0);
        }
        assert_eq!(scene.cover_shift(scene.time), 0.0);
        let rest = ship::rest_yaw(&scene.terrain.sea.round, scene.time);
        assert!(
            camera::wrap_angle(scene.gaze.yaw - rest).abs() < 0.5,
            "{}",
            scene.gaze.yaw
        );
        // Without the reel, no clearing.
        let plain = Scene::with_mood(1, &NIGHT);
        assert_eq!(plain.cover_shift(1.0), 0.0);
    }

    #[test]
    fn most_dawn_and_gloaming_coves_face_the_low_sun_wherever_and_whenever() {
        // Three runs in four, at a bearing over the coastal plain; never at night.
        for mood in [&mood::DAWN, &mood::GLOAMING] {
            let facing_runs = (0..400u64)
                .filter_map(|seed| facing(seed, mood, false))
                .inspect(|&b| {
                    let d = b.to_degrees();
                    assert!((FACING_BEARING.0..=FACING_BEARING.1).contains(&d), "{d}");
                })
                .count();
            assert!((270..=330).contains(&facing_runs), "{facing_runs}");
        }
        assert!((0..400u64).all(|seed| facing(seed, &NIGHT, false).is_none()));
        assert!((0..50u64).all(|seed| facing(seed, &NIGHT, true).is_none()));
        // Sydney and Melbourne (the live place), through the year: the turned cove puts
        // the setting or rising sun at the run's bearing; a free run keeps the compass.
        let places = [
            crate::celestial::Observer {
                latitude: -33.87,
                longitude: 151.21,
            },
            crate::celestial::Observer {
                latitude: -37.81,
                longitude: 144.96,
            },
        ];
        for observer in places {
            for date in [
                "2026-12-18T13:00:00Z",
                "2027-03-20T13:00:00Z",
                "2027-06-21T13:00:00Z",
            ] {
                let start = crate::celestial::time::parse_iso8601(date).expect("valid");
                for mood in [&mood::DAWN, &mood::GLOAMING] {
                    let target = 88f32.to_radians();
                    let mut heavens = heavens::Heavens::new(1, observer, start);
                    face_sun(&mut heavens, mood, Some(target), 0.0);
                    let sun = real_sun(&heavens, mood).azimuth;
                    assert!(
                        camera::wrap_angle(sun - target).abs() < 1e-4,
                        "{date} {sun}"
                    );
                    let mut free = heavens::Heavens::new(1, observer, start);
                    face_sun(&mut free, mood, None, 0.0);
                    assert_eq!(free.cove_turn(), 0.0);
                }
            }
        }
    }

    /// The share of `secs` the sun's disc is on a 1920 x 1080 frame, stepping `scene` at 30 Hz,
    /// and when it first is.
    fn sun_on_screen(scene: &mut Scene, secs: f64) -> (f64, Option<f64>) {
        let sun = scene.sun();
        let (mut shown, mut samples, mut first) = (0, 0, None);
        for k in 0..(secs * 30.0) as usize {
            scene.step(1.0 / 30.0);
            if k % 6 != 0 {
                continue;
            }
            samples += 1;
            let p = Projector::new(&scene.view(), 1920, 1080);
            let r = p.focal * sun.radius.tan();
            if p.project(sun.azimuth, sun.elevation.tan())
                .is_some_and(|(x, y)| x > -r && x < 1920.0 + r && y > -r && y < 1080.0 + r)
            {
                shown += 1;
                first = first.or(Some(scene.time));
            }
        }
        (f64::from(shown) / f64::from(samples), first)
    }

    #[test]
    fn the_eyes_own_swing_brings_the_low_sun_into_view_now_and_then() {
        // A facing cove: the sun drifts in and out, a good share of the time but not always.
        let seed = (1..)
            .find(|&s| facing(s, &mood::GLOAMING, false).is_some())
            .unwrap();
        let mut scene = Scene::with_mood(seed, &mood::GLOAMING);
        let (share, _) = sun_on_screen(&mut scene, 600.0);
        assert!((0.12..=0.40).contains(&share), "facing {share}");
        // A free cove at the reference sunset (south-west): the eye rests on the land, away.
        let free = (1..)
            .find(|&s| facing(s, &mood::GLOAMING, false).is_none())
            .unwrap();
        let mut scene = Scene::with_mood(free, &mood::GLOAMING);
        // The swing alone: meteor events turn the eye where they like, and which come depends
        // on the run's course and sea.
        scene.shower.scheduled = false;
        let (share, _) = sun_on_screen(&mut scene, 300.0);
        assert!(share < 0.05, "free {share}");
        // The sun reel: out of view at first, in on the swing within half a minute.
        let mut reel = Scene::plain(1, &mood::GLOAMING, facing(1, &mood::GLOAMING, true));
        let (share, first) = sun_on_screen(&mut reel, 120.0);
        let first = first.expect("the sun comes into view");
        assert!(
            (5.0..30.0).contains(&first) && share > 0.3,
            "{first} {share}"
        );
    }

    #[test]
    fn the_showcase_plays_its_reel_then_hands_over_to_the_shower() {
        let mut scene = Scene::with_mood(1, &mood::GLOAMING);
        // The reel's events are set for today's course and sea, as `Scene::showcase` plays it.
        scene.set_sea(world::TODAY);
        scene.shower.showcase(0.0);
        let dt = 1.0 / 30.0;
        let (mut seen, mut struck) = (Vec::new(), Vec::new());
        let mut before: Vec<meteors::Event> = Vec::new();
        for _ in 0..(150 * 30) {
            scene.step(dt);
            let now = scene.time;
            for event in scene.shower.events() {
                if event.kind != Kind::BurnUp && !before.contains(event) {
                    seen.push((event.kind, event.start, event.strike));
                }
            }
            before = scene.shower.events().copied().collect();
            for (kind, at) in scene.shower.strikes.into_iter().flatten() {
                struck.push((kind, now, at));
            }
        }
        eprintln!("SHOWCASE seen {seen:?}");
        let near = |kind: Kind, strike: f64| {
            seen.iter()
                .any(|&(k, _, s)| k == kind && (s - strike).abs() < 0.6)
        };
        assert!(
            seen.iter()
                .any(|&(k, start, _)| k == Kind::LowGrazer && (start - 5.0).abs() < 0.5),
            "{seen:?}"
        );
        for (kind, strike) in [
            (Kind::Ocean, 20.0),
            (Kind::Coast, 50.0),
            (Kind::Mountain, 70.0),
            (Kind::Ocean, 90.0),
            (Kind::Ocean, 98.0),
            (Kind::Skip, 19.0),
            (Kind::Breakup, 27.0),
        ] {
            assert!(near(kind, strike), "no {kind:?} at {strike}: {seen:?}");
        }
        // The coast strike breaks on the north cliffs.
        let coast = struck
            .iter()
            .find(|s| s.0 == Kind::Coast)
            .expect("the coast strike")
            .2;
        let bearing = world::azimuth(coast.x, coast.z).to_degrees();
        assert!(
            !(25.0..=330.0).contains(&bearing.rem_euclid(360.0)),
            "coast at {bearing}"
        );
        // Nothing else notable during the reel; the shower's own after it.
        let others = |range: std::ops::Range<f64>| {
            seen.iter()
                .filter(|&&(_, start, strike)| {
                    range.contains(&start)
                        && ![5.0 + 8.0, 19.0, 20.0, 27.0, 50.0, 70.0, 90.0, 98.0]
                            .iter()
                            .any(|&s| (strike - s).abs() < 0.6)
                })
                .count()
        };
        assert_eq!(others(0.0..100.0), 0, "{seen:?}");
        assert!(
            others(112.0..150.0) >= 1,
            "the shower never took over: {seen:?}"
        );
    }

    #[test]
    fn render_rejects_a_short_canvas() {
        let mut scene = Scene::new(1);
        let mut canvas = vec![0u8; 10];
        assert!(scene.render(&mut canvas, 4, 4, 1).is_err());
        assert!(scene.render(&mut canvas, 0, 4, 1).is_err());
    }
}
