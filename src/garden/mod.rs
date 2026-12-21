//! walled-garden: a hillside clearing in the Dandenongs under the real sky, in the weather
//! happening there now, becoming a ruined village of faerie stones. V0 clears the ground: the
//! bare, misty clearing among the mountain ash, the old broken wall (until V1's village), the
//! sky lit by the real sun and moon at the station, the floating lights, the hoppers and wisps,
//! fog, shafts and bloom, the camera drifting round at eye height, and the clock. One finishing
//! pass grades the frame and dithers it with blue noise as it is doubled onto the canvas.

pub mod bloom;
pub mod camera;
pub mod clock;
pub mod clouds;
pub mod config;
pub mod creatures;
pub mod finish;
pub mod flora;
pub mod fog;
pub mod framelog;
pub mod gaze;
pub mod heavens;
pub mod json;
pub mod lights;
pub mod pool;
pub mod rain;
pub mod render;
pub mod scene;
pub mod shafts;
pub mod sky;
pub mod weather;
pub mod wind;

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use anyhow::{Result, bail};

use crate::{
    options::Options,
    skyfall::{
        palette::cap_luma,
        profile::{Profile, STAGES, Stage, ms},
        vector::Band,
    },
};
use camera::Drift;
use config::{Config, Flags, Station};
use flora::Flora;
use render::{Buffers, Skyline, View};
use scene::{Ground, Wall};
use weather::{Forced, Observation, Reading, Refresher, Source, Weather};
use wind::Wind;

pub const NAME: &str = "walled-garden";

pub struct Garden {
    seed: u64,
    time: f64,
    config: Config,
    observation: Observation,
    source: Source,
    weather: Weather,
    refresher: Option<Refresher>,
    profile: Option<Profile>,
    /// `GARDEN_FRAME_CSV`: every frame's times, for finding what the slow ones are.
    frame_log: Option<framelog::FrameLog>,
    precompute: Duration,
    /// The last render's own work, ms.
    last_frame_ms: f32,
    ground: Ground,
    drift: Drift,
    skyline: Skyline,
    wall: Wall,
    flora: Flora,
    lights: lights::Lights,
    creatures: creatures::Creatures,
    /// The faerie fog, the light shafts through it and the bloom round what glows.
    fog: fog::Fog,
    shafts: shafts::Shafts,
    bloom: bloom::Bloom,
    /// The finish's grade (the identity until V2 grades the scene), and a deep row for each
    /// of its chunks.
    grade: finish::Grade,
    deep: Vec<[u16; 4]>,
    /// The creatures' share of the profiled frames, milliseconds in all.
    creatures_ms: f64,
    /// The time in those three over the frames profiled, for the report: fog, shafts, bloom;
    /// and how many frames.
    atmosphere_ms: [f64; 4],
    atmosphere_frames: u32,
    /// Frames the atmosphere has been worked out for: its passes alternate rows.
    atmosphere_tick: u64,
    clouds: clouds::Sky,
    heavens: heavens::Heavens,
    /// The eye's slow looks up at the night sky.
    gaze: gaze::Gaze,
    /// The threads that draw each frame, 1..=4 shares.
    pool: pool::Pool,
    buffers: Buffers,
    /// The instant the garden starts at, Unix seconds. Headless, or with `GARDEN_TIME`, the
    /// garden's time runs on from it; live, it follows the system clock.
    start: f64,
    from_start: bool,
    /// `GARDEN_AT=seconds`: how far round its loop the camera starts, for dumps.
    camera_offset: f64,
    /// `GARDEN_WEATHER`: weather forced for dumps.
    forced_weather: Option<Forced>,
    /// The local time zone's offset from UTC at the start, seconds east.
    utc_offset: i64,
}

/// The overrides `--station`, `--cloud-station` and `--clock` gave.
pub fn flags(options: &Options) -> Flags {
    Flags {
        station: options.station.clone(),
        cloud_station: options.cloud_station.clone(),
        clock: options.clock.clone(),
        constellations: options.constellations.clone(),
    }
}

/// The garden's seed: `--seed`, else one drawn from the station's built-in coordinates, so the
/// same place always looks the same.
pub fn seed(options: &Options, station: &Station) -> u64 {
    options
        .seed
        .unwrap_or_else(|| location_seed(station.lat, station.lon))
}

/// A seed from a place, to a ten-thousandth of a degree (about 10 m).
pub fn location_seed(lat: f64, lon: f64) -> u64 {
    let micro = |degrees: f64| (degrees * 10_000.0).round() as i64 as u64;
    let mut rng = crate::skyfall::noise::Rng::new(micro(lat).rotate_left(32) ^ micro(lon));
    rng.next_u64()
}

/// `GARDEN_AT=seconds`: a development hook starting the camera that many seconds round its
/// loop, so a dump shows a chosen view. Unset or unreadable, it starts at the loop's start.
fn camera_offset_from_env() -> f64 {
    let Some(text) = std::env::var_os("GARDEN_AT") else {
        return 0.0;
    };
    let text = text.to_string_lossy();
    match text.trim().parse::<f64>() {
        Ok(seconds) if seconds.is_finite() => seconds,
        _ => {
            eprintln!("walled-garden: GARDEN_AT {text:?} is not a number of seconds; ignored");
            0.0
        }
    }
}

/// `GARDEN_LOOK=elevation,azimuth,until`: a development hook raising the eye from the start
/// to `elevation` degrees up (at most 55) and the compass `azimuth` in degrees, held until
/// `until` seconds and then eased back down, so a dump shows the sky through the gap.
fn look_from_env() -> Option<(f32, f32, f64)> {
    let text = std::env::var_os("GARDEN_LOOK")?;
    let text = text.to_string_lossy();
    let parts: Vec<f64> = text
        .split(',')
        .filter_map(|part| part.trim().parse().ok())
        .filter(|v: &f64| v.is_finite())
        .collect();
    if let &[elevation, azimuth, until] = &parts[..] {
        Some((elevation as f32, azimuth as f32, until))
    } else {
        eprintln!("walled-garden: GARDEN_LOOK {text:?} wants elevation,azimuth,until; ignored");
        None
    }
}

/// An observation as a reading, with anything GARDEN_WEATHER forces put in.
fn reading_of(observation: &Observation, held: Reading, forced: Option<&Forced>) -> Reading {
    let mut reading = Reading::from_observation(observation, held);
    if let Some(forced) = forced {
        forced.apply(&mut reading);
    }
    reading
}

fn system_time() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

impl Garden {
    /// The garden for `options`. The weather starts from the cache, or made up; outside
    /// `--headless` a background thread refreshes it from BOM.
    pub fn new(options: &Options) -> Self {
        let started = Instant::now();
        let config = config::load(&flags(options));
        let seed = seed(options, config.station);
        let cache = weather::cache_path();
        let now = weather::unix_now();
        let (observation, source) = weather::initial(&config, cache.as_deref(), seed, now);
        if source == Source::MadeUp {
            weather::log_made_up_once();
        }
        let refresher = match (&cache, options.headless) {
            (Some(path), false) => {
                let (every, tell) = weather::refresh_every();
                // A fresh cache waits out its age, or GARDEN_REFRESH_S's interval if shorter.
                let first = match source {
                    Source::Cache { stale: false } => Duration::from_secs(
                        (observation.fetched + weather::REFRESH_SECONDS).saturating_sub(now),
                    )
                    .min(every),
                    _ => Duration::ZERO,
                };
                Some(Refresher::spawn(
                    path.clone(),
                    config.station,
                    config.cloud_station,
                    (first, every),
                    tell,
                ))
            }
            _ => None,
        };
        let forced_weather = Forced::from_env();
        let weather = Weather::new(reading_of(
            &observation,
            Reading::default(),
            forced_weather.as_ref(),
        ));
        let ground = Ground::new(seed);
        let drift = Drift::along(seed, f64::from(ground.contour_bearing()));
        let skyline = Skyline::new(&ground, &drift);
        let wall = Wall::new(seed, &ground, &drift);
        let flora = Flora::new(seed, &ground);
        let fog = fog::Fog::new(seed, &ground, std::iter::empty());
        let heavens =
            heavens::Heavens::new(observation.lat, observation.lon, config.constellations);
        let real = system_time();
        let forced = sky::forced_time_from_env();
        let date = sky::forced_date_from_env();
        let start = match (date, forced) {
            (Some(date), _) => {
                let (h, m) = forced.unwrap_or_else(|| sky::local_hh_mm(real));
                sky::local_at(date, h, m)
            }
            (None, Some((h, m))) => sky::today_at(real, h, m),
            (None, None) => real,
        };
        let showcase = std::env::var("GARDEN_SHOWCASE").is_ok_and(|v| v.trim() == "1");
        // `GARDEN_SHOWCASE=1`: every event within the first minute, for live showings.
        let creatures = creatures::Creatures::new(seed, showcase, &wall);
        Self {
            seed,
            time: 0.0,
            config,
            observation,
            source,
            weather,
            refresher,
            profile: Profile::from_env(),
            frame_log: framelog::FrameLog::from_env(),
            precompute: started.elapsed(),
            last_frame_ms: 0.0,
            ground,
            drift,
            skyline,
            wall,
            flora,
            lights: lights::Lights::new(seed),
            creatures,
            fog,
            shafts: shafts::Shafts::new(),
            bloom: bloom::Bloom::new(),
            grade: finish::Grade::identity(),
            deep: Vec::new(),
            atmosphere_ms: [0.0; 4],
            creatures_ms: 0.0,
            atmosphere_frames: 0,
            atmosphere_tick: 0,
            clouds: clouds::Sky::new(seed),
            heavens,
            gaze: {
                let mut gaze = gaze::Gaze::default();
                // In a showcase the eye stays on the garden while the events play.
                if showcase {
                    gaze.hold_off(creatures::SHOWCASE_LENGTH);
                }
                if let Some((elevation, azimuth, until)) = look_from_env() {
                    gaze.force(elevation, azimuth, until);
                }
                // A forced look starts at once, from the first frame.
                gaze
            },
            // Made once: a frame on any number of threads spawns and allocates nothing.
            // `GARDEN_THREADS` (1..=4) in place of one per core, for timing.
            pool: pool::Pool::new(
                std::env::var("GARDEN_THREADS")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
                    .clamp(1, render::MAX_THREADS),
            ),
            buffers: Buffers::new(),
            start,
            from_start: forced.is_some() || date.is_some() || options.headless,
            utc_offset: sky::utc_offset(start),
            camera_offset: camera_offset_from_env(),
            forced_weather,
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn weather(&self) -> &Weather {
        &self.weather
    }

    pub fn source(&self) -> &Source {
        &self.source
    }

    pub fn wall(&self) -> &Wall {
        &self.wall
    }

    /// Starts the garden's time at `unix` and runs it on from there, whatever the clock says:
    /// for tests and dumps.
    pub fn pin_time(&mut self, unix: f64) {
        self.start = unix - self.time;
        self.from_start = true;
        self.utc_offset = sky::utc_offset(unix);
    }

    /// The instant shown now, Unix seconds UTC.
    pub fn unix(&self) -> f64 {
        if self.from_start {
            self.start + self.time
        } else {
            system_time()
        }
    }

    /// The light now: the real sun at the observation's station, and the moon's light as
    /// the heavens last worked it out.
    pub fn light(&self) -> sky::Light {
        let sun = sky::sun_position(self.unix(), self.observation.lat, self.observation.lon);
        let tonight = &self.heavens.now;
        let moon = tonight.moon.map_or([0.0, 1.0, 0.0], |m| m.towards);
        sky::light(sun.altitude as f32, sun.azimuth as f32)
            .moonlit(moon, tonight.moonlight)
            .fogged(self.weather.current.fog)
    }

    /// Works out the night sky for the instant shown now.
    fn update_heavens(&mut self) {
        let unix = self.unix();
        let sun = sky::sun_position(unix, self.observation.lat, self.observation.lon);
        self.heavens
            .update(unix, sun.altitude as f32, self.weather.current.fog);
    }

    /// The camera's pose on its drift now, before any gaze.
    fn drift_pose(&self) -> camera::Pose {
        self.drift.pose(self.time + self.camera_offset, |x, z| {
            self.ground.land(x, z)
        })
    }

    /// The camera's pose now, raised by any gaze.
    pub fn pose(&self) -> camera::Pose {
        self.gaze.turn(self.time, self.drift_pose())
    }

    /// Raises the eye to `elevation` and the compass `azimuth`, degrees, from now until
    /// `until` scene seconds, then eases it back down: `GARDEN_LOOK`'s hook.
    pub fn look(&mut self, elevation: f32, azimuth: f32, until: f64) {
        self.gaze.force(elevation, azimuth, until);
    }

    /// Whether the eye is looking up now.
    pub fn gazing(&self) -> bool {
        self.gaze.active(self.time)
    }

    /// Plans this period's gaze, once: where to look, if the sky is clear enough. Allocates
    /// nothing.
    fn plan_gaze(&mut self) {
        let drift = self.drift_pose();
        let sun = sky::sun_position(self.unix(), self.observation.lat, self.observation.lon);
        let sky = gaze::Conditions {
            sun: sun.altitude as f32,
            oktas: self.weather.current.oktas,
            fog: self.weather.current.fog,
        };
        let sights = self.heavens.sights();
        let (flora, eye) = (&self.flora, [drift.x, drift.y, drift.z]);
        self.gaze.plan(self.time, &drift, || {
            gaze::choose(&sights, &sky, |azimuth, altitude| {
                flora.sky_open(eye, azimuth.to_radians(), altitude.to_radians())
            })
        });
    }

    /// How many floating lights are aloft now: embers, pollen and fireflies together.
    /// The fog's mean veil over the last frame, and how much glow its bloom gathered: for
    /// tests.
    pub fn atmosphere(&self) -> (f32, f32) {
        let glow = self.bloom.glow.iter().map(|g| g[0] + g[1] + g[2]).sum();
        (self.fog.mean_veil(), glow)
    }

    /// Runs the creatures' events in turn from now, as `GARDEN_SHOWCASE=1` does from the start.
    pub fn showcase(&mut self) {
        self.creatures.showcase_from(self.time);
    }

    /// How many creatures are out, and how many events have begun: for tests.
    pub fn creatures(&self) -> (usize, u32) {
        (
            self.creatures.alive().iter().sum(),
            self.creatures.begun().iter().sum(),
        )
    }

    pub fn lights_aloft(&self) -> usize {
        self.lights.alive().iter().sum()
    }

    /// Advances by `dt` seconds, taking in any new observation. Allocates nothing.
    pub fn step(&mut self, dt: f64) {
        let dt = dt.max(0.0);
        self.time += dt;
        if let Some(observation) = self.refresher.as_ref().and_then(Refresher::poll) {
            self.weather.set_target(reading_of(
                &observation,
                self.weather.target,
                self.forced_weather.as_ref(),
            ));
            self.observation = observation;
            self.source = Source::Feed;
        }
        self.weather.step(dt);
    }

    /// Sets the rain to `mm_h` millimetres an hour, now and from here on: for tests.
    pub fn force_rain(&mut self, mm_h: f32) {
        self.weather.current.rain_mm_h = mm_h;
        self.weather.target.rain_mm_h = mm_h;
    }

    /// The last render's own frame work (ms).
    pub fn last_frame_ms(&self) -> f32 {
        self.last_frame_ms
    }

    /// How long [`Garden::new`] took.
    pub fn precompute_time(&self) -> Duration {
        self.precompute
    }

    /// Per-stage timings so far, when `SKYFALL_PROFILE` was set as the garden was made.
    /// How many threads draw each frame; clamped to 1..=4.
    pub fn set_threads(&mut self, threads: usize) {
        self.pool = pool::Pool::new(threads.clamp(1, render::MAX_THREADS));
    }

    pub fn profile(&self) -> Option<&Profile> {
        self.profile.as_ref()
    }

    /// Draws the frame over all of `canvas`: `width` x `height` little-endian ARGB8888 pixels.
    pub fn render(
        &mut self,
        canvas: &mut [u8],
        width: i32,
        height: i32,
        _scale: i32,
    ) -> Result<()> {
        if width <= 0 || height <= 0 {
            bail!("{NAME} canvas is {width}x{height}");
        }
        let (width, height) = (width as usize, height as usize);
        if canvas.len() < width * height * 4 {
            bail!(
                "{NAME} canvas holds {} bytes, {width}x{height} needs {}",
                canvas.len(),
                width * height * 4
            );
        }
        if let Some(log) = &mut self.frame_log {
            self.pool.take_stats();
            log.begin();
        }
        let frame_started = Instant::now();
        let mut sample = [0.0f32; STAGES];
        let mut lap = Instant::now();
        let mut mark = |stage: Stage, sample: &mut [f32; STAGES]| {
            sample[stage_index(stage)] += ms(lap);
            lap = Instant::now();
        };
        self.buffers.fit(width, height);
        self.update_heavens();
        self.plan_gaze();
        let light = self.light();
        let pose = self.pose();
        let view = View::new(&pose, self.buffers.fb.width, self.buffers.fb.height);
        // The land first: the sky then fills only what it left open.
        render::land_threaded(
            &mut self.buffers,
            &view,
            &light,
            &self.ground,
            Some(&self.skyline),
            &self.pool,
        );
        mark(Stage::TerrainFills, &mut sample);
        self.clouds.set(self.weather.current.oktas, &light);
        let half = (self.buffers.fb.width, self.buffers.fb.height);
        let sky_rows = self.buffers.sky_extent();
        // Mist and thin cloud widen the moon's halo.
        let haze = (light.fog.powf(0.6))
            .max(0.7 * clouds::share_for(self.weather.current.oktas))
            .min(1.0);
        let stars = self.heavens.glow(&view, haze);
        let clouds = self
            .clouds
            .showing()
            .then(|| self.clouds.work(&view, &light, self.time, half, sky_rows));
        // One set of threads draws the clouds, then the sky: the time until the clouds were
        // drawn is theirs, the rest the sky's.
        let clouds_ms = render::sky(&mut self.buffers, &view, &light, clouds, stars, &self.pool);
        mark(Stage::Gradient, &mut sample);
        sample[stage_index(Stage::Gradient)] -= clouds_ms;
        sample[stage_index(Stage::Clouds)] += clouds_ms;
        render::stones(
            &mut self.buffers,
            &view,
            &light,
            &self.wall.stones,
            &self.pool,
        );
        mark(Stage::TerrainVertices, &mut sample);
        let wind = Wind::new(&self.weather.current, self.time);
        flora::fills(
            &mut self.buffers,
            &view,
            &light,
            &wind,
            &mut self.flora,
            &self.pool,
        );
        mark(Stage::LayerLow, &mut sample);
        flora::crowns(
            &mut self.buffers,
            &view,
            &light,
            &wind,
            &mut self.flora,
            &self.pool,
        );
        mark(Stage::LayerMid, &mut sample);
        // The floating lights.
        self.lights
            .update(self.time, &view, &light, &wind, &self.ground);
        self.lights
            .draw(&mut self.buffers, &view, &light, self.time);
        // The creatures among them: their glowing cores now, for the bloom; their shapes once
        // the frame is doubled.
        let creatures_started = Instant::now();
        self.creatures.shelter(
            self.weather.current.rain_mm_h,
            self.weather.current.wind_kmh,
        );
        let gazing = self.gazing();
        self.creatures
            .update(self.time, &view, &light, &wind, (&self.ground, gazing));
        self.creatures.draw_cores(&mut self.buffers, &view, &light);
        self.creatures.prepare(&view, (width, height), self.time);
        let mut creatures_ms = ms(creatures_started);
        mark(Stage::CloudThreads, &mut sample);
        self.flora
            .prepare(&view, self.buffers.fb.height, &light, &wind);
        mark(Stage::Objects, &mut sample);
        // The bloom round what glows, the shafts toward the moon or the low sun, and the fog,
        // laid over the frame together as it is doubled, while the frame's own glow is
        // gathered for the next.
        // Each pass works half its rows a frame, alternately: all of them on the first.
        let parity = (self.atmosphere_tick > 0).then_some((self.atmosphere_tick & 1) as usize);
        self.atmosphere_tick += 1;
        let started = Instant::now();
        // Sized before anything reads its size, so all fit on the first frame.
        let half = (self.buffers.fb.width, self.buffers.fb.height);
        self.bloom.fit(half);
        self.bloom.settle(&self.pool);
        let bloom_ms = ms(started);
        let started = Instant::now();
        self.shafts
            .render((&view, &light), self.time, &self.bloom, parity, &self.pool);
        let shafts_ms = ms(started);
        let started = Instant::now();
        self.fog.advance(self.time, &wind);
        self.fog.render(
            (&self.buffers, &view, &light),
            (&self.bloom, &self.shafts),
            &self.ground,
            parity,
            &self.pool,
        );
        self.fog.settle(&light);
        let fog_ms = ms(started);
        let started = Instant::now();
        let shafts_due = shafts::strength(&light, self.time) > 0.0;
        let gather = self.bloom.plan(half, (&light, shafts_due), parity);
        let quarter_width = self.bloom.width;
        let (glow, open) = match gather {
            Some(_) => self.bloom.sums(),
            None => (&mut [][..], &mut [][..]),
        };
        // A deep row for each chunk of the finish: made when the frame's size changes.
        let deep_len = render::MOST_FINISH * half.0;
        if self.deep.len() != deep_len {
            self.deep = vec![[0u16; 4]; deep_len];
        }
        let (fog, depth) = (&self.fog, &self.buffers.depth);
        render::finish_frame(
            (&self.buffers.fb, canvas),
            (width, height),
            &self.pool,
            (glow, open, quarter_width),
            (&self.grade, finish::blue_noise(), &mut self.deep),
            &|y, r, row, deep, (glow, open)| {
                // The glow gathered before the fog is laid on.
                if let Some(gather) = gather {
                    let q = (r / bloom::DIV) * quarter_width;
                    let span = q..q + quarter_width;
                    gather.row(
                        y,
                        (row, &depth[y * half.0..(y + 1) * half.0]),
                        (&mut glow[span.clone()], &mut open[span]),
                    );
                }
                finish::deepen(row, deep);
                fog.blend(y, deep);
            },
        );
        let finish_ms = ms(started);
        if self.profile.is_some() {
            self.atmosphere_frames += 1;
            for (total, t) in self
                .atmosphere_ms
                .iter_mut()
                .zip([fog_ms, shafts_ms, bloom_ms, finish_ms])
            {
                *total += f64::from(t);
            }
        }
        mark(Stage::Compose, &mut sample);
        // The stars, the planets, the figures and the moon, where the sky shows.
        let clear = (1.0 - light.fog.powf(0.6)) * self.clouds.showing;
        let cover = self.clouds.showing().then_some((&self.clouds, clear));
        self.heavens.draw(
            canvas,
            (width, height),
            &self.buffers,
            &view,
            cover,
            self.time,
        );
        mark(Stage::Sun, &mut sample);
        let started = Instant::now();
        self.creatures.draw(
            canvas,
            (width, height),
            (&self.buffers, &self.fog),
            &self.pool,
        );
        creatures_ms += ms(started);
        if self.profile.is_some() {
            self.creatures_ms += f64::from(creatures_ms);
        }
        mark(Stage::ComposeThreads, &mut sample);
        render::lines(
            canvas,
            (width, height),
            &self.buffers,
            &view,
            &light,
            (&self.wall, self.flora.segments()),
            &self.pool,
        );
        mark(Stage::TerrainLines, &mut sample);
        rain::draw(
            (canvas, &self.pool),
            (width, height),
            &self.buffers,
            &view,
            &light,
            &self.weather.current,
            self.time,
        );
        mark(Stage::Stars, &mut sample);
        if let Some(clock) = &self.config.clock {
            let local = self.unix() + self.utc_offset as f64;
            let seconds = local.rem_euclid(86_400.0);
            let (hour, minute) = ((seconds / 3600.0) as u32 % 24, (seconds / 60.0) as u32 % 60);
            let colour = cap_luma(light.line.map(|c| c * 1.3), light.peak * 0.75);
            let mut band = Band {
                pixels: canvas,
                width,
                first_row: 0,
                rows: height,
            };
            clock::draw(
                &mut band,
                clock,
                hour,
                minute,
                (seconds % 60.0) as f32,
                colour,
            );
        }
        mark(Stage::ObjectsStep, &mut sample);
        sample[stage_index(Stage::Frame)] = ms(frame_started);
        self.last_frame_ms = sample[stage_index(Stage::Frame)];
        if let Some(profile) = &mut self.profile {
            profile.record(sample);
        }
        if let Some(log) = &mut self.frame_log {
            log.end(
                &sample,
                [fog_ms, shafts_ms, bloom_ms, finish_ms],
                self.pool.take_stats(),
            );
        }
        Ok(())
    }
}

impl Drop for Garden {
    /// With the profile on, the faerie atmosphere's share of each frame, which the profile's
    /// sixteen stages have no room for: they all count in compose+upscale.
    fn drop(&mut self) {
        if self.profile.is_some() {
            let frames = f64::from(self.atmosphere_frames.max(1));
            for (name, total) in ["fog", "shafts", "bloom", "finish"]
                .iter()
                .zip(self.atmosphere_ms)
            {
                eprintln!("profile stage=garden.{name} avg_ms={:.3}", total / frames);
            }
            eprintln!(
                "profile stage=garden.creatures avg_ms={:.3}",
                self.creatures_ms / frames
            );
        }
    }
}

/// Where a stage's time goes in a profile sample, in the order `profile::STAGES` lists them.
/// The garden reuses skyfall's stage names: gradient is the sky, terrain.fills the land,
/// terrain.vertices the wall's stones, layer.low the ash trunks, layer.mid the crowns,
/// layer.high nothing now, objects.draw the ash limbs made ready, compose+upscale the
/// doubling into the canvas, sun the night sky's points and the moon, terrain.lines the stone
/// outlines and the limbs, stars the rain, objects.list the clock, clouds the clouds,
/// clouds.threads the floating lights and the creatures, and compose.threads the creatures'
/// lines.
fn stage_index(stage: Stage) -> usize {
    match stage {
        Stage::Gradient => 0,
        Stage::Stars => 1,
        Stage::Clouds => 2,
        Stage::CloudThreads => 3,
        Stage::Compose => 4,
        Stage::ComposeThreads => 5,
        Stage::Sun => 10,
        Stage::Frame => 6,
        Stage::LayerLow => 7,
        Stage::LayerMid => 8,
        Stage::LayerHigh => 9,
        Stage::TerrainVertices => 11,
        Stage::TerrainFills => 12,
        Stage::TerrainLines => 13,
        Stage::ObjectsStep => 14,
        Stage::Objects => 15,
    }
}

/// `--weather`: the resolved settings and the weather now, fetched first if the cache is
/// missing or older than 30 minutes. Prints to stdout and exits.
pub fn print_weather(options: &Options) -> Result<i32> {
    let config = config::load(&flags(options));
    let seed = seed(options, config.station);
    let cache = weather::cache_path();
    let now = weather::unix_now();
    let (mut observation, mut source) = weather::initial(&config, cache.as_deref(), seed, now);
    let fetch = match (&source, &cache) {
        (Source::Cache { stale: false }, _) => "not needed: the cache is fresh".to_owned(),
        (_, None) => "skipped: no HOME for the cache".to_owned(),
        (_, Some(path)) => match weather::refresh(path, config.station, config.cloud_station) {
            Ok(fetched) => {
                observation = fetched;
                source = Source::Feed;
                format!("ok, {}", weather::FEED_URL)
            }
            Err(error) => format!("failed ({error}); keeping what there was"),
        },
    };
    if source == Source::MadeUp {
        weather::log_made_up_once();
    }
    // What the garden would draw: GARDEN_WEATHER's forced values in.
    let forced = Forced::from_env();
    if forced.is_some() {
        eprintln!("walled-garden: GARDEN_WEATHER forces some of this weather");
    }
    let reading = reading_of(&observation, Reading::default(), forced.as_ref());
    let weather = Weather::new(reading);
    print!(
        "{}",
        report(
            &config,
            seed,
            options.seed.is_some(),
            cache,
            &fetch,
            &observation,
            &source,
            now,
            &weather
        )
    );
    Ok(0)
}

#[allow(clippy::too_many_arguments)]
fn report(
    config: &Config,
    seed: u64,
    seed_given: bool,
    cache: Option<PathBuf>,
    fetch: &str,
    o: &Observation,
    source: &Source,
    now: u64,
    weather: &Weather,
) -> String {
    let mut out = String::from("walled-garden settings\n");
    out += &config.to_string();
    out += &format!(
        "seed           {seed} ({})\n",
        if seed_given {
            "--seed".to_owned()
        } else {
            format!("from {}'s coordinates", config.station.name)
        }
    );
    out += "\nweather\n";
    out += &format!(
        "cache          {}\n",
        cache.map_or("none (no HOME)".into(), |p| p.display().to_string())
    );
    out += &format!("fetch          {fetch}\n");
    let age = now.saturating_sub(o.fetched) / 60;
    out += &format!(
        "source         {}\n",
        match source {
            Source::Feed => "BOM feed, just fetched".to_owned(),
            Source::Cache { stale } => format!(
                "cache, fetched {age} min ago{}",
                if *stale { " (stale)" } else { "" }
            ),
            Source::MadeUp => "made up from the date, the hour and the seed".to_owned(),
        }
    );
    let cloud = config.cloud_station;
    out += &format!(
        "observed       {} (local), {}\n",
        if o.time_local.is_empty() {
            "?"
        } else {
            &o.time_local
        },
        if o.time_utc.is_empty() {
            "?"
        } else {
            &o.time_utc
        },
    );
    out += &format!(
        "at             {} lat {} lon {}, {} m\n",
        config.station.name, o.lat, o.lon, o.height
    );
    out += "reading\n";
    let value =
        |v: Option<f64>, unit: &str| v.map_or("missing".to_owned(), |v| format!("{v}{unit}"));
    out += &format!("  air_temperature  {}\n", value(o.air_temperature, " °C"));
    out += &format!("  dew_point        {}\n", value(o.dew_point, " °C"));
    out += &format!("  rel-humidity     {}\n", value(o.rel_humidity, " %"));
    out += &format!("  wind_spd_kmh     {}\n", value(o.wind_spd_kmh, ""));
    out += &format!("  wind_dir_deg     {}\n", value(o.wind_dir_deg, ""));
    out += &format!("  gust_kmh         {}\n", value(o.gust_kmh, ""));
    out += &format!(
        "  rainfall         {}\n",
        value(o.rainfall, " mm since 9 am")
    );
    out += &format!("  rain rate        {}\n", value(o.rain_mm_h, " mm/h"));
    out += &format!("  pres             {}\n", value(o.pres, " hPa"));
    out += &format!(
        "  cloud_oktas      {} (at {})\n",
        value(o.cloud_oktas, ""),
        cloud.name
    );
    out += "smoothed\n";
    out += &weather.current.to_string();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_seed_comes_from_the_place_unless_given() {
        let options = Options::default();
        let [melbourne, viewbank, ferny, ..] = &config::STATIONS;
        assert_eq!(seed(&options, ferny), seed(&options, ferny));
        assert_ne!(seed(&options, ferny), seed(&options, viewbank));
        assert_ne!(seed(&options, melbourne), seed(&options, viewbank));
        let given = Options {
            seed: Some(5),
            ..Options::default()
        };
        assert_eq!(seed(&given, ferny), 5);
    }

    fn headless_garden(seed: u64) -> Garden {
        let options = Options {
            headless: true,
            seed: Some(seed),
            ..Options::default()
        };
        Garden::new(&options)
    }

    /// The highest the eye looks over one gaze period from 22:00 on a moonless winter night,
    /// degrees, with the weather set to `oktas` of cloud and no fog.
    fn highest_look(oktas: f32) -> f32 {
        let mut garden = headless_garden(1);
        garden.pin_time(sky::local_at((2027, 6, 5), 22, 0));
        garden.weather.current.oktas = oktas;
        garden.weather.current.fog = 0.0;
        garden.weather.target = garden.weather.current;
        let mut highest = f32::MIN;
        for _ in 0..(gaze::PERIOD as usize * 2) {
            garden.time += 0.5;
            garden.update_heavens();
            garden.plan_gaze();
            highest = highest.max(garden.pose().pitch.to_degrees());
        }
        highest
    }

    #[test]
    fn on_a_clear_night_the_eye_looks_up_through_the_gap_and_under_cloud_it_does_not() {
        let clear = highest_look(0.0);
        assert!(clear >= 40.0, "clear: {clear}");
        let overcast = highest_look(8.0);
        assert!(overcast < 5.0, "overcast: {overcast}");
    }

    /// Prints the moon, the planets, Crux and the camera's heading for candidate nights, to
    /// choose the sheets' dates and views.
    #[test]
    #[ignore = "probe"]
    fn probe_the_night() {
        let mut garden = Garden::new(&Options {
            headless: true,
            ..Options::default()
        });
        let nights: Vec<((i64, u32, u32), u32, u32)> = std::env::var("PROBE_NIGHTS")
            .unwrap_or_default()
            .split(';')
            .filter_map(|n| {
                let (d, t) = n.split_once(' ')?;
                Some((sky::parse_date(d)?, sky::parse_hh_mm(t)?))
            })
            .map(|(d, (h, m))| (d, h, m))
            .collect();
        for (date, h, m) in nights {
            garden.pin_time(sky::local_at(date, h, m));
            garden.update_heavens();
            let now = garden.heavens.now;
            let sun = sky::sun_position(
                garden.unix(),
                garden.observation.lat,
                garden.observation.lon,
            );
            let moon = now.moon.map(|m| {
                (
                    m.towards[1].asin().to_degrees(),
                    m.towards[0]
                        .atan2(m.towards[2])
                        .to_degrees()
                        .rem_euclid(360.0),
                    m.illuminated,
                )
            });
            eprintln!(
                "NIGHT {date:?} {h:02}:{m:02} sun {:.1} limit {:.2} milky {:.2} moonlight {:.2} moon {moon:?}",
                sun.altitude, now.limit, now.milky, now.moonlight
            );
            eprintln!(
                "  acrux {:?} gacrux {:?} alpha-cen {:?}",
                garden.heavens.star_now(19),
                garden.heavens.star_now(23),
                garden.heavens.star_now(3)
            );
            eprintln!("  planets {:?}", garden.heavens.planets_now());
            eprintln!("  sights {:?}", garden.heavens.sights());
            if let Some(at) = std::env::var("PROBE_AT").ok().and_then(|a| a.parse().ok()) {
                garden.camera_offset = at;
                let view = View::new(&garden.pose(), 960, 540);
                for i in [19, 23, 17, 132, 3, 10] {
                    eprintln!(
                        "  star {i} on screen {:?}",
                        garden.heavens.star_on(i, &view)
                    );
                }
            }
            let row = garden.heavens.milky_row(15);
            eprintln!(
                "  milky at 15 deg by az/15: {:?}",
                row.map(|b| (b * 100.0).round() as i32)
            );
        }
        for at in (0..900).step_by(30) {
            garden.camera_offset = at as f64;
            let pose = garden.pose();
            eprintln!(
                "AT {at} yaw {:.0} pitch {:.2}",
                pose.yaw.to_degrees().rem_euclid(360.0),
                pose.pitch
            );
        }
    }

    /// A misty moonless night's frames from `seed` on `threads` threads, 640 x 360: every
    /// tenth of 40, the fog and bloom settled in.
    fn misty_frames(seed: u64, threads: usize) -> Vec<Vec<u8>> {
        let mut garden = headless_garden(seed);
        garden.set_threads(threads);
        garden.pin_time(sky::local_at((2027, 6, 5), 22, 0));
        garden.weather.current.fog = 0.3;
        garden.weather.target = garden.weather.current;
        let (width, height) = (640, 360);
        let mut canvas = vec![0u8; width * height * 4];
        let mut frames = Vec::new();
        for k in 0..40 {
            garden.step(1.0 / 30.0);
            garden
                .render(&mut canvas, width as i32, height as i32, 1)
                .unwrap();
            if k % 10 == 9 {
                frames.push(canvas.clone());
            }
        }
        frames
    }

    #[test]
    fn a_frame_is_the_same_from_the_same_seed_on_one_thread_or_four_and_dithered_finely() {
        let one = misty_frames(3, 1);
        assert!(one == misty_frames(3, 1), "the same seed drew other frames");
        assert!(one == misty_frames(3, 4), "four threads drew other frames");
        assert!(
            one != misty_frames(4, 1),
            "another seed drew the same frames"
        );
        // The finish dithers each canvas pixel, not each doubled one: in the fog, many 2 x 2
        // blocks of the canvas hold more than one value.
        let last = &one[3];
        let (width, height) = (640, 360);
        let mut split = 0;
        for by in 0..height / 2 {
            for bx in 0..width / 2 {
                let px = |dx: usize, dy: usize| {
                    let i = ((2 * by + dy) * width + 2 * bx + dx) * 4;
                    [last[i], last[i + 1], last[i + 2]]
                };
                let block = [px(0, 0), px(1, 0), px(0, 1), px(1, 1)];
                if block.iter().any(|p| *p != block[0]) {
                    split += 1;
                }
            }
        }
        let blocks = (width / 2) * (height / 2);
        assert!(
            split * 10 > blocks,
            "only {split} of {blocks} blocks dithered apart"
        );
    }

    #[test]
    fn a_bad_canvas_is_refused() {
        let mut garden = headless_garden(1);
        let (width, height) = (64, 48);
        let mut canvas = vec![0u8; width * height * 4];
        garden
            .render(&mut canvas, width as i32, height as i32, 1)
            .unwrap();
        assert!(
            garden
                .render(&mut canvas, width as i32, height as i32 + 1, 1)
                .is_err()
        );
        assert!(garden.render(&mut canvas, 0, height as i32, 1).is_err());
    }

    #[test]
    fn a_refreshed_observation_reaches_the_frame_loop() {
        let mut garden = headless_garden(2);
        let fresh = Observation {
            station: garden.config.station.wmo,
            cloud_station: garden.config.cloud_station.wmo,
            air_temperature: Some(31.5),
            ..Observation::default()
        };
        let sent = fresh.clone();
        garden.refresher = Some(Refresher::spawn_with(
            move || Ok(sent.clone()),
            Duration::ZERO,
            Duration::from_secs(3600),
        ));
        let deadline = Instant::now() + Duration::from_secs(10);
        while garden.source != Source::Feed && Instant::now() < deadline {
            garden.step(1.0 / 120.0);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(garden.source, Source::Feed);
        assert_eq!(garden.observation, fresh);
        // The weather eases towards it rather than jumping.
        assert!((garden.weather.target.temperature - 31.5).abs() < 1e-4);
        assert!(garden.weather.current.temperature < 31.0);
    }

    #[test]
    fn stage_times_land_where_the_profile_reads_them() {
        for stage in [
            Stage::Gradient,
            Stage::Stars,
            Stage::Clouds,
            Stage::CloudThreads,
            Stage::Compose,
            Stage::ComposeThreads,
            Stage::Sun,
            Stage::Frame,
            Stage::LayerLow,
            Stage::LayerMid,
            Stage::LayerHigh,
            Stage::TerrainVertices,
            Stage::TerrainFills,
            Stage::TerrainLines,
            Stage::ObjectsStep,
            Stage::Objects,
        ] {
            let mut profile = Profile::new();
            let mut sample = [0.0f32; STAGES];
            sample[stage_index(stage)] = 7.0;
            profile.record(sample);
            assert_eq!(profile.stage(stage).0, 7.0, "{stage:?}");
        }
    }
}
