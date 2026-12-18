//! walled-garden: a hillside clearing in the Dandenongs under the real sky, in the weather
//! happening there now. W2 draws the place: the clearing's ground in the bush, a low, broken
//! dry-stone wall across it, the sky lit by the real sun at the station, the camera drifting
//! round at eye height, and the clock. Weather is read and smoothed, not yet drawn.

pub mod camera;
pub mod clock;
pub mod clouds;
pub mod config;
pub mod flora;
pub mod json;
pub mod rain;
pub mod render;
pub mod scene;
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

/// How far from the middle of the clearing its contours are made.
const CONTOUR_RADIUS: f32 = 46.0;

pub struct Garden {
    seed: u64,
    time: f64,
    config: Config,
    observation: Observation,
    source: Source,
    weather: Weather,
    refresher: Option<Refresher>,
    profile: Option<Profile>,
    precompute: Duration,
    ground: Ground,
    drift: Drift,
    skyline: Skyline,
    wall: Wall,
    flora: Flora,
    clouds: clouds::Sky,
    /// Threads for the land march, 1..=4.
    threads: usize,
    contours: Vec<[[f32; 3]; 2]>,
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
                let first = match source {
                    Source::Cache { stale: false } => Duration::from_secs(
                        (observation.fetched + weather::REFRESH_SECONDS).saturating_sub(now),
                    ),
                    _ => Duration::ZERO,
                };
                Some(Refresher::spawn(
                    path.clone(),
                    config.station,
                    config.cloud_station,
                    first,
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
        let flora = Flora::new(seed, &ground, &drift, &wall);
        let contours = scene::contours(&ground, CONTOUR_RADIUS);
        let real = system_time();
        let forced = sky::forced_time_from_env();
        let start = forced.map_or(real, |(h, m)| sky::today_at(real, h, m));
        Self {
            seed,
            time: 0.0,
            config,
            observation,
            source,
            weather,
            refresher,
            profile: Profile::from_env(),
            precompute: started.elapsed(),
            ground,
            drift,
            skyline,
            wall,
            flora,
            clouds: clouds::Sky::new(seed),
            // Spawning the scoped threads allocates a bounded amount per frame; one thread
            // allocates nothing.
            threads: std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(render::MAX_THREADS),
            contours,
            buffers: Buffers::new(),
            start,
            from_start: forced.is_some() || options.headless,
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

    /// The light now: the real sun at the observation's station.
    pub fn light(&self) -> sky::Light {
        let sun = sky::sun_position(self.unix(), self.observation.lat, self.observation.lon);
        sky::light(sun.altitude as f32, sun.azimuth as f32).fogged(self.weather.current.fog)
    }

    /// The camera's pose now.
    pub fn pose(&self) -> camera::Pose {
        self.drift.pose(self.time + self.camera_offset, |x, z| {
            self.ground.land(x, z)
        })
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

    /// How long [`Garden::new`] took.
    pub fn precompute_time(&self) -> Duration {
        self.precompute
    }

    /// Per-stage timings so far, when `SKYFALL_PROFILE` was set as the garden was made.
    /// How many threads march the land; clamped to 1..=4.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.clamp(1, render::MAX_THREADS);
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
        let frame_started = Instant::now();
        let mut sample = [0.0f32; STAGES];
        let mut lap = Instant::now();
        let mut mark = |stage: Stage, sample: &mut [f32; STAGES]| {
            sample[stage_index(stage)] += ms(lap);
            lap = Instant::now();
        };
        self.buffers.fit(width, height);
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
            self.threads,
        );
        mark(Stage::TerrainFills, &mut sample);
        self.clouds.set(self.weather.current.oktas, &light);
        let half = (self.buffers.fb.width, self.buffers.fb.height);
        let sky_rows = self.buffers.sky_extent();
        let clouds = self
            .clouds
            .showing()
            .then(|| self.clouds.work(&view, &light, self.time, half, sky_rows));
        // One set of threads draws the clouds, then the sky: the time until the clouds were
        // drawn is theirs, the rest the sky's.
        let clouds_ms = render::sky(&mut self.buffers, &view, &light, clouds, self.threads);
        mark(Stage::Gradient, &mut sample);
        sample[stage_index(Stage::Gradient)] -= clouds_ms;
        sample[stage_index(Stage::Clouds)] += clouds_ms;
        render::stones(&mut self.buffers, &view, &light, &self.wall.stones);
        render::stones(&mut self.buffers, &view, &light, &self.flora.rocks);
        let wind = Wind::new(&self.weather.current, self.time);
        flora::fills(&mut self.buffers, &view, &light, &wind, &self.flora);
        flora::crowns(
            &mut self.buffers,
            &view,
            &light,
            &wind,
            &mut self.flora,
            self.threads,
        );
        self.flora
            .prepare(&view, self.buffers.fb.height, &light, &wind);
        mark(Stage::Objects, &mut sample);
        self.buffers.fb.upscale_into(canvas, width, height, 1);
        mark(Stage::Compose, &mut sample);
        render::lines(
            canvas,
            (width, height),
            &self.buffers,
            &view,
            &light,
            &self.contours,
            (&self.wall, &self.flora.rocks, self.flora.segments()),
        );
        mark(Stage::TerrainLines, &mut sample);
        rain::draw(
            canvas,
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
        if let Some(profile) = &mut self.profile {
            sample[stage_index(Stage::Frame)] = ms(frame_started);
            profile.record(sample);
        }
        Ok(())
    }
}

/// Where a stage's time goes in a profile sample, in the order `profile::STAGES` lists them.
/// The garden reuses skyfall's stage names: gradient is the sky, terrain.fills the land,
/// objects.draw the stones, compose+upscale the doubling into the canvas, terrain.lines the
/// contours and outlines, objects.list the clock, clouds the clouds and stars.project the rain.
fn stage_index(stage: Stage) -> usize {
    match stage {
        Stage::Gradient => 0,
        Stage::Stars => 1,
        Stage::Clouds => 2,
        Stage::Compose => 4,
        Stage::Frame => 6,
        Stage::TerrainFills => 12,
        Stage::TerrainLines => 13,
        Stage::ObjectsStep => 14,
        Stage::Objects => 15,
        _ => unreachable!("walled-garden does not record {stage:?}"),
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
            Stage::Compose,
            Stage::Frame,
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
