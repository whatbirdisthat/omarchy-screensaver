//! walled-garden: a hillside clearing in the Dandenongs under the real sky, in the weather
//! happening there now. W1 draws only a dark, dithered gradient; it reads the settings and the
//! weather that later stages draw from.

pub mod config;
pub mod json;
pub mod weather;

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use anyhow::{Result, bail};

use crate::{
    options::Options,
    skyfall::{
        palette::{bayer_threshold, dither_pixel},
        profile::{Profile, STAGES, Stage, ms},
    },
};
use config::{Config, Flags, Station};
use weather::{Observation, Reading, Refresher, Source, Weather};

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
    precompute: Duration,
    /// Each canvas row's eight dithered pixels, repeated across it; made at a new height.
    rows: Vec<[u32; 8]>,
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
        let weather = Weather::new(Reading::from_observation(&observation, Reading::default()));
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
            rows: Vec::new(),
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

    /// Advances by `dt` seconds, taking in any new observation. Allocates nothing.
    pub fn step(&mut self, dt: f64) {
        let dt = dt.max(0.0);
        self.time += dt;
        if let Some(observation) = self.refresher.as_ref().and_then(Refresher::poll) {
            self.weather
                .set_target(Reading::from_observation(&observation, self.weather.target));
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
        if self.rows.len() != height {
            self.rows = gradient_rows(height);
        }
        for (row, pattern) in canvas
            .chunks_exact_mut(width * 4)
            .take(height)
            .zip(&self.rows)
        {
            for (x, pixel) in row.chunks_exact_mut(4).enumerate() {
                pixel.copy_from_slice(&pattern[x & 7].to_le_bytes());
            }
        }
        if let Some(profile) = &mut self.profile {
            let mut sample = [0.0f32; STAGES];
            let elapsed = ms(frame_started);
            sample[stage_index(Stage::Gradient)] = elapsed;
            sample[stage_index(Stage::Frame)] = elapsed;
            profile.record(sample);
        }
        Ok(())
    }
}

/// Where a stage's time goes in a profile sample: the order `profile::STAGES` lists them in.
fn stage_index(stage: Stage) -> usize {
    match stage {
        Stage::Gradient => 0,
        Stage::Frame => 6,
        _ => unreachable!("walled-garden records only the gradient and the frame"),
    }
}

/// The sky's top and the ground's foot, in sRGB: a night-dim blue going down to a dark green.
const TOP: [f32; 3] = [7.0, 9.0, 17.0];
const FOOT: [f32; 3] = [17.0, 22.0, 16.0];

/// Every row's dithered pixels, eight to a row, for a canvas `height` rows tall.
fn gradient_rows(height: usize) -> Vec<[u32; 8]> {
    (0..height)
        .map(|y| {
            let t = if height > 1 {
                y as f32 / (height - 1) as f32
            } else {
                0.0
            };
            // Eased, so the middle of the frame stays dark.
            let t = t * t * (3.0 - 2.0 * t);
            let rgb = [0, 1, 2].map(|c| TOP[c] + (FOOT[c] - TOP[c]) * t);
            std::array::from_fn(|x| dither_pixel(rgb, bayer_threshold(x, y)))
        })
        .collect()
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
    let reading = Reading::from_observation(&observation, Reading::default());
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

    #[test]
    fn the_gradient_is_dark_and_dithered() {
        let options = Options {
            headless: true,
            seed: Some(1),
            ..Options::default()
        };
        let mut garden = Garden::new(&options);
        let (width, height) = (64, 48);
        let mut canvas = vec![0u8; width * height * 4];
        garden
            .render(&mut canvas, width as i32, height as i32, 1)
            .unwrap();
        let luma = crate::skyfall::palette::luma_stats(&canvas);
        assert!(luma.mean > 0.02 && luma.mean < 0.08, "{}", luma.mean);
        assert!(luma.max < 0.12, "{}", luma.max);
        // Dithered: a row holds more than one colour somewhere.
        let mixed = canvas.chunks_exact(width * 4).any(|row| {
            let first = &row[..4];
            row.chunks_exact(4).any(|pixel| pixel != first)
        });
        assert!(mixed);
        assert!(
            garden
                .render(&mut canvas, width as i32, height as i32 + 1, 1)
                .is_err()
        );
        assert!(garden.render(&mut canvas, 0, height as i32, 1).is_err());
    }
}
