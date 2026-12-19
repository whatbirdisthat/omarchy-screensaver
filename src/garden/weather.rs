//! The weather at the garden: BOM's anonymous FTP observations for Victoria, fetched by `curl`
//! as a child process, scanned by hand, cached as `key=value` lines, and smoothed so nothing
//! drawn from it ever jumps. With no cache and no network, plausible weather is made up from
//! the date, the hour and the seed.

use std::{
    env, fmt, fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use super::config::{Config, Station};
use crate::skyfall::noise::Rng;

/// Every Victorian station's latest observation, about 300 KB. The www JSON feed refuses
/// curl's User-Agent, and we do not pretend to be a browser.
pub const FEED_URL: &str = "ftp://ftp.bom.gov.au/anon/gen/fwo/IDV60920.xml";

/// The cache is refreshed when it is this old, and this often while running.
pub const REFRESH_SECONDS: u64 = 30 * 60;

/// The time constant of the smoothing: a new reading is 63 % of the way in after this long.
pub const SMOOTHING_SECONDS: f64 = 180.0;

/// One station's latest observation, with the cloud station's cover.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Observation {
    pub station: u32,
    pub lat: f64,
    pub lon: f64,
    /// Metres above sea level.
    pub height: f64,
    /// As the feed gives it, e.g. `2026-12-18T03:30:00+00:00`.
    pub time_utc: String,
    pub time_local: String,
    pub air_temperature: Option<f64>,
    pub dew_point: Option<f64>,
    /// Percent.
    pub rel_humidity: Option<f64>,
    pub wind_spd_kmh: Option<f64>,
    /// Where the wind blows from, degrees clockwise from north.
    pub wind_dir_deg: Option<f64>,
    pub gust_kmh: Option<f64>,
    /// Millimetres since 9 am local time.
    pub rainfall: Option<f64>,
    /// Station-level pressure, hPa.
    pub pres: Option<f64>,
    pub cloud_station: u32,
    /// Eighths of the sky covered, at the cloud station.
    pub cloud_oktas: Option<f64>,
    /// Rain rate from the change in `rainfall` since the previous observation, mm per hour;
    /// `None` until there are two observations to compare.
    pub rain_mm_h: Option<f64>,
    /// When this was fetched (or made up), Unix seconds.
    pub fetched: u64,
}

// ---------------------------------------------------------------------------------------------
// The scanner.

/// The value of attribute `name` in a tag's text, e.g. `wmo-id` in `<station wmo-id="94872" …`.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let mut rest = tag;
    loop {
        let at = rest.find(name)?;
        let before = rest[..at].chars().next_back();
        let after = &rest[at + name.len()..];
        // A tag's text starts at its first attribute, so the start is a boundary too.
        if before.is_none_or(char::is_whitespace)
            && let Some(quoted) = after.strip_prefix("=\"")
        {
            return quoted.split_once('"').map(|(value, _)| value);
        }
        rest = after;
    }
}

/// Each `<open …>` tag's attribute text and the text up to its closing tag, in order.
fn blocks<'a>(
    xml: &'a str,
    open: &'a str,
    close: &'a str,
) -> impl Iterator<Item = (&'a str, &'a str)> + 'a {
    let mut rest = xml;
    std::iter::from_fn(move || {
        let start = rest.find(open)?;
        let after = &rest[start + open.len()..];
        let tag_end = after.find('>')?;
        let tag = &after[..tag_end];
        let body_start = &after[tag_end + 1..];
        if tag.ends_with('/') {
            rest = body_start;
            return Some((tag, ""));
        }
        let body_end = body_start.find(close).unwrap_or(body_start.len());
        rest = &body_start[body_end..];
        Some((tag, &body_start[..body_end]))
    })
}

/// The station `wmo`'s tag and body in the feed.
fn station_block(xml: &str, wmo: u32) -> Option<(&str, &str)> {
    let id = wmo.to_string();
    blocks(xml, "<station ", "</station>")
        .find(|(tag, _)| attribute(tag, "wmo-id") == Some(id.as_str()))
}

/// The number in `<element … type="kind">value</element>`; `None` if missing or not a number.
fn element(body: &str, kind: &str) -> Option<f64> {
    blocks(body, "<element ", "</element>")
        .find(|(tag, _)| attribute(tag, "type") == Some(kind))
        .and_then(|(_, text)| text.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite())
}

/// The observation at `station` from a feed's text, with `cloud`'s cover; `None` if the feed
/// has no such station.
pub fn parse(xml: &str, station: &Station, cloud: &Station, fetched: u64) -> Option<Observation> {
    let (tag, body) = station_block(xml, station.wmo)?;
    let number = |name: &str, fallback: f64| {
        attribute(tag, name)
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(fallback)
    };
    let period = blocks(body, "<period ", "</period>")
        .next()
        .map(|(tag, _)| tag);
    let time = |name: &str| {
        period
            .and_then(|p| attribute(p, name))
            .unwrap_or_default()
            .to_owned()
    };
    let cloud_oktas = station_block(xml, cloud.wmo)
        .and_then(|(_, body)| element(body, "cloud_oktas"))
        .filter(|oktas| (0.0..=9.0).contains(oktas));
    Some(Observation {
        station: station.wmo,
        lat: number("lat", station.lat),
        lon: number("lon", station.lon),
        height: number("stn-height", station.height),
        time_utc: time("time-utc"),
        time_local: time("time-local"),
        air_temperature: element(body, "air_temperature"),
        dew_point: element(body, "dew_point"),
        rel_humidity: element(body, "rel-humidity"),
        wind_spd_kmh: element(body, "wind_spd_kmh"),
        wind_dir_deg: element(body, "wind_dir_deg"),
        gust_kmh: element(body, "gust_kmh"),
        rainfall: element(body, "rainfall"),
        pres: element(body, "pres"),
        cloud_station: cloud.wmo,
        // Nine oktas is "sky obscured", by fog among other things: as good as covered.
        cloud_oktas: cloud_oktas.map(|o| o.min(8.0)),
        rain_mm_h: None,
        fetched,
    })
}

// ---------------------------------------------------------------------------------------------
// Time.

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Days from 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's algorithm).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Unix seconds of an ISO 8601 time with an offset, as the feed writes them:
/// `2026-12-18T14:30:00+11:00`.
pub fn unix_time(text: &str) -> Option<i64> {
    let b = text.as_bytes();
    if b.len() < 25
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let n = |range: std::ops::Range<usize>| text.get(range)?.parse::<i64>().ok();
    let (year, month, day) = (n(0..4)?, n(5..7)?, n(8..10)?);
    let (hour, minute, second) = (n(11..13)?, n(14..16)?, n(17..19)?);
    let sign = match b[19] {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let offset = sign * (n(20..22)? * 3600 + n(23..25)? * 60);
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }
    Some(days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second - offset)
}

/// The local calendar date and hour at Unix time `now`, from the C library's time zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalTime {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    /// Day of the year, 0 for 1 January.
    pub yday: u32,
    pub hour: u32,
    pub minute: u32,
}

pub fn local_time(now: u64) -> LocalTime {
    let now = now as libc::time_t;
    // SAFETY: localtime_r only reads `now` and writes the `tm` it is given; both live here.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let filled = unsafe { libc::localtime_r(&now, &mut tm) };
    if filled.is_null() {
        return LocalTime {
            year: 1970,
            month: 1,
            day: 1,
            yday: 0,
            hour: 0,
            minute: 0,
        };
    }
    LocalTime {
        year: tm.tm_year + 1900,
        month: (tm.tm_mon + 1).clamp(1, 12) as u32,
        day: tm.tm_mday.clamp(1, 31) as u32,
        yday: tm.tm_yday.clamp(0, 365) as u32,
        hour: tm.tm_hour.clamp(0, 23) as u32,
        minute: tm.tm_min.clamp(0, 59) as u32,
    }
}

// ---------------------------------------------------------------------------------------------
// The cache.

/// `~/.cache/walled-garden/weather.txt`.
pub fn cache_path() -> Option<PathBuf> {
    env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/walled-garden/weather.txt"))
}

/// Whether an observation fetched at `fetched` needs fetching again at `now`. A time in the
/// future (a clock set back) counts as stale too.
pub fn is_stale(fetched: u64, now: u64) -> bool {
    now.saturating_sub(fetched) >= REFRESH_SECONDS || fetched > now + 300
}

/// Whether a cached observation is for the stations `config` wants.
pub fn matches(observation: &Observation, config: &Config) -> bool {
    observation.station == config.station.wmo
        && observation.cloud_station == config.cloud_station.wmo
}

impl Observation {
    /// The cache file's text: one `key=value` line each, missing values left out.
    pub fn to_cache_text(&self) -> String {
        let mut out = format!(
            "fetched={}\nstation={}\nlat={}\nlon={}\nheight={}\ntime_utc={}\ntime_local={}\ncloud_station={}\n",
            self.fetched,
            self.station,
            self.lat,
            self.lon,
            self.height,
            self.time_utc,
            self.time_local,
            self.cloud_station
        );
        for (key, value) in self.values() {
            if let Some(value) = value {
                out += &format!("{key}={value}\n");
            }
        }
        out
    }

    fn values(&self) -> [(&'static str, Option<f64>); 10] {
        [
            ("air_temperature", self.air_temperature),
            ("dew_point", self.dew_point),
            ("rel-humidity", self.rel_humidity),
            ("wind_spd_kmh", self.wind_spd_kmh),
            ("wind_dir_deg", self.wind_dir_deg),
            ("gust_kmh", self.gust_kmh),
            ("rainfall", self.rainfall),
            ("pres", self.pres),
            ("cloud_oktas", self.cloud_oktas),
            ("rain_mm_h", self.rain_mm_h),
        ]
    }

    /// Reads a cache file's text; `None` without its station, cloud station and fetch time.
    pub fn from_cache_text(text: &str) -> Option<Self> {
        let mut out = Observation::default();
        let (mut station, mut cloud, mut fetched) = (false, false, false);
        for line in text.lines() {
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            let (key, value) = (key.trim(), value.trim());
            let number = || value.parse::<f64>().ok().filter(|v| v.is_finite());
            match key {
                "fetched" => {
                    out.fetched = value.parse().ok()?;
                    fetched = true;
                }
                "station" => {
                    out.station = value.parse().ok()?;
                    station = true;
                }
                "cloud_station" => {
                    out.cloud_station = value.parse().ok()?;
                    cloud = true;
                }
                "lat" => out.lat = number()?,
                "lon" => out.lon = number()?,
                "height" => out.height = number()?,
                "time_utc" => out.time_utc = value.to_owned(),
                "time_local" => out.time_local = value.to_owned(),
                "air_temperature" => out.air_temperature = number(),
                "dew_point" => out.dew_point = number(),
                "rel-humidity" => out.rel_humidity = number(),
                "wind_spd_kmh" => out.wind_spd_kmh = number(),
                "wind_dir_deg" => out.wind_dir_deg = number(),
                "gust_kmh" => out.gust_kmh = number(),
                "rainfall" => out.rainfall = number(),
                "pres" => out.pres = number(),
                "cloud_oktas" => out.cloud_oktas = number(),
                "rain_mm_h" => out.rain_mm_h = number(),
                _ => {}
            }
        }
        (station && cloud && fetched).then_some(out)
    }

    /// The rain rate between `previous` and this observation, from the change in the
    /// rainfall since 9 am; it resets at 9 am, so a fall in the total is all new rain.
    pub fn with_rain_rate_since(mut self, previous: Option<&Observation>) -> Self {
        let Some(previous) = previous.filter(|p| p.station == self.station) else {
            return self;
        };
        let (Some(now), Some(before)) = (self.rainfall, previous.rainfall) else {
            return self;
        };
        let (Some(t1), Some(t0)) = (unix_time(&self.time_utc), unix_time(&previous.time_utc))
        else {
            return self;
        };
        if t1 == t0 {
            // The same observation fetched again: keep the rate it had.
            self.rain_mm_h = previous.rain_mm_h;
            return self;
        }
        if t1 < t0 {
            return self;
        }
        let fallen = if now >= before { now - before } else { now };
        let hours = (t1 - t0) as f64 / 3600.0;
        // Readings far apart say little about the rain now.
        if hours <= 6.0 {
            self.rain_mm_h = Some(fallen / hours);
        }
        self
    }
}

pub fn read_cache(path: &Path) -> Option<Observation> {
    Observation::from_cache_text(&fs::read_to_string(path).ok()?)
}

/// Writes the cache through a temporary file and a rename, so a reader never sees half of one.
pub fn write_cache(path: &Path, observation: &Observation) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("txt.{}.tmp", std::process::id()));
    fs::write(&tmp, observation.to_cache_text())?;
    fs::rename(&tmp, path)
}

// ---------------------------------------------------------------------------------------------
// Fetching.

/// Downloads the feed with curl into a temporary file beside the cache and returns its text.
pub fn fetch_feed(dir: &Path) -> Result<String, String> {
    fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    let tmp = dir.join(format!("IDV60920.xml.{}.part", std::process::id()));
    let output = Command::new("curl")
        .args(["--silent", "--show-error", "--max-time", "20", "-o"])
        .arg(&tmp)
        .arg(FEED_URL)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    let result = match output {
        Err(error) => Err(format!("running curl: {error}")),
        Ok(output) if !output.status.success() => Err(format!(
            "curl {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )),
        Ok(_) => fs::read(&tmp)
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .map_err(|e| format!("reading {}: {e}", tmp.display())),
    };
    let _ = fs::remove_file(&tmp);
    result
}

/// Fetches, parses and caches a new observation for `station` and `cloud`, its rain rate
/// worked out against the cache it replaces.
pub fn refresh(cache: &Path, station: &Station, cloud: &Station) -> Result<Observation, String> {
    let dir = cache.parent().ok_or("the cache has no directory")?;
    let xml = fetch_feed(dir)?;
    let observation = parse(&xml, station, cloud, unix_now())
        .ok_or_else(|| format!("the feed has no station {}", station.wmo))?
        .with_rain_rate_since(read_cache(cache).as_ref());
    write_cache(cache, &observation).map_err(|e| format!("writing {}: {e}", cache.display()))?;
    Ok(observation)
}

/// How often the live garden refetches the feed: every [`REFRESH_SECONDS`], or every
/// `GARDEN_REFRESH_S` seconds (10 to 86400) for a live test, and whether that was asked for.
pub fn refresh_every() -> (Duration, bool) {
    let asked = std::env::var("GARDEN_REFRESH_S")
        .ok()
        .and_then(|text| text.trim().parse::<u64>().ok())
        .filter(|seconds| (10..=86_400).contains(seconds));
    match asked {
        Some(seconds) => (Duration::from_secs(seconds), true),
        None => (Duration::from_secs(REFRESH_SECONDS), false),
    }
}

/// Refreshes the cache in a background thread, every `every` after a first wait, and hands
/// each new observation over. A failure keeps the cache, silently unless `tell` (for a live
/// test), when each try is logged. The thread ends when this is dropped (after any curl in
/// flight, at most 20 s).
pub struct Refresher {
    observations: Receiver<Observation>,
    _stop: Sender<()>,
}

impl Refresher {
    pub fn spawn(
        cache: PathBuf,
        station: &'static Station,
        cloud: &'static Station,
        (first, every): (Duration, Duration),
        tell: bool,
    ) -> Self {
        Self::spawn_with(
            move || {
                let result = refresh(&cache, station, cloud);
                if tell {
                    match &result {
                        Ok(o) => eprintln!(
                            "walled-garden: GARDEN_REFRESH_S: refetched station {} as of {}: {:?} C, {:?} oktas, {:?} mm/h rain",
                            o.station, o.time_local, o.air_temperature, o.cloud_oktas, o.rain_mm_h,
                        ),
                        Err(why) => eprintln!("walled-garden: GARDEN_REFRESH_S: no refetch: {why}"),
                    }
                }
                result
            },
            first,
            every,
        )
    }

    /// The same loop round any `fetch`, waiting `first` and then `every` between tries.
    pub fn spawn_with(
        fetch: impl Fn() -> Result<Observation, String> + Send + 'static,
        first: Duration,
        every: Duration,
    ) -> Self {
        let (sender, observations) = mpsc::channel();
        let (stop, stopped) = mpsc::channel::<()>();
        let spawned = thread::Builder::new()
            .name("garden-weather".into())
            .spawn(move || {
                let mut wait = first;
                loop {
                    match stopped.recv_timeout(wait) {
                        Err(RecvTimeoutError::Timeout) => {}
                        _ => return,
                    }
                    if let Ok(observation) = fetch()
                        && sender.send(observation).is_err()
                    {
                        return;
                    }
                    wait = every;
                }
            });
        if let Err(error) = spawned {
            eprintln!("walled-garden: no weather refresh thread: {error}");
        }
        Self {
            observations,
            _stop: stop,
        }
    }

    /// The newest observation since the last call, if any. Allocates nothing.
    pub fn poll(&self) -> Option<Observation> {
        self.observations.try_iter().last()
    }
}

// ---------------------------------------------------------------------------------------------
// Made-up weather.

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Plausible weather for `station` on a local date and hour, the same for the same seed. The
/// day's character (its warmth, damp, wind, cloud and rain) is drawn once per date; the hour
/// shapes it through the day.
pub fn synthetic(
    station: &Station,
    cloud: &Station,
    seed: u64,
    when: LocalTime,
    fetched: u64,
) -> Observation {
    let day_key = (when.year as u64) << 16 | u64::from(when.yday);
    let mut rng = Rng::new(mix(seed ^ mix(day_key)));
    let tau = std::f64::consts::TAU;
    // 1 in mid-January, -1 in mid-July.
    let summer = (tau * (f64::from(when.yday) - 15.0) / 365.25).cos();
    // 1 at 3 pm, -1 at 3 am.
    let afternoon = (tau * (f64::from(when.hour) - 15.0) / 24.0).cos();
    let r = |rng: &mut Rng, lo: f64, hi: f64| f64::from(rng.range(lo as f32, hi as f32));

    let mean = 14.5 + 5.5 * summer - 0.0065 * station.height + r(&mut rng, -4.0, 4.0);
    let swing = 4.0 + 1.5 * summer + r(&mut rng, 0.0, 2.0);
    let temperature = mean + swing * afternoon;
    // Damper by night; some days are close all day.
    let spread = (r(&mut rng, 0.5, 9.0) * (0.6 + 0.4 * afternoon)).max(0.3);
    let dew_point = temperature - spread;
    let magnus = |t: f64| (17.625 * t / (243.04 + t)).exp();
    let humidity = (100.0 * magnus(dew_point) / magnus(temperature)).clamp(1.0, 100.0);
    let wind = r(&mut rng, 3.0, 25.0) * (0.75 + 0.25 * afternoon);
    let gust = wind * r(&mut rng, 1.3, 1.9);
    // Mostly from the north round to the south-west.
    let direction = (r(&mut rng, 0.0, 225.0) + 315.0).rem_euclid(360.0);
    // The feed's `pres` reads like sea-level pressure even at Ferny Creek (1023.7 hPa at
    // 513 m beside a 1024.7 at Moorabbin), so no correction for height.
    let pressure = r(&mut rng, 1006.0, 1030.0);
    let oktas = r(&mut rng, 0.0, 9.0).floor().min(8.0);
    let wet = rng.unit() < (0.3 - 0.15 * summer) as f32;
    let rate = if wet { r(&mut rng, 0.1, 2.0) } else { 0.0 };
    let hours_since_nine = (f64::from(when.hour) + 24.0 - 9.0) % 24.0;
    let round = |v: f64, places: i32| {
        let scale = 10f64.powi(places);
        (v * scale).round() / scale
    };
    Observation {
        station: station.wmo,
        lat: station.lat,
        lon: station.lon,
        height: station.height,
        time_utc: String::new(),
        time_local: format!(
            "{:04}-{:02}-{:02}T{:02}:00 (made up)",
            when.year, when.month, when.day, when.hour
        ),
        air_temperature: Some(round(temperature, 1)),
        dew_point: Some(round(dew_point, 1)),
        rel_humidity: Some(humidity.round()),
        wind_spd_kmh: Some(wind.round()),
        wind_dir_deg: Some(round(direction, -1) % 360.0),
        gust_kmh: Some(gust.round()),
        rainfall: Some(round(rate * hours_since_nine, 1)),
        pres: Some(round(pressure, 1)),
        cloud_station: cloud.wmo,
        cloud_oktas: Some(if wet { oktas.max(6.0) } else { oktas }),
        rain_mm_h: Some(round(rate, 1)),
        fetched,
    }
}

static MADE_UP_LOGGED: AtomicBool = AtomicBool::new(false);

/// Says once per process that the weather is made up.
pub fn log_made_up_once() {
    if !MADE_UP_LOGGED.swap(true, Ordering::Relaxed) {
        eprintln!("walled-garden: no cached weather and no feed yet; making up plausible weather");
    }
}

/// Where the weather came from.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Feed,
    /// The cache, and whether it was older than [`REFRESH_SECONDS`].
    Cache {
        stale: bool,
    },
    MadeUp,
}

/// The best observation to start from without waiting on the network: the cache, if it is for
/// these stations, else made-up weather.
pub fn initial(
    config: &Config,
    cache: Option<&Path>,
    seed: u64,
    now: u64,
) -> (Observation, Source) {
    if let Some(cached) = cache.and_then(read_cache).filter(|o| matches(o, config)) {
        let stale = is_stale(cached.fetched, now);
        return (cached, Source::Cache { stale });
    }
    (
        synthetic(
            config.station,
            config.cloud_station,
            seed,
            local_time(now),
            now,
        ),
        Source::MadeUp,
    )
}

// ---------------------------------------------------------------------------------------------
// Smoothing.

/// The weather in the units the visuals use, every value present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    pub temperature: f32,
    pub dew_point: f32,
    pub humidity: f32,
    pub wind_kmh: f32,
    pub gust_kmh: f32,
    /// Where the wind blows from, as a unit vector: east and north components.
    pub wind_from: [f32; 2],
    pub rain_mm_h: f32,
    pub pressure: f32,
    pub oktas: f32,
    /// Fog: 0 (clear) to 1 (thick), from how near the air is to its dew point.
    pub fog: f32,
}

/// Fog from the dew-point spread (degrees) and the humidity (percent): none at a 3 degree
/// spread or below 80 %, mist at about 1.5 degrees, thick when saturated.
fn fog_from(spread: f32, humidity: f32) -> f32 {
    let near = ((3.0 - spread) / 2.7).clamp(0.0, 1.0);
    let damp = ((humidity - 80.0) / 18.0).clamp(0.0, 1.0);
    near * damp
}

/// `GARDEN_WEATHER=oktas,fog,rain,wind_kmh,gust_kmh,dir_deg`: weather forced for dumps. An
/// empty or missing field leaves that value to the live or cached reading.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Forced {
    pub oktas: Option<f32>,
    /// 0 (clear) to 1 (thick).
    pub fog: Option<f32>,
    pub rain_mm_h: Option<f32>,
    pub wind_kmh: Option<f32>,
    pub gust_kmh: Option<f32>,
    /// Where the wind blows from, degrees clockwise from north.
    pub wind_dir_deg: Option<f32>,
}

impl Forced {
    /// Reads the six comma-separated fields; fewer is fine, more or a bad value is not.
    pub fn parse(text: &str) -> Result<Self, String> {
        let fields: Vec<&str> = text.split(',').map(str::trim).collect();
        if fields.len() > 6 {
            return Err(format!("{} fields, at most 6", fields.len()));
        }
        let names = ["oktas", "fog", "rain", "wind_kmh", "gust_kmh", "dir_deg"];
        let limits = [
            (0.0, 8.0),
            (0.0, 1.0),
            (0.0, 500.0),
            (0.0, 300.0),
            (0.0, 400.0),
            (f32::MIN, f32::MAX),
        ];
        let mut values = [None; 6];
        for (k, field) in fields.iter().enumerate() {
            if field.is_empty() {
                continue;
            }
            let value: f32 = field
                .parse()
                .ok()
                .filter(|v: &f32| v.is_finite())
                .ok_or_else(|| format!("{} {field:?} is not a number", names[k]))?;
            let (lo, hi) = limits[k];
            if !(lo..=hi).contains(&value) {
                return Err(format!("{} {value} is outside {lo}..={hi}", names[k]));
            }
            values[k] = Some(value);
        }
        let [oktas, fog, rain_mm_h, wind_kmh, gust_kmh, wind_dir_deg] = values;
        Ok(Self {
            oktas,
            fog,
            rain_mm_h,
            wind_kmh,
            gust_kmh,
            wind_dir_deg: wind_dir_deg.map(|d| d.rem_euclid(360.0)),
        })
    }

    /// From the environment, if set; a value that does not parse warns once and is ignored.
    pub fn from_env() -> Option<Self> {
        let text = std::env::var("GARDEN_WEATHER").ok()?;
        match Self::parse(&text) {
            Ok(forced) => Some(forced),
            Err(why) => {
                eprintln!("walled-garden: GARDEN_WEATHER {text:?}: {why}; using the real weather");
                None
            }
        }
    }

    /// Puts the forced values into `reading`. Gusts are never below the wind.
    pub fn apply(&self, reading: &mut Reading) {
        let set = |slot: &mut f32, value: Option<f32>| {
            if let Some(v) = value {
                *slot = v;
            }
        };
        set(&mut reading.oktas, self.oktas);
        set(&mut reading.fog, self.fog);
        set(&mut reading.rain_mm_h, self.rain_mm_h);
        set(&mut reading.wind_kmh, self.wind_kmh);
        set(&mut reading.gust_kmh, self.gust_kmh);
        reading.gust_kmh = reading.gust_kmh.max(reading.wind_kmh);
        if let Some(deg) = self.wind_dir_deg {
            let (east, north) = deg.to_radians().sin_cos();
            reading.wind_from = [east, north];
        }
    }
}

impl Default for Reading {
    /// A mild, still, half-cloudy day: what a missing value is taken to be.
    fn default() -> Self {
        Self {
            temperature: 14.0,
            dew_point: 8.0,
            humidity: 67.0,
            wind_kmh: 8.0,
            gust_kmh: 12.0,
            wind_from: [0.0, 1.0],
            rain_mm_h: 0.0,
            pressure: 1015.0,
            oktas: 4.0,
            fog: 0.0,
        }
    }
}

impl Reading {
    /// The reading of an observation; a value it lacks keeps the one in `held`.
    pub fn from_observation(observation: &Observation, held: Reading) -> Self {
        let pick = |value: Option<f64>, held: f32| value.map_or(held, |v| v as f32);
        let wind_from = observation.wind_dir_deg.map_or(held.wind_from, |deg| {
            let (east, north) = (deg as f32).to_radians().sin_cos();
            [east, north]
        });
        Self {
            temperature: pick(observation.air_temperature, held.temperature),
            dew_point: pick(observation.dew_point, held.dew_point),
            humidity: pick(observation.rel_humidity, held.humidity),
            wind_kmh: pick(observation.wind_spd_kmh, held.wind_kmh),
            gust_kmh: pick(observation.gust_kmh, held.gust_kmh),
            wind_from,
            rain_mm_h: pick(observation.rain_mm_h, 0.0),
            pressure: pick(observation.pres, held.pressure),
            oktas: pick(observation.cloud_oktas, held.oktas),
            fog: match (observation.air_temperature, observation.dew_point) {
                (Some(t), Some(d)) => fog_from(
                    (t - d) as f32,
                    pick(observation.rel_humidity, held.humidity),
                ),
                _ => held.fog,
            },
        }
    }

    /// Where the wind blows from, degrees clockwise from north.
    pub fn wind_direction(&self) -> f32 {
        self.wind_from[0]
            .atan2(self.wind_from[1])
            .to_degrees()
            .rem_euclid(360.0)
    }

    fn approach(&mut self, target: &Reading, k: f32) {
        let ease = |a: &mut f32, b: f32| *a += (b - *a) * k;
        ease(&mut self.temperature, target.temperature);
        ease(&mut self.dew_point, target.dew_point);
        ease(&mut self.humidity, target.humidity);
        ease(&mut self.wind_kmh, target.wind_kmh);
        ease(&mut self.gust_kmh, target.gust_kmh);
        ease(&mut self.rain_mm_h, target.rain_mm_h);
        ease(&mut self.pressure, target.pressure);
        ease(&mut self.oktas, target.oktas);
        ease(&mut self.fog, target.fog);
        // The direction turns the short way round: ease the vector and renormalise it.
        let [mut east, mut north] = self.wind_from;
        let [to_east, to_north] = target.wind_from;
        if east * to_east + north * to_north < -0.999 {
            // Exactly opposite, the eased vector would only shrink and flip back: nudge it
            // clockwise so it turns.
            let (s, c) = 0.05f32.sin_cos();
            (east, north) = (east * c + north * s, north * c - east * s);
        }
        ease(&mut east, to_east);
        ease(&mut north, to_north);
        let length = east.hypot(north);
        if length > 1e-6 {
            self.wind_from = [east / length, north / length];
        }
    }
}

/// The weather the visuals see: it eases towards each new reading over minutes, so nothing
/// drawn from it ever jumps.
#[derive(Clone, Debug)]
pub struct Weather {
    pub current: Reading,
    pub target: Reading,
}

impl Weather {
    /// Starts at a reading, already settled.
    pub fn new(reading: Reading) -> Self {
        Self {
            current: reading,
            target: reading,
        }
    }

    pub fn set_target(&mut self, reading: Reading) {
        self.target = reading;
    }

    /// Eases `dt` seconds towards the target. Allocates nothing.
    pub fn step(&mut self, dt: f64) {
        let k = 1.0 - (-dt.max(0.0) / SMOOTHING_SECONDS).exp();
        let target = self.target;
        self.current.approach(&target, k as f32);
    }
}

impl fmt::Display for Reading {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "  air_temperature  {:.1} °C", self.temperature)?;
        writeln!(f, "  dew_point        {:.1} °C", self.dew_point)?;
        writeln!(f, "  rel-humidity     {:.0} %", self.humidity)?;
        writeln!(
            f,
            "  wind             {:.0} km/h from {:.0}°, gusts {:.0} km/h",
            self.wind_kmh,
            self.wind_direction(),
            self.gust_kmh
        )?;
        writeln!(f, "  rain             {:.1} mm/h", self.rain_mm_h)?;
        writeln!(f, "  pres             {:.1} hPa", self.pressure)?;
        writeln!(f, "  cloud_oktas      {:.1}", self.oktas)?;
        writeln!(f, "  fog              {:.2}", self.fog)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::config::{CLOUD_STATIONS, STATIONS};

    const FEED: &str = include_str!("../../tests/fixtures/IDV60920-trimmed.xml");

    fn station(wmo: u32) -> &'static Station {
        STATIONS
            .iter()
            .chain(CLOUD_STATIONS.iter())
            .find(|s| s.wmo == wmo)
            .unwrap()
    }

    /// O'Shannassy Catchment, which reports no pressure, rainfall or cloud: in the fixture,
    /// but not a garden station.
    const OSHANNASSY: Station = Station {
        name: "O'Shannassy",
        wmo: 99828,
        lat: 0.0,
        lon: 0.0,
        height: 0.0,
        aliases: &[],
    };

    #[test]
    fn reads_ferny_creek_with_moorabbins_cloud() {
        let o = parse(FEED, station(94872), station(94870), 7).unwrap();
        assert_eq!(o.station, 94872);
        assert_eq!((o.lat, o.lon, o.height), (-37.8748, 145.3497, 512.9));
        assert_eq!(o.time_utc, "2026-12-18T03:30:00+00:00");
        assert_eq!(o.time_local, "2026-12-18T14:30:00+11:00");
        assert_eq!(o.air_temperature, Some(15.9));
        assert_eq!(o.dew_point, Some(9.1));
        assert_eq!(o.rel_humidity, Some(64.0));
        assert_eq!(o.wind_spd_kmh, Some(15.0));
        assert_eq!(o.wind_dir_deg, Some(116.0));
        assert_eq!(o.gust_kmh, Some(32.0));
        // Not rainfall_24hr, which follows it in the feed with the same prefix.
        assert_eq!(o.rainfall, Some(0.0));
        assert_eq!(o.pres, Some(1023.7));
        assert_eq!(o.cloud_station, 94870);
        assert_eq!(o.cloud_oktas, Some(3.0));
        assert_eq!(o.rain_mm_h, None);
        assert_eq!(o.fetched, 7);
    }

    #[test]
    fn reads_moorabbin_itself() {
        let o = parse(FEED, station(94870), station(94870), 0).unwrap();
        assert_eq!((o.lat, o.lon, o.height), (-37.98, 145.0962, 12.1));
        assert_eq!(o.pres, Some(1024.7));
        assert_eq!(o.cloud_oktas, Some(3.0));
    }

    #[test]
    fn a_station_missing_values_reads_as_missing() {
        let o = parse(FEED, &OSHANNASSY, station(94870), 0).unwrap();
        assert_eq!(o.air_temperature, Some(11.1));
        assert_eq!(o.rel_humidity, Some(65.0));
        assert_eq!(o.pres, None);
        assert_eq!(o.rainfall, None);
        assert_eq!(o.height, 1240.0);
        // As the cloud station, it has no cover to give.
        let o = parse(FEED, station(94872), &OSHANNASSY, 0).unwrap();
        assert_eq!(o.cloud_oktas, None);
        // A missing value keeps the one held.
        let held = Reading {
            pressure: 999.0,
            ..Reading::default()
        };
        assert_eq!(
            Reading::from_observation(&parse(FEED, &OSHANNASSY, station(94870), 0).unwrap(), held)
                .pressure,
            999.0
        );
    }

    #[test]
    fn a_station_not_in_the_feed_is_none() {
        // Mt Burnett is a garden station, trimmed out of the fixture.
        assert_eq!(parse(FEED, station(99827), station(94870), 0), None);
        assert_eq!(parse("", station(94872), station(94870), 0), None);
        assert_eq!(
            parse(
                "<station wmo-id=\"94872\"",
                station(94872),
                station(94870),
                0
            ),
            None
        );
    }

    #[test]
    fn attributes_match_whole_names() {
        let tag = r#"station bom-id="086266" xwmo-id="1" wmo-id="94872" lat="-37.8748""#;
        assert_eq!(attribute(tag, "wmo-id"), Some("94872"));
        assert_eq!(attribute(tag, "lat"), Some("-37.8748"));
        assert_eq!(attribute(tag, "lon"), None);
    }

    #[test]
    fn non_numbers_and_dashes_read_as_missing() {
        let body = r#"<element type="air_temperature">-</element><element type="pres"></element>
            <element type="dew_point">NaN</element><element type="gust_kmh">12</element>"#;
        assert_eq!(element(body, "air_temperature"), None);
        assert_eq!(element(body, "pres"), None);
        assert_eq!(element(body, "dew_point"), None);
        assert_eq!(element(body, "gust_kmh"), Some(12.0));
    }

    #[test]
    fn the_cache_round_trips() {
        let o = parse(FEED, station(94872), station(94870), 1_766_028_600)
            .unwrap()
            .with_rain_rate_since(None);
        let back = Observation::from_cache_text(&o.to_cache_text()).unwrap();
        assert_eq!(back, o);
        let missing = parse(FEED, &OSHANNASSY, &OSHANNASSY, 5).unwrap();
        assert_eq!(
            Observation::from_cache_text(&missing.to_cache_text()).unwrap(),
            missing
        );
        assert_eq!(
            Observation::from_cache_text("station=94872\ncloud_station=94870\n"),
            None
        );
        assert_eq!(
            Observation::from_cache_text("fetched=x\nstation=1\ncloud_station=2\n"),
            None
        );
    }

    #[test]
    fn the_cache_is_stale_after_30_minutes() {
        let fetched = 1_000_000;
        assert!(!is_stale(fetched, fetched));
        assert!(!is_stale(fetched, fetched + 29 * 60 + 59));
        assert!(is_stale(fetched, fetched + 30 * 60));
        assert!(is_stale(fetched, fetched + 86_400));
        // A small skew is fine; a fetch time far in the future is not to be trusted.
        assert!(!is_stale(fetched + 60, fetched));
        assert!(is_stale(fetched + 3600, fetched));
        assert!(is_stale(0, fetched));
    }

    #[test]
    fn the_cache_is_written_and_read_back() {
        let dir = env::temp_dir().join(format!("garden-cache-{}", std::process::id()));
        let path = dir.join("weather.txt");
        let o = parse(FEED, station(94872), station(94870), 42).unwrap();
        write_cache(&path, &o).unwrap();
        assert_eq!(read_cache(&path), Some(o));
        let config = Config::default();
        let (cached, source) = initial(&config, Some(&path), 1, 42 + 60);
        assert_eq!(source, Source::Cache { stale: false });
        assert_eq!(cached.air_temperature, Some(15.9));
        let (_, source) = initial(&config, Some(&path), 1, 42 + REFRESH_SECONDS);
        assert_eq!(source, Source::Cache { stale: true });
        // Another station's cache is not used.
        let viewbank = Config {
            station: station(95874),
            ..Config::default()
        };
        assert_eq!(initial(&viewbank, Some(&path), 1, 100).1, Source::MadeUp);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(initial(&config, Some(&path), 1, 100).1, Source::MadeUp);
    }

    #[test]
    fn reads_the_feeds_times() {
        assert_eq!(unix_time("1970-01-01T00:00:00+00:00"), Some(0));
        assert_eq!(unix_time("2026-12-18T03:30:00+00:00"), Some(1_797_564_600));
        assert_eq!(unix_time("2026-12-18T14:30:00+11:00"), Some(1_797_564_600));
        assert_eq!(unix_time("2000-03-01T00:00:00-01:30"), Some(951_874_200));
        assert_eq!(unix_time("2026-12-18 03:30:00+00:00"), None);
        assert_eq!(unix_time("2026-13-18T03:30:00+00:00"), None);
        assert_eq!(unix_time(""), None);
    }

    fn at(time_utc: &str, rainfall: f64) -> Observation {
        Observation {
            station: 94872,
            time_utc: time_utc.into(),
            rainfall: Some(rainfall),
            ..Observation::default()
        }
    }

    #[test]
    fn rain_rate_comes_from_the_change_in_rainfall() {
        let before = at("2026-12-18T03:00:00+00:00", 1.0);
        let rate = |o: Observation, p: &Observation| o.with_rain_rate_since(Some(p)).rain_mm_h;
        assert_eq!(
            rate(at("2026-12-18T03:30:00+00:00", 2.5), &before),
            Some(3.0)
        );
        assert_eq!(
            rate(at("2026-12-18T03:30:00+00:00", 1.0), &before),
            Some(0.0)
        );
        // The 9 am reset: what is there now all fell since.
        assert_eq!(
            rate(at("2026-12-18T03:30:00+00:00", 0.4), &before),
            Some(0.8)
        );
        // Too far apart, out of order, or another station: no rate.
        assert_eq!(rate(at("2026-12-18T12:00:00+00:00", 2.0), &before), None);
        assert_eq!(rate(at("2026-12-18T02:00:00+00:00", 2.0), &before), None);
        let elsewhere = Observation {
            station: 1,
            ..before.clone()
        };
        assert_eq!(rate(at("2026-12-18T03:30:00+00:00", 2.0), &elsewhere), None);
        // The same observation again keeps its rate.
        let rated = Observation {
            rain_mm_h: Some(1.5),
            ..before.clone()
        };
        assert_eq!(rate(before.clone(), &rated), Some(1.5));
    }

    fn when(year: i32, yday: u32, hour: u32) -> LocalTime {
        LocalTime {
            year,
            month: 1,
            day: 1,
            yday,
            hour,
            minute: 0,
        }
    }

    #[test]
    fn made_up_weather_is_the_same_for_a_seed_and_differs_between_seeds() {
        let make = |seed, w| synthetic(station(94872), station(94870), seed, w, 0);
        let w = when(2026, 351, 14);
        assert_eq!(make(7, w), make(7, w));
        assert_ne!(make(7, w), make(8, w));
        assert_ne!(make(7, w), make(7, when(2026, 352, 14)));
        assert_ne!(
            make(7, w).air_temperature,
            make(7, when(2026, 351, 3)).air_temperature
        );
    }

    #[test]
    fn made_up_weather_is_plausible() {
        for seed in 0..200 {
            for (yday, hour) in [(15, 15), (15, 4), (196, 15), (196, 4), (100, 9)] {
                let o = synthetic(
                    station(94872),
                    station(94870),
                    seed,
                    when(2026, yday, hour),
                    0,
                );
                let t = o.air_temperature.unwrap();
                let d = o.dew_point.unwrap();
                assert!((-5.0..42.0).contains(&t), "{t}");
                assert!(d < t, "{d} {t}");
                assert!((1.0..=100.0).contains(&o.rel_humidity.unwrap()));
                assert!((0.0..=8.0).contains(&o.cloud_oktas.unwrap()));
                assert!((0.0..360.0).contains(&o.wind_dir_deg.unwrap()));
                assert!(o.gust_kmh.unwrap() >= o.wind_spd_kmh.unwrap());
                assert!(o.rainfall.unwrap() >= 0.0 && o.rain_mm_h.unwrap() >= 0.0);
                assert!((900.0..1040.0).contains(&o.pres.unwrap()));
            }
        }
        // Summer afternoons are warmer than winter nights, on average.
        let mean = |yday, hour| {
            (0..100)
                .map(|seed| {
                    synthetic(
                        station(94872),
                        station(94870),
                        seed,
                        when(2026, yday, hour),
                        0,
                    )
                    .air_temperature
                    .unwrap()
                })
                .sum::<f64>()
                / 100.0
        };
        assert!(mean(15, 15) > mean(196, 4) + 8.0);
    }

    #[test]
    fn garden_weather_forces_some_fields_and_leaves_the_rest() {
        let forced = Forced::parse("2,,,45,70,270").unwrap();
        assert_eq!(forced.oktas, Some(2.0));
        assert_eq!(forced.fog, None);
        assert_eq!(forced.rain_mm_h, None);
        assert_eq!(forced.wind_kmh, Some(45.0));
        assert_eq!(forced.gust_kmh, Some(70.0));
        assert_eq!(forced.wind_dir_deg, Some(270.0));
        let held = Reading {
            rain_mm_h: 1.5,
            fog: 0.25,
            ..Reading::default()
        };
        let mut reading = held;
        forced.apply(&mut reading);
        assert_eq!(reading.oktas, 2.0);
        assert_eq!((reading.rain_mm_h, reading.fog), (1.5, 0.25));
        assert_eq!((reading.wind_kmh, reading.gust_kmh), (45.0, 70.0));
        assert!((reading.wind_direction() - 270.0).abs() < 1e-3);
        // Fewer fields are fine; a calm forced wind keeps gusts no lower than it.
        let calm = Forced::parse("8,0.5,0,0").unwrap();
        let mut reading = Reading {
            gust_kmh: 30.0,
            ..Reading::default()
        };
        calm.apply(&mut reading);
        assert_eq!(
            (reading.oktas, reading.fog, reading.wind_kmh),
            (8.0, 0.5, 0.0)
        );
        assert_eq!(reading.gust_kmh, 30.0);
        let mut reading = Reading::default();
        Forced::parse(",,,40,10").unwrap().apply(&mut reading);
        assert_eq!(reading.gust_kmh, 40.0);
        // Directions wrap.
        assert_eq!(Forced::parse(",,,,,-90").unwrap().wind_dir_deg, Some(270.0));
        for bad in [
            "9",
            ",2",
            "a",
            ",,-1",
            "1,2,3,4,5,6,7",
            ",,,nan",
            ",,,,,inf",
        ] {
            assert!(Forced::parse(bad).is_err(), "{bad:?}");
        }
        // Empty forces nothing.
        assert_eq!(Forced::parse("").unwrap(), Forced::default());
    }

    #[test]
    fn fog_comes_with_air_at_its_dew_point() {
        assert_eq!(fog_from(5.0, 99.0), 0.0);
        assert_eq!(fog_from(0.0, 78.0), 0.0);
        assert_eq!(fog_from(0.0, 100.0), 1.0);
        // Mist at a 1.5 degree spread (about 90 %), thick fog at 0.3 degrees and 98 %.
        let mist = fog_from(1.5, 90.0);
        assert!((0.2..0.45).contains(&mist), "mist {mist}");
        let thick = fog_from(0.3, 98.0);
        assert!(thick > 0.9, "thick fog {thick}");
    }

    #[test]
    fn the_refresher_refetches_on_its_interval_and_rides_out_failures_quietly() {
        use std::sync::{
            Arc,
            atomic::{AtomicU32, Ordering},
        };
        // The first two tries fail, as with no network at startup; then each try brings a
        // newer reading.
        let tries = Arc::new(AtomicU32::new(0));
        let counter = Arc::clone(&tries);
        let refresher = Refresher::spawn_with(
            move || {
                let n = counter.fetch_add(1, Ordering::Relaxed);
                if n < 2 {
                    return Err("no network".into());
                }
                Ok(Observation {
                    air_temperature: Some(f64::from(n)),
                    ..Observation::default()
                })
            },
            Duration::ZERO,
            Duration::from_millis(20),
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let mut seen = Vec::new();
        while seen.len() < 3 && std::time::Instant::now() < deadline {
            if let Some(o) = refresher.poll() {
                seen.push(o.air_temperature.unwrap());
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(seen.len() >= 3, "only {seen:?} arrived");
        // Nothing from the failed tries; each later one newer than the last.
        assert!(seen[0] >= 2.0, "{seen:?}");
        assert!(seen.windows(2).all(|w| w[1] > w[0]), "{seen:?}");
        assert!(tries.load(Ordering::Relaxed) >= 5);
    }

    #[test]
    fn garden_refresh_shortens_the_interval_only_when_sensible() {
        // SAFETY: no other test reads or writes GARDEN_REFRESH_S.
        let set = |v: Option<&str>| unsafe {
            match v {
                Some(v) => std::env::set_var("GARDEN_REFRESH_S", v),
                None => std::env::remove_var("GARDEN_REFRESH_S"),
            }
        };
        set(None);
        assert_eq!(
            refresh_every(),
            (Duration::from_secs(REFRESH_SECONDS), false)
        );
        set(Some("60"));
        assert_eq!(refresh_every(), (Duration::from_secs(60), true));
        for bad in ["3", "oops", "100000"] {
            set(Some(bad));
            assert!(!refresh_every().1, "{bad}");
        }
        set(None);
    }

    #[test]
    fn smoothing_eases_in_over_minutes_and_never_jumps() {
        let mut weather = Weather::new(Reading {
            temperature: 10.0,
            oktas: 0.0,
            ..Reading::default()
        });
        weather.set_target(Reading {
            temperature: 20.0,
            oktas: 8.0,
            ..Reading::default()
        });
        // One frame moves it a hair.
        weather.step(1.0 / 30.0);
        assert!(
            weather.current.temperature - 10.0 < 0.01,
            "{}",
            weather.current.temperature
        );
        // One time constant in: about 63 % of the way, never past the target.
        let mut steps = 0.0;
        while steps < SMOOTHING_SECONDS {
            weather.step(1.0);
            steps += 1.0;
            assert!(weather.current.oktas <= 8.0);
        }
        let t = weather.current.temperature;
        assert!((15.9..16.5).contains(&t), "{t}");
        for _ in 0..3600 {
            weather.step(1.0);
        }
        assert!((weather.current.temperature - 20.0).abs() < 0.01);
    }

    #[test]
    fn the_wind_turns_the_short_way_round() {
        let from = |deg: f64| {
            let o = Observation {
                wind_dir_deg: Some(deg),
                ..Observation::default()
            };
            Reading::from_observation(&o, Reading::default())
        };
        let mut weather = Weather::new(from(350.0));
        weather.set_target(from(10.0));
        let mut seen = Vec::new();
        for _ in 0..1200 {
            weather.step(1.0);
            seen.push(weather.current.wind_direction());
        }
        // Through north, never round by the south.
        assert!(seen.iter().all(|d| *d >= 349.0 || *d <= 11.0), "{seen:?}");
        assert!((weather.current.wind_direction() - 10.0).abs() < 0.5);
        // Straight opposite still settles.
        let mut weather = Weather::new(from(0.0));
        weather.set_target(from(180.0));
        for _ in 0..3600 {
            weather.step(1.0);
        }
        assert!((weather.current.wind_direction() - 180.0).abs() < 0.5);
    }
}
