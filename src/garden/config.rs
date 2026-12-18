//! walled-garden's settings: `screensaver.walled_garden` in `~/.config/omarchy/shell.json`,
//! overridden by `--station`, `--cloud-station` and `--clock`. A bad value warns and falls back
//! to its default; nothing here ever stops the effect starting.

use std::{env, fmt, fs, path::PathBuf};

use super::json::{self, Value};

/// A BOM observing station, with built-in coordinates for when there is no feed.
#[derive(Debug, PartialEq)]
pub struct Station {
    pub name: &'static str,
    pub wmo: u32,
    pub lat: f64,
    pub lon: f64,
    /// Metres above sea level.
    pub height: f64,
    /// Other names it answers to, compared like the name.
    pub(super) aliases: &'static [&'static str],
}

/// The stations a garden can stand at, along the line east from Melbourne. Coordinates are
/// the feed's own (IDV60920, 2026-12-18).
pub const STATIONS: [Station; 5] = [
    Station {
        name: "Melbourne (Olympic Park)",
        wmo: 95936,
        lat: -37.8255,
        lon: 144.9816,
        height: 7.53,
        aliases: &["Melbourne", "Olympic Park"],
    },
    Station {
        name: "Viewbank",
        wmo: 95874,
        lat: -37.7408,
        lon: 145.0972,
        height: 66.1,
        aliases: &[],
    },
    Station {
        name: "Ferny Creek",
        wmo: 94872,
        lat: -37.8748,
        lon: 145.3497,
        height: 512.9,
        aliases: &[],
    },
    Station {
        name: "Coldstream",
        wmo: 94864,
        lat: -37.7239,
        lon: 145.4092,
        height: 83.0,
        aliases: &[],
    },
    Station {
        name: "Mt Burnett",
        wmo: 99827,
        lat: -37.9730,
        lon: 145.4956,
        height: 308.0,
        aliases: &["Mount Burnett", "Mt Burnett (CFA)"],
    },
];

/// Stations near Melbourne that report `cloud_oktas`.
pub const CLOUD_STATIONS: [Station; 6] = [
    Station {
        name: "Moorabbin Airport",
        wmo: 94870,
        lat: -37.98,
        lon: 145.0962,
        height: 12.1,
        aliases: &["Moorabbin"],
    },
    Station {
        name: "Melbourne Airport",
        wmo: 94866,
        lat: -37.6654,
        lon: 144.8329,
        height: 113.4,
        aliases: &["Tullamarine"],
    },
    Station {
        name: "Essendon Airport",
        wmo: 95866,
        lat: -37.7276,
        lon: 144.9066,
        height: 78.4,
        aliases: &["Essendon"],
    },
    Station {
        name: "Laverton",
        wmo: 94865,
        lat: -37.8565,
        lon: 144.7565,
        height: 20.1,
        aliases: &[],
    },
    Station {
        name: "Point Cook",
        wmo: 95941,
        lat: -37.9273,
        lon: 144.7566,
        height: 3.13,
        aliases: &[],
    },
    Station {
        name: "Avalon",
        wmo: 94854,
        lat: -38.0288,
        lon: 144.4783,
        height: 10.6,
        aliases: &["Avalon Airport"],
    },
];

const DEFAULT_STATION: usize = 2;
const DEFAULT_CLOUD_STATION: usize = 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockStyle {
    /// 24-hour.
    Digital,
    Analog,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corner {
    TopRight,
    TopLeft,
    BottomRight,
    BottomLeft,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockSize {
    Small,
    Medium,
    Large,
    /// A height in pixels.
    Pixels(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clock {
    pub style: ClockStyle,
    pub position: Corner,
    pub size: ClockSize,
}

impl Default for Clock {
    fn default() -> Self {
        Self {
            style: ClockStyle::Digital,
            position: Corner::TopRight,
            size: ClockSize::Small,
        }
    }
}

/// A pixel clock height is clamped to this range.
const CLOCK_PIXELS: std::ops::RangeInclusive<u32> = 8..=1024;

#[derive(Debug, PartialEq)]
pub struct Config {
    pub station: &'static Station,
    pub cloud_station: &'static Station,
    /// `None` is `"off"`.
    pub clock: Option<Clock>,
    /// Whether the night sky shows the constellation figures.
    pub constellations: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            station: &STATIONS[DEFAULT_STATION],
            cloud_station: &CLOUD_STATIONS[DEFAULT_CLOUD_STATION],
            clock: Some(Clock::default()),
            constellations: true,
        }
    }
}

/// The command-line overrides, as given.
#[derive(Clone, Debug, Default)]
pub struct Flags {
    pub station: Option<String>,
    pub cloud_station: Option<String>,
    pub clock: Option<String>,
    pub constellations: Option<String>,
}

/// The settings from `~/.config/omarchy/shell.json` and `flags`, warning on stderr about any
/// value it could not use.
pub fn load(flags: &Flags) -> Config {
    let text = env::var_os("HOME").and_then(|home| {
        fs::read_to_string(PathBuf::from(home).join(".config/omarchy/shell.json")).ok()
    });
    resolve(text.as_deref(), flags, &mut |warning| {
        eprintln!("walled-garden: {warning}");
    })
}

/// The settings from a shell.json's text (if any) and `flags`, which win. Each value that cannot
/// be used goes to `warn` and leaves its default.
pub fn resolve(shell_json: Option<&str>, flags: &Flags, warn: &mut dyn FnMut(String)) -> Config {
    let mut config = Config::default();
    let section = match shell_json.map(json::parse) {
        Some(Some(root)) => root
            .get("screensaver")
            .and_then(|s| s.get("walled_garden"))
            .cloned(),
        Some(None) => {
            warn("shell.json is not valid JSON; using the default settings".into());
            None
        }
        None => None,
    };
    if let Some(section) = &section
        && !matches!(section, Value::Object(_))
    {
        warn(format!(
            "screensaver.walled_garden should be an object, not {}; using the default settings",
            section.describe()
        ));
    }
    let setting = |key: &str| section.as_ref().and_then(|s| s.get(key));

    if let Some(value) = setting("station") {
        set_station(&mut config.station, "station", value, &STATIONS, warn);
    }
    if let Some(value) = setting("cloud_station") {
        set_station(
            &mut config.cloud_station,
            "cloud_station",
            value,
            &CLOUD_STATIONS,
            warn,
        );
    }
    if let Some(value) = setting("clock") {
        config.clock = clock_from_json(value, warn);
    }
    if let Some(value) = setting("constellations") {
        match value {
            Value::Bool(on) => config.constellations = *on,
            other => warn(format!(
                "constellations {} should be true or false; using true",
                other.describe()
            )),
        }
    }

    if let Some(name) = &flags.station {
        set_station(
            &mut config.station,
            "--station",
            &Value::String(name.clone()),
            &STATIONS,
            warn,
        );
    }
    if let Some(name) = &flags.cloud_station {
        set_station(
            &mut config.cloud_station,
            "--cloud-station",
            &Value::String(name.clone()),
            &CLOUD_STATIONS,
            warn,
        );
    }
    if let Some(spec) = &flags.clock {
        config.clock = clock_from_flag(spec, warn);
    }
    if let Some(word) = &flags.constellations {
        match word.trim().to_ascii_lowercase().as_str() {
            "on" | "true" => config.constellations = true,
            "off" | "false" => config.constellations = false,
            _ => warn(format!(
                "--constellations {word:?} is not on or off; using {}",
                if config.constellations { "on" } else { "off" }
            )),
        }
    }
    config
}

/// Lower-case letters and digits only, so "MT  BURNETT (cfa)" matches "Mt Burnett (CFA)".
fn fold(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// The station named or numbered by `value`: a name or alias, any case, or a WMO id as a
/// string or a number.
pub fn find_station<'a>(value: &Value, stations: &'a [Station]) -> Option<&'a Station> {
    let wmo = match value {
        Value::Number(n) if n.fract() == 0.0 && *n > 0.0 => Some(*n as u32),
        Value::String(s) => s.trim().parse::<u32>().ok(),
        _ => None,
    };
    if let Some(wmo) = wmo {
        return stations.iter().find(|s| s.wmo == wmo);
    }
    let wanted = fold(value.as_str()?);
    if wanted.is_empty() {
        return None;
    }
    stations
        .iter()
        .find(|s| fold(s.name) == wanted || s.aliases.iter().any(|a| fold(a) == wanted))
}

fn set_station(
    slot: &mut &'static Station,
    key: &str,
    value: &Value,
    stations: &'static [Station],
    warn: &mut dyn FnMut(String),
) {
    match find_station(value, stations) {
        Some(station) => *slot = station,
        None => {
            let names: Vec<String> = stations
                .iter()
                .map(|s| format!("{} ({})", s.name, s.wmo))
                .collect();
            warn(format!(
                "{key} {} is not one of {}; using {}",
                value.describe(),
                names.join(", "),
                slot.name
            ));
        }
    }
}

fn style(word: &str) -> Option<ClockStyle> {
    match word.trim().to_ascii_lowercase().as_str() {
        "digital" => Some(ClockStyle::Digital),
        "analog" | "analogue" => Some(ClockStyle::Analog),
        _ => None,
    }
}

fn corner(word: &str) -> Option<Corner> {
    match word.trim().to_ascii_lowercase().as_str() {
        "top-right" => Some(Corner::TopRight),
        "top-left" => Some(Corner::TopLeft),
        "bottom-right" => Some(Corner::BottomRight),
        "bottom-left" => Some(Corner::BottomLeft),
        _ => None,
    }
}

fn size_word(word: &str) -> Option<ClockSize> {
    let word = word.trim().to_ascii_lowercase();
    match word.as_str() {
        "small" => Some(ClockSize::Small),
        "medium" => Some(ClockSize::Medium),
        "large" => Some(ClockSize::Large),
        _ => {
            let digits = word.strip_suffix("px").unwrap_or(&word);
            pixels(digits.parse::<f64>().ok()?)
        }
    }
}

fn pixels(n: f64) -> Option<ClockSize> {
    (n.is_finite() && n.fract() == 0.0 && n > 0.0)
        .then(|| ClockSize::Pixels((n as u32).clamp(*CLOCK_PIXELS.start(), *CLOCK_PIXELS.end())))
}

/// `"off"`, or an object of `style`, `position` and `size`, each defaulting on its own.
fn clock_from_json(value: &Value, warn: &mut dyn FnMut(String)) -> Option<Clock> {
    let mut clock = Clock::default();
    match value {
        Value::String(s) if s.trim().eq_ignore_ascii_case("off") => return None,
        Value::Object(_) => {}
        other => {
            warn(format!(
                "clock {} should be \"off\" or an object; using the default clock",
                other.describe()
            ));
            return Some(clock);
        }
    }
    if let Some(v) = value.get("style") {
        match v.as_str().and_then(style) {
            Some(s) => clock.style = s,
            None => warn(format!(
                "clock.style {} is not digital or analog; using digital",
                v.describe()
            )),
        }
    }
    if let Some(v) = value.get("position") {
        match v.as_str().and_then(corner) {
            Some(c) => clock.position = c,
            None => warn(format!(
                "clock.position {} is not top-right, top-left, bottom-right or bottom-left; using top-right",
                v.describe()
            )),
        }
    }
    if let Some(v) = value.get("size") {
        let size = match v {
            Value::String(s) => size_word(s),
            Value::Number(n) => pixels(*n),
            _ => None,
        };
        match size {
            Some(s) => clock.size = s,
            None => warn(format!(
                "clock.size {} is not small, medium, large or a pixel height; using small",
                v.describe()
            )),
        }
    }
    Some(clock)
}

/// `--clock off`, or a comma-separated list of a style, a corner and a size in any order, each
/// defaulting on its own: `--clock analog,bottom-left,120`.
fn clock_from_flag(spec: &str, warn: &mut dyn FnMut(String)) -> Option<Clock> {
    if spec.trim().eq_ignore_ascii_case("off") {
        return None;
    }
    let mut clock = Clock::default();
    for word in spec.split(',').map(str::trim).filter(|w| !w.is_empty()) {
        if let Some(s) = style(word) {
            clock.style = s;
        } else if let Some(c) = corner(word) {
            clock.position = c;
        } else if let Some(s) = size_word(word) {
            clock.size = s;
        } else {
            warn(format!(
                "--clock {word:?} is not off, a style (digital, analog), a corner (top-right, …) or a size (small, medium, large, N); ignored"
            ));
        }
    }
    Some(clock)
}

impl fmt::Display for Station {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (WMO {})", self.name, self.wmo)
    }
}

impl fmt::Display for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "station        {}", self.station)?;
        writeln!(f, "cloud_station  {}", self.cloud_station)?;
        match &self.clock {
            None => writeln!(f, "clock          off")?,
            Some(clock) => {
                let style = match clock.style {
                    ClockStyle::Digital => "digital (24-hour)",
                    ClockStyle::Analog => "analog",
                };
                let position = match clock.position {
                    Corner::TopRight => "top-right",
                    Corner::TopLeft => "top-left",
                    Corner::BottomRight => "bottom-right",
                    Corner::BottomLeft => "bottom-left",
                };
                let size = match clock.size {
                    ClockSize::Small => "small".to_owned(),
                    ClockSize::Medium => "medium".to_owned(),
                    ClockSize::Large => "large".to_owned(),
                    ClockSize::Pixels(px) => format!("{px} px"),
                };
                writeln!(f, "clock          {style}, {position}, {size}")?;
            }
        }
        let figures = if self.constellations { "on" } else { "off" };
        writeln!(f, "constellations {figures}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolved(shell_json: Option<&str>, flags: &Flags) -> (Config, Vec<String>) {
        let mut warnings = Vec::new();
        let config = resolve(shell_json, flags, &mut |w| warnings.push(w));
        (config, warnings)
    }

    fn from_json(shell_json: &str) -> (Config, Vec<String>) {
        resolved(Some(shell_json), &Flags::default())
    }

    #[test]
    fn defaults_to_ferny_creek_moorabbin_and_a_small_digital_clock() {
        for text in [
            None,
            Some(r#"{"idle": {"screensaver": 150}}"#),
            Some(r#"{"screensaver": {"font": "Iosevka"}}"#),
            Some(r#"{"screensaver": {"walled_garden": {}}}"#),
        ] {
            let (config, warnings) = resolved(text, &Flags::default());
            assert_eq!(config.station.wmo, 94872, "{text:?}");
            assert_eq!(config.cloud_station.wmo, 94870, "{text:?}");
            assert_eq!(
                config.clock,
                Some(Clock {
                    style: ClockStyle::Digital,
                    position: Corner::TopRight,
                    size: ClockSize::Small,
                }),
                "{text:?}"
            );
            assert!(warnings.is_empty(), "{text:?}: {warnings:?}");
        }
    }

    #[test]
    fn reads_every_setting() {
        let (config, warnings) = from_json(
            r#"{"screensaver": {"font": "x", "walled_garden": {
                "station": "viewbank", "cloud_station": 94866,
                "clock": {"style": "Analog", "position": "bottom-left", "size": 96}}}}"#,
        );
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(config.station.name, "Viewbank");
        assert_eq!(config.cloud_station.name, "Melbourne Airport");
        assert_eq!(
            config.clock,
            Some(Clock {
                style: ClockStyle::Analog,
                position: Corner::BottomLeft,
                size: ClockSize::Pixels(96),
            })
        );
    }

    #[test]
    fn finds_stations_by_any_case_alias_or_wmo_id() {
        let find = |text: &str| find_station(&Value::String(text.into()), &STATIONS).map(|s| s.wmo);
        assert_eq!(find("MELBOURNE (OLYMPIC PARK)"), Some(95936));
        assert_eq!(find("olympic park"), Some(95936));
        assert_eq!(find("Viewbank"), Some(95874));
        assert_eq!(find("ferny creek"), Some(94872));
        assert_eq!(find("Coldstream"), Some(94864));
        assert_eq!(find("mount burnett"), Some(99827));
        assert_eq!(find("Mt Burnett (CFA)"), Some(99827));
        for id in [95936, 95874, 94872, 94864, 99827] {
            assert_eq!(find(&id.to_string()), Some(id));
            assert_eq!(
                find_station(&Value::Number(f64::from(id)), &STATIONS).map(|s| s.wmo),
                Some(id)
            );
        }
        assert_eq!(find("Moorabbin Airport"), None, "not a garden station");
        assert_eq!(find("94870"), None, "not a garden station");
        assert_eq!(find(""), None);
        assert_eq!(find("()"), None);
    }

    #[test]
    fn bad_values_warn_and_fall_back_to_their_defaults() {
        let cases = [
            (r#"{"station": "Atlantis"}"#, "station \"Atlantis\""),
            (r#"{"station": 12345}"#, "station 12345"),
            (r#"{"station": true}"#, "station true"),
            (
                r#"{"cloud_station": "Ferny Creek"}"#,
                "cloud_station \"Ferny Creek\"",
            ),
            (r#"{"clock": "on"}"#, "clock \"on\""),
            (r#"{"clock": {"style": "sundial"}}"#, "clock.style"),
            (r#"{"clock": {"position": "middle"}}"#, "clock.position"),
            (r#"{"clock": {"size": "huge"}}"#, "clock.size"),
            (r#"{"clock": {"size": -4}}"#, "clock.size"),
            (r#"{"clock": {"size": 12.5}}"#, "clock.size"),
        ];
        let default = Config::default();
        for (section, expected) in cases {
            let text = format!(r#"{{"screensaver": {{"walled_garden": {section}}}}}"#);
            let (config, warnings) = from_json(&text);
            assert_eq!(config, default, "{section}");
            assert_eq!(warnings.len(), 1, "{section}: {warnings:?}");
            assert!(warnings[0].starts_with(expected), "{section}: {warnings:?}");
        }
    }

    #[test]
    fn one_bad_field_keeps_the_good_ones() {
        let (config, warnings) = from_json(
            r#"{"screensaver": {"walled_garden": {"station": "nowhere", "cloud_station": "laverton",
                "clock": {"style": "analog", "position": "nowhere", "size": "large"}}}}"#,
        );
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert_eq!(config.station.wmo, 94872);
        assert_eq!(config.cloud_station.wmo, 94865);
        assert_eq!(
            config.clock,
            Some(Clock {
                style: ClockStyle::Analog,
                position: Corner::TopRight,
                size: ClockSize::Large,
            })
        );
    }

    #[test]
    fn a_broken_file_or_section_warns_and_uses_the_defaults() {
        for text in [
            "{not json",
            r#"{"screensaver": {"walled_garden": "Ferny Creek"}}"#,
        ] {
            let (config, warnings) = from_json(text);
            assert_eq!(config, Config::default(), "{text}");
            assert_eq!(warnings.len(), 1, "{text}: {warnings:?}");
        }
    }

    #[test]
    fn the_clock_can_be_off_and_pixel_sizes_are_clamped() {
        let (config, _) = from_json(r#"{"screensaver": {"walled_garden": {"clock": "OFF"}}}"#);
        assert_eq!(config.clock, None);
        let size = |s: &str| {
            let text =
                format!(r#"{{"screensaver": {{"walled_garden": {{"clock": {{"size": {s}}}}}}}}}"#);
            from_json(&text).0.clock.unwrap().size
        };
        assert_eq!(size("\"48px\""), ClockSize::Pixels(48));
        assert_eq!(size("\"48\""), ClockSize::Pixels(48));
        assert_eq!(size("2"), ClockSize::Pixels(8));
        assert_eq!(size("100000"), ClockSize::Pixels(1024));
        assert_eq!(size("\"Medium\""), ClockSize::Medium);
    }

    #[test]
    fn constellations_default_on_and_the_file_and_flag_can_turn_them_off() {
        assert!(Config::default().constellations);
        let file = |v: &str| {
            from_json(&format!(
                r#"{{"screensaver": {{"walled_garden": {{"constellations": {v}}}}}}}"#
            ))
        };
        let (config, warnings) = file("false");
        assert!(
            !config.constellations && warnings.is_empty(),
            "{warnings:?}"
        );
        assert!(file("true").0.constellations);
        let (config, warnings) = file("\"no\"");
        assert!(config.constellations && warnings.len() == 1, "{warnings:?}");
        let flag = |word: &str, text: Option<&str>| {
            let flags = Flags {
                constellations: Some(word.into()),
                ..Flags::default()
            };
            resolved(text, &flags)
        };
        let off = r#"{"screensaver": {"walled_garden": {"constellations": false}}}"#;
        assert!(!flag("off", None).0.constellations);
        assert!(flag("ON", Some(off)).0.constellations);
        let (config, warnings) = flag("dim", Some(off));
        assert!(
            !config.constellations && warnings.len() == 1,
            "{warnings:?}"
        );
        assert!(config.to_string().contains("constellations off"));
    }

    #[test]
    fn flags_override_the_file() {
        let text = r#"{"screensaver": {"walled_garden": {"station": "Viewbank", "clock": "off"}}}"#;
        let flags = Flags {
            station: Some("99827".into()),
            cloud_station: Some("essendon".into()),
            clock: Some("analog, bottom-right, 64".into()),
            constellations: None,
        };
        let (config, warnings) = resolved(Some(text), &flags);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(config.station.name, "Mt Burnett");
        assert_eq!(config.cloud_station.name, "Essendon Airport");
        assert_eq!(
            config.clock,
            Some(Clock {
                style: ClockStyle::Analog,
                position: Corner::BottomRight,
                size: ClockSize::Pixels(64),
            })
        );
        let off = Flags {
            clock: Some("off".into()),
            ..Flags::default()
        };
        assert_eq!(resolved(None, &off).0.clock, None);
    }

    #[test]
    fn a_bad_flag_warns_and_keeps_what_the_file_said() {
        let text = r#"{"screensaver": {"walled_garden": {"station": "Coldstream"}}}"#;
        let flags = Flags {
            station: Some("Atlantis".into()),
            cloud_station: None,
            clock: Some("analog,sideways".into()),
            constellations: None,
        };
        let (config, warnings) = resolved(Some(text), &flags);
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(
            warnings[0].starts_with("--station \"Atlantis\""),
            "{warnings:?}"
        );
        assert!(
            warnings[1].starts_with("--clock \"sideways\""),
            "{warnings:?}"
        );
        assert_eq!(config.station.name, "Coldstream");
        assert_eq!(config.clock.unwrap().style, ClockStyle::Analog);
    }
}
