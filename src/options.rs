use std::{env, fs, path::PathBuf};

use anyhow::{Context, Result, bail};

#[derive(Clone, Debug)]
pub struct Options {
    pub force: bool,
    pub headless: bool,
    pub input_path: Option<PathBuf>,
    pub effect: Option<String>,
    pub cols: i32,
    pub rows: i32,
    pub frames: usize,
    /// The headless pixel size of a scene.
    pub size: (i32, i32),
    pub canvas_width: i32,
    pub canvas_height: i32,
    pub reuse_canvas: bool,
    pub anchor_canvas: String,
    pub anchor_text: String,
    pub no_eol: bool,
    pub no_restore_cursor: bool,
    pub seed: Option<u64>,
    pub include_effects: Vec<String>,
    pub exclude_effects: Vec<String>,
    /// skyfall's mood: night, dawn, gloaming, or auto by the local hour.
    pub mood: String,
    /// skyfall's sky over this place, rather than the time zone's.
    pub location: Option<crate::celestial::Observer>,
    /// walled-garden's overrides of `screensaver.walled_garden` in shell.json.
    pub station: Option<String>,
    pub cloud_station: Option<String>,
    pub clock: Option<String>,
    pub constellations: Option<String>,
    /// Print walled-garden's settings and weather, then exit.
    pub weather: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            force: false,
            headless: false,
            input_path: None,
            effect: None,
            cols: 0,
            rows: 0,
            frames: 30,
            size: (1920, 1080),
            canvas_width: 0,
            canvas_height: 0,
            reuse_canvas: true,
            anchor_canvas: "c".into(),
            anchor_text: "c".into(),
            no_eol: true,
            no_restore_cursor: true,
            seed: None,
            include_effects: Vec::new(),
            exclude_effects: Vec::new(),
            mood: "auto".into(),
            location: None,
            station: None,
            cloud_station: None,
            clock: None,
            constellations: None,
            weather: false,
        }
    }
}

pub fn parse() -> Result<Option<Options>> {
    parse_from(env::args().skip(1))
}

fn parse_from(args: impl IntoIterator<Item = String>) -> Result<Option<Options>> {
    let args: Vec<String> = args.into_iter().collect();
    let mut out = Options::default();
    let mut i = 0;
    while i < args.len() {
        let raw = &args[i];
        let (key, inline) = raw
            .strip_prefix("--")
            .and_then(|rest| {
                rest.split_once('=')
                    .map(|(k, v)| (format!("--{k}"), Some(v)))
            })
            .unwrap_or_else(|| (raw.clone(), None));
        let mut take = |name: &str| -> Result<String> {
            if let Some(value) = inline {
                return Ok(value.to_owned());
            }
            i += 1;
            args.get(i)
                .cloned()
                .with_context(|| format!("{name} needs a value"))
        };
        let int = |name: &str, value: String| -> Result<i32> {
            value
                .parse()
                .with_context(|| format!("{name} expects an integer, got '{value}'"))
        };
        match key.as_str() {
            "force" | "--force" => out.force = true,
            "-h" | "--help" => return Ok(None),
            "-i" | "--input" | "--input-file" => out.input_path = Some(take("--input")?.into()),
            "--effect" => out.effect = Some(take("--effect")?),
            "-R" | "--random-effect" | "--random" => out.effect = None,
            "--include-effects" => out.include_effects = split_list(&take("--include-effects")?),
            "--exclude-effects" => out.exclude_effects = split_list(&take("--exclude-effects")?),
            "--canvas-width" => out.canvas_width = int("--canvas-width", take("--canvas-width")?)?,
            "--canvas-height" => {
                out.canvas_height = int("--canvas-height", take("--canvas-height")?)?
            }
            "--reuse-canvas" => out.reuse_canvas = true,
            "--anchor-canvas" => out.anchor_canvas = take("--anchor-canvas")?,
            "--anchor-text" => out.anchor_text = take("--anchor-text")?,
            "--no-eol" => out.no_eol = true,
            "--no-restore-cursor" => out.no_restore_cursor = true,
            "--seed" => {
                let value = take("--seed")?;
                out.seed = Some(
                    value
                        .parse()
                        .with_context(|| format!("--seed expects an integer, got '{value}'"))?,
                );
            }
            "--headless" => out.headless = true,
            "--station" => out.station = Some(take("--station")?),
            "--cloud-station" => out.cloud_station = Some(take("--cloud-station")?),
            "--clock" => out.clock = Some(take("--clock")?),
            "--constellations" => out.constellations = Some(take("--constellations")?),
            "--weather" => out.weather = true,
            "--mood" => {
                let mood = take("--mood")?;
                if !["night", "dawn", "gloaming", "auto"].contains(&mood.as_str()) {
                    bail!("--mood expects night, dawn, gloaming or auto, got '{mood}'");
                }
                out.mood = mood;
            }
            "--location" => {
                let text = take("--location")?;
                let Some(observer) = crate::celestial::parse_location(&text) else {
                    bail!(
                        "--location expects LAT,LON in degrees, north and east positive, got '{text}'"
                    );
                };
                out.location = Some(observer);
            }
            "--frames" => {
                let value = int("--frames", take("--frames")?)?;
                out.frames = value.max(0) as usize;
            }
            "--size" => out.size = parse_size(&take("--size")?)?,
            "--cols" => out.cols = int("--cols", take("--cols")?)?,
            "--rows" => out.rows = int("--rows", take("--rows")?)?,
            _ => bail!("unknown arg {raw}"),
        }
        i += 1;
    }
    Ok(Some(out))
}

fn parse_size(value: &str) -> Result<(i32, i32)> {
    let parsed = value.split_once(['x', 'X']).and_then(|(width, height)| {
        Some((
            width.trim().parse::<i32>().ok()?,
            height.trim().parse::<i32>().ok()?,
        ))
    });
    match parsed {
        Some((width, height)) if width > 0 && height > 0 => Ok((width, height)),
        _ => bail!("--size expects WIDTHxHEIGHT, got '{value}'"),
    }
}

fn split_list(value: &str) -> Vec<String> {
    value
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

pub fn load_input(options: &Options) -> Result<String> {
    if let Some(path) = &options.input_path {
        let value = fs::read_to_string(path)
            .with_context(|| format!("cannot read --input {}", path.display()))?;
        if value.is_empty() {
            bail!("cannot read --input {}", path.display());
        }
        return Ok(value);
    }
    if let Some(home) = env::var_os("HOME") {
        let path = PathBuf::from(home).join(".config/omarchy/branding/screensaver.txt");
        if let Ok(value) = fs::read_to_string(path)
            && !value.is_empty()
        {
            return Ok(value);
        }
    }
    Ok(include_str!("../assets/screensaver.txt").to_owned())
}

pub fn print_help() {
    print!(
        r#"omarchy-launch-screensaver — Omarchy screensaver (Rust + Wayland + ttfx)

Usage:
  omarchy-launch-screensaver [force] [options]

Native layer-shell overlay per output. No terminal, Qt, C++, or ttfx child.
Frames are committed only after content invalidation and compositor readiness.

  force, --force          launch even if screensaver toggle is off
  -h, --help              show this help
  -i, --input PATH        input text (also --input-file)
  --effect NAME           pin one effect (still loops it)
  -R, --random-effect     pick a random effect (default)
  --include-effects LIST  limit random pick (comma-separated)
  --exclude-effects LIST  skip these when random
  --canvas-width N        0 = output width
  --canvas-height N       0 = output height
  --reuse-canvas          keep canvas between frames (default on)
  --anchor-canvas c|...   canvas anchor (default c)
  --anchor-text c|...     text anchor (default c)
  --no-eol                omit trailing newline (default on)
  --no-restore-cursor     leave cursor hidden (default on)
  --seed N                deterministic RNG
  --mood NAME             skyfall: night, dawn, gloaming, or auto by the
                          local hour (default auto)
  --location LAT,LON      skyfall: the sky over this place, degrees north
                          and east (default: the time zone's place)
  --station NAME|ID       walled-garden: the BOM station (default Ferny Creek)
  --cloud-station NAME|ID walled-garden: where cloud cover comes from
                          (default Moorabbin Airport)
  --clock SPEC            walled-garden: off, or style,corner,size in any
                          order, e.g. analog,bottom-left,96
  --constellations on|off walled-garden: the faint constellation figures
                          (default on)
  --weather               walled-garden: print the settings and the weather
                          now, fetching it if the cache is stale, and exit
  --headless              no Wayland; for tests
  --frames N              headless only (default 30)
  --cols N --rows N       headless canvas (default 80x24)
  --size WxH              headless scene size in pixels (default 1920x1080)

Input file default: ~/.config/omarchy/branding/screensaver.txt
then the bundled assets/screensaver.txt.
"#
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_force_and_effect() {
        let options = parse_from(["force".into(), "--effect=print".into()])
            .unwrap()
            .expect("unexpected help");
        assert!(options.force);
        assert_eq!(options.effect.as_deref(), Some("print"));
    }

    #[test]
    fn parses_the_walled_garden_flags() {
        let options = parse_from(
            [
                "--station",
                "viewbank",
                "--cloud-station=94866",
                "--clock",
                "analog,top-left",
                "--constellations",
                "off",
                "--weather",
            ]
            .map(String::from),
        )
        .unwrap()
        .unwrap();
        assert_eq!(options.station.as_deref(), Some("viewbank"));
        assert_eq!(options.cloud_station.as_deref(), Some("94866"));
        assert_eq!(options.clock.as_deref(), Some("analog,top-left"));
        assert_eq!(options.constellations.as_deref(), Some("off"));
        assert!(options.weather);
        let none = parse_from([]).unwrap().unwrap();
        assert_eq!(
            (none.station, none.clock, none.weather),
            (None, None, false)
        );
        assert!(parse_from(["--station".into()]).is_err());
    }

    #[test]
    fn parses_a_scene_size() {
        let size = |arg: &str| parse_from(["--size".into(), arg.into()]).map(|o| o.unwrap().size);
        assert_eq!(Options::default().size, (1920, 1080));
        assert_eq!(size("1280x720").unwrap(), (1280, 720));
        assert_eq!(size("7X5").unwrap(), (7, 5));
        for bad in ["1280", "0x720", "-1x5", "axb", "12x"] {
            assert!(size(bad).is_err(), "{bad}");
        }
    }
}
