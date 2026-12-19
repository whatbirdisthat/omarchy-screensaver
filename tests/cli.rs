use std::process::{Command, Stdio};

fn binary() -> Command {
    Command::new(env!("CARGO_BIN_EXE_omarchy-launch-screensaver"))
}

#[test]
fn help_describes_native_rust_contract() {
    let output = binary().arg("--help").output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Rust + Wayland + ttfx"));
    assert!(stdout.contains("No terminal, Qt, C++, or ttfx child"));
}

#[test]
fn seeded_headless_render_has_content() {
    let output = binary()
        .args([
            "--headless",
            "--frames",
            "80",
            "--effect",
            "print",
            "--cols",
            "40",
            "--rows",
            "12",
            "--seed",
            "1",
            "--input",
            "assets/screensaver.txt",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("frames=80 cells=40x12"));
    assert!(stdout.contains("backend=rust"));
    assert!(!stdout.contains("non_space=0"));
}

#[test]
fn headless_render_survives_closed_standard_streams() {
    let status = binary()
        .args([
            "--headless",
            "--frames",
            "10",
            "--effect",
            "print",
            "--cols",
            "40",
            "--rows",
            "12",
            "--seed",
            "1",
            "--input",
            "assets/screensaver.txt",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap();
    assert!(status.success());
}

fn stat(stdout: &str, key: &str) -> f64 {
    let value = stdout
        .split_whitespace()
        .find_map(|field| field.strip_prefix(&format!("{key}=")))
        .unwrap_or_else(|| panic!("no {key} in {stdout}"));
    value.trim_end_matches('%').parse().unwrap()
}

#[test]
fn headless_skyfall_stays_dim() {
    let ppm = std::env::temp_dir().join(format!("skyfall-cli-{}.ppm", std::process::id()));
    let output = binary()
        .args([
            "--headless",
            "--effect",
            "skyfall",
            "--frames",
            "120",
            "--size",
            "320x180",
            "--seed",
            "1",
            "--mood",
            "night",
        ])
        .env("SSAVER_DUMP_PPM", &ppm)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("frames=120 size=320x180"), "{stdout}");
    assert!(stdout.contains("backend=skyfall"), "{stdout}");
    // Y' in percent: the mean, the 99.99th percentile, and the brightest pixel.
    let mean = stat(&stdout, "mean_luma");
    let peak = stat(&stdout, "peak_luma");
    let max = stat(&stdout, "max_luma");
    assert!(0.0 < mean && mean <= 8.0, "{stdout}");
    assert!(mean <= peak && peak <= 35.0, "{stdout}");
    assert!(peak <= max && max <= 50.0, "{stdout}");
    assert!(stat(&stdout, "avg_ms") > 0.0, "{stdout}");

    let image = std::fs::read(&ppm).unwrap();
    std::fs::remove_file(&ppm).unwrap();
    let header = b"P6\n320 180\n255\n";
    assert_eq!(&image[..header.len()], header);
    assert_eq!(image.len(), header.len() + 320 * 180 * 3);
}

/// Headless skyfall stats for a mood: mean, 99.99th percentile and brightest Y', in percent.
/// Ten seconds in, past the fade-in, where the brief's bands apply.
fn mood_luma(mood: &str) -> (f64, f64, f64) {
    let output = binary()
        .args([
            "--headless",
            "--effect",
            "skyfall",
            "--frames",
            "600",
            "--size",
            "320x180",
            "--seed",
            "1",
            "--mood",
            mood,
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    (
        stat(&stdout, "mean_luma"),
        stat(&stdout, "peak_luma"),
        stat(&stdout, "max_luma"),
    )
}

#[test]
fn dawn_and_gloaming_land_in_their_luma_bands() {
    let (mean, peak, max) = mood_luma("dawn");
    assert!((18.0..=25.0).contains(&mean), "dawn mean {mean}");
    assert!(peak <= 65.0 && max <= 65.5, "dawn peak {peak} max {max}");
    let (mean, peak, max) = mood_luma("gloaming");
    assert!((12.0..=18.0).contains(&mean), "gloaming mean {mean}");
    assert!(
        peak <= 55.0 && max <= 55.5,
        "gloaming peak {peak} max {max}"
    );
}

#[test]
fn an_unknown_mood_is_a_usage_error() {
    let output = binary()
        .args(["--headless", "--mood", "noon"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--mood"));
}

/// A fresh, empty HOME under the temp dir, for walled-garden runs that must not touch the real one.
fn scratch_home(name: &str) -> std::path::PathBuf {
    let home = std::env::temp_dir().join(format!("garden-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join(".config/omarchy")).unwrap();
    home
}

#[test]
fn weather_prints_the_settings_and_a_fresh_cache_without_fetching() {
    let home = scratch_home("cache");
    std::fs::write(
        home.join(".config/omarchy/shell.json"),
        r#"{"screensaver": {"walled_garden": {"station": "Viewbank", "clock": "off"}}}"#,
    )
    .unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    std::fs::create_dir_all(home.join(".cache/walled-garden")).unwrap();
    std::fs::write(
        home.join(".cache/walled-garden/weather.txt"),
        format!(
            "fetched={now}\nstation=95874\ncloud_station=94870\nlat=-37.7408\nlon=145.0972\nheight=66.1\nair_temperature=21.2\ncloud_oktas=3\n"
        ),
    )
    .unwrap();
    // No curl on the PATH: a fetch would fail, and the output would say so.
    let output = binary()
        .arg("--weather")
        .env("HOME", &home)
        .env("PATH", "/nonexistent")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    assert!(
        stdout.contains("station        Viewbank (WMO 95874)"),
        "{stdout}"
    );
    assert!(
        stdout.contains("cloud_station  Moorabbin Airport (WMO 94870)"),
        "{stdout}"
    );
    assert!(stdout.contains("clock          off"), "{stdout}");
    assert!(
        stdout.contains("not needed: the cache is fresh"),
        "{stdout}"
    );
    assert!(stdout.contains("air_temperature  21.2 °C"), "{stdout}");
    assert!(stdout.contains("dew_point        missing"), "{stdout}");
    assert!(stdout.contains("cloud_oktas      3.0"), "{stdout}");
    std::fs::remove_dir_all(&home).unwrap();
}

#[test]
fn garden_weather_forces_what_the_garden_draws() {
    let home = scratch_home("forced");
    let run = |forced: &str| {
        binary()
            .args(["--weather", "--seed", "7"])
            .env("HOME", &home)
            .env("PATH", "/nonexistent")
            .env("GARDEN_WEATHER", forced)
            .output()
            .unwrap()
    };
    let out = run("7,0.5,,45,70,270");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}{stderr}");
    assert!(stderr.contains("GARDEN_WEATHER forces"), "{stderr}");
    assert!(stdout.contains("cloud_oktas      7.0"), "{stdout}");
    assert!(stdout.contains("fog              0.50"), "{stdout}");
    assert!(
        stdout.contains("wind             45 km/h from 270°, gusts 70 km/h"),
        "{stdout}"
    );
    // A value out of range is refused, with a warning, and the real weather kept.
    let out = run("9");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}{stderr}");
    assert!(stderr.contains("GARDEN_WEATHER \"9\""), "{stderr}");
    assert!(!stdout.contains("cloud_oktas      9.0"), "{stdout}");
    std::fs::remove_dir_all(&home).unwrap();
}

#[test]
fn weather_without_a_cache_or_network_is_made_up_and_the_same_for_a_seed() {
    let home = scratch_home("offline");
    let run = || {
        binary()
            .args(["--weather", "--seed", "7", "--station", "atlantis"])
            .env("HOME", &home)
            .env("PATH", "/nonexistent")
            .output()
            .unwrap()
    };
    let (first, second) = (run(), run());
    let stdout = String::from_utf8_lossy(&first.stdout);
    let stderr = String::from_utf8_lossy(&first.stderr);
    assert!(first.status.success(), "{stdout}{stderr}");
    assert!(
        stderr.contains("--station \"atlantis\" is not one of"),
        "{stderr}"
    );
    assert!(stderr.contains("making up plausible weather"), "{stderr}");
    assert!(
        stdout.contains("station        Ferny Creek (WMO 94872)"),
        "{stdout}"
    );
    assert!(stdout.contains("source         made up"), "{stdout}");
    assert_eq!(first.stdout, second.stdout);
    std::fs::remove_dir_all(&home).unwrap();
}

#[test]
fn headless_walled_garden_renders_dim_at_any_time_of_day() {
    // The real clock sets the light here, so only the bounds every hour keeps are asserted;
    // the per-hour bands are pinned with GARDEN_TIME below.
    let home = scratch_home("render");
    let output = binary()
        .args([
            "--headless",
            "--effect",
            "walled-garden",
            "--size",
            "160x90",
            "--frames",
            "3",
            "--seed",
            "2",
        ])
        .env("HOME", &home)
        .env_remove("GARDEN_TIME")
        .env_remove("GARDEN_AT")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    assert!(stdout.contains("effect=walled-garden"), "{stdout}");
    let mean = stat(&stdout, "mean_luma");
    assert!((2.0..=18.0).contains(&mean), "{stdout}");
    assert!(stat(&stdout, "max_luma") <= 55.5, "{stdout}");
    std::fs::remove_dir_all(&home).unwrap();
}

/// Headless walled-garden luma at a local time: mean, 99.99th percentile and brightest Y', in
/// percent.
fn garden_luma(date: Option<&str>, time: &str) -> (f64, f64, f64) {
    let home = scratch_home(&format!(
        "luma-{}-{}",
        date.unwrap_or("today"),
        time.replace(':', "")
    ));
    let mut command = binary();
    if let Some(date) = date {
        command.env("GARDEN_DATE", date);
    } else {
        command.env_remove("GARDEN_DATE");
    }
    let output = command
        .args([
            "--headless",
            "--effect",
            "walled-garden",
            "--size",
            "640x360",
            "--frames",
            "2",
        ])
        .env("HOME", &home)
        .env("GARDEN_TIME", time)
        .env_remove("GARDEN_AT")
        // Clear weather, so the luma is the sky's and not the day's weather, made up or fetched.
        .env("GARDEN_WEATHER", "0,0,0,5,8,250")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}");
    std::fs::remove_dir_all(&home).unwrap();
    (
        stat(&stdout, "mean_luma"),
        stat(&stdout, "peak_luma"),
        stat(&stdout, "max_luma"),
    )
}

#[test]
fn walled_garden_keeps_the_night_rule_and_caps_the_day() {
    // A moonless night is darker than the night rule; a full moon high brings the land up
    // into it. Stars and the moon stay under half luma.
    let (moonless, _, max) = garden_luma(Some("2027-01-08"), "03:00");
    assert!((1.5..5.0).contains(&moonless), "moonless mean {moonless}");
    assert!(max <= 50.0, "moonless max {max}");
    let (full, _, max) = garden_luma(Some("2027-01-23"), "00:30");
    assert!((5.0..=8.0).contains(&full), "full moon mean {full}");
    assert!(
        full > moonless + 1.0,
        "full moon {full} against moonless {moonless}"
    );
    assert!(max <= 50.0, "full moon max {max}");
    // Day: no brighter than skyfall's gloaming band.
    let (mean, peak, max) = garden_luma(None, "13:00");
    assert!((12.0..=18.0).contains(&mean), "13:00 mean {mean}");
    assert!(peak <= 55.0 && max <= 55.5, "13:00 peak {peak} max {max}");
}

#[test]
fn a_bad_location_is_a_usage_error() {
    for bad in ["91,0", "-33.9", "north,east"] {
        let output = binary()
            .args(["--headless", "--location", bad])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{bad} was accepted");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("--location"),
            "{bad}"
        );
    }
}

/// A headless night frame's bytes, with extra arguments and environment.
fn night_frame(name: &str, args: &[&str], env: &[(&str, &str)]) -> Vec<u8> {
    let dir = std::env::temp_dir().join(format!("skyfall-sky-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ppm = dir.join(format!("{name}.ppm"));
    let mut command = binary();
    command
        .args([
            "--headless",
            "--effect",
            "skyfall",
            "--frames",
            "90",
            "--size",
            "480x270",
            "--seed",
            "1",
            "--mood",
            "night",
        ])
        .args(args)
        .env_remove("SKYFALL_TIME")
        .env("SSAVER_DUMP_PPM", &ppm);
    for (key, value) in env {
        command.env(key, value);
    }
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::read(&ppm).unwrap()
}

#[test]
fn the_sky_follows_location_and_time_and_headless_keeps_its_reference() {
    let reference = night_frame("reference", &[], &[]);
    assert_eq!(
        reference,
        night_frame("again", &[], &[]),
        "headless is reproducible"
    );
    // The reference is Sydney: the same place named outright draws the same sky.
    assert_eq!(
        reference,
        night_frame(
            "sydney",
            &["--location", "-33.87,151.21"],
            &[("SKYFALL_TIME", "2026-12-18T13:00:00Z")]
        )
    );
    // Six hours on, or the other side of the world, the stars stand elsewhere.
    let later = night_frame("later", &[], &[("SKYFALL_TIME", "2026-12-18T19:00:00Z")]);
    let north = night_frame("north", &["--location", "51.5,-0.1"], &[]);
    assert_ne!(reference, later, "the time is honoured");
    assert_ne!(reference, north, "the place is honoured");
}

#[test]
fn invalid_argument_returns_usage_error() {
    let output = binary().arg("--not-an-option").output().unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("unknown arg --not-an-option"));
}
