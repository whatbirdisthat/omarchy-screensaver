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
