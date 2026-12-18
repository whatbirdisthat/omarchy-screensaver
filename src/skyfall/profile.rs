//! Per-stage frame timing, on when `SKYFALL_PROFILE` is set. Samples go into a ring made once,
//! so profiling allocates nothing per frame either.

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

/// What a frame's time is split into. Stages marked isolated are extra runs outside the frame,
/// timed alone so a layer's own cost shows; they are not part of `Frame`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The sky and ocean colour of every scenery row.
    Gradient,
    /// Projecting, twinkling and sorting the stars.
    Stars,
    /// The cloud pass, wall time.
    Clouds,
    /// Of that, the time no thread was working: spawning, waking and joining.
    CloudThreads,
    /// Composing scenery rows and doubling them into the canvas, wall time.
    Compose,
    /// Of that, the time no thread was working.
    ComposeThreads,
    /// The whole render call.
    Frame,
    /// One cloud layer alone over the frame's cloud rows (isolated).
    LayerLow,
    LayerMid,
    LayerHigh,
    /// The sun disc and halo alone on one thread (isolated).
    Sun,
    /// The terrain's vertices, the longest band (inside the cloud phase).
    TerrainVertices,
    /// The terrain's filled faces, the longest band (inside compose).
    TerrainFills,
    /// The terrain's wireframe, the longest band (after the upscale).
    TerrainLines,
    /// Meteors, flashes and particles: moving and listing them (one thread), and drawing
    /// them, the longest band.
    ObjectsStep,
    Objects,
}

pub const STAGES: usize = 16;
const ORDER: [Stage; STAGES] = [
    Stage::Gradient,
    Stage::Stars,
    Stage::Clouds,
    Stage::CloudThreads,
    Stage::Compose,
    Stage::ComposeThreads,
    Stage::Frame,
    Stage::LayerLow,
    Stage::LayerMid,
    Stage::LayerHigh,
    Stage::Sun,
    Stage::TerrainVertices,
    Stage::TerrainFills,
    Stage::TerrainLines,
    Stage::ObjectsStep,
    Stage::Objects,
];
const CAPACITY: usize = 8192;

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Stage::Gradient => "gradient",
            Stage::Stars => "stars",
            Stage::Clouds => "clouds",
            Stage::CloudThreads => "clouds.threads",
            Stage::Compose => "compose+upscale",
            Stage::ComposeThreads => "compose.threads",
            Stage::Frame => "frame",
            Stage::LayerLow => "layer.low(isolated)",
            Stage::LayerMid => "layer.mid(isolated)",
            Stage::LayerHigh => "layer.high(isolated)",
            Stage::Sun => "sun(isolated,1thread)",
            Stage::TerrainVertices => "terrain.vertices",
            Stage::TerrainFills => "terrain.fills",
            Stage::TerrainLines => "terrain.lines",
            Stage::ObjectsStep => "objects.list",
            Stage::Objects => "objects.draw",
        }
    }

    fn index(self) -> usize {
        ORDER
            .iter()
            .position(|&s| s == self)
            .expect("every stage is ordered")
    }
}

/// One frame's stage times in milliseconds.
pub type Sample = [f32; STAGES];

pub struct Profile {
    ring: Vec<Sample>,
    next: usize,
    filled: usize,
}

impl Profile {
    /// A profile when `SKYFALL_PROFILE` is set.
    pub fn from_env() -> Option<Self> {
        std::env::var_os("SKYFALL_PROFILE").map(|_| Self::new())
    }

    pub fn new() -> Self {
        Self {
            ring: vec![[0.0; STAGES]; CAPACITY],
            next: 0,
            filled: 0,
        }
    }

    pub fn record(&mut self, sample: Sample) {
        self.ring[self.next] = sample;
        self.next = (self.next + 1) % CAPACITY;
        self.filled = (self.filled + 1).min(CAPACITY);
    }

    pub fn frames(&self) -> usize {
        self.filled
    }

    /// The average and 99th percentile of a stage over the recorded frames.
    pub fn stage(&self, stage: Stage) -> (f64, f64) {
        let mut values: Vec<f32> = self.ring[..self.filled]
            .iter()
            .map(|s| s[stage.index()])
            .collect();
        if values.is_empty() {
            return (0.0, 0.0);
        }
        values.sort_by(f32::total_cmp);
        let avg = values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64;
        let p99 = values[(values.len() * 99).div_ceil(100) - 1];
        (avg, f64::from(p99))
    }

    /// The recorded frames oldest first, as CSV with a header of stage names.
    pub fn csv(&self) -> String {
        let names = ORDER.map(|s| s.name().replace(',', ";"));
        let mut out = names.join(",") + "\n";
        let first = if self.filled < CAPACITY { 0 } else { self.next };
        for k in 0..self.filled {
            let sample = &self.ring[(first + k) % CAPACITY];
            let row: Vec<String> = ORDER
                .iter()
                .map(|s| format!("{:.3}", sample[s.index()]))
                .collect();
            out += &(row.join(",") + "\n");
        }
        out
    }

    /// One line per stage: `profile stage=NAME avg_ms=… p99_ms=…`. With
    /// `SKYFALL_PROFILE_CSV` naming a file, every recorded frame is written there too.
    pub fn report(&self) -> String {
        if let Some(path) = std::env::var_os("SKYFALL_PROFILE_CSV")
            && let Err(error) = std::fs::write(&path, self.csv())
        {
            eprintln!("skyfall: could not write the profile CSV: {error}");
        }
        let mut out = format!("profile frames={}\n", self.filled);
        for stage in ORDER {
            let (avg, p99) = self.stage(stage);
            out += &format!(
                "profile stage={} avg_ms={avg:.3} p99_ms={p99:.3}\n",
                stage.name()
            );
        }
        out
    }
}

impl Default for Profile {
    fn default() -> Self {
        Self::new()
    }
}

/// Times the bands of a parallel pass: the longest any band worked, so the pass's wall time
/// minus it is the time spent on threads rather than work.
pub struct BandClock {
    on: bool,
    longest_ns: AtomicU64,
}

impl BandClock {
    pub fn new(on: bool) -> Self {
        Self {
            on,
            longest_ns: AtomicU64::new(0),
        }
    }

    /// Runs one band's work, timing it when the clock is on.
    pub fn band(&self, work: impl FnOnce()) {
        if !self.on {
            work();
            return;
        }
        let started = Instant::now();
        work();
        self.longest_ns
            .fetch_max(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Records one band's total of work timed by its caller.
    pub fn record(&self, ns: u64) {
        if self.on {
            self.longest_ns.fetch_max(ns, Ordering::Relaxed);
        }
    }

    pub fn longest_ms(&self) -> f32 {
        self.longest_ns.load(Ordering::Relaxed) as f32 / 1e6
    }
}

/// Milliseconds since `started`.
pub fn ms(started: Instant) -> f32 {
    started.elapsed().as_secs_f32() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_report_their_average_and_p99() {
        let mut profile = Profile::new();
        for i in 0..100 {
            let mut sample = [0.0; STAGES];
            sample[Stage::Clouds.index()] = if i == 99 { 50.0 } else { 1.0 };
            sample[Stage::Frame.index()] = i as f32;
            profile.record(sample);
        }
        assert_eq!(profile.frames(), 100);
        let (avg, p99) = profile.stage(Stage::Clouds);
        assert!((avg - 1.49).abs() < 1e-6, "{avg}");
        assert_eq!(p99, 1.0);
        assert_eq!(profile.stage(Stage::Frame).1, 98.0);
        let report = profile.report();
        assert!(report.contains("profile stage=clouds avg_ms=1.490 p99_ms=1.000"));
        assert_eq!(report.lines().count(), STAGES + 1);
    }

    #[test]
    fn the_ring_keeps_the_latest_frames() {
        let mut profile = Profile::new();
        for i in 0..CAPACITY + 10 {
            let mut sample = [0.0; STAGES];
            sample[0] = if i < 10 { 1000.0 } else { 1.0 };
            profile.record(sample);
        }
        assert_eq!(profile.frames(), CAPACITY);
        assert_eq!(profile.stage(Stage::Gradient), (1.0, 1.0));
        let csv = profile.csv();
        assert_eq!(csv.lines().count(), CAPACITY + 1);
        assert!(csv.starts_with("gradient,stars,clouds,"));
        assert!(csv.lines().nth(1).unwrap().starts_with("1.000,"));
    }

    #[test]
    fn a_band_clock_keeps_the_longest_band() {
        let clock = BandClock::new(true);
        clock.band(|| std::thread::sleep(std::time::Duration::from_millis(3)));
        clock.band(|| {});
        assert!(clock.longest_ms() >= 3.0);
        let off = BandClock::new(false);
        off.band(|| std::thread::sleep(std::time::Duration::from_millis(1)));
        assert_eq!(off.longest_ms(), 0.0);
    }
}
