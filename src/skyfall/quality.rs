//! Adaptive quality: a safety net for a machine that cannot keep up. It watches how long each
//! frame's work takes and, only when frames run over a 30 fps budget for a sustained spell
//! (more than `OVER_SHARE` of them across `WINDOW` seconds, in at least `SPREAD` of those
//! seconds), steps down one level of optional work; after a long quiet spell at a level it
//! steps back up, waiting longer each time a step up did not hold. A one-off spike, or a
//! short stall of the whole machine, never moves it.
//!
//! The levels only ever take optional work away, never the clouds' own look:
//! 1. a king wave's coast breaks: at most `KING_MOST_LOW` at once (from 6), half the spray;
//! 2. whitecaps: `CAP_LOW` of the run's share, thinned over `CAP_RAMP` seconds;
//! 3. the cirrocumulus deck dissolves (its cover raised to clear) over `DECK_RAMP` seconds,
//!    and is not drawn once clear.
//!
//! Each takes effect where it cannot be seen to pop: breaks already standing live out their
//! lives, whitecaps thin and the deck clears gradually, and they come back the same way.
//!
//! It runs by itself only when live: headless runs and tests are drawn the same whatever the
//! machine, unless `SKYFALL_QUALITY` asks (`auto`, or a fixed level `0` to `3`).

/// A frame's work over this (ms) misses a 30 fps frame.
pub const BUDGET_MS: f32 = 1000.0 / 30.0;
/// The share of frames over budget, across `WINDOW` one-second buckets (with at least
/// `WINDOW_FRAMES` frames in them), that steps down.
pub const OVER_SHARE: f32 = 0.05;
pub const WINDOW: usize = 10;
const WINDOW_FRAMES: u32 = 100;
/// Sustained, not one stall: the overruns fall in at least this many of the window's
/// seconds (a whole-machine stall of a second or two touches two or three).
pub const SPREAD: usize = 5;
/// A step up needs `QUIET` seconds at a level (doubled, up to `QUIET_MOST`, each time a step
/// up is followed by a step down within `QUIET` of it) with under `QUIET_SHARE` of frames
/// over budget.
pub const QUIET: f64 = 60.0;
const QUIET_MOST: f64 = 480.0;
const QUIET_SHARE: f32 = 0.005;
pub const MAX_LEVEL: u8 = 3;
/// What each level asks for.
pub const KING_MOST_LOW: usize = 4;
pub const CAP_LOW: f32 = 0.6;
pub const CAP_RAMP: f32 = 20.0;
pub const DECK_RAMP: f32 = 15.0;
/// Buckets kept: enough for the longest quiet spell's judgement is not needed, only a count.
const BUCKETS: usize = WINDOW;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Always full quality: headless runs and tests.
    Off,
    /// Held at a level: `SKYFALL_QUALITY=0..3`, for a sheet or a timing.
    Fixed(u8),
    /// Watching the frames.
    Auto,
}

#[derive(Clone, Debug)]
pub struct Quality {
    pub mode: Mode,
    level: u8,
    /// Frames and frames over budget in each of the last `BUCKETS` whole seconds, by second.
    buckets: [(u32, u32); BUCKETS],
    second: i64,
    /// Since the last change of level: frames, and frames over budget.
    since_frames: u32,
    since_over: u32,
    changed: f64,
    quiet: f64,
    last_up: f64,
    /// Every change of level, for a report: (time, level).
    pub changes: u32,
}

impl Quality {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            level: match mode {
                Mode::Fixed(l) => l.min(MAX_LEVEL),
                _ => 0,
            },
            buckets: [(0, 0); BUCKETS],
            second: i64::MIN,
            since_frames: 0,
            since_over: 0,
            changed: 0.0,
            quiet: QUIET,
            last_up: f64::NEG_INFINITY,
            changes: 0,
        }
    }

    /// The mode `SKYFALL_QUALITY` asks for, or `live`'s default: watching when live, off
    /// otherwise.
    pub fn from_env(live: bool) -> Self {
        let mode = match std::env::var("SKYFALL_QUALITY").as_deref() {
            Ok("auto") => Mode::Auto,
            Ok("off") => Mode::Off,
            Ok(v) => match v.parse::<u8>() {
                Ok(l) => Mode::Fixed(l.min(MAX_LEVEL)),
                Err(_) if live => Mode::Auto,
                Err(_) => Mode::Off,
            },
            Err(_) if live => Mode::Auto,
            Err(_) => Mode::Off,
        };
        Self::new(mode)
    }

    pub fn level(&self) -> u8 {
        self.level
    }

    /// One frame's work, `work_ms`, ending at scene time `now`.
    pub fn observe(&mut self, now: f64, work_ms: f32) {
        if self.mode != Mode::Auto {
            return;
        }
        let over = u32::from(work_ms > BUDGET_MS);
        let second = now.floor() as i64;
        if second != self.second {
            // Clear the buckets the clock has passed since the last frame.
            let gap = if self.second == i64::MIN {
                BUCKETS as i64
            } else {
                (second - self.second).clamp(0, BUCKETS as i64)
            };
            for k in 1..=gap {
                self.buckets[(self.second.wrapping_add(k)).rem_euclid(BUCKETS as i64) as usize] =
                    (0, 0);
            }
            self.second = second;
        }
        let bucket = &mut self.buckets[second.rem_euclid(BUCKETS as i64) as usize];
        bucket.0 += 1;
        bucket.1 += over;
        self.since_frames += 1;
        self.since_over += over;
        let (frames, overs) = self
            .buckets
            .iter()
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let spread = self.buckets.iter().filter(|b| b.1 > 0).count();
        let at_level = now - self.changed;
        if self.level < MAX_LEVEL
            && at_level >= WINDOW as f64
            && frames >= WINDOW_FRAMES
            && overs as f32 > OVER_SHARE * frames as f32
            && spread >= SPREAD
        {
            // A step down soon after a step up: that level was too much; wait longer next time.
            if now - self.last_up < self.quiet {
                self.quiet = (self.quiet * 2.0).min(QUIET_MOST);
            }
            self.set(now, self.level + 1);
        } else if self.level > 0
            && at_level >= self.quiet
            && (self.since_over as f32) < QUIET_SHARE * self.since_frames as f32
        {
            self.last_up = now;
            self.set(now, self.level - 1);
        }
    }

    fn set(&mut self, now: f64, level: u8) {
        self.level = level;
        self.changed = now;
        self.since_frames = 0;
        self.since_over = 0;
        self.buckets = [(0, 0); BUCKETS];
        self.changes += 1;
    }
}

/// Moves `value` towards `target` by at most `rate * dt`.
pub fn ramp(value: f32, target: f32, rate: f32, dt: f32) -> f32 {
    let step = rate * dt;
    if (target - value).abs() <= step {
        target
    } else {
        value + step.copysign(target - value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `q` at 30 fps for `seconds` from `from`, each frame's work from `work(time)`.
    fn run(q: &mut Quality, from: f64, seconds: f64, work: impl Fn(f64) -> f32) -> Vec<(f64, u8)> {
        let mut levels = Vec::new();
        let mut last = q.level();
        for i in 0..(seconds * 30.0) as usize {
            let t = from + i as f64 / 30.0;
            q.observe(t, work(t));
            if q.level() != last {
                last = q.level();
                levels.push((t, last));
            }
        }
        levels
    }

    #[test]
    fn spikes_and_short_stalls_never_move_it() {
        let mut q = Quality::new(Mode::Auto);
        // The iMac's own trace: a frame in 50 over budget, in short runs of three, and a whole
        // machine stall of 2 s once a minute: never a sustained overrun.
        let changes = run(&mut q, 0.0, 600.0, |t| {
            let frame = (t * 30.0).round() as i64;
            if frame % 150 < 3 || t.rem_euclid(60.0) < 2.0 {
                40.0
            } else {
                21.0
            }
        });
        assert_eq!(changes, vec![], "{changes:?}");
        assert_eq!(q.level(), 0);
    }

    #[test]
    fn a_sustained_overrun_steps_down_one_level_at_a_time_then_holds() {
        let mut q = Quality::new(Mode::Auto);
        // A slow machine: 1 frame in 8 over budget, until a lighter level brings it under.
        let level = std::cell::Cell::new(0u8);
        let mut changes = Vec::new();
        for i in 0..(180.0 * 30.0) as usize {
            let t = i as f64 / 30.0;
            let frame = i as i64;
            // Each level takes a frame in 8 over budget down to a frame in 24, then none.
            let every = [8, 12, 1_000_000, 1_000_000][usize::from(level.get())];
            q.observe(t, if frame % every == 0 { 40.0 } else { 25.0 });
            if q.level() != level.get() {
                level.set(q.level());
                changes.push((t, q.level()));
            }
        }
        // Down to 1 after about 10 s, to 2 after another 10 (1 in 12 is still over), held
        // there for its quiet minute, then a try at 1, which does not hold.
        assert_eq!(changes.len(), 4, "{changes:?}");
        assert!(
            (10.0..12.0).contains(&changes[0].0) && changes[0].1 == 1,
            "{changes:?}"
        );
        assert!(
            (20.0..23.0).contains(&changes[1].0) && changes[1].1 == 2,
            "{changes:?}"
        );
        // After a quiet minute at 2 it tries 1 again.
        assert!(
            changes[2].1 == 1 && changes[2].0 - changes[1].0 >= QUIET,
            "{changes:?}"
        );
        assert!(
            changes[3].1 == 2 && (10.0..13.0).contains(&(changes[3].0 - changes[2].0)),
            "{changes:?}"
        );
    }

    #[test]
    fn a_step_up_that_does_not_hold_waits_longer_before_the_next() {
        let mut q = Quality::new(Mode::Auto);
        let level = std::cell::Cell::new(0u8);
        let mut ups = Vec::new();
        for i in 0..(900.0 * 30.0) as usize {
            let t = i as f64 / 30.0;
            // At level 0 the machine runs a frame in 8 over; at 1, none.
            let over = level.get() == 0 && i % 8 == 0;
            q.observe(t, if over { 40.0 } else { 25.0 });
            if q.level() < level.get() {
                ups.push(t);
            }
            level.set(q.level());
        }
        // Each step up fails, so the waits grow: 60 s, then 120, then 240.
        assert!(ups.len() >= 3, "{ups:?}");
        let waits: Vec<f64> = ups.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(waits.windows(2).all(|w| w[1] > w[0] * 1.5), "{waits:?}");
    }

    #[test]
    fn off_and_fixed_never_watch() {
        for (mode, level) in [(Mode::Off, 0), (Mode::Fixed(2), 2), (Mode::Fixed(9), 3)] {
            let mut q = Quality::new(mode);
            run(&mut q, 0.0, 60.0, |_| 50.0);
            assert_eq!(q.level(), level, "{mode:?}");
        }
    }

    #[test]
    fn a_ramp_moves_at_its_rate_and_stops_at_its_target() {
        let mut v = 1.0;
        for _ in 0..10 {
            v = ramp(v, 0.6, 0.02, 1.0);
        }
        assert!((v - 0.8).abs() < 1e-5, "{v}");
        for _ in 0..100 {
            v = ramp(v, 0.6, 0.02, 1.0);
        }
        assert_eq!(v, 0.6);
    }
}
