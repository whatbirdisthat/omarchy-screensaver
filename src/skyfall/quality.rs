//! Adaptive quality: a safety net for a machine that cannot keep up. It watches how long each
//! frame's work takes and, only when frames run over a 30 fps budget for a sustained spell
//! (more than `OVER_SHARE` of them across `WINDOW` seconds, in at least `SPREAD` of those
//! seconds), tries cutting a piece of optional work, and keeps the cut only if it helped.
//!
//! Each cut is a trial. Once the cut has taken full effect (its own ramp), the next `WINDOW`
//! seconds are compared with the window that called for it: the cut is kept only if the
//! overrun rate fell to at most `HELPS` of before *and* the mean frame work fell by at least
//! `SAVES_MS`. Otherwise it is undone, that cut waits out a doubling backoff, and no other cut
//! is tried for `QUIET` seconds: a machine slowed by its own heat (an old iMac throttles a
//! fifth under load) is not helped by thinning the sky, so the sky is left alone. Cuts are
//! tried biggest measured saving first, from `PRIOR` until a cut has been measured. After a
//! quiet spell the last kept cut is undone, waiting longer each time that did not hold.
//!
//! The cuts only ever take optional work away, never the clouds' own look:
//! - the cirrocumulus deck dissolves (its cover raised to clear) over `DECK_RAMP` seconds, and
//!   is not drawn once clear;
//! - whitecaps: `CAP_LOW` of the run's share, thinned over `CAP_RAMP` seconds;
//! - a king wave's coast breaks: at most `KING_MOST_LOW` at once (from 6), half the spray;
//!   breaks already standing live out their lives.
//!
//! Each comes back the same way.
//!
//! It runs by itself only when live: headless runs and tests are drawn the same whatever the
//! machine, unless `SKYFALL_QUALITY` asks (`auto`, or a fixed level `0` to `3`: the first that
//! many cuts of king breaks, whitecaps and the deck).

/// A frame's work over this (ms) misses a 30 fps frame.
pub const BUDGET_MS: f32 = 1000.0 / 30.0;
/// The share of frames over budget, across `WINDOW` one-second buckets (with at least
/// `WINDOW_FRAMES` frames in them), that calls for a cut.
pub const OVER_SHARE: f32 = 0.05;
pub const WINDOW: usize = 10;
const WINDOW_FRAMES: u32 = 100;
/// Sustained, not one stall: the overruns fall in at least this many of the window's
/// seconds (a whole-machine stall of a second or two touches two or three).
pub const SPREAD: usize = 5;
/// A cut is kept only if, once in full effect, the overrun rate is at most this share of the
/// rate that called for it, and the mean frame work fell by at least `SAVES_MS`.
pub const HELPS: f32 = 2.0 / 3.0;
pub const SAVES_MS: f32 = 0.5;
/// After a cut that did not help: no cut for `QUIET` seconds, and that cut not for its own
/// backoff, from `BACKOFF.0` doubling to `BACKOFF.1`.
const BACKOFF: (f64, f64) = (120.0, 960.0);
/// A kept cut is undone after `QUIET` seconds (doubled, up to `QUIET_MOST`, each time an undo
/// is followed by the cut again within `QUIET` of it) with under `QUIET_SHARE` of frames over
/// budget.
pub const QUIET: f64 = 60.0;
const QUIET_MOST: f64 = 480.0;
const QUIET_SHARE: f32 = 0.005;
pub const MAX_LEVEL: u8 = 3;
/// What each cut asks for, and how long it takes to come into full effect.
pub const KING_MOST_LOW: usize = 4;
pub const CAP_LOW: f32 = 0.6;
pub const CAP_RAMP: f32 = 20.0;
pub const DECK_RAMP: f32 = 15.0;
const BUCKETS: usize = WINDOW;

/// A piece of optional work that can be cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cut {
    Kings = 0,
    Caps = 1,
    Deck = 2,
}
const CUTS: usize = 3;
const ALL: [Cut; CUTS] = [Cut::Kings, Cut::Caps, Cut::Deck];
/// The order cuts are tried in before any has been measured: the deck saves the most where it
/// is drawn (about 1 ms of an old iMac's 7 ms of clouds), whitecaps next, king breaks least.
const PRIOR: [Cut; CUTS] = [Cut::Deck, Cut::Caps, Cut::Kings];

impl Cut {
    /// How long the cut takes to come into full effect (s).
    fn settle(self) -> f64 {
        match self {
            Cut::Kings => 0.0,
            Cut::Caps => f64::from(CAP_RAMP),
            Cut::Deck => f64::from(DECK_RAMP),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Always full quality: headless runs and tests.
    Off,
    /// Held: `SKYFALL_QUALITY=0..3`, the first that many cuts of `ALL`, for a sheet or a timing.
    Fixed(u8),
    /// Watching the frames.
    Auto,
}

/// A cut on trial: when, and the window that called for it.
#[derive(Clone, Copy, Debug)]
struct Trial {
    cut: Cut,
    /// From when its window is measured (in full effect), and whether it has begun.
    measure_from: f64,
    measuring: bool,
    rate_before: f32,
    mean_before: f32,
}

#[derive(Clone, Debug)]
pub struct Quality {
    pub mode: Mode,
    active: [bool; CUTS],
    /// Kept cuts, in the order made (undone last first).
    stack: [Option<Cut>; CUTS],
    /// Frames, frames over budget and work (ms) in each of the last `BUCKETS` whole seconds.
    buckets: [(u32, u32, f32); BUCKETS],
    second: i64,
    /// Since the last change: frames, and frames over budget.
    since_frames: u32,
    since_over: u32,
    changed: f64,
    trial: Option<Trial>,
    /// No cut before this; each cut not before its own time, with its next backoff.
    hold_until: f64,
    blocked_until: [f64; CUTS],
    backoff: [f64; CUTS],
    /// Each cut's saving (ms of mean frame work) as last measured.
    saving: [Option<f32>; CUTS],
    quiet: f64,
    last_up: f64,
    /// Changes made (cuts tried, undone or kept and later undone), for a report; and cuts
    /// undone for not helping.
    pub changes: u32,
    pub refused: u32,
}

impl Quality {
    pub fn new(mode: Mode) -> Self {
        let mut active = [false; CUTS];
        if let Mode::Fixed(level) = mode {
            for cut in ALL.iter().take(usize::from(level.min(MAX_LEVEL))) {
                active[*cut as usize] = true;
            }
        }
        Self {
            mode,
            active,
            stack: [None; CUTS],
            buckets: [(0, 0, 0.0); BUCKETS],
            second: i64::MIN,
            since_frames: 0,
            since_over: 0,
            changed: 0.0,
            trial: None,
            hold_until: f64::NEG_INFINITY,
            blocked_until: [f64::NEG_INFINITY; CUTS],
            backoff: [BACKOFF.0; CUTS],
            saving: [None; CUTS],
            quiet: QUIET,
            last_up: f64::NEG_INFINITY,
            changes: 0,
            refused: 0,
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

    /// Whether `cut` is made now (on trial or kept).
    pub fn cut(&self, cut: Cut) -> bool {
        self.active[cut as usize]
    }

    /// How many cuts are made now.
    pub fn level(&self) -> u8 {
        self.active.iter().filter(|&&a| a).count() as u8
    }

    /// Each cut's state (kept, on trial, or off) and its saving as last measured, for a
    /// report: `deck:off(0.21ms),caps:kept(1.40ms),kings:off(-)`.
    pub fn describe(&self) -> String {
        ALL.iter()
            .rev()
            .map(|&c| {
                let state = if self.trial.is_some_and(|t| t.cut == c) {
                    "trial"
                } else if self.active[c as usize] {
                    "kept"
                } else {
                    "off"
                };
                let saved =
                    self.saving[c as usize].map_or_else(|| "-".to_owned(), |s| format!("{s:.2}ms"));
                let name = match c {
                    Cut::Deck => "deck",
                    Cut::Caps => "caps",
                    Cut::Kings => "kings",
                };
                format!("{name}:{state}({saved})")
            })
            .collect::<Vec<_>>()
            .join(",")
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
                    (0, 0, 0.0);
            }
            self.second = second;
        }
        // A trial's window begins once its cut is in full effect.
        if let Some(trial) = &mut self.trial
            && !trial.measuring
            && now >= trial.measure_from
        {
            trial.measuring = true;
            self.buckets = [(0, 0, 0.0); BUCKETS];
        }
        let bucket = &mut self.buckets[second.rem_euclid(BUCKETS as i64) as usize];
        bucket.0 += 1;
        bucket.1 += over;
        bucket.2 += work_ms;
        self.since_frames += 1;
        self.since_over += over;
        let (frames, overs, work) = self
            .buckets
            .iter()
            .fold((0, 0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let spread = self.buckets.iter().filter(|b| b.1 > 0).count();
        let rate = overs as f32 / frames.max(1) as f32;
        let mean = work / frames.max(1) as f32;
        if let Some(trial) = self.trial {
            if trial.measuring && now >= trial.measure_from + WINDOW as f64 {
                self.judge(now, trial, rate, mean);
            }
            return;
        }
        let at_level = now - self.changed;
        if at_level >= WINDOW as f64
            && now >= self.hold_until
            && frames >= WINDOW_FRAMES
            && rate > OVER_SHARE
            && spread >= SPREAD
            && let Some(cut) = self.next_cut(now)
        {
            // Cut again soon after an undo: that undo was too early; wait longer next time.
            if now - self.last_up < self.quiet {
                self.quiet = (self.quiet * 2.0).min(QUIET_MOST);
            }
            self.active[cut as usize] = true;
            self.trial = Some(Trial {
                cut,
                measure_from: now + cut.settle(),
                measuring: false,
                rate_before: rate,
                mean_before: mean,
            });
            self.mark(now);
        } else if let Some(depth) = self.stack.iter().rposition(Option::is_some)
            && at_level >= self.quiet
            && (self.since_over as f32) < QUIET_SHARE * self.since_frames as f32
        {
            // A quiet spell: the last kept cut is undone.
            let cut = self.stack[depth].take().expect("a kept cut");
            self.active[cut as usize] = false;
            self.last_up = now;
            self.mark(now);
        }
    }

    /// A trial's verdict: kept if it helped, else undone and held off.
    fn judge(&mut self, now: f64, trial: Trial, rate: f32, mean: f32) {
        let saved = trial.mean_before - mean;
        self.saving[trial.cut as usize] = Some(saved);
        self.trial = None;
        let helped = rate <= HELPS * trial.rate_before && saved >= SAVES_MS;
        if helped {
            if let Some(slot) = self.stack.iter().position(Option::is_none) {
                self.stack[slot] = Some(trial.cut);
            }
        } else {
            let c = trial.cut as usize;
            self.active[c] = false;
            self.blocked_until[c] = now + self.backoff[c];
            self.backoff[c] = (self.backoff[c] * 2.0).min(BACKOFF.1);
            self.hold_until = now + QUIET;
            self.refused += 1;
        }
        self.mark(now);
    }

    /// The cut to try next, of those not made and not blocked: the biggest measured saving
    /// first, then those not yet measured in the prior order, then (their backoff over) those
    /// whose last measured saving fell short.
    fn next_cut(&self, now: f64) -> Option<Cut> {
        let free = |c: &Cut| !self.active[*c as usize] && now >= self.blocked_until[*c as usize];
        let saving = |c: &Cut| self.saving[*c as usize];
        let measured = ALL
            .iter()
            .filter(|c| free(c))
            .filter_map(|c| saving(c).map(|s| (*c, s)))
            .filter(|&(_, s)| s >= SAVES_MS)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(c, _)| c);
        measured
            .or_else(|| {
                PRIOR
                    .iter()
                    .copied()
                    .find(|c| free(c) && saving(c).is_none())
            })
            .or_else(|| PRIOR.iter().copied().find(|c| free(c)))
    }

    fn mark(&mut self, now: f64) {
        self.changed = now;
        self.since_frames = 0;
        self.since_over = 0;
        self.buckets = [(0, 0, 0.0); BUCKETS];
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

    /// A machine whose frame work at time `t` is `base(t)`, less each cut's saving once it has
    /// settled, with a jitter of up to ±`jitter` ms (hashed from the frame, the same every run).
    struct Machine {
        base: fn(f64) -> f32,
        saves: [f32; CUTS],
        jitter: f32,
    }

    impl Machine {
        fn work(&self, q: &Quality, since: &[f64; CUTS], frame: u64, t: f64) -> f32 {
            let mut h = frame.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h ^= h >> 29;
            let jitter = ((h % 2001) as f32 / 1000.0 - 1.0) * self.jitter;
            let mut w = (self.base)(t) + jitter;
            for c in ALL {
                if q.cut(c) && t - since[c as usize] >= c.settle() {
                    w -= self.saves[c as usize];
                }
            }
            w
        }

        /// Runs at 30 fps for `seconds`: the most cuts made at once, each cut's seconds made,
        /// the times the number of cuts changed, and when the deck was cut.
        #[allow(clippy::type_complexity)]
        fn run(
            &self,
            q: &mut Quality,
            seconds: f64,
        ) -> (u8, [f64; CUTS], Vec<(f64, u8)>, Vec<f64>) {
            let mut since = [0.0; CUTS];
            let mut made = [0.0; CUTS];
            let (mut most, mut last, mut changes) = (0, [false; CUTS], Vec::new());
            let mut decks = Vec::new();
            for frame in 0..(seconds * 30.0) as u64 {
                let t = frame as f64 / 30.0;
                q.observe(t, self.work(q, &since, frame, t));
                for c in ALL {
                    let on = q.cut(c);
                    if on && !last[c as usize] {
                        since[c as usize] = t;
                        if c == Cut::Deck {
                            decks.push(t);
                        }
                    }
                    if on {
                        made[c as usize] += 1.0 / 30.0;
                    }
                    last[c as usize] = on;
                }
                most = most.max(q.level());
                if changes.last().is_none_or(|&(_, l)| l != q.level()) {
                    changes.push((t, q.level()));
                }
            }
            (most, made, changes, decks)
        }
    }

    #[test]
    fn spikes_and_short_stalls_never_move_it() {
        let mut q = Quality::new(Mode::Auto);
        // The iMac's own trace: a frame in 50 over budget, in short runs of three, and a whole
        // machine stall of 2 s once a minute: never a sustained overrun.
        let mut since = 0;
        for frame in 0..(600 * 30) as u64 {
            let t = frame as f64 / 30.0;
            let slow = frame % 150 < 3 || t.rem_euclid(60.0) < 2.0;
            q.observe(t, if slow { 40.0 } else { 21.0 });
            since += u32::from(q.level() > 0);
        }
        assert_eq!((q.changes, since), (0, 0));
    }

    #[test]
    fn a_machine_slowed_by_its_own_heat_keeps_its_sky() {
        // Throttled: about 15% of frames over budget whatever is cut (the cuts save a fifth of
        // a millisecond, as on the iMac in the heat).
        let machine = Machine {
            base: |_| 30.5,
            saves: [0.1, 0.1, 0.2],
            jitter: 4.0,
        };
        let mut q = Quality::new(Mode::Auto);
        let (most, made, _, decks) = machine.run(&mut q, 1800.0);
        // It tries, sees no help, undoes, and holds off: never two cuts at once, never one
        // kept, and the deck there for all but a few trials' worth of the half hour.
        assert_eq!(most, 1, "{q:?}");
        assert_eq!(q.level(), 0);
        assert!(q.refused >= 2, "{q:?}");
        assert!(made[Cut::Deck as usize] < 0.15 * 1800.0, "{made:?}");
        // Each try at the deck waits at least as long as the one before, and the waits grow
        // (the first is set by the hold while the other cuts have their turn).
        let gaps: Vec<f64> = decks.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(
            gaps.len() >= 3
                && gaps.windows(2).all(|g| g[1] >= g[0])
                && gaps[gaps.len() - 1] >= 1.8 * gaps[0],
            "{decks:?}"
        );
    }

    #[test]
    fn a_cut_that_helps_is_kept_and_the_biggest_saving_is_tried_first() {
        // Overloaded, and the deck is the cure: 3 ms. Whitecaps would save 0.3 ms.
        let machine = Machine {
            base: |_| 31.0,
            saves: [0.1, 0.3, 3.0],
            jitter: 4.0,
        };
        let mut q = Quality::new(Mode::Auto);
        let (_, _, changes, _) = machine.run(&mut q, 90.0);
        assert!(
            q.cut(Cut::Deck) && !q.cut(Cut::Caps) && !q.cut(Cut::Kings),
            "{q:?}"
        );
        assert_eq!(q.refused, 0);
        // Tried at about 10 s, judged after its ramp and a window, kept.
        assert!((10.0..12.0).contains(&changes[1].0), "{changes:?}");
    }

    #[test]
    fn a_cut_that_does_not_help_gives_way_to_one_that_does() {
        // The deck saves too little here (no deck on this run, say); whitecaps save 2.5 ms.
        let machine = Machine {
            base: |_| 31.0,
            saves: [0.1, 2.5, 0.2],
            jitter: 4.0,
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 200.0);
        assert!(q.cut(Cut::Caps) && !q.cut(Cut::Deck), "{q:?}");
        assert_eq!(q.refused, 1, "{q:?}");
        assert!(q.saving[Cut::Deck as usize].is_some_and(|s| s < SAVES_MS));
    }

    #[test]
    fn a_kept_cut_is_undone_once_the_load_has_passed_and_waits_longer_if_it_comes_back() {
        // Overloaded for the first 3 minutes, then light.
        let machine = Machine {
            base: |t| if t < 180.0 { 31.0 } else { 20.0 },
            saves: [0.1, 0.3, 3.0],
            jitter: 4.0,
        };
        let mut q = Quality::new(Mode::Auto);
        let (_, _, changes, _) = machine.run(&mut q, 400.0);
        assert_eq!(q.level(), 0, "{changes:?}");
        assert!(
            changes.iter().any(|&(t, l)| t > 180.0 && l == 0),
            "{changes:?}"
        );
    }

    #[test]
    fn a_cut_that_saves_work_but_not_the_overruns_is_undone() {
        // The overruns are spikes of their own, every tenth frame, that no cut touches; the
        // deck saves 3 ms of every other frame's work.
        let machine = Machine {
            base: |t| {
                if (t * 30.0).round() as i64 % 10 == 0 {
                    60.0
                } else {
                    24.0
                }
            },
            saves: [0.1, 0.3, 3.0],
            jitter: 0.5,
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 40.0);
        assert!(
            q.saving[Cut::Deck as usize].is_some_and(|s| s >= SAVES_MS),
            "{q:?}"
        );
        assert!(!q.cut(Cut::Deck) && q.refused == 1, "{q:?}");
    }

    #[test]
    fn a_cut_that_only_nudges_frames_under_the_budget_is_undone() {
        // Frames sit just over budget; the deck's 0.3 ms takes them all just under: the
        // overruns go, but the saving is too small to be worth the sky.
        let machine = Machine {
            base: |_| 33.5,
            saves: [0.1, 0.1, 0.3],
            jitter: 0.1,
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 40.0);
        assert!(!q.cut(Cut::Deck) && q.refused == 1, "{q:?}");
    }

    #[test]
    fn off_and_fixed_never_watch() {
        for (mode, level) in [(Mode::Off, 0), (Mode::Fixed(2), 2), (Mode::Fixed(9), 3)] {
            let mut q = Quality::new(mode);
            for frame in 0..1800 {
                q.observe(frame as f64 / 30.0, 50.0);
                // Not once, on any frame.
                assert_eq!(q.level(), level, "{mode:?} at frame {frame}");
            }
            assert_eq!(q.changes, 0, "{mode:?}");
        }
        // Fixed levels cut in the order king breaks, whitecaps, deck.
        let two = Quality::new(Mode::Fixed(2));
        assert!(two.cut(Cut::Kings) && two.cut(Cut::Caps) && !two.cut(Cut::Deck));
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
