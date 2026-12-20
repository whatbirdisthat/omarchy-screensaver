//! Adaptive quality: a safety net for a machine that cannot keep up, off unless asked for
//! (`SKYFALL_QUALITY=auto`): by default nothing ever changes the look by itself.
//!
//! When on, it watches each frame's render work (the profiler's extras apart). Only a
//! sustained overload calls for a cut: more than `OVER_SHARE` of frames over a 30 fps budget
//! across `WINDOW` seconds, at least `OVER_LEAST` of them, in at least `SPREAD` of those
//! seconds. And only a cut that could cure it is tried: its own measured cost (the deck's share
//! of the clouds, the whitecap pass, a king wave's breaks' drawing) must be at least `SAVES_MS`,
//! and at least half the slow frames must have run over by less than that cost. A machine
//! stalling in its own heat (an old iMac's frames run 40 ms when it throttles) is not helped by
//! a millisecond's thinning, so nothing is tried and the sky is left alone.
//!
//! A cut is a trial: once it has taken full effect (its own ramp), the next `WINDOW` seconds
//! must hold at most half the slow frames of the window that called for it, or it is undone,
//! that cut waits out a doubling backoff, and no cut is tried for `QUIET` seconds. A kept cut
//! holds for at least `KEPT_GAP` before another is tried, and is undone only once the frames
//! have room for it again: a quiet spell, and the mean frame work plus the cut's cost under
//! `ROOM` of the budget. A king breaks' trial with too few frames of breaks standing proves
//! nothing, and is undone without counting.
//!
//! The cuts only ever take optional work away, never the clouds' own look:
//! - the cirrocumulus deck dissolves (its cover raised to clear) over `DECK_RAMP` seconds, and
//!   is not drawn once clear;
//! - whitecaps: `CAP_LOW` of the run's share, thinned over `CAP_RAMP` seconds;
//! - a king wave's coast breaks: at most `KING_MOST_LOW` at once (from 6), half the spray;
//!   breaks already standing live out their lives.
//!
//! Each comes back the same way. `SKYFALL_QUALITY` takes `off` (the default), `auto`, or a
//! fixed level `0` to `3`: the first that many cuts of king breaks, whitecaps and the deck.

/// A frame's work over this (ms) misses a 30 fps frame.
pub const BUDGET_MS: f32 = 1000.0 / 30.0;
/// A sustained overload: more than `OVER_SHARE` of the frames over budget across `WINDOW`
/// one-second buckets, at least `OVER_LEAST` of them, in at least `SPREAD` of the seconds.
pub const OVER_SHARE: f32 = 0.08;
pub const OVER_LEAST: u32 = 40;
pub const WINDOW: usize = 30;
pub const SPREAD: usize = 10;
/// A cut is tried only if its own cost over the window is at least `SAVES_MS` a frame and at
/// least half the slow frames ran over by no more than it; kept only if the next window holds
/// at most `HELPS` of the slow frames.
pub const SAVES_MS: f32 = 0.5;
pub const HELPS: f32 = 0.5;
/// The slow frames' overruns are counted by how far over the budget they ran (ms): within
/// each of these.
const MARGINS: [f32; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0];
/// A king breaks' cost needs at least this many frames with breaks standing in its window; it
/// is their drawing less the objects' drawing without breaks, followed over `BARE_FRAMES`.
const KING_FRAMES: u32 = 30;
const BARE_FRAMES: f32 = 300.0;
/// After a cut that did not help: no cut for `QUIET` seconds, and that cut not for its own
/// backoff, from `BACKOFF.0` doubling to `BACKOFF.1`.
const BACKOFF: (f64, f64) = (300.0, 1920.0);
pub const QUIET: f64 = 60.0;
/// After a cut is kept, none other for this long (s).
pub const KEPT_GAP: f64 = 300.0;
/// A kept cut is undone after `QUIET` seconds with under `QUIET_SHARE` of frames over budget,
/// once the mean frame work plus the cut's own cost is under `ROOM` of the budget.
const QUIET_SHARE: f32 = 0.005;
const ROOM: f32 = 0.75;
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
/// Between cuts that cost the same, the order they are tried in.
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

    fn name(self) -> &'static str {
        match self {
            Cut::Deck => "deck",
            Cut::Caps => "caps",
            Cut::Kings => "kings",
        }
    }
}

/// One frame's measured costs of the optional work (ms), from the renders of a tick: the deck's
/// share of the clouds, the whitecap pass, and the objects' drawing, with whether a king
/// wave's breaks were standing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Costs {
    pub deck: f32,
    pub caps: f32,
    pub objects_draw: f32,
    pub kings_standing: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Always full quality: the default, and headless runs and tests.
    Off,
    /// Held: `SKYFALL_QUALITY=0..3`, the first that many cuts of `ALL`, for a sheet or a timing.
    Fixed(u8),
    /// Watching the frames: `SKYFALL_QUALITY=auto`.
    Auto,
}

/// A second's frames: how many, over budget (and by how much), the work and the optional
/// work's costs summed.
#[derive(Clone, Copy, Debug, Default)]
struct Bucket {
    frames: u32,
    overs: u32,
    /// Slow frames that ran over by no more than each of `MARGINS`.
    within: [u32; MARGINS.len()],
    work: f32,
    deck: f32,
    caps: f32,
    /// The objects' drawing summed over frames with king breaks standing.
    draw_kings: f32,
    kings_frames: u32,
}

/// A cut on trial: when it is measured from (in full effect), and the slow frames of the
/// window that called for it.
#[derive(Clone, Copy, Debug)]
struct Trial {
    cut: Cut,
    measure_from: f64,
    measuring: bool,
    overs_before: u32,
    frames_before: u32,
}

#[derive(Clone, Debug)]
pub struct Quality {
    pub mode: Mode,
    active: [bool; CUTS],
    /// Kept cuts, in the order made (undone last first), with each one's cost when kept.
    stack: [Option<Cut>; CUTS],
    kept_cost: [f32; CUTS],
    buckets: [Bucket; BUCKETS],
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
    /// Each cut's own cost (ms a frame) over the last window that called for a cut.
    cost: [Option<f32>; CUTS],
    /// The objects' drawing with no king breaks standing, followed (ms).
    bare_draw: Option<f32>,
    /// Over the whole run: frames, the costs summed, and frames with king breaks standing
    /// with their drawing summed; for a report.
    run: (u64, f64, f64, f64, u64, f64),
    /// Changes made (cuts tried, undone or kept and later undone), for a report; cuts undone
    /// for not helping; and king trials that proved nothing.
    pub changes: u32,
    pub refused: u32,
    pub void: u32,
    /// Each change (and an overload no cut could cure) is told on stderr: set by `from_env`
    /// when the mode is not off, never in tests.
    pub log: bool,
    /// Frames over budget over the whole run (watching only).
    run_over: u64,
    /// When an overload no cut could cure was last told.
    told_uncured: f64,
    /// Tests: each line told, as it was.
    #[cfg(test)]
    told: Vec<String>,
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
            kept_cost: [0.0; CUTS],
            buckets: [Bucket::default(); BUCKETS],
            second: i64::MIN,
            since_frames: 0,
            since_over: 0,
            changed: 0.0,
            trial: None,
            hold_until: f64::NEG_INFINITY,
            blocked_until: [f64::NEG_INFINITY; CUTS],
            backoff: [BACKOFF.0; CUTS],
            cost: [None; CUTS],
            bare_draw: None,
            run: (0, 0.0, 0.0, 0.0, 0, 0.0),
            changes: 0,
            refused: 0,
            void: 0,
            log: false,
            run_over: 0,
            told_uncured: f64::NEG_INFINITY,
            #[cfg(test)]
            told: Vec::new(),
        }
    }

    /// The mode `SKYFALL_QUALITY` asks for: `auto`, a fixed level, or (by default, and for
    /// anything else) off. `_live` is kept for the callers: live and headless default alike.
    pub fn from_env(_live: bool) -> Self {
        let mode = match std::env::var("SKYFALL_QUALITY").as_deref() {
            Ok("auto") => Mode::Auto,
            Ok(v) => v
                .parse::<u8>()
                .map_or(Mode::Off, |l| Mode::Fixed(l.min(MAX_LEVEL))),
            Err(_) => Mode::Off,
        };
        let mut quality = Self::new(mode);
        quality.log = mode != Mode::Off;
        if quality.log {
            eprintln!(
                "skyfall quality: {mode:?}, level {} cuts={}; a cut is tried on over {:.0}% of \
                 frames over {BUDGET_MS:.1} ms across {WINDOW} s (at least {OVER_LEAST})",
                quality.level(),
                quality.describe(),
                OVER_SHARE * 100.0,
            );
        }
        quality
    }

    /// For a report: the mode, the level, the changes made, refused and void, each cut's
    /// state and cost, and the costs measured over the run.
    pub fn summary(&self) -> String {
        format!(
            "quality={:?} level={} changes={} refused={} void={} cuts={} measured={}",
            self.mode,
            self.level(),
            self.changes,
            self.refused,
            self.void,
            self.describe(),
            self.measured(),
        )
    }

    /// Frames watched, and those over budget, over the whole run.
    pub fn watched(&self) -> (u64, u64) {
        (self.run.0, self.run_over)
    }

    /// Tells a change at scene time `now` on stderr, with the level and cuts it left.
    fn tell(&mut self, now: f64, what: std::fmt::Arguments) {
        if self.log {
            let line = format!(
                "skyfall quality t={now:.1}s {what}: level {} cuts={}",
                self.level(),
                self.describe()
            );
            eprintln!("{line}");
            #[cfg(test)]
            self.told.push(line);
        }
    }

    /// Whether `cut` is made now (on trial or kept).
    pub fn cut(&self, cut: Cut) -> bool {
        self.active[cut as usize]
    }

    /// How many cuts are made now.
    pub fn level(&self) -> u8 {
        self.active.iter().filter(|&&a| a).count() as u8
    }

    /// Whether the costs are being watched: what the scene's measuring is for.
    pub fn watching(&self) -> bool {
        self.mode == Mode::Auto
    }

    /// Each cut's state (kept, on trial, or off) and its own cost as last measured, for a
    /// report: `deck:off(0.21ms),caps:kept(1.40ms),kings:off(-)`.
    pub fn describe(&self) -> String {
        PRIOR
            .iter()
            .map(|&c| {
                let state = if self.trial.is_some_and(|t| t.cut == c) {
                    "trial"
                } else if self.active[c as usize] {
                    "kept"
                } else {
                    "off"
                };
                let cost =
                    self.cost[c as usize].map_or_else(|| "-".to_owned(), |s| format!("{s:.2}ms"));
                format!("{}:{state}({cost})", c.name())
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    /// The costs it was given, as means over the whole run (ms a frame): the deck's share of
    /// the clouds, the whitecap pass, and the objects' drawing without and with king breaks
    /// standing (and on how many frames).
    pub fn measured(&self) -> String {
        let (n, deck, caps, bare, kings, drawn) = self.run;
        let mean = |sum: f64, count: u64| sum / count.max(1) as f64;
        format!(
            "deck={:.3} caps={:.3} draw={:.3} draw_kings={:.3}({kings}/{n})",
            mean(deck, n),
            mean(caps, n),
            mean(bare, n - kings),
            mean(drawn, kings),
        )
    }

    /// One frame's render work, `work_ms`, and its optional work's `costs`, ending at scene
    /// time `now`.
    pub fn observe(&mut self, now: f64, work_ms: f32, costs: Costs) {
        if self.mode != Mode::Auto {
            return;
        }
        let over = u32::from(work_ms > BUDGET_MS);
        let run = &mut self.run;
        run.0 += 1;
        self.run_over += u64::from(over);
        run.1 += f64::from(costs.deck);
        run.2 += f64::from(costs.caps);
        if costs.kings_standing {
            run.4 += 1;
            run.5 += f64::from(costs.objects_draw);
        } else {
            run.3 += f64::from(costs.objects_draw);
        }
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
                    Bucket::default();
            }
            self.second = second;
        }
        // A trial's window begins once its cut is in full effect.
        if let Some(trial) = &mut self.trial
            && !trial.measuring
            && now >= trial.measure_from
        {
            trial.measuring = true;
            self.buckets = [Bucket::default(); BUCKETS];
        }
        let b = &mut self.buckets[second.rem_euclid(BUCKETS as i64) as usize];
        b.frames += 1;
        b.overs += over;
        b.work += work_ms;
        if over == 1 {
            for (count, margin) in b.within.iter_mut().zip(MARGINS) {
                *count += u32::from(work_ms - BUDGET_MS <= margin);
            }
        }
        b.deck += costs.deck;
        b.caps += costs.caps;
        if costs.kings_standing {
            b.draw_kings += costs.objects_draw;
            b.kings_frames += 1;
        } else {
            let bare = self.bare_draw.get_or_insert(costs.objects_draw);
            *bare += (costs.objects_draw - *bare) / BARE_FRAMES;
        }
        self.since_frames += 1;
        self.since_over += over;
        let w = self.window();
        let spread = self.buckets.iter().filter(|b| b.overs > 0).count();
        if let Some(trial) = self.trial {
            if trial.measuring && now >= trial.measure_from + WINDOW as f64 {
                self.judge(now, trial, &w);
            }
            return;
        }
        let at_level = now - self.changed;
        let rate = w.overs as f32 / w.frames.max(1) as f32;
        if at_level >= WINDOW as f64
            && now >= self.hold_until
            && rate > OVER_SHARE
            && w.overs >= OVER_LEAST
            && spread >= SPREAD
        {
            // What each cut's own work cost over this window.
            let frames = w.frames.max(1) as f32;
            self.cost[Cut::Deck as usize] = Some(w.deck / frames);
            self.cost[Cut::Caps as usize] = Some(w.caps / frames);
            // The breaks' drawing, over the frames they stood, less the bare drawing: their
            // share of the window's frames.
            let bare = self.bare_draw.unwrap_or(0.0);
            self.cost[Cut::Kings as usize] = (w.kings_frames >= KING_FRAMES).then(|| {
                (w.draw_kings / w.kings_frames as f32 - bare) * w.kings_frames as f32 / frames
            });
            // Written only when told: no allocation while nothing is.
            let trigger = |q: &Self| {
                let ms = |c: Cut| q.cost[c as usize].map_or("-".into(), |v| format!("{v:.2}"));
                format!(
                    "{} of {} frames over budget ({:.1}%) in {spread} of {WINDOW} s; costs deck {} \
                 caps {} kings {} ms",
                    w.overs,
                    w.frames,
                    rate * 100.0,
                    ms(Cut::Deck),
                    ms(Cut::Caps),
                    ms(Cut::Kings),
                )
            };
            if let Some(cut) = self.next_cut(now, &w) {
                self.active[cut as usize] = true;
                self.trial = Some(Trial {
                    cut,
                    measure_from: now + cut.settle(),
                    measuring: false,
                    overs_before: w.overs,
                    frames_before: w.frames,
                });
                self.mark(now);
                if self.log {
                    let trigger = trigger(self);
                    self.tell(now, format_args!("trying {}: {trigger}", cut.name()));
                }
            } else if self.log && now - self.told_uncured >= QUIET {
                self.told_uncured = now;
                self.tell(
                    now,
                    format_args!("overloaded, but no cut could cure it: {}", trigger(self)),
                );
            }
        } else if let Some(depth) = self.stack.iter().rposition(Option::is_some) {
            // Room again: a quiet spell, and the frames' mean work with the cut's cost back
            // well within the budget. The last kept cut is undone.
            let cut = self.stack[depth].expect("a kept cut");
            let mean = w.work / w.frames.max(1) as f32;
            if at_level >= QUIET
                && (self.since_over as f32) < QUIET_SHARE * self.since_frames as f32
                && w.frames > 0
                && mean + self.kept_cost[cut as usize] < ROOM * BUDGET_MS
            {
                self.stack[depth] = None;
                self.active[cut as usize] = false;
                self.mark(now);
                let kept = self.kept_cost[cut as usize];
                self.tell(
                    now,
                    format_args!(
                        "undid {}: room again (mean work {mean:.1} ms + its {kept:.2} ms, quiet {at_level:.0} s)",
                        cut.name(),
                    ),
                );
            }
        }
    }

    /// The buckets summed: the window.
    fn window(&self) -> Bucket {
        self.buckets.iter().fold(Bucket::default(), |a, b| Bucket {
            frames: a.frames + b.frames,
            overs: a.overs + b.overs,
            within: std::array::from_fn(|i| a.within[i] + b.within[i]),
            work: a.work + b.work,
            deck: a.deck + b.deck,
            caps: a.caps + b.caps,
            draw_kings: a.draw_kings + b.draw_kings,
            kings_frames: a.kings_frames + b.kings_frames,
        })
    }

    /// A trial's verdict: kept if the slow frames (as a share of the frames) at least halved,
    /// else undone and held off. A king breaks' trial with too few frames of breaks standing
    /// proves nothing either way.
    fn judge(&mut self, now: f64, trial: Trial, w: &Bucket) {
        self.trial = None;
        let c = trial.cut as usize;
        let before = trial.overs_before as f32 / trial.frames_before.max(1) as f32;
        let after = w.overs as f32 / w.frames.max(1) as f32;
        let verdict;
        if trial.cut == Cut::Kings && w.kings_frames < KING_FRAMES {
            self.active[c] = false;
            self.void += 1;
            verdict = "void (too few frames with king breaks)";
        } else if after <= HELPS * before {
            verdict = "kept";
            if let Some(slot) = self.stack.iter().position(Option::is_none) {
                self.stack[slot] = Some(trial.cut);
            }
            self.kept_cost[c] = self.cost[c].unwrap_or(0.0);
            self.hold_until = now + KEPT_GAP;
        } else {
            self.active[c] = false;
            self.blocked_until[c] = now + self.backoff[c];
            self.backoff[c] = (self.backoff[c] * 2.0).min(BACKOFF.1);
            self.hold_until = now + QUIET;
            self.refused += 1;
            verdict = "refused";
        }
        self.mark(now);
        self.tell(
            now,
            format_args!(
                "{} {verdict}: over budget {:.1}% before, {:.1}% after ({} of {} frames)",
                trial.cut.name(),
                before * 100.0,
                after * 100.0,
                w.overs,
                w.frames,
            ),
        );
    }

    /// The cut to try next: of those not made and not blocked whose own cost over the window
    /// was at least `SAVES_MS` and could bring at least half the slow frames back under the
    /// budget (they ran over by no more than it), the costliest (`PRIOR` between equals).
    fn next_cut(&self, now: f64, w: &Bucket) -> Option<Cut> {
        let curable = |cost: f32| {
            // The slow frames within the largest margin the cost covers.
            let within = MARGINS
                .iter()
                .zip(w.within)
                .filter(|&(&m, _)| m <= cost)
                .map(|(_, n)| n)
                .next_back()
                .unwrap_or(0);
            within as f32 >= 0.5 * w.overs as f32
        };
        PRIOR
            .iter()
            .copied()
            .filter(|c| !self.active[*c as usize] && now >= self.blocked_until[*c as usize])
            .filter_map(|c| self.cost[c as usize].map(|cost| (c, cost)))
            .filter(|&(_, cost)| cost >= SAVES_MS && curable(cost))
            .fold(None, |best: Option<(Cut, f32)>, (c, cost)| match best {
                Some((_, b)) if b >= cost => best,
                _ => Some((c, cost)),
            })
            .map(|(c, _)| c)
    }

    fn mark(&mut self, now: f64) {
        self.changed = now;
        self.since_frames = 0;
        self.since_over = 0;
        self.buckets = [Bucket::default(); BUCKETS];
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

    /// A frame's hash: a unit value, the same every run.
    fn unit(frame: u64, salt: u64) -> f32 {
        let mut h = (frame ^ salt).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 29;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 32;
        (h % 100_000) as f32 / 100_000.0
    }

    /// A machine: at time `t` (frame `frame`) its frame work is `base`, plus each cut's own
    /// cost while that cut is not made (once made and settled it is gone), with a jitter of up
    /// to ±`jitter` ms; except a frame `stall` names, which takes that long whatever is cut. A
    /// king wave's breaks stand while `kings` says, and cost `cost[kings]`.
    struct Machine {
        base: fn(f64, u64) -> f32,
        cost: [f32; CUTS],
        kings: fn(f64) -> bool,
        jitter: f32,
        stall: fn(u64) -> Option<f32>,
    }

    fn never(_: f64) -> bool {
        false
    }

    fn no_stall(_: u64) -> Option<f32> {
        None
    }

    impl Machine {
        fn frame(&self, q: &Quality, since: &[f64; CUTS], frame: u64, t: f64) -> (f32, Costs) {
            let gone = |c: Cut| q.cut(c) && t - since[c as usize] >= c.settle();
            let standing = (self.kings)(t);
            let own = |c: Cut| if gone(c) { 0.0 } else { self.cost[c as usize] };
            let (deck, caps) = (own(Cut::Deck), own(Cut::Caps));
            let kings = if standing { own(Cut::Kings) } else { 0.0 };
            let jitter = (unit(frame, 7) * 2.0 - 1.0) * self.jitter;
            let work = (self.stall)(frame)
                .unwrap_or_else(|| (self.base)(t, frame) + jitter + deck + caps + kings);
            let costs = Costs {
                deck,
                caps,
                objects_draw: 0.05 + kings,
                kings_standing: standing,
            };
            (work, costs)
        }

        /// Runs at 30 fps for `seconds`: the most cuts made at once, each cut's seconds made,
        /// and the cuts made at the end of each second.
        fn run(&self, q: &mut Quality, seconds: f64) -> (u8, [f64; CUTS]) {
            let mut since = [0.0; CUTS];
            let mut made = [0.0; CUTS];
            let (mut most, mut last) = (0, [false; CUTS]);
            for frame in 0..(seconds * 30.0) as u64 {
                let t = frame as f64 / 30.0;
                let (work, costs) = self.frame(q, &since, frame, t);
                q.observe(t, work, costs);
                for c in ALL {
                    let on = q.cut(c);
                    if on && !last[c as usize] {
                        since[c as usize] = t;
                    }
                    if on {
                        made[c as usize] += 1.0 / 30.0;
                    }
                    last[c as usize] = on;
                }
                most = most.max(q.level());
            }
            (most, made)
        }
    }

    #[test]
    fn it_is_off_unless_asked_for() {
        // Nothing changes the look by itself: live or headless, no setting means off.
        if std::env::var_os("SKYFALL_QUALITY").is_none() {
            assert_eq!(Quality::from_env(true).mode, Mode::Off);
            assert_eq!(Quality::from_env(false).mode, Mode::Off);
            // And off, it says nothing.
            assert!(!Quality::from_env(true).log);
        }
    }

    #[test]
    fn each_change_is_told_with_its_trigger_and_nothing_when_not_asked() {
        // A genuine overload: the deck is tried, then kept; each line says why.
        let overload = Machine {
            base: |_, _| 27.2,
            cost: [0.0, 0.8, 3.0],
            kings: never,
            jitter: 4.0,
            stall: no_stall,
        };
        let mut q = Quality::new(Mode::Auto);
        q.log = true;
        overload.run(&mut q, 120.0);
        assert_eq!(q.told.len(), 2, "{:#?}", q.told);
        assert!(
            q.told[0].contains("trying deck: ")
                && q.told[0].contains("frames over budget")
                && q.told[0].contains("costs deck 3.00 caps 0.80 kings - ms")
                && q.told[0]
                    .ends_with("level 1 cuts=deck:trial(3.00ms),caps:off(0.80ms),kings:off(-)"),
            "{}",
            q.told[0]
        );
        assert!(
            q.told[1].contains("deck kept: over budget") && q.told[1].contains("level 1"),
            "{}",
            q.told[1]
        );
        // Undone once there is room: told too.
        let passing = Machine {
            base: |t, _| if t < 180.0 { 27.2 } else { 14.0 },
            ..overload
        };
        let mut q = Quality::new(Mode::Auto);
        q.log = true;
        passing.run(&mut q, 400.0);
        assert!(
            q.told
                .last()
                .is_some_and(|l| l.contains("undid deck: room again")),
            "{:#?}",
            q.told
        );
        assert_eq!(q.told.len() as u32, q.changes, "a line for each change");
        // Heat: no cut is tried, but the overload is told, at most once a minute.
        let heat = Machine {
            base: |_, _| 23.0,
            cost: [0.0, 0.6, 1.0],
            kings: never,
            jitter: 1.0,
            stall: |frame| (unit(frame, 3) < 0.15).then_some(42.0),
        };
        let mut q = Quality::new(Mode::Auto);
        q.log = true;
        heat.run(&mut q, 600.0);
        assert_eq!(q.changes, 0);
        assert!(
            (5..=10).contains(&q.told.len())
                && q.told.iter().all(|l| l.contains("no cut could cure it")),
            "{:#?}",
            q.told
        );
        // Not asked (as tests and off are): nothing told, the same verdicts.
        let mut q = Quality::new(Mode::Auto);
        overload.run(&mut q, 120.0);
        assert!(q.told.is_empty() && q.changes == 2);
        // Watched frames and their overruns, for the summary.
        let (frames, over) = q.watched();
        assert_eq!(frames, 3600);
        assert!(over > 0 && over < frames, "{over}");
        assert!(
            q.summary()
                .starts_with("quality=Auto level=1 changes=2 refused=0 void=0 cuts=deck:kept")
        );
    }

    #[test]
    fn spikes_and_short_stalls_never_move_it() {
        let mut q = Quality::new(Mode::Auto);
        // The iMac's own trace: a frame in 50 over budget, in short runs of three, and a whole
        // machine stall of 2 s once a minute.
        let machine = Machine {
            base: |t, frame| {
                if frame % 150 < 3 || t.rem_euclid(60.0) < 2.0 {
                    40.0
                } else {
                    20.0
                }
            },
            cost: [0.0, 0.6, 1.0],
            kings: never,
            jitter: 0.5,
            stall: no_stall,
        };
        let (most, _) = machine.run(&mut q, 600.0);
        assert_eq!((q.changes, most), (0, 0));
    }

    #[test]
    fn a_machine_slowed_by_its_own_heat_keeps_every_cut_off_for_half_an_hour() {
        // Throttled: 15% of frames stall to 42 ms whatever is cut, far past what the deck's
        // 1 ms or the whitecaps' 0.6 could bring back: nothing is even tried.
        let machine = Machine {
            base: |_, _| 23.0,
            cost: [0.0, 0.6, 1.0],
            kings: never,
            jitter: 1.0,
            stall: |frame| (unit(frame, 3) < 0.15).then_some(42.0),
        };
        let mut q = Quality::new(Mode::Auto);
        let (most, made) = machine.run(&mut q, 1800.0);
        assert_eq!((most, q.changes), (0, 0), "{q:?}");
        assert_eq!(made, [0.0; CUTS]);
    }

    #[test]
    fn a_genuine_overload_is_cut_and_stays_cut() {
        // The frames run just over the budget, and the deck's 3 ms is what pushes them over.
        let machine = Machine {
            base: |_, _| 27.2,
            cost: [0.0, 0.8, 3.0],
            kings: never,
            jitter: 4.0,
            stall: no_stall,
        };
        let mut q = Quality::new(Mode::Auto);
        let (most, made) = machine.run(&mut q, 900.0);
        assert!(
            q.cut(Cut::Deck) && !q.cut(Cut::Caps) && !q.cut(Cut::Kings),
            "{q:?}"
        );
        // Tried, then kept: two changes, and no more.
        assert_eq!((most, q.refused, q.changes), (1, 0, 2), "{q:?}");
        // Cut after the first window, and held for the rest of the quarter hour.
        assert!(made[Cut::Deck as usize] > 860.0, "{made:?}");
    }

    #[test]
    fn after_a_cut_is_kept_no_other_is_tried_for_five_minutes() {
        // Overloaded past what the deck (4 ms) cures: it halves the slow frames and is kept,
        // but they are still a sustained overload, which whitecaps (2 ms) would ease. They wait
        // out the gap first.
        let machine = Machine {
            base: |_, _| 30.5,
            cost: [0.0, 2.0, 4.0],
            kings: never,
            jitter: 4.0,
            stall: no_stall,
        };
        let mut q = Quality::new(Mode::Auto);
        let (_, made) = machine.run(&mut q, 360.0);
        assert!(q.cut(Cut::Deck), "{q:?}");
        assert_eq!(made[Cut::Caps as usize], 0.0, "{q:?}");
        let mut q = Quality::new(Mode::Auto);
        let (_, made) = machine.run(&mut q, 500.0);
        assert!(
            made[Cut::Caps as usize] > 0.0 && made[Cut::Caps as usize] < 500.0 - 360.0,
            "{made:?}"
        );
    }

    #[test]
    fn a_cut_whose_own_cost_is_under_half_a_millisecond_is_never_tried() {
        // Frames sit just over budget, and the deck's 0.3 ms would take them under; but it
        // costs too little to be worth the sky. Whitecaps cost 2.5 ms: they go.
        let machine = Machine {
            base: |_, _| 30.6,
            cost: [0.0, 2.5, 0.3],
            kings: never,
            jitter: 0.1,
            stall: no_stall,
        };
        let mut q = Quality::new(Mode::Auto);
        let (_, made) = machine.run(&mut q, 120.0);
        assert_eq!(made[Cut::Deck as usize], 0.0, "{q:?}");
        assert!(q.cut(Cut::Caps) && q.refused == 0, "{q:?}");
    }

    #[test]
    fn a_cut_that_does_not_halve_the_slow_frames_is_undone() {
        // 12% of frames stall just over the budget (by 0.47 ms) whatever is cut: the deck's
        // 1 ms looks as if it could bring them back, so it is tried; they stay, so it goes.
        let machine = Machine {
            base: |_, _| 23.0,
            cost: [0.0, 0.2, 1.0],
            kings: never,
            jitter: 1.0,
            stall: |frame| (unit(frame, 5) < 0.12).then_some(BUDGET_MS + 0.47),
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 120.0);
        assert!(!q.cut(Cut::Deck) && q.refused == 1, "{q:?}");
    }

    #[test]
    fn a_king_waves_cost_is_its_breaks_drawing_and_a_trial_without_them_proves_nothing() {
        // Overloaded only while a king wave's breaks stand (they cost 4 ms), until 30.5 s: the
        // trial's window (30-60 s, the cut in effect at once) has too few frames of them, so it
        // proves nothing and is not held against the cut; the cost seen is the breaks' own
        // drawing, less the bare drawing (none seen yet: taken as nothing).
        let machine = Machine {
            base: |_, _| 27.0,
            cost: [4.0, 0.2, 0.2],
            kings: |t| t < 30.5,
            jitter: 3.0,
            stall: no_stall,
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 70.0);
        assert!(
            q.cost[Cut::Kings as usize].is_some_and(|c| (c - 4.05).abs() < 0.05),
            "{q:?}"
        );
        assert_eq!((q.void, q.refused), (1, 0), "{q:?}");
        assert!(!q.cut(Cut::Kings));
        // While breaks stand all through, the cut is tried, works, and is kept.
        let machine = Machine {
            base: |_, _| 27.0,
            cost: [4.0, 0.2, 0.2],
            kings: |_| true,
            jitter: 3.0,
            stall: no_stall,
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 70.0);
        assert!(q.cut(Cut::Kings) && q.void == 0, "{q:?}");
    }

    #[test]
    fn a_kept_cut_is_undone_once_the_frames_have_room_for_it() {
        // Overloaded for the first 3 minutes, then light: the deck comes back.
        let machine = Machine {
            base: |t, _| if t < 180.0 { 27.2 } else { 14.0 },
            cost: [0.0, 0.8, 3.0],
            kings: never,
            jitter: 4.0,
            stall: no_stall,
        };
        let mut q = Quality::new(Mode::Auto);
        let (most, made) = machine.run(&mut q, 400.0);
        // Tried, kept, and undone once there was room.
        assert_eq!((most, q.level(), q.changes), (1, 0, 3), "{q:?}");
        assert!(
            (100.0..200.0).contains(&made[Cut::Deck as usize]),
            "{made:?}"
        );
    }

    #[test]
    fn off_and_fixed_never_watch() {
        let heavy = Costs {
            deck: 5.0,
            caps: 5.0,
            objects_draw: 5.0,
            kings_standing: true,
        };
        for (mode, level) in [(Mode::Off, 0), (Mode::Fixed(2), 2), (Mode::Fixed(9), 3)] {
            let mut q = Quality::new(mode);
            for frame in 0..3600 {
                // Just over the budget, every frame, with costly cuts to make: a watching
                // controller would cut.
                q.observe(frame as f64 / 30.0, BUDGET_MS + 0.6, heavy);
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
