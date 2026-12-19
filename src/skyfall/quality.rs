//! Adaptive quality: a safety net for a machine that cannot keep up. It watches how long each
//! frame's render work takes and, only when frames run over a 30 fps budget for a sustained
//! spell (more than `OVER_SHARE` of them across `WINDOW` seconds, in at least `SPREAD` of those
//! seconds), tries cutting a piece of optional work, and keeps the cut only if it helped.
//!
//! What each cut would save is measured directly, as its own work's time, never as a
//! difference of whole frames (the view swings and a king wave's hit comes and goes between
//! windows): the deck's share of the clouds (the deck alone over a rotating sliver of rows), the
//! whitecap pass, and a king wave's breaks (the objects' drawing with breaks standing, less
//! without). Only a cut whose own cost over the window that called for it is at least
//! `SAVES_MS` is tried, the costliest first.
//!
//! Each cut is a trial. Once it has taken full effect (its own ramp), the next `WINDOW` seconds
//! are compared with the window that called for it: the cut is kept only if the overrun rate
//! fell to at most `HELPS` of before. Otherwise it is undone, that cut waits out a doubling
//! backoff, and no other cut is tried for `QUIET` seconds: a machine slowed by its own heat (an
//! old iMac throttles a fifth under load) is not helped by thinning the sky, so the sky is left
//! alone. A king breaks' trial with no hit standing in its window proves nothing, and is undone
//! without counting. After a quiet spell the last kept cut is undone, waiting longer each time
//! that did not hold.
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
/// Only a cut whose own work took at least `SAVES_MS` a frame, over the window that called for
/// it, is tried; it is kept only if the overrun rate then fell to at most `HELPS` of before.
pub const HELPS: f32 = 2.0 / 3.0;
pub const SAVES_MS: f32 = 0.5;
/// A king breaks' cost needs at least this many frames with breaks standing in its window; it
/// is their drawing less the objects' drawing without breaks, followed over `BARE_FRAMES`.
const KING_FRAMES: u32 = 30;
const BARE_FRAMES: f32 = 300.0;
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
    /// Always full quality: headless runs and tests.
    Off,
    /// Held: `SKYFALL_QUALITY=0..3`, the first that many cuts of `ALL`, for a sheet or a timing.
    Fixed(u8),
    /// Watching the frames.
    Auto,
}

/// A second's frames: how many, over budget, and the optional work's costs summed.
#[derive(Clone, Copy, Debug, Default)]
struct Bucket {
    frames: u32,
    overs: u32,
    deck: f32,
    caps: f32,
    /// The objects' drawing summed over frames with king breaks standing.
    draw_kings: f32,
    kings_frames: u32,
}

/// A cut on trial: when it is measured from (in full effect), and the window that called
/// for it.
#[derive(Clone, Copy, Debug)]
struct Trial {
    cut: Cut,
    measure_from: f64,
    measuring: bool,
    rate_before: f32,
}

#[derive(Clone, Debug)]
pub struct Quality {
    pub mode: Mode,
    active: [bool; CUTS],
    /// Kept cuts, in the order made (undone last first).
    stack: [Option<Cut>; CUTS],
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
    quiet: f64,
    last_up: f64,
    /// Changes made (cuts tried, undone or kept and later undone), for a report; cuts undone
    /// for not helping; and king trials that proved nothing.
    pub changes: u32,
    pub refused: u32,
    pub void: u32,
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
            quiet: QUIET,
            last_up: f64::NEG_INFINITY,
            changes: 0,
            refused: 0,
            void: 0,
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
        let rate = w.overs as f32 / w.frames.max(1) as f32;
        if let Some(trial) = self.trial {
            if trial.measuring && now >= trial.measure_from + WINDOW as f64 {
                let kings_seen = w.kings_frames >= KING_FRAMES;
                self.judge(now, trial, rate, kings_seen);
            }
            return;
        }
        let at_level = now - self.changed;
        if at_level >= WINDOW as f64
            && now >= self.hold_until
            && w.frames >= WINDOW_FRAMES
            && rate > OVER_SHARE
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
            if let Some(cut) = self.next_cut(now) {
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
                });
                self.mark(now);
            }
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

    /// The buckets summed: the window.
    fn window(&self) -> Bucket {
        self.buckets.iter().fold(Bucket::default(), |a, b| Bucket {
            frames: a.frames + b.frames,
            overs: a.overs + b.overs,
            deck: a.deck + b.deck,
            caps: a.caps + b.caps,
            draw_kings: a.draw_kings + b.draw_kings,
            kings_frames: a.kings_frames + b.kings_frames,
        })
    }

    /// A trial's verdict: kept if the overruns fell, else undone and held off. A king breaks'
    /// trial with no breaks standing in its window proves nothing either way.
    fn judge(&mut self, now: f64, trial: Trial, rate: f32, kings_seen: bool) {
        self.trial = None;
        let c = trial.cut as usize;
        if trial.cut == Cut::Kings && !kings_seen {
            self.active[c] = false;
            self.void += 1;
        } else if rate <= HELPS * trial.rate_before {
            if let Some(slot) = self.stack.iter().position(Option::is_none) {
                self.stack[slot] = Some(trial.cut);
            }
        } else {
            self.active[c] = false;
            self.blocked_until[c] = now + self.backoff[c];
            self.backoff[c] = (self.backoff[c] * 2.0).min(BACKOFF.1);
            self.hold_until = now + QUIET;
            self.refused += 1;
        }
        self.mark(now);
    }

    /// The cut to try next: of those not made and not blocked whose own cost over the window
    /// was at least `SAVES_MS`, the costliest (`PRIOR` between equals).
    fn next_cut(&self, now: f64) -> Option<Cut> {
        PRIOR
            .iter()
            .copied()
            .filter(|c| !self.active[*c as usize] && now >= self.blocked_until[*c as usize])
            .filter_map(|c| self.cost[c as usize].map(|cost| (c, cost)))
            .filter(|&(_, cost)| cost >= SAVES_MS)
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
    /// to ±`jitter` ms. A king wave's breaks stand while `kings` says, and cost `cost[kings]`.
    struct Machine {
        base: fn(f64, u64) -> f32,
        cost: [f32; CUTS],
        kings: fn(f64) -> bool,
        jitter: f32,
    }

    impl Machine {
        fn frame(&self, q: &Quality, since: &[f64; CUTS], frame: u64, t: f64) -> (f32, Costs) {
            let gone = |c: Cut| q.cut(c) && t - since[c as usize] >= c.settle();
            let standing = (self.kings)(t);
            let deck = if gone(Cut::Deck) {
                0.0
            } else {
                self.cost[Cut::Deck as usize]
            };
            let caps = if gone(Cut::Caps) {
                0.0
            } else {
                self.cost[Cut::Caps as usize]
            };
            let kings = if standing && !gone(Cut::Kings) {
                self.cost[Cut::Kings as usize]
            } else {
                0.0
            };
            let jitter = (unit(frame, 7) * 2.0 - 1.0) * self.jitter;
            let work = (self.base)(t, frame) + jitter + deck + caps + kings;
            let costs = Costs {
                deck,
                caps,
                objects_draw: 0.05 + kings,
                kings_standing: standing,
            };
            (work, costs)
        }

        /// Runs at 30 fps for `seconds`: the most cuts made at once, each cut's seconds made,
        /// and when the deck was cut.
        fn run(&self, q: &mut Quality, seconds: f64) -> (u8, [f64; CUTS], Vec<f64>) {
            let mut since = [0.0; CUTS];
            let mut made = [0.0; CUTS];
            let (mut most, mut last, mut decks) = (0, [false; CUTS], Vec::new());
            for frame in 0..(seconds * 30.0) as u64 {
                let t = frame as f64 / 30.0;
                let (work, costs) = self.frame(q, &since, frame, t);
                q.observe(t, work, costs);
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
            }
            (most, made, decks)
        }
    }

    fn never(_: f64) -> bool {
        false
    }

    #[test]
    fn spikes_and_short_stalls_never_move_it() {
        let mut q = Quality::new(Mode::Auto);
        // The iMac's own trace: a frame in 50 over budget, in short runs of three, and a whole
        // machine stall of 2 s once a minute: never a sustained overrun.
        let machine = Machine {
            base: |t, frame| {
                if frame % 150 < 3 || t.rem_euclid(60.0) < 2.0 {
                    40.0
                } else {
                    20.0
                }
            },
            cost: [0.0, 0.3, 1.0],
            kings: never,
            jitter: 0.5,
        };
        let (most, _, _) = machine.run(&mut q, 600.0);
        assert_eq!((q.changes, most), (0, 0));
    }

    #[test]
    fn a_machine_slowed_by_its_own_heat_keeps_its_sky() {
        // Throttled: 15% of frames stall past the budget whatever is cut; the deck costs 1 ms,
        // whitecaps 0.3.
        let machine = Machine {
            base: |_, frame| if unit(frame, 3) < 0.15 { 42.0 } else { 23.0 },
            cost: [0.0, 0.3, 1.0],
            kings: never,
            jitter: 1.0,
        };
        let mut q = Quality::new(Mode::Auto);
        let (most, made, decks) = machine.run(&mut q, 1800.0);
        // It tries the deck (whitecaps cost too little to try), sees no help, undoes it and
        // holds off: never kept, never with another cut, the deck there for all but a few
        // trials' worth of the half hour, and each try waits at least as long as the last.
        assert_eq!(most, 1, "{q:?}");
        assert_eq!(q.level(), 0);
        assert!(q.refused >= 2, "{q:?}");
        assert_eq!(made[Cut::Caps as usize], 0.0);
        assert!(made[Cut::Deck as usize] < 0.15 * 1800.0, "{made:?}");
        let gaps: Vec<f64> = decks.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(
            gaps.len() >= 2
                && gaps.windows(2).all(|g| g[1] >= g[0])
                && gaps[gaps.len() - 1] >= 1.8 * gaps[0],
            "{decks:?}"
        );
    }

    #[test]
    fn a_cut_that_helps_is_kept_and_the_costliest_is_tried_first() {
        // Overloaded, and the deck (3 ms) is the cure; whitecaps cost 0.8.
        let machine = Machine {
            base: |_, _| 27.2,
            cost: [0.0, 0.8, 3.0],
            kings: never,
            jitter: 4.0,
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 90.0);
        assert!(
            q.cut(Cut::Deck) && !q.cut(Cut::Caps) && !q.cut(Cut::Kings),
            "{q:?}"
        );
        assert_eq!(q.refused, 0);
        assert!(
            q.cost[Cut::Deck as usize].is_some_and(|c| (c - 3.0).abs() < 0.01),
            "{q:?}"
        );
    }

    #[test]
    fn a_cut_whose_own_cost_is_under_half_a_millisecond_is_never_tried() {
        // Frames sit just over budget, and the deck's 0.3 ms would take them all just under;
        // but it costs too little to be worth the sky, and whitecaps cost 2.5 ms: they go.
        let machine = Machine {
            base: |_, _| 30.6,
            cost: [0.0, 2.5, 0.3],
            kings: never,
            jitter: 0.1,
        };
        let mut q = Quality::new(Mode::Auto);
        let (_, made, _) = machine.run(&mut q, 90.0);
        assert_eq!(made[Cut::Deck as usize], 0.0, "{q:?}");
        assert!(q.cut(Cut::Caps) && q.refused == 0, "{q:?}");
    }

    #[test]
    fn a_cut_that_saves_work_but_not_the_overruns_is_undone() {
        // The overruns are spikes of their own, every tenth frame, that no cut touches; the
        // deck costs 3 ms of every frame.
        let machine = Machine {
            base: |_, frame| if frame % 10 == 0 { 60.0 } else { 21.0 },
            cost: [0.0, 0.3, 3.0],
            kings: never,
            jitter: 0.5,
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 40.0);
        assert!(!q.cut(Cut::Deck) && q.refused == 1, "{q:?}");
    }

    #[test]
    fn a_king_waves_cost_is_its_breaks_drawing_and_a_trial_without_them_proves_nothing() {
        // Overloaded only while a king wave's breaks stand (they cost 4 ms), until 10.5 s: the
        // trial's window (10-20 s, the cut in effect at once) has too few frames of them, so
        // it proves nothing and is not held against the cut; the cost seen is the breaks' own
        // drawing, less the bare drawing (none seen yet: taken as nothing).
        let machine = Machine {
            base: |_, _| 27.0,
            cost: [4.0, 0.2, 0.2],
            kings: |t| t < 10.5,
            jitter: 3.0,
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 40.0);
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
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 40.0);
        assert!(q.cut(Cut::Kings) && q.void == 0, "{q:?}");
    }

    #[test]
    fn a_kept_cut_is_undone_once_the_load_has_passed() {
        // Overloaded for the first 3 minutes, then light.
        let machine = Machine {
            base: |t, _| if t < 180.0 { 27.2 } else { 16.0 },
            cost: [0.0, 0.3, 3.0],
            kings: never,
            jitter: 4.0,
        };
        let mut q = Quality::new(Mode::Auto);
        machine.run(&mut q, 400.0);
        assert_eq!(q.level(), 0, "{q:?}");
        assert!(q.changes >= 2, "{q:?}");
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
            for frame in 0..1800 {
                q.observe(frame as f64 / 30.0, 50.0, heavy);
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
