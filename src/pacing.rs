//! Frame pacing for machines that cannot keep up. When rendering takes most of a refresh
//! interval, frames land on alternating one and two vblanks, an uneven judder. The pacer then
//! drops to an even half rate: after each frame callback it waits just long enough that the
//! render ends in the middle of the second refresh interval, as far as can be from the vblank it
//! must miss and the one it must make, so every frame shows exactly two vblanks after the last
//! however a render's time wanders. It steps back up once rendering has been comfortably fast
//! for a while.
//!
//! The refresh interval is the output's own, from its current mode, when that is known; else it
//! is learnt from each surface's frame callbacks, at full rate from gaps near one interval and
//! at half rate from gaps near two. A frame that missed its vblank teaches nothing, so the
//! interval cannot creep.
//!
//! How half rate is kept can be chosen with `SKYFALL_PRESENT`: `timed` (the default: render on
//! the callback, and commit asking the compositor, with `wp_commit_timing_v1`, not to show the
//! frame before a set time after the surface's last shown frame, by default three quarters of a
//! refresh interval, and `timed:X` X intervals; see [`Timing`]), `wait` (as above: the fallback
//! when the compositor cannot do `timed`, or when `timed` misbehaves live; see [`Fault`]),
//! `hold` (render on the callback, hold the commit a refresh interval past it) or `now` (render
//! on the callback and commit at once). Only half rate differs between them. The display's own
//! account of each frame, from presentation feedback, is counted by [`Truth`].
//!
//! Live, each change of rate is told on stderr, and the run's pacing at its end.

use std::time::{Duration, Instant};

/// Drop to half rate when renders average more than this share of a refresh interval...
const SLOW: f64 = 0.80;
/// ...for this many renders in a row.
const SLOW_RENDERS: u32 = 30;
/// Come back to full rate when renders average less than this share...
const FAST: f64 = 0.70;
/// ...for this many renders in a row.
const FAST_RENDERS: u32 = 120;
/// Where, in refresh intervals after its frame callback, a half-rate render aims to end: the
/// middle of the second interval.
const LAND: f64 = 1.5;
/// With `hold`, a half-rate commit waits until a refresh interval and this many seconds after
/// its frame callback.
const HOLD_PAST: f64 = 0.0005;
/// With `timed`, where a half-rate commit asks not to be shown before, in hundredths of a
/// refresh interval after its surface's last shown frame. `SKYFALL_PRESENT=timed:X` sets it to
/// X intervals, from 0.5 to 2. Hyprland (0.57.2's CommitTiming.cpp) renders a released commit at
/// the next vblank and shows it a vblank later, so the commit must be released before the vblank
/// after the last shown frame to show two after it. Tried live on the iMac (seed 7, two minutes
/// each), frames shown two vblanks apart: 87.8% at 0.75, 80.9% at 0.95, 63.4% at 1.5, against
/// 72.1% with `wait`; singles 0.5% at 0.75 against 15.3%. The rest, about a tenth, are vblanks
/// the compositor misses whatever the aim (`wait` shows as many), and the model in the tests
/// says aiming lower brings singles back without curing them.
const STAMP: u16 = 75;
/// With `timed`, commits the display has not answered within `UNANSWERED` this many times in
/// `GAVE_UP_WITHIN` seconds send the pacer back to `wait`.
const GAVE_UP: usize = 3;
const GAVE_UP_WITHIN: f64 = 10.0;
/// With `timed`, a finished half-rate render waits for the display to answer its surface's last
/// commit, so that no two frames aim at the same vblank, but no longer than this, in seconds.
const UNANSWERED: f64 = 0.1;
/// Smoothing for the render time and the learnt refresh interval.
const SMOOTHING: f64 = 0.1;
/// The callback gaps the interval is learnt from, as shares of it: at full rate anything up
/// to a little over one interval (a faster display teaches its own), at half rate gaps near
/// two intervals, halved. A missed vblank (two at full rate, three at half) is outside both.
const FULL_GAPS: f64 = 1.25;
const HALF_GAPS: (f64, f64) = (1.75, 2.25);
/// Callback gaps shorter than this are not a refresh interval (a second surface, a burst).
const SHORTEST: f64 = 0.004;
/// Refresh intervals an output may report and be believed: 10 Hz to 1 kHz.
const BELIEVED: (f64, f64) = (0.001, 0.1);
/// The presentation clock that is CLOCK_MONOTONIC on Linux, as `wp_presentation.clock_id`
/// names it: only then can its times be set against the client's.
pub const CLOCK_MONOTONIC: u32 = 1;

/// How half rate is kept, from `SKYFALL_PRESENT`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Present {
    /// Wait after the frame callback so the render ends mid-way through the second interval.
    Wait,
    /// Render on the callback; hold the commit until a refresh interval past it.
    Hold,
    /// Render on the callback and commit at once.
    Now,
    /// Render on the callback; commit once the display has answered the last commit, asking
    /// not to be shown before this many hundredths of a refresh interval after the last shown
    /// frame.
    Timed(u16),
}

impl Present {
    /// The mode `SKYFALL_PRESENT` names: unset is `timed`; `timed` may say where it aims,
    /// `timed:1.2`; anything else unknown is an error.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        let refused = |other: &str| {
            format!("SKYFALL_PRESENT={other} is not wait, hold, now, timed or timed:X (X 0.5 to 2)")
        };
        match value.map(str::trim) {
            None | Some("timed") => Ok(Self::Timed(STAMP)),
            Some("wait") => Ok(Self::Wait),
            Some("hold") => Ok(Self::Hold),
            Some("now") => Ok(Self::Now),
            Some(other) => match other.strip_prefix("timed:").map(str::parse::<f64>) {
                Some(Ok(x)) if (0.5..=2.0).contains(&x) => {
                    Ok(Self::Timed((x * 100.0).round() as u16))
                }
                _ => Err(refused(other)),
            },
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::Wait => "wait".to_owned(),
            Self::Hold => "hold".to_owned(),
            Self::Now => "now".to_owned(),
            Self::Timed(at) => format!("timed:{:.2}", f64::from(at) / 100.0),
        }
    }

    /// The mode for `SKYFALL_PRESENT`'s `value` on a compositor with or without commit timing
    /// and presentation feedback, and why: `default`, `SKYFALL_PRESENT`, or `fallback: …` to
    /// `wait` when `timed` cannot be done there or the value is not a mode.
    pub fn choose(value: Option<&str>, commit_timing: bool, presentation: bool) -> (Self, String) {
        let asked = if value.is_some() {
            "SKYFALL_PRESENT"
        } else {
            "default"
        };
        match Self::parse(value) {
            Err(error) => (Self::Wait, format!("fallback: {error}")),
            Ok(Self::Timed(_)) if !commit_timing => {
                (Self::Wait, "fallback: no commit_timing".to_owned())
            }
            Ok(Self::Timed(_)) if !presentation => {
                (Self::Wait, "fallback: no wp_presentation".to_owned())
            }
            Ok(present) => (present, asked.to_owned()),
        }
    }
}

/// What sends `timed` back to `wait` for the rest of a run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fault {
    /// The presentation clock is not the client's CLOCK_MONOTONIC.
    Clock,
    /// A frame was shown before its not-before time.
    Early,
    /// A timed commit was discarded.
    Discarded,
    /// The display left `GAVE_UP` commits unanswered within `GAVE_UP_WITHIN` seconds.
    Unanswered,
}

impl Fault {
    fn why(self) -> &'static str {
        match self {
            Self::Clock => "the presentation clock is not CLOCK_MONOTONIC",
            Self::Early => "a frame was shown before its not-before time",
            Self::Discarded => "a timed commit was discarded",
            Self::Unanswered => "the display left 3 commits unanswered within 10 s",
        }
    }
}

/// When the render after a frame callback may start, and when its commit may go.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Gate {
    pub render: Instant,
    pub commit: Instant,
}

/// Counts of values, in ms, in `N` fixed bins `width` wide from `from`, with one more for
/// anything under and one for anything past them: their quantiles to a bin, their mean and
/// their maximum, without allocating.
struct Bins<const N: usize> {
    from: f64,
    width: f64,
    counts: [u32; N],
    below: u32,
    above: u32,
    total: u64,
    sum: f64,
    max: f64,
}

impl<const N: usize> Bins<N> {
    const fn new(from: f64, width: f64) -> Self {
        Self {
            from,
            width,
            counts: [0; N],
            below: 0,
            above: 0,
            total: 0,
            sum: 0.0,
            max: f64::NEG_INFINITY,
        }
    }

    fn add(&mut self, ms: f64) {
        let at = (ms - self.from) / self.width;
        if at < 0.0 {
            self.below += 1;
        } else if at >= N as f64 {
            self.above += 1;
        } else {
            self.counts[at as usize] += 1;
        }
        self.total += 1;
        self.sum += ms;
        self.max = self.max.max(ms);
    }

    /// The top of the bin holding the `q` quantile, `<…`/`>…` past the bins, `-` if empty.
    fn quantile(&self, q: f64) -> String {
        if self.total == 0 {
            return "-".to_owned();
        }
        let want = (q * self.total as f64).ceil().max(1.0) as u64;
        let mut seen = u64::from(self.below);
        if seen >= want {
            return format!("<{:.1}ms", self.from);
        }
        for (bin, &count) in self.counts.iter().enumerate() {
            seen += u64::from(count);
            if seen >= want {
                return format!("{:.1}ms", self.from + (bin + 1) as f64 * self.width);
            }
        }
        format!(">{:.1}ms", self.from + N as f64 * self.width)
    }

    fn mean(&self) -> String {
        if self.total == 0 {
            "-".to_owned()
        } else {
            format!("{:.1}ms", self.sum / self.total as f64)
        }
    }

    fn max(&self) -> String {
        if self.total == 0 {
            "-".to_owned()
        } else {
            format!("{:.1}ms", self.max)
        }
    }
}

pub struct Pacer {
    /// The display's refresh interval, in seconds.
    interval: f64,
    /// Whether `interval` is the output's own refresh, not learnt from callbacks.
    from_output: bool,
    /// Recent render time, in seconds, smoothed.
    render: f64,
    half: bool,
    /// Renders in a row on the far side of the threshold that would switch rate.
    streak: u32,
    /// Whether changes of rate are told on stderr.
    log: bool,
    present: Present,
    /// The first frame callback, and the latest from any surface.
    first_callback: Option<Instant>,
    last_callback: Option<Instant>,
    tally: Tally,
    /// Render times.
    renders: Bins<128>,
    /// With `timed`, when the display last left commits unanswered, latest first.
    gave_up: [Option<Instant>; GAVE_UP - 1],
}

/// The run's pacing so far, for the end line.
#[derive(Default)]
struct Tally {
    /// Frame callbacks, from every surface.
    frames: u64,
    /// Each surface's callback gaps, in refresh intervals: 1, 2, 3, 4 or more.
    callbacks: [u64; 4],
    half_secs: f64,
    latches: u32,
    unlatches: u32,
    /// Seconds from the first callback to the first drop to half rate.
    first_latch: Option<f64>,
    /// Half-rate waits before a render (`wait`), summed in seconds, and how many.
    waited: f64,
    waits: u64,
    /// Commits, by the time since their surface's frame callback, in refresh intervals:
    /// under one, one to two, two or more.
    commits: [u64; 3],
    /// Half-rate commits, and the time their finished renders waited to go, summed in seconds.
    holds: u64,
    held: f64,
    /// `timed` commits sent with their not-before time, and those whose time had passed.
    stamped: u64,
    late: u64,
}

impl Default for Pacer {
    fn default() -> Self {
        Self::new()
    }
}

impl Pacer {
    pub fn new() -> Self {
        Self {
            interval: 1.0 / 60.0,
            from_output: false,
            render: 0.0,
            half: false,
            streak: 0,
            log: false,
            present: Present::Wait,
            first_callback: None,
            last_callback: None,
            tally: Tally::default(),
            renders: Bins::new(0.0, 0.5),
            gave_up: [None; GAVE_UP - 1],
        }
    }

    /// `timed` went wrong: keeps half rate by `wait` for the rest of the run, saying why once.
    /// True if this sent it back; a pacer not on `timed` is left alone.
    pub fn fault(&mut self, fault: Fault) -> bool {
        let Present::Timed(_) = self.present else {
            return false;
        };
        if self.log {
            eprintln!(
                "skyfall present: mode=wait (fallback from {}: {})",
                self.present.name(),
                fault.why()
            );
        }
        self.present = Present::Wait;
        true
    }

    /// With `timed`, a commit went at `now` without the display having answered the last; the
    /// `GAVE_UP`th within `GAVE_UP_WITHIN` seconds is a [`Fault::Unanswered`].
    pub fn gave_up(&mut self, now: Instant) -> bool {
        let oldest = self.gave_up[GAVE_UP - 2];
        self.gave_up.rotate_right(1);
        self.gave_up[0] = Some(now);
        let within = Duration::from_secs_f64(GAVE_UP_WITHIN);
        oldest.is_some_and(|at| now.saturating_duration_since(at) <= within)
            && self.fault(Fault::Unanswered)
    }

    /// A pacer that tells each change of rate on stderr.
    pub fn logging() -> Self {
        Self {
            log: true,
            ..Self::new()
        }
    }

    /// The same pacer, keeping half rate as `present` says.
    pub fn presenting(self, present: Present) -> Self {
        Self { present, ..self }
    }

    pub fn present(&self) -> Present {
        self.present
    }

    /// Whether frames are being presented at half the refresh rate.
    pub fn half_rate(&self) -> bool {
        self.half
    }

    /// The refresh interval in use, in seconds.
    pub fn interval(&self) -> f64 {
        self.interval
    }

    /// The outputs' refresh interval, when their modes give one (the longest, when they
    /// differ); `None` goes back to learning it from frame callbacks.
    pub fn set_refresh(&mut self, interval: Option<Duration>) {
        match interval.map(|i| i.as_secs_f64()) {
            Some(i) if (BELIEVED.0..=BELIEVED.1).contains(&i) => {
                self.interval = i;
                self.from_output = true;
            }
            _ => self.from_output = false,
        }
    }

    /// A frame callback arrived at `now`, `gap` after the same surface's last one: returns when
    /// the next render may start and when its commit may go.
    pub fn frame_callback(&mut self, now: Instant, gap: Option<Duration>) -> Gate {
        self.first_callback.get_or_insert(now);
        if let Some(last) = self.last_callback
            && self.half
        {
            self.tally.half_secs += now.saturating_duration_since(last).as_secs_f64();
        }
        self.last_callback = Some(now);
        self.tally.frames += 1;
        if let Some(gap) = gap.map(|g| g.as_secs_f64()) {
            let intervals = (gap / self.interval).round().clamp(1.0, 4.0) as usize;
            self.tally.callbacks[intervals - 1] += 1;
            if !self.from_output {
                let taught = if self.half {
                    let near = HALF_GAPS.0 * self.interval..HALF_GAPS.1 * self.interval;
                    near.contains(&gap).then_some(gap / 2.0)
                } else {
                    (SHORTEST..FULL_GAPS * self.interval)
                        .contains(&gap)
                        .then_some(gap)
                };
                if let Some(taught) = taught {
                    self.interval += (taught - self.interval) * SMOOTHING;
                }
            }
        }
        let at_once = Gate {
            render: now,
            commit: now,
        };
        if !self.half {
            return at_once;
        }
        match self.present {
            Present::Wait => {
                let wait = (LAND * self.interval - self.render).max(0.0);
                self.tally.waited += wait;
                self.tally.waits += 1;
                Gate {
                    render: now + Duration::from_secs_f64(wait),
                    commit: now,
                }
            }
            Present::Hold => Gate {
                render: now,
                commit: now + Duration::from_secs_f64(self.interval + HOLD_PAST),
            },
            // `timed` holds the commit by its surface's [`Timing`], not by the clock.
            Present::Now | Present::Timed(_) => at_once,
        }
    }

    /// With `timed` at half rate, where a commit aims, in refresh intervals after its
    /// surface's last shown frame.
    fn stamp(&self) -> Option<f64> {
        match self.present {
            Present::Timed(at) if self.half => Some(f64::from(at) / 100.0),
            _ => None,
        }
    }

    /// A `timed` commit was given its not-before time, or was `late`: its time had passed.
    pub fn stamped(&mut self, late: bool) {
        if late {
            self.tally.late += 1;
        } else {
            self.tally.stamped += 1;
        }
    }

    /// A frame took `took` to render.
    pub fn rendered(&mut self, took: Duration) {
        let took = took.as_secs_f64();
        self.renders.add(took * 1e3);
        self.render += (took - self.render) * SMOOTHING;
        let switching = if self.half {
            self.render < self.interval * FAST
        } else {
            self.render > self.interval * SLOW
        };
        self.streak = if switching { self.streak + 1 } else { 0 };
        let needed = if self.half {
            FAST_RENDERS
        } else {
            SLOW_RENDERS
        };
        if self.streak >= needed {
            self.half = !self.half;
            self.streak = 0;
            let t = self.seconds_at(self.last_callback);
            if self.half {
                self.tally.latches += 1;
                self.tally.first_latch.get_or_insert(t);
            } else {
                self.tally.unlatches += 1;
            }
            if self.log {
                eprintln!(
                    "skyfall pace t={t:.1}s: half rate {} (render {:.1} ms smoothed, interval {:.2} ms {})",
                    if self.half { "on" } else { "off" },
                    self.render * 1e3,
                    self.interval * 1e3,
                    self.source()
                );
            }
        }
    }

    /// A surface committed, `since` after its last frame callback (if it has had one), its
    /// finished render having waited `held` to go.
    pub fn committed(&mut self, since: Option<Duration>, held: Duration) {
        if let Some(since) = since {
            let intervals = since.as_secs_f64() / self.interval;
            self.tally.commits[(intervals as usize).min(2)] += 1;
        }
        if self.half {
            self.tally.holds += 1;
            self.tally.held += held.as_secs_f64();
        }
    }

    /// Drops to half rate and back, so far.
    pub fn flips(&self) -> (u32, u32) {
        (self.tally.latches, self.tally.unlatches)
    }

    /// Each surface's callback gaps so far, in refresh intervals: 1, 2, 3, 4 or more.
    pub fn callbacks(&self) -> [u64; 4] {
        self.tally.callbacks
    }

    /// The run's pacing at `now`, for its end: `skyfall pace end t=…s mode=…: frames=…
    /// half=…s (…%) latches=… unlatches=… first=…s interval=…ms (output|learnt) render
    /// ema=…ms mean=…ms p10=… p50=… p90=… max=… wait=…ms held=…ms stamped=… late=… commit
    /// <1:…,1-2:…,2+:… callback 1:…,2:…,3:…,4+:…`. `ema` is the smoothed render time at the end
    /// and `mean` the run's; the percentiles are the tops of half-millisecond bins. `wait` is the
    /// mean wait before a half-rate render (`wait` only), `held` the mean wait of a half-rate
    /// commit after its render (`hold`, and `timed` waiting for the display's answer);
    /// `stamped` counts `timed` commits sent with a not-before time and `late` those whose time
    /// had passed; `commit` counts commits by refresh intervals since their frame callback, and
    /// `callback` each surface's callback gaps, in refresh intervals: the compositor's frame
    /// callbacks, not the display's vblanks.
    pub fn end_line(&self, now: Instant) -> String {
        let t = self.seconds_at(Some(now));
        let mut half = self.tally.half_secs;
        if self.half
            && let Some(last) = self.last_callback
        {
            half += now.saturating_duration_since(last).as_secs_f64();
        }
        let first = self
            .tally
            .first_latch
            .map_or_else(|| "-".to_owned(), |f| format!("{f:.1}s"));
        let ms = |count: u64, secs: f64| {
            if count > 0 {
                format!("{:.1}ms", secs / count as f64 * 1e3)
            } else {
                "-".to_owned()
            }
        };
        let c = self.tally.commits;
        let g = self.tally.callbacks;
        format!(
            "skyfall pace end t={t:.1}s mode={}: frames={} half={half:.0}s ({:.0}%) latches={} \
             unlatches={} first={first} interval={:.2}ms ({}) render ema={:.1}ms mean={} p10={} \
             p50={} p90={} max={} wait={} held={} stamped={} late={} commit <1:{},1-2:{},2+:{} \
             callback 1:{},2:{},3:{},4+:{}",
            self.present.name(),
            self.tally.frames,
            100.0 * half / t.max(1e-9),
            self.tally.latches,
            self.tally.unlatches,
            self.interval * 1e3,
            self.source(),
            self.render * 1e3,
            self.renders.mean(),
            self.renders.quantile(0.10),
            self.renders.quantile(0.50),
            self.renders.quantile(0.90),
            self.renders.max(),
            ms(self.tally.waits, self.tally.waited),
            ms(self.tally.holds, self.tally.held),
            self.tally.stamped,
            self.tally.late,
            c[0],
            c[1],
            c[2],
            g[0],
            g[1],
            g[2],
            g[3],
        )
    }

    fn source(&self) -> &'static str {
        if self.from_output { "output" } else { "learnt" }
    }

    fn seconds_at(&self, at: Option<Instant>) -> f64 {
        match (self.first_callback, at) {
            (Some(first), Some(at)) => at.saturating_duration_since(first).as_secs_f64(),
            _ => 0.0,
        }
    }
}

/// One surface's commits with `timed`, from presentation feedback: when its last frame was shown,
/// and whether the display has answered its last commit. A half-rate commit asks not to be shown
/// before its aim after the last shown frame (see `STAMP`), so the compositor shows it two
/// vblanks after that frame; and it waits until the last commit has
/// been answered, so it never aims at the vblank its predecessor already aims at. Times are ns
/// on the presentation clock, which is the client's CLOCK_MONOTONIC when `timed` is in use.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    /// When its latest frame was shown, and the refresh reported then (ns, 0 if unknown).
    shown: Option<i64>,
    refresh: u32,
    /// When its latest commit went, until the display answers it.
    unanswered: Option<i64>,
}

impl Timing {
    /// The surface committed at `now`.
    pub fn committed(&mut self, now: i64) {
        self.unanswered = Some(now);
    }

    /// One of its commits was shown at `at` with `refresh` (ns); `latest` if it was the latest.
    pub fn presented(&mut self, latest: bool, at: i64, refresh: u32) {
        if self.shown.is_none_or(|shown| at > shown) {
            self.shown = Some(at);
            self.refresh = refresh;
        }
        if latest {
            self.unanswered = None;
        }
    }

    /// One of its commits was never shown; `latest` if it was the latest.
    pub fn discarded(&mut self, latest: bool) {
        if latest {
            self.unanswered = None;
        }
    }

    /// With `timed` at half rate, how much longer a finished render must wait at `now` for the
    /// display to answer the last commit; `None` if it may commit.
    pub fn waits(&self, pacer: &Pacer, now: i64) -> Option<Duration> {
        pacer.stamp()?;
        let since = now - self.unanswered?;
        let left = UNANSWERED - since as f64 / 1e9;
        (left > 0.0).then(|| Duration::from_secs_f64(left))
    }

    /// With `timed` at half rate, whether a commit at `now` goes without the display having
    /// answered the last, having waited `UNANSWERED` for it in vain.
    pub fn gave_up(&self, pacer: &Pacer, now: i64) -> bool {
        pacer.stamp().is_some() && self.unanswered.is_some() && self.waits(pacer, now).is_none()
    }

    /// With `timed` at half rate, the time a commit asks not to be shown before: its stamp, in
    /// refresh intervals, after the last shown frame. The refresh is the one reported with that
    /// frame, else the pacer's.
    pub fn not_before(&self, pacer: &Pacer) -> Option<i64> {
        let stamp = pacer.stamp()?;
        let refresh = f64::from(self.refresh) / 1e9;
        let refresh = if (BELIEVED.0..=BELIEVED.1).contains(&refresh) {
            refresh
        } else {
            pacer.interval()
        };
        Some(self.shown? + (stamp * refresh * 1e9).round() as i64)
    }
}

/// The display's own account of each frame, from presentation feedback: how many vblanks apart
/// the frames were really shown, which feedbacks were discarded, and the latencies, when the
/// presentation clock is the client's.
pub struct Truth {
    /// Whether the compositor offers presentation feedback at all.
    available: bool,
    /// The presentation clock, once told.
    clock: Option<u32>,
    presented: u64,
    discarded: u64,
    /// Commits that `hold` delayed: their feedbacks, and how many of those were discarded.
    held: u64,
    held_discarded: u64,
    /// Each surface's presented frames, by display sequence numbers since its last: 1, 2, 3,
    /// 4 or more; and how many came with the same sequence number as the last.
    gaps: [u64; 4],
    same_seq: u64,
    /// The latest refresh reported, in ns (0: unknown or variable).
    refresh: u32,
    /// Presented frames with each flag: vsync, hw_clock, hw_completion, zero_copy.
    flags: [u64; 4],
    /// From commit to presentation, in ms.
    latency: Bins<128>,
    /// A frame's presentation less its frame callback, in ms: positive when the callback came
    /// first.
    offset: Bins<128>,
    /// `timed` frames: when each was shown less its not-before time, in ms (negative: shown
    /// before it, against the protocol); and their frame callbacks that came before that time
    /// and after it (on the client's clock only).
    after_stamp: Bins<128>,
    callbacks_before_stamp: u64,
    callbacks_after_stamp: u64,
}

impl Truth {
    pub fn new(available: bool) -> Self {
        Self {
            available,
            clock: None,
            presented: 0,
            discarded: 0,
            held: 0,
            held_discarded: 0,
            gaps: [0; 4],
            same_seq: 0,
            refresh: 0,
            flags: [0; 4],
            latency: Bins::new(0.0, 0.5),
            offset: Bins::new(-32.0, 0.5),
            after_stamp: Bins::new(0.0, 0.5),
            callbacks_before_stamp: 0,
            callbacks_after_stamp: 0,
        }
    }

    /// A `timed` frame was shown `ms` after its not-before time (negative: before it).
    pub fn shown_after_stamp(&mut self, ms: f64) {
        self.after_stamp.add(ms);
    }

    /// A `timed` frame's callback came `before` its not-before time, or not.
    pub fn callback_vs_stamp(&mut self, before: bool) {
        if self.monotonic() {
            if before {
                self.callbacks_before_stamp += 1;
            } else {
                self.callbacks_after_stamp += 1;
            }
        }
    }

    pub fn set_clock(&mut self, clock: u32) {
        self.clock = Some(clock);
    }

    /// Whether presentation times are on the client's clock, so latencies mean something.
    pub fn monotonic(&self) -> bool {
        self.clock == Some(CLOCK_MONOTONIC)
    }

    /// A frame was presented: `seqs` display sequence numbers after its surface's last (none
    /// for the first), with the `refresh` (ns) and `flags` reported, `latency` from its commit
    /// and `offset` from its frame callback (ms, on the client's clock only); `held` if `hold`
    /// delayed its commit.
    pub fn presented(
        &mut self,
        seqs: Option<u64>,
        refresh: u32,
        flags: u32,
        latency: Option<f64>,
        held: bool,
    ) {
        self.presented += 1;
        self.held += u64::from(held);
        match seqs {
            Some(0) => self.same_seq += 1,
            Some(n) => self.gaps[(n.min(4) - 1) as usize] += 1,
            None => {}
        }
        self.refresh = refresh;
        for (bit, count) in self.flags.iter_mut().enumerate() {
            *count += u64::from(flags & (1 << bit) != 0);
        }
        if let Some(latency) = latency.filter(|_| self.monotonic()) {
            self.latency.add(latency);
        }
    }

    /// A frame's presentation less its frame callback, in ms.
    pub fn offset(&mut self, ms: f64) {
        if self.monotonic() {
            self.offset.add(ms);
        }
    }

    /// A frame was never presented; `held` if `hold` delayed its commit.
    pub fn discarded(&mut self, held: bool) {
        self.discarded += 1;
        self.held += u64::from(held);
        self.held_discarded += u64::from(held);
    }

    /// The display's account, for the end: `skyfall present end mode=…: clock=…
    /// presented=… discarded=… (held …/… discarded) true 1:…,2:…,3:…,4+:… same=…
    /// refresh=…ns flags vsync=… hw_clock=… hw_completion=… zero_copy=… latency p10=…
    /// p50=… p90=… max=… callback_to_present p10=… p50=… p90=… stamp shown=… before=… after
    /// p10=… p50=… p90=… callbacks before=… after=…`. `true` counts each surface's presented
    /// frames by vblanks since its last; `stamp` tells the `timed` frames: how many were shown,
    /// how many before their not-before time, how long after it the rest were, and whether
    /// their frame callbacks came before that time or after it.
    pub fn end_line(&self, present: Present) -> String {
        let mode = present.name();
        if !self.available {
            return format!(
                "skyfall present end mode={mode}: no wp_presentation, so no display account"
            );
        }
        let clock = match self.clock {
            Some(CLOCK_MONOTONIC) => format!("{CLOCK_MONOTONIC} (monotonic)"),
            Some(other) => format!("{other} (NOT monotonic: latencies void)"),
            None => "- (never told: latencies void)".to_owned(),
        };
        let g = self.gaps;
        let f = self.flags;
        format!(
            "skyfall present end mode={mode}: clock={clock} presented={} discarded={} (held {}/{} \
             discarded) true 1:{},2:{},3:{},4+:{} same={} refresh={}ns flags vsync={} \
             hw_clock={} hw_completion={} zero_copy={} latency p10={} p50={} p90={} max={} \
             callback_to_present p10={} p50={} p90={} stamp shown={} before={} after p10={} \
             p50={} p90={} callbacks before={} after={}",
            self.presented,
            self.discarded,
            self.held_discarded,
            self.held,
            g[0],
            g[1],
            g[2],
            g[3],
            self.same_seq,
            self.refresh,
            f[0],
            f[1],
            f[2],
            f[3],
            self.latency.quantile(0.10),
            self.latency.quantile(0.50),
            self.latency.quantile(0.90),
            self.latency.max(),
            self.offset.quantile(0.10),
            self.offset.quantile(0.50),
            self.offset.quantile(0.90),
            self.after_stamp.total,
            self.after_stamp.below,
            self.after_stamp.quantile(0.10),
            self.after_stamp.quantile(0.50),
            self.after_stamp.quantile(0.90),
            self.callbacks_before_stamp,
            self.callbacks_after_stamp,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: f64) -> Duration {
        Duration::from_secs_f64(n / 1000.0)
    }

    /// The iMac's display: 59.934 Hz.
    const VBLANK: f64 = 1000.0 / 59.934;

    /// Callbacks every `interval` ms, each render taking `render` ms, for `frames` frames.
    fn run(pacer: &mut Pacer, start: Instant, interval: f64, render: f64, frames: u32) -> Instant {
        let mut now = start;
        for _ in 0..frames {
            let gap = if pacer.half_rate() {
                interval * 2.0
            } else {
                interval
            };
            pacer.frame_callback(now, Some(ms(gap)));
            pacer.rendered(ms(render));
            now += ms(gap);
        }
        now
    }

    /// Render times, normal about a mean, from a fixed seed.
    struct Renders(u64);

    impl Renders {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn next(&mut self, mean: f64, sd: f64) -> f64 {
            let (a, b) = (self.unit().max(1e-12), self.unit());
            let normal = (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos();
            (mean + sd * normal).max(1.0)
        }
    }

    /// A display and a client: vblanks every `VBLANK` ms; a frame callback comes at the first
    /// vblank after a commit; the render starts when the pacer allows, takes its time, and is
    /// committed. Counts where each frame landed by the display's own vblanks, not the pacer's.
    struct Display {
        base: Instant,
        /// The next frame callback, in ms.
        callback: f64,
        last: Option<f64>,
        renders: Renders,
    }

    #[derive(Debug, Default)]
    struct Landed {
        frames: u32,
        /// Frames shown 1, 2, 3, 4 and 5 or more vblanks after the last.
        gaps: [u32; 5],
        latches: u32,
        unlatches: u32,
        secs: f64,
    }

    impl Landed {
        fn fps(&self) -> f64 {
            f64::from(self.frames) / self.secs
        }

        /// The share of frames shown two vblanks after the last.
        fn even(&self) -> f64 {
            f64::from(self.gaps[1]) / f64::from(self.frames)
        }
    }

    impl Display {
        fn new(seed: u64) -> Self {
            Self {
                base: Instant::now(),
                callback: 0.0,
                last: None,
                renders: Renders(seed),
            }
        }

        fn at(&self, t: f64) -> Instant {
            self.base + ms(t)
        }

        /// `secs` of renders of `mean` ± `sd` ms.
        fn run(&mut self, pacer: &mut Pacer, secs: f64, mean: f64, sd: f64) -> Landed {
            let mut landed = Landed::default();
            let start = self.callback;
            let end = start + secs * 1000.0;
            while self.callback < end {
                let cb = self.callback;
                let was = pacer.half_rate();
                let gap = self.last.map(|last| ms(cb - last));
                let gate = pacer.frame_callback(self.at(cb), gap);
                let since = |at: Instant| at.saturating_duration_since(self.base).as_secs_f64();
                let begin = since(gate.render) * 1000.0;
                let render = self.renders.next(mean, sd);
                pacer.rendered(ms(render));
                let done = begin.max(cb) + render;
                let commit = done.max(since(gate.commit) * 1000.0);
                pacer.committed(Some(ms(commit - cb)), ms(commit - done));
                let next = ((commit / VBLANK).floor() + 1.0) * VBLANK;
                let k = ((next - cb) / VBLANK).round() as usize;
                landed.gaps[k.clamp(1, 5) - 1] += 1;
                landed.frames += 1;
                match (was, pacer.half_rate()) {
                    (false, true) => landed.latches += 1,
                    (true, false) => landed.unlatches += 1,
                    _ => {}
                }
                self.last = Some(cb);
                self.callback = next;
            }
            landed.secs = (self.callback - start) / 1000.0;
            landed
        }
    }

    #[test]
    fn slow_renders_drop_to_half_rate_and_fast_ones_come_back_with_hysteresis() {
        let mut pacer = Pacer::new();
        let start = Instant::now();
        // Comfortably fast: stays at full rate.
        let now = run(&mut pacer, start, 16.7, 9.0, 200);
        assert!(!pacer.half_rate());
        // Over the threshold: half rate after the streak, not before.
        let now = run(&mut pacer, now, 16.7, 18.0, 20);
        assert!(!pacer.half_rate(), "switched too soon");
        let now = run(&mut pacer, now, 16.7, 18.0, 60);
        assert!(pacer.half_rate());
        // Hovering between the thresholds keeps half rate: no flapping.
        let now = run(&mut pacer, now, 16.7, 12.5, 400);
        assert!(pacer.half_rate(), "flapped back at 12.5 ms");
        // Comfortably fast again, for long enough: full rate.
        run(&mut pacer, now, 16.7, 8.0, 200);
        assert!(!pacer.half_rate());
        assert_eq!(pacer.flips(), (1, 1));
    }

    #[test]
    fn at_half_rate_a_render_starts_so_it_ends_mid_way_through_the_second_interval() {
        let mut pacer = Pacer::new();
        let start = Instant::now();
        let now = run(&mut pacer, start, 16.0, 20.0, 120);
        assert!(pacer.half_rate());
        // The interval was learnt as 16 ms and renders take 20: aimed to end at 24 ms.
        let gate = pacer.frame_callback(now, Some(ms(32.0)));
        let wait = gate.render.duration_since(now).as_secs_f64() * 1000.0;
        assert!((wait - 4.0).abs() < 0.3, "waits {wait} ms");
        assert_eq!(gate.commit, now, "and commits as soon as it is done");
        // A render longer than one and a half intervals starts at once.
        let now = run(&mut pacer, now, 16.0, 30.0, 60);
        let gate = pacer.frame_callback(now, Some(ms(32.0)));
        assert_eq!((gate.render, gate.commit), (now, now));
        // At full rate there is no wait.
        let mut fresh = Pacer::new();
        let gate = fresh.frame_callback(now, None);
        assert_eq!((gate.render, gate.commit), (now, now));
    }

    #[test]
    fn each_present_mode_gates_the_half_rate_render_and_commit_its_own_way() {
        for present in [
            Present::Wait,
            Present::Hold,
            Present::Now,
            Present::Timed(150),
        ] {
            let mut pacer = Pacer::new().presenting(present);
            assert_eq!(pacer.present(), present);
            let start = Instant::now();
            // Full rate: every mode renders and commits at once.
            let gate = pacer.frame_callback(start, None);
            assert_eq!((gate.render, gate.commit), (start, start), "{present:?}");
            let now = run(&mut pacer, start, 16.0, 20.0, 120);
            assert!(pacer.half_rate(), "{present:?}");
            let gate = pacer.frame_callback(now, Some(ms(32.0)));
            let after = |at: Instant| at.duration_since(now).as_secs_f64() * 1000.0;
            let (render, commit) = (after(gate.render), after(gate.commit));
            match present {
                Present::Wait => {
                    assert!(
                        (render - 4.0).abs() < 0.3 && commit == 0.0,
                        "{render} {commit}"
                    );
                }
                Present::Hold => {
                    assert!(
                        render == 0.0 && (commit - 16.5).abs() < 0.3,
                        "{render} {commit}"
                    );
                }
                // `timed` holds the commit by its surface's Timing, not by the clock.
                Present::Now | Present::Timed(_) => {
                    assert!(render == 0.0 && commit == 0.0, "{render} {commit}");
                }
            }
        }
    }

    #[test]
    fn skyfall_present_names_the_mode_and_refuses_anything_else() {
        assert_eq!(Present::parse(None), Ok(Present::Timed(75)));
        assert_eq!(Present::parse(Some("wait")), Ok(Present::Wait));
        assert_eq!(Present::parse(Some(" hold\n")), Ok(Present::Hold));
        assert_eq!(Present::parse(Some("now")), Ok(Present::Now));
        assert_eq!(Present::parse(Some("timed")), Ok(Present::Timed(75)));
        assert_eq!(Present::parse(Some("timed:1.2")), Ok(Present::Timed(120)));
        assert_eq!(Present::parse(Some("timed:0.5")), Ok(Present::Timed(50)));
        assert_eq!(Present::parse(Some("timed:2")), Ok(Present::Timed(200)));
        for bad in [
            "",
            "30",
            "HOLD",
            "fifo",
            "timed:",
            "timed:0.4",
            "timed:2.1",
            "timed:x",
            "timed1.2",
        ] {
            let error = Present::parse(Some(bad)).expect_err(bad);
            assert!(
                error.contains("not wait, hold, now, timed or timed:X (X 0.5 to 2)"),
                "{error}"
            );
        }
        for present in [
            Present::Wait,
            Present::Hold,
            Present::Now,
            Present::Timed(150),
            Present::Timed(120),
        ] {
            assert_eq!(Present::parse(Some(&present.name())), Ok(present));
        }
        assert_eq!(Present::Timed(120).name(), "timed:1.20");
    }

    #[test]
    fn a_missed_vblank_at_half_rate_teaches_the_interval_nothing() {
        // Learnt from callbacks alone: renders that latch half rate and sometimes miss.
        let mut pacer = Pacer::new();
        let mut display = Display::new(7);
        display.run(&mut pacer, 120.0, 17.0, 3.0);
        assert!(pacer.half_rate());
        let learnt = pacer.interval() * 1000.0;
        assert!(
            (learnt - VBLANK).abs() < 0.1,
            "learnt {learnt:.2} ms for a {VBLANK:.2} ms display"
        );
        // Three-vblank gaps, a little short, over and over: still nothing.
        let mut pacer = Pacer::new();
        let start = Instant::now();
        let mut now = run(&mut pacer, start, VBLANK, 20.0, 60);
        assert!(pacer.half_rate());
        for _ in 0..600 {
            let gap = 3.0 * VBLANK - 0.5;
            now += ms(gap);
            pacer.frame_callback(now, Some(ms(gap)));
            pacer.rendered(ms(20.0));
        }
        let learnt = pacer.interval() * 1000.0;
        assert!((learnt - VBLANK).abs() < 0.1, "crept to {learnt:.2} ms");
    }

    #[test]
    fn the_outputs_refresh_wins_over_callback_gaps() {
        let mut pacer = Pacer::new();
        pacer.set_refresh(Some(ms(VBLANK)));
        let start = Instant::now();
        // Callbacks a fifth slower than the output's refresh teach nothing (the refresh is
        // held to the nanosecond, as a Duration).
        let now = run(&mut pacer, start, VBLANK * 1.2, 9.0, 300);
        assert!((pacer.interval() * 1000.0 - VBLANK).abs() < 1e-5);
        assert!(pacer.end_line(now).contains("(output)"));
        // An unbelievable refresh is not taken; without one it is learnt again.
        pacer.set_refresh(Some(Duration::ZERO));
        run(&mut pacer, now, 12.0, 6.0, 300);
        let learnt = pacer.interval() * 1000.0;
        assert!((learnt - 12.0).abs() < 0.1, "learnt {learnt:.2} ms");
    }

    /// Where frames land on a 59.934 Hz display, for renders that average 15 to 21 ms with
    /// 3 ms of spread: once at half rate, every frame two vblanks after the last, 30 a second.
    #[test]
    fn at_half_rate_every_frame_lands_two_vblanks_after_the_last() {
        for (refresh, seed) in [(None, 11), (Some(ms(VBLANK)), 12)] {
            for mean in [15.0, 17.0, 19.0, 21.0] {
                let mut pacer = Pacer::new();
                pacer.set_refresh(refresh);
                let mut display = Display::new(seed);
                let settle = display.run(&mut pacer, 5.0, mean, 3.0);
                let landed = display.run(&mut pacer, 60.0, mean, 3.0);
                let label = format!("{mean}±3 ms, refresh {refresh:?}: {settle:?} then {landed:?}");
                assert_eq!(settle.latches, 1, "{label}");
                assert_eq!((landed.latches, landed.unlatches), (0, 0), "{label}");
                assert!(landed.even() > 0.99, "{label}");
                assert!((landed.fps() - 59.934 / 2.0).abs() < 0.2, "{label}");
            }
        }
    }

    /// The sequence that latched the old pacer for good at 20 fps: a fast start, a few seconds
    /// of heavier frames, then renders a little over a refresh interval.
    #[test]
    fn a_heavy_spell_then_steady_renders_keeps_an_even_thirty() {
        let mut pacer = Pacer::new();
        let mut display = Display::new(5);
        let fast = display.run(&mut pacer, 10.0, 15.0, 2.0);
        let heavy = display.run(&mut pacer, 5.0, 19.0, 2.0);
        let steady = display.run(&mut pacer, 120.0, 17.0, 3.0);
        let label = format!("{fast:?} then {heavy:?} then {steady:?}");
        assert_eq!(fast.latches + heavy.latches, 1, "{label}");
        assert_eq!((steady.latches, steady.unlatches), (0, 0), "{label}");
        assert!(steady.even() > 0.99, "{label}");
        assert!((steady.fps() - 59.934 / 2.0).abs() < 0.2, "{label}");
    }

    #[test]
    fn fast_renders_keep_full_rate_and_come_back_to_it() {
        let mut pacer = Pacer::new();
        let mut display = Display::new(3);
        let fast = display.run(&mut pacer, 60.0, 9.0, 1.5);
        assert_eq!(fast.latches, 0, "{fast:?}");
        assert!(
            f64::from(fast.gaps[0]) / f64::from(fast.frames) > 0.99,
            "{fast:?}"
        );
        let slow = display.run(&mut pacer, 10.0, 19.0, 3.0);
        assert_eq!(slow.latches, 1, "{slow:?}");
        let back = display.run(&mut pacer, 60.0, 9.0, 1.5);
        assert_eq!(back.unlatches, 1, "{back:?}");
        assert!(!pacer.half_rate());
    }

    #[test]
    fn the_end_line_counts_what_the_display_saw() {
        let mut pacer = Pacer::new();
        pacer.set_refresh(Some(ms(VBLANK)));
        let mut display = Display::new(9);
        let mut seen = Landed::default();
        for (secs, mean, sd) in [(10.0, 9.0, 1.5), (20.0, 19.0, 3.0), (60.0, 9.0, 1.5)] {
            let l = display.run(&mut pacer, secs, mean, sd);
            seen.frames += l.frames;
            seen.latches += l.latches;
            seen.unlatches += l.unlatches;
            for (all, one) in seen.gaps.iter_mut().zip(l.gaps) {
                *all += one;
            }
        }
        assert_eq!(pacer.flips(), (seen.latches, seen.unlatches));
        assert_eq!((seen.latches, seen.unlatches), (1, 1));
        // The pacer counts a surface's gaps from its second callback on; the display counts
        // each frame's landing, the last one's included.
        let p = pacer.callbacks();
        let g = seen.gaps;
        assert_eq!(p.iter().sum::<u64>(), u64::from(seen.frames) - 1);
        assert!(p[0].abs_diff(u64::from(g[0])) <= 1 && p[1].abs_diff(u64::from(g[1])) <= 1);
        // Every commit is counted by the intervals since its callback.
        let c = pacer.tally.commits;
        assert_eq!(c.iter().sum::<u64>(), u64::from(seen.frames));
        let end = display.at(display.callback);
        let line = pacer.end_line(end);
        let want = format!("frames={} ", seen.frames);
        assert!(line.starts_with("skyfall pace end t="), "{line}");
        for part in [
            " mode=wait: ",
            want.as_str(),
            "latches=1 unlatches=1 ",
            "(output)",
            " render ema=",
            " p90=",
            " wait=",
            " held=",
            " commit <1:",
            " callback 1:",
        ] {
            assert!(line.contains(part), "{part} not in {line}");
        }
        assert!(!line.contains("presented"), "{line}");
        assert!(Pacer::new().end_line(Instant::now()).contains("first=- "));
    }

    #[test]
    fn the_pace_end_line_gives_the_renders_spread_and_each_modes_waits() {
        let mut pacer = Pacer::new().presenting(Present::Hold);
        // Renders of 0.7 to 99.7 ms, a millisecond apart: p10 and p50 the tops of their
        // half-millisecond bins, p90 past the bins' 64 ms told as over, max and mean exact.
        for n in 1..=100 {
            pacer.rendered(ms(f64::from(n) - 0.3));
        }
        let line = pacer.end_line(Instant::now());
        for part in [
            " mode=hold: ",
            " mean=50.2ms ",
            " p10=10.0ms ",
            " p50=50.0ms ",
            " p90=>64.0ms ",
            " max=99.7ms ",
            " wait=- ",
        ] {
            assert!(line.contains(part), "{part} not in {line}");
        }
        // With hold, a half-rate commit's wait after its render is counted; there is no
        // wait before it.
        let mut pacer = Pacer::new().presenting(Present::Hold);
        let now = run(&mut pacer, Instant::now(), VBLANK, 20.0, 60);
        assert!(pacer.half_rate());
        for held in [1.0, 3.0] {
            pacer.committed(Some(ms(VBLANK + 1.0)), ms(held));
        }
        let line = pacer.end_line(now);
        assert!(
            line.contains(" wait=- held=2.0ms stamped=0 late=0 commit <1:0,1-2:2,2+:0 "),
            "{line}"
        );
    }

    #[test]
    fn the_present_end_line_tells_the_displays_account() {
        let mut truth = Truth::new(true);
        truth.set_clock(CLOCK_MONOTONIC);
        assert!(truth.monotonic());
        // A first frame (no gap), then 2, 2, 1, 3, 5 vblanks apart and one repeat; vsync and
        // hw_clock on all, zero_copy on one; latencies 10..=16 ms; callbacks 4 ms before.
        let mut latency = 10.0;
        for (seqs, flags) in [
            (None, 0b0011),
            (Some(2), 0b0011),
            (Some(2), 0b0011),
            (Some(1), 0b1011),
            (Some(3), 0b0011),
            (Some(5), 0b0011),
            (Some(0), 0b0011),
        ] {
            truth.presented(seqs, 16_685_000, flags, Some(latency), false);
            truth.offset(4.0);
            latency += 1.0;
        }
        truth.discarded(false);
        truth.presented(Some(2), 16_685_000, 0b0011, Some(17.0), true);
        truth.discarded(true);
        let line = truth.end_line(Present::Hold);
        for part in [
            "skyfall present end mode=hold: ",
            "clock=1 (monotonic) ",
            "presented=8 discarded=2 (held 1/2 discarded) ",
            "true 1:1,2:3,3:1,4+:1 same=1 ",
            "refresh=16685000ns ",
            "flags vsync=8 hw_clock=8 hw_completion=0 zero_copy=1 ",
            "latency p10=10.5ms p50=13.5ms p90=17.5ms max=17.0ms ",
            "callback_to_present p10=4.5ms p50=4.5ms p90=4.5ms",
        ] {
            assert!(line.contains(part), "{part} not in {line}");
        }
        // Another clock: the latencies are void, and say so.
        let mut other = Truth::new(true);
        other.set_clock(0);
        other.presented(None, 0, 0, Some(5.0), false);
        other.offset(1.0);
        let line = other.end_line(Present::Wait);
        assert!(
            line.contains("clock=0 (NOT monotonic: latencies void)"),
            "{line}"
        );
        assert!(line.contains("latency p10=- p50=- p90=- max=-"), "{line}");
        assert!(line.contains("callback_to_present p10=- "), "{line}");
        let untold = Truth::new(true).end_line(Present::Now);
        assert!(
            untold.contains("clock=- (never told: latencies void)"),
            "{untold}"
        );
        let absent = Truth::new(false).end_line(Present::Wait);
        assert!(absent.contains("no wp_presentation"), "{absent}");
    }

    /// What the modelled compositor's client does, in time order.
    #[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
    enum Ev {
        /// The compositor flips to its rendered frame at a vblank.
        Flip,
        /// A commit's not-before time comes.
        Timer(u64),
        /// Another client damages the output.
        Other,
        /// The client gets a frame callback.
        Done,
        /// The client's render may start.
        RenderStart,
        /// The client's render finishes.
        RenderEnd,
        /// The client tries again to commit its finished render.
        Retry,
        /// The compositor renders at the vblank it waited for.
        Render,
    }

    /// How the modelled client presents.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Client {
        /// As wayland.rs does: a finished render waits for its Timing's answer.
        Guarded,
        /// Without the guard: a `timed` render commits as soon as it is done (for red-proofs).
        Unguarded,
    }

    /// How the modelled compositor behaves.
    #[derive(Clone, Copy, Debug)]
    struct Compositor {
        /// The chance an idle compositor renders a plain commit at once, else at the next vblank.
        immediate: f64,
        /// The chance a render due at a vblank misses it and goes at the one after.
        skip: f64,
        /// How late a not-before timer fires, on average (ms, exponential).
        jitter: f64,
        /// The chance a timed commit, though locked, makes an idle compositor render at once.
        empty: f64,
        /// Other clients' damage, per second, at random.
        other: f64,
        /// Whether it ignores not-before times, taking timed commits as plain ones.
        ignores: bool,
        /// Whether it never sends presentation feedback.
        mute: bool,
    }

    /// Hyprland on the iMac, fit to the four live runs of 2026-12-23 (seed 7, two minutes
    /// each; frames shown 1/2/3 vblanks apart): `wait` 15.3/72.1/12.4%, `timed:1.5`
    /// 0.4/63.4/34%, `timed:0.95` 0.4/80.9/18.5%, `timed:0.75` 0.5/87.8/11.4%. Its release
    /// rules are those of 0.57.2's CommitTiming.cpp; how often it renders at once, misses a
    /// vblank, fires a timer late and renders on a locked commit are fitted, not read.
    const HYPRLAND: Compositor = Compositor {
        immediate: 0.2,
        skip: 0.10,
        jitter: 0.5,
        empty: 0.7,
        other: 5.0,
        ignores: false,
        mute: false,
    };

    /// A compositor that never misses a vblank, never renders at once and shows nothing else.
    const STEADY: Compositor = Compositor {
        immediate: 0.0,
        skip: 0.0,
        jitter: 0.0,
        empty: 0.0,
        other: 0.0,
        ignores: false,
        mute: false,
    };

    /// A compositor modelled on Hyprland's source (protocols/CommitTiming.cpp, the same in
    /// 0.57.2 and on its main branch) and the live runs on the iMac, and one client driving the
    /// pacer as wayland.rs does. Frame callbacks are part of a commit's locked state, so none
    /// comes before its commit's not-before time unless something releases it early.
    ///
    /// Compositor: a commit whose not-before time is still ahead is locked until a timer at that
    /// time (fired `jitter` late), or until a flip after which the next flip is at or past it;
    /// commits apply in order. Applied content is rendered right after the pending flip if there
    /// is one; else a plain commit is rendered at once with chance `immediate`, and anything else
    /// at the next vblank, which with chance `skip` it misses for the one after. A locked commit
    /// makes an idle compositor render, with nothing new, with chance `empty`. A render takes 0.3
    /// to 0.8 ms, sends the frame callbacks of the commits it took when it ends, and flips at
    /// the first vblank after, when the frame is shown. A commit applied over one not yet
    /// rendered replaces it, which is discarded. Other clients damage the output `other` times a
    /// second, at random.
    ///
    /// Client: hears of a flip 0.2 ms after the compositor has handled it; a frame callback lets
    /// the pacer gate the next render; renders take lognormal times; a finished render commits
    /// when the gate and its surface's Timing allow, with its not-before time when Timing gives
    /// one still ahead. Faults reach the pacer as wayland.rs sends them.
    struct Model {
        base: Instant,
        /// Vblank interval, ns.
        r: i64,
        c: Compositor,
        events: std::collections::BinaryHeap<std::cmp::Reverse<(i64, u64, Ev)>>,
        seq: u64,
        rng: Renders,
        /// Compositor: commits not yet applied (id, not-before, locked), the applied commit not
        /// yet rendered, frame callbacks waiting for a render, the pending flip (when, what),
        /// and whether a render is owed after it.
        queue: std::collections::VecDeque<(u64, Option<i64>, bool)>,
        unrendered: Option<u64>,
        callbacks: u32,
        flip: Option<(i64, Option<u64>)>,
        owed: bool,
        /// Whether a render waits for a vblank.
        scheduled: bool,
        /// Client.
        client: Client,
        pacer: Pacer,
        timing: Timing,
        mean: f64,
        sigma: f64,
        ready: Option<i64>,
        commit_after: i64,
        last_callback: Option<i64>,
        latest: u64,
        committed_at: Vec<i64>,
        stamps: Vec<Option<i64>>,
        /// What the display showed: the last shown frame, gaps 1..=5+, latencies (ms).
        shown: Option<i64>,
        gaps: [u32; 5],
        latencies: Vec<f64>,
    }

    impl Model {
        fn new(present: Present, client: Client, c: Compositor, seed: u64) -> Self {
            let mut pacer = Pacer::new().presenting(present);
            pacer.set_refresh(Some(ms(VBLANK)));
            let mut model = Self {
                base: Instant::now(),
                r: (VBLANK * 1e6).round() as i64,
                c,
                events: std::collections::BinaryHeap::new(),
                seq: 0,
                rng: Renders(seed),
                queue: std::collections::VecDeque::new(),
                unrendered: None,
                callbacks: 0,
                flip: None,
                owed: false,
                scheduled: false,
                client,
                pacer,
                timing: Timing::default(),
                mean: 20.0,
                sigma: 0.16,
                ready: None,
                commit_after: 0,
                last_callback: None,
                latest: 0,
                committed_at: vec![0],
                stamps: vec![None],
                shown: None,
                gaps: [0; 5],
                latencies: Vec::new(),
            };
            model.push(0, Ev::RenderStart);
            if c.other > 0.0 {
                let first = model.exponential();
                model.push(first, Ev::Other);
            }
            model
        }

        fn push(&mut self, at: i64, ev: Ev) {
            self.seq += 1;
            self.events.push(std::cmp::Reverse((at, self.seq, ev)));
        }

        fn at(&self, t: i64) -> Instant {
            self.base + Duration::from_nanos(t as u64)
        }

        fn ns(&self, at: Instant) -> i64 {
            at.saturating_duration_since(self.base).as_nanos() as i64
        }

        fn exponential(&mut self) -> i64 {
            (-self.rng.unit().max(1e-12).ln() / self.c.other * 1e9) as i64
        }

        fn normal(&mut self) -> f64 {
            let (a, b) = (self.rng.unit().max(1e-12), self.rng.unit());
            (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
        }

        /// Runs `secs` of renders lognormal about `mean` ms with `sigma`; what the display
        /// showed in that time.
        fn run(&mut self, secs: f64, mean: f64, sigma: f64) -> Shown {
            (self.mean, self.sigma) = (mean, sigma);
            self.gaps = [0; 5];
            self.latencies.clear();
            let from = self.events.peek().map_or(0, |e| e.0.0);
            let until = from + (secs * 1e9) as i64;
            let (latches, unlatches) = self.pacer.flips();
            while let Some(std::cmp::Reverse((t, _, ev))) = self.events.pop() {
                if t > until {
                    self.push(t, ev);
                    break;
                }
                self.step(t, ev);
            }
            let (l, u) = self.pacer.flips();
            Shown {
                gaps: self.gaps,
                latches: l - latches,
                unlatches: u - unlatches,
                latency: quantiles(&mut self.latencies),
            }
        }

        fn step(&mut self, t: i64, ev: Ev) {
            match ev {
                Ev::Flip => self.flipped(t),
                Ev::Timer(id) => {
                    for state in &mut self.queue {
                        if state.0 == id {
                            state.2 = false;
                        }
                    }
                    self.drain(t);
                }
                Ev::Other => {
                    self.damage(t);
                    let next = t + self.exponential();
                    self.push(next, Ev::Other);
                }
                Ev::Done => {
                    let gap = self.last_callback.map(|last| ms((t - last) as f64 / 1e6));
                    self.last_callback = Some(t);
                    let gate = self.pacer.frame_callback(self.at(t), gap);
                    self.commit_after = self.ns(gate.commit);
                    let start = self.ns(gate.render).max(t);
                    self.push(start, Ev::RenderStart);
                }
                Ev::RenderStart => {
                    let mu = self.mean.ln() - self.sigma * self.sigma / 2.0;
                    let took = (mu + self.sigma * self.normal()).exp();
                    self.pacer.rendered(ms(took));
                    self.push(t + (took * 1e6) as i64, Ev::RenderEnd);
                }
                Ev::RenderEnd => {
                    self.ready = Some(t);
                    self.try_commit(t);
                }
                Ev::Retry => self.try_commit(t),
                Ev::Render => {
                    self.scheduled = false;
                    if self.flip.is_none() {
                        self.render(t);
                    } else {
                        self.owed = true;
                    }
                }
            }
        }

        fn try_commit(&mut self, t: i64) {
            let Some(finished) = self.ready else {
                return;
            };
            if t < self.commit_after {
                self.push(self.commit_after, Ev::Retry);
                return;
            }
            if self.client == Client::Guarded
                && let Some(wait) = self.timing.waits(&self.pacer, t)
            {
                self.push(t + wait.as_nanos() as i64, Ev::Retry);
                return;
            }
            if self.timing.gave_up(&self.pacer, t) {
                let now = self.at(t);
                self.pacer.gave_up(now);
            }
            let not_before = self.timing.not_before(&self.pacer);
            let stamp = not_before.filter(|&s| s > t);
            if not_before.is_some() {
                self.pacer.stamped(stamp.is_none());
            }
            self.timing.committed(t);
            let since = self.last_callback.map(|cb| ms((t - cb) as f64 / 1e6));
            self.pacer.committed(since, ms((t - finished) as f64 / 1e6));
            self.ready = None;
            self.latest += 1;
            self.committed_at.push(t);
            self.stamps.push(stamp);
            let id = self.latest;
            match stamp.filter(|_| !self.c.ignores) {
                Some(s) => {
                    self.queue.push_back((id, Some(s), true));
                    let late = if self.c.jitter > 0.0 {
                        (-self.rng.unit().max(1e-12).ln() * self.c.jitter * 1e6) as i64
                    } else {
                        0
                    };
                    self.push(s + late, Ev::Timer(id));
                    if self.flip.is_none() && !self.scheduled && self.rng.unit() < self.c.empty {
                        self.render(t);
                    }
                }
                None => self.queue.push_back((id, None, false)),
            }
            self.drain(t);
        }

        /// Applies the commits at the front of the queue that are no longer locked.
        fn drain(&mut self, t: i64) {
            while self.queue.front().is_some_and(|state| !state.2) {
                let (id, stamp, _) = self.queue.pop_front().expect("a front");
                if let Some(old) = self.unrendered.replace(id) {
                    if self.stamps[old as usize].is_some() {
                        self.pacer.fault(Fault::Discarded);
                    }
                    self.timing.discarded(old == self.latest);
                    self.try_commit(t);
                }
                self.callbacks += 1;
                self.arrive(t, stamp.is_some());
            }
        }

        fn damage(&mut self, t: i64) {
            if self.flip.is_some() {
                self.owed = true;
            } else if self.scheduled {
            } else if self.rng.unit() < self.c.immediate {
                self.render(t);
            } else {
                self.scheduled = true;
                self.push((t / self.r + 1) * self.r, Ev::Render);
            }
        }

        fn arrive(&mut self, t: i64, released: bool) {
            if self.flip.is_some() {
                self.owed = true;
            } else if self.scheduled {
            } else if !released && self.rng.unit() < self.c.immediate {
                self.render(t);
            } else {
                self.scheduled = true;
                let mut v = (t + self.r - 1) / self.r * self.r;
                if self.rng.unit() < self.c.skip {
                    v += self.r;
                }
                self.push(v, Ev::Render);
            }
        }

        fn render(&mut self, t: i64) {
            let took = (0.3 + 0.5 * self.rng.unit()) * 1e6;
            let end = t + took as i64;
            if std::mem::take(&mut self.callbacks) > 0 {
                self.push(end, Ev::Done);
            }
            let vblank = (end / self.r + 1) * self.r;
            self.flip = Some((vblank, self.unrendered.take()));
            self.push(vblank, Ev::Flip);
        }

        fn flipped(&mut self, v: i64) {
            let (_, content) = self.flip.take().expect("a pending flip");
            if let Some(id) = content {
                if let Some(last) = self.shown {
                    let k = ((v - last) as f64 / self.r as f64).round() as usize;
                    self.gaps[k.clamp(1, 5) - 1] += 1;
                }
                self.shown = Some(v);
                self.latencies
                    .push((v - self.committed_at[id as usize]) as f64 / 1e6);
                if !self.c.mute {
                    if self.stamps[id as usize].is_some_and(|stamp| v < stamp) {
                        self.pacer.fault(Fault::Early);
                    }
                    self.timing.presented(id == self.latest, v, self.r as u32);
                    self.push(v + 200_000, Ev::Retry);
                }
            }
            let upcoming = v + self.r;
            for state in &mut self.queue {
                if state.1.is_some_and(|s| s <= upcoming) {
                    state.2 = false;
                }
            }
            self.drain(v);
            if self.owed && self.flip.is_none() {
                self.owed = false;
                if !self.scheduled {
                    if self.rng.unit() < self.c.skip {
                        self.scheduled = true;
                        self.push(v + self.r, Ev::Render);
                    } else {
                        self.render(v);
                    }
                }
            }
        }
    }

    /// What the modelled display showed.
    #[derive(Debug)]
    struct Shown {
        /// Frames shown 1, 2, 3, 4 and 5 or more vblanks after the last.
        gaps: [u32; 5],
        latches: u32,
        unlatches: u32,
        /// Commit to shown, ms: p10, p50, p90.
        latency: [f64; 3],
    }

    impl Shown {
        fn share(&self, vblanks: usize) -> f64 {
            f64::from(self.gaps[vblanks - 1]) / f64::from(self.gaps.iter().sum::<u32>().max(1))
        }
    }

    fn quantiles(values: &mut [f64]) -> [f64; 3] {
        if values.is_empty() {
            return [f64::NAN; 3];
        }
        values.sort_by(f64::total_cmp);
        [0.1, 0.5, 0.9].map(|q| values[((values.len() - 1) as f64 * q) as usize])
    }

    /// Ten seconds to settle into half rate, then two minutes: what the display showed in
    /// each, and the mode the pacer ended on.
    fn modelled(
        present: Present,
        client: Client,
        c: Compositor,
        renders: (f64, f64),
    ) -> (Shown, Shown, Present) {
        let mut model = Model::new(present, client, c, 7);
        let settle = model.run(10.0, renders.0, renders.1);
        let shown = model.run(120.0, renders.0, renders.1);
        (settle, shown, model.pacer.present())
    }

    /// Renders as on the iMac (mean 19.8 ms, p10 16, p90 24), and heavier, wilder ones.
    const RENDERS: (f64, f64) = (20.0, 0.16);
    const HEAVY: (f64, f64) = (21.0, 0.40);

    /// The model answers as Hyprland did on the iMac in all four live runs (see `HYPRLAND`),
    /// and raises no fault; one that renders every plain commit at once does not answer `wait`
    /// as live did.
    #[test]
    fn the_modelled_compositor_answers_as_hyprland_did_live() {
        let live = [
            (Present::Wait, 0.10..0.20, 0.64..0.80, 0.08..0.18),
            (Present::Timed(150), 0.0..0.01, 0.55..0.72, 0.27..0.42),
            (Present::Timed(95), 0.0..0.01, 0.76..0.90, 0.10..0.22),
            (Present::Timed(75), 0.0..0.01, 0.83..0.94, 0.06..0.15),
        ];
        for (present, one, two, three) in live {
            let (_, shown, ended) = modelled(present, Client::Guarded, HYPRLAND, RENDERS);
            let label = format!("{}: {shown:?}", present.name());
            assert!(one.contains(&shown.share(1)), "{label}");
            assert!(two.contains(&shown.share(2)), "{label}");
            assert!(three.contains(&shown.share(3)), "{label}");
            assert_eq!(ended, present, "{label}");
        }
        // Latencies, live: wait p10 10.5 p50 24.5 p90 33.0 ms; timed:0.75 26.0, 30.5, 44.0.
        let (_, wait, _) = modelled(Present::Wait, Client::Guarded, HYPRLAND, RENDERS);
        let [p10, p50, p90] = wait.latency;
        assert!(
            (5.0..15.0).contains(&p10)
                && (21.0..28.0).contains(&p50)
                && (28.0..35.0).contains(&p90),
            "{wait:?}"
        );
        let (_, aim, _) = modelled(Present::Timed(75), Client::Guarded, HYPRLAND, RENDERS);
        let [p10, p50, _] = aim.latency;
        assert!(
            (22.0..29.0).contains(&p10) && (27.0..33.0).contains(&p50),
            "{aim:?}"
        );
        let eager = Compositor {
            immediate: 1.0,
            ..HYPRLAND
        };
        let (_, eager, _) = modelled(Present::Wait, Client::Guarded, eager, RENDERS);
        assert!(eager.latency[1] < 15.0, "{eager:?}");
    }

    /// On a compositor that never misses a vblank, `timed` shows every frame two vblanks after
    /// the last; heavy, wild renders (a tenth over two intervals) show late only when they
    /// overrun, no more often than with `wait`, and never early.
    #[test]
    fn timed_shows_every_frame_two_vblanks_after_the_last_where_no_vblank_is_missed() {
        for (renders, even) in [(RENDERS, 0.99), (HEAVY, 0.88)] {
            let (settle, shown, ended) =
                modelled(Present::Timed(STAMP), Client::Guarded, STEADY, renders);
            let label = format!("{renders:?}: {settle:?} then {shown:?}");
            assert_eq!((settle.latches, settle.unlatches), (1, 0), "{label}");
            assert_eq!((shown.latches, shown.unlatches), (0, 0), "{label}");
            assert!(shown.share(2) >= even, "{label}");
            assert_eq!(shown.gaps[0], 0, "{label}");
            assert_eq!(ended, Present::Timed(STAMP), "{label}");
            let (_, wait, _) = modelled(Present::Wait, Client::Guarded, STEADY, renders);
            assert!(shown.share(2) >= wait.share(2), "{label} against {wait:?}");
        }
    }

    /// On Hyprland as modelled, a commit released after the vblank that follows the last shown
    /// frame shows three vblanks after it, so aiming mid-way through the second interval shows
    /// a third of the frames late (34% live). Aiming at three quarters of the first gains on
    /// `wait` by losing its singles; the late frames left are the compositor's missed vblanks,
    /// which aiming lower does not cure, and brings singles back.
    #[test]
    fn on_hyprland_as_modelled_timed_must_aim_before_the_next_vblank() {
        let (_, mid, _) = modelled(Present::Timed(150), Client::Guarded, HYPRLAND, RENDERS);
        assert!(mid.share(3) > 0.25, "{mid:?}");
        let (_, wait, _) = modelled(Present::Wait, Client::Guarded, HYPRLAND, RENDERS);
        let (_, aim, _) = modelled(Present::Timed(STAMP), Client::Guarded, HYPRLAND, RENDERS);
        assert!(
            aim.share(2) > wait.share(2) + 0.1
                && aim.share(1) < 0.01
                && aim.share(3) < wait.share(3),
            "{aim:?} against {wait:?}"
        );
        let (_, lower, _) = modelled(Present::Timed(50), Client::Guarded, HYPRLAND, RENDERS);
        assert!(
            lower.share(1) > aim.share(1) && lower.share(3) > aim.share(3) - 0.02,
            "{lower:?} against {aim:?}"
        );
        let unmissed = Compositor {
            skip: 0.0,
            ..HYPRLAND
        };
        let (_, unmissed, _) = modelled(Present::Timed(STAMP), Client::Guarded, unmissed, RENDERS);
        assert!(unmissed.share(3) < 0.03, "{unmissed:?}");
    }

    /// A finished render that commits before the display has answered its predecessor aims
    /// from a stale frame, too early: one-vblank gaps.
    #[test]
    fn waiting_for_the_answer_keeps_two_frames_from_aiming_at_one_vblank() {
        for c in [HYPRLAND, STEADY] {
            let (_, guarded, _) = modelled(Present::Timed(STAMP), Client::Guarded, c, HEAVY);
            let (_, unguarded, _) = modelled(Present::Timed(STAMP), Client::Unguarded, c, HEAVY);
            assert!(guarded.share(1) < 0.01, "{c:?}: {guarded:?}");
            assert!(
                unguarded.share(1) > guarded.share(1) + 0.05,
                "{c:?}: {unguarded:?} against {guarded:?}"
            );
        }
    }

    /// The guard, end to end: a compositor that ignores not-before times and shows a frame
    /// before its time, or one that never answers, sends `timed` back to `wait`; the same
    /// compositor keeping to the protocol leaves it on `timed`.
    #[test]
    fn a_compositor_that_breaks_timed_sends_it_back_to_wait() {
        let eager = Compositor {
            immediate: 1.0,
            ..HYPRLAND
        };
        let ignores = Compositor {
            ignores: true,
            ..eager
        };
        let mute = Compositor {
            mute: true,
            ..HYPRLAND
        };
        for (c, ends) in [
            (ignores, Present::Wait),
            (eager, Present::Timed(150)),
            (mute, Present::Wait),
        ] {
            let (_, shown, ended) = modelled(Present::Timed(150), Client::Guarded, c, RENDERS);
            assert_eq!(ended, ends, "{c:?}: {shown:?}");
        }
    }

    /// A fault sends `timed` back to `wait` for good, and says so once; other modes are left
    /// alone. The display leaving commits unanswered is a fault the third time within 10 s.
    #[test]
    fn a_fault_sends_timed_back_to_wait_for_the_rest_of_the_run() {
        for fault in [
            Fault::Clock,
            Fault::Early,
            Fault::Discarded,
            Fault::Unanswered,
        ] {
            let mut pacer = Pacer::new().presenting(Present::Timed(STAMP));
            assert!(pacer.fault(fault), "{fault:?}");
            assert_eq!(pacer.present(), Present::Wait, "{fault:?}");
            assert!(!pacer.fault(fault), "{fault:?}");
            assert_eq!(pacer.present(), Present::Wait, "{fault:?}");
        }
        for present in [Present::Wait, Present::Hold, Present::Now] {
            let mut pacer = Pacer::new().presenting(present);
            assert!(!pacer.fault(Fault::Early), "{present:?}");
            assert_eq!(pacer.present(), present);
        }
        let start = Instant::now();
        let at = |secs: f64| start + Duration::from_secs_f64(secs);
        let mut pacer = Pacer::new().presenting(Present::Timed(STAMP));
        assert!(!pacer.gave_up(at(0.0)));
        assert!(!pacer.gave_up(at(5.0)));
        assert_eq!(pacer.present(), Present::Timed(STAMP));
        assert!(pacer.gave_up(at(10.0)));
        assert_eq!(pacer.present(), Present::Wait);
        let mut spread = Pacer::new().presenting(Present::Timed(STAMP));
        for secs in [0.0, 6.0, 12.0, 18.0, 24.0] {
            assert!(!spread.gave_up(at(secs)), "{secs}");
        }
        assert_eq!(spread.present(), Present::Timed(STAMP));
    }

    /// A commit gives up on the display's answer only with `timed` at half rate, and only once
    /// it has waited `UNANSWERED` for it.
    #[test]
    fn a_commit_gives_up_only_at_half_rate_after_waiting_in_vain() {
        let mut pacer = Pacer::new().presenting(Present::Timed(STAMP));
        pacer.set_refresh(Some(ms(VBLANK)));
        let mut timing = Timing::default();
        timing.committed(0);
        assert!(!timing.gave_up(&pacer, 200_000_000));
        run(&mut pacer, Instant::now(), VBLANK, 20.0, 60);
        assert!(pacer.half_rate());
        assert!(!timing.gave_up(&pacer, 50_000_000));
        assert!(timing.gave_up(&pacer, 100_000_000));
        timing.presented(true, 90_000_000, 16_685_000);
        assert!(!timing.gave_up(&pacer, 200_000_000));
        let mut wait = Pacer::new().presenting(Present::Wait);
        run(&mut wait, Instant::now(), VBLANK, 20.0, 60);
        timing.committed(300_000_000);
        assert!(!timing.gave_up(&wait, 500_000_000));
    }

    /// `timed:0.75` by default; `wait` where the compositor lacks commit timing or presentation
    /// feedback, or the value is not a mode; any mode asked for, `wait` included, as asked.
    #[test]
    fn the_mode_is_timed_by_default_wait_where_timed_cannot_work_and_any_as_asked() {
        let said = |present: Present, why: &str| (present, why.to_owned());
        assert_eq!(
            Present::choose(None, true, true),
            said(Present::Timed(75), "default")
        );
        assert_eq!(Present::Timed(STAMP).name(), "timed:0.75");
        assert_eq!(
            Present::choose(Some("wait"), true, true),
            said(Present::Wait, "SKYFALL_PRESENT")
        );
        assert_eq!(
            Present::choose(Some("timed:1.5"), true, true),
            said(Present::Timed(150), "SKYFALL_PRESENT")
        );
        assert_eq!(
            Present::choose(None, false, true),
            said(Present::Wait, "fallback: no commit_timing")
        );
        assert_eq!(
            Present::choose(None, true, false),
            said(Present::Wait, "fallback: no wp_presentation")
        );
        assert_eq!(
            Present::choose(Some("timed"), false, false),
            said(Present::Wait, "fallback: no commit_timing")
        );
        assert_eq!(
            Present::choose(Some("wait"), false, false),
            said(Present::Wait, "SKYFALL_PRESENT")
        );
        assert_eq!(
            Present::choose(Some("hold"), false, false),
            said(Present::Hold, "SKYFALL_PRESENT")
        );
        let (present, why) = Present::choose(Some("fast"), true, true);
        assert_eq!(present, Present::Wait);
        assert!(
            why.starts_with("fallback: SKYFALL_PRESENT=fast is not "),
            "{why}"
        );
    }

    /// `timed` changes nothing at full rate, where fast effects such as the text ones stay:
    /// the same gates as `wait`, no not-before time, no waiting and no giving up.
    #[test]
    fn at_full_rate_timed_paces_as_wait_does() {
        let start = Instant::now();
        let mut timed = Pacer::new().presenting(Present::Timed(STAMP));
        let mut wait = Pacer::new().presenting(Present::Wait);
        let mut timing = Timing::default();
        let refresh = (VBLANK * 1e6).round() as i64;
        for i in 0..600_i64 {
            let now = start + Duration::from_nanos((i * refresh) as u64);
            let gap = (i > 0).then(|| ms(VBLANK));
            assert_eq!(
                timed.frame_callback(now, gap),
                wait.frame_callback(now, gap),
                "{i}"
            );
            timed.rendered(ms(4.0));
            wait.rendered(ms(4.0));
            timing.committed(i * refresh);
            assert!(!timed.half_rate(), "{i}");
            assert_eq!(timing.not_before(&timed), None, "{i}");
            assert_eq!(timing.waits(&timed, i * refresh + 1), None, "{i}");
            assert!(!timing.gave_up(&timed, i * refresh + 200_000_000), "{i}");
            timing.presented(true, i * refresh + refresh, refresh as u32);
        }
    }

    #[test]
    fn timing_aims_after_the_last_shown_frame_and_waits_for_the_answer() {
        let mut pacer = Pacer::new().presenting(Present::Timed(150));
        pacer.set_refresh(Some(ms(VBLANK)));
        let mut timing = Timing::default();
        // Full rate: no not-before time and no wait.
        timing.committed(0);
        timing.presented(false, 500_000_000, 16_685_000);
        assert_eq!(timing.not_before(&pacer), None);
        assert_eq!(timing.waits(&pacer, 1), None);
        run(&mut pacer, Instant::now(), VBLANK, 20.0, 60);
        assert!(pacer.half_rate());
        // Half rate: the commit at 0 is unanswered; a render waits the rest of 100 ms, then
        // gives up.
        let left = timing.waits(&pacer, 30_000_000).expect("waits");
        assert!((left.as_secs_f64() - 0.070).abs() < 1e-9, "{left:?}");
        assert_eq!(timing.waits(&pacer, 100_000_000), None);
        // Shown at 1 s with a 16.685 ms refresh: aims 1.5 refreshes later, and is answered.
        timing.presented(true, 1_000_000_000, 16_685_000);
        assert_eq!(timing.not_before(&pacer), Some(1_025_027_500));
        assert_eq!(timing.waits(&pacer, 1_000_000_001), None);
        // An older commit's answer neither moves the anchor back nor answers the latest.
        timing.committed(1_010_000_000);
        timing.presented(false, 990_000_000, 16_685_000);
        timing.discarded(false);
        assert_eq!(timing.not_before(&pacer), Some(1_025_027_500));
        assert!(timing.waits(&pacer, 1_020_000_000).is_some());
        timing.discarded(true);
        assert_eq!(timing.waits(&pacer, 1_020_000_000), None);
        // A refresh that cannot be believed gives way to the pacer's.
        timing.presented(true, 2_000_000_000, 0);
        let refresh = (1.5 * pacer.interval() * 1e9).round() as i64;
        assert_eq!(timing.not_before(&pacer), Some(2_000_000_000 + refresh));
        // timed:0.75 aims three quarters of a refresh after it.
        let mut early = Pacer::new().presenting(Present::Timed(75));
        run(&mut early, Instant::now(), VBLANK, 20.0, 60);
        timing.presented(true, 3_000_000_000, 16_000_000);
        assert_eq!(timing.not_before(&early), Some(3_012_000_000));
        // Other modes neither aim nor wait.
        for present in [Present::Wait, Present::Hold, Present::Now] {
            let mut other = Pacer::new().presenting(present);
            run(&mut other, Instant::now(), VBLANK, 20.0, 60);
            assert!(other.half_rate());
            timing.committed(3_001_000_000);
            assert_eq!(timing.not_before(&other), None, "{present:?}");
            assert_eq!(timing.waits(&other, 3_002_000_000), None, "{present:?}");
        }
    }

    #[test]
    fn the_end_lines_tell_the_timed_commits() {
        let mut pacer = Pacer::new().presenting(Present::Timed(75));
        for late in [false, true, false, false] {
            pacer.stamped(late);
        }
        let line = pacer.end_line(Instant::now());
        assert!(line.contains(" mode=timed:0.75: "), "{line}");
        assert!(line.contains(" stamped=3 late=1 commit "), "{line}");
        let mut truth = Truth::new(true);
        truth.set_clock(CLOCK_MONOTONIC);
        for after in [-1.0, 2.0, 4.0] {
            truth.shown_after_stamp(after);
        }
        for before in [true, false, false] {
            truth.callback_vs_stamp(before);
        }
        let line = truth.end_line(Present::Timed(150));
        assert!(
            line.contains("skyfall present end mode=timed:1.50: "),
            "{line}"
        );
        assert!(
            line.ends_with(
                " stamp shown=3 before=1 after p10=<0.0ms p50=2.5ms p90=4.5ms callbacks \
                 before=1 after=2"
            ),
            "{line}"
        );
        // Callbacks are set against not-before times on the client's clock only.
        let mut other = Truth::new(true);
        other.set_clock(0);
        other.callback_vs_stamp(true);
        other.shown_after_stamp(3.0);
        let line = other.end_line(Present::Timed(150));
        assert!(line.contains(" stamp shown=1 before=0 "), "{line}");
        assert!(line.ends_with(" callbacks before=0 after=0"), "{line}");
    }
}
