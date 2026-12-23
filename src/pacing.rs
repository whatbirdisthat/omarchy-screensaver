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
//! How half rate is kept can be chosen with `SKYFALL_PRESENT`, to compare them live: `wait`
//! (the default, as above), `hold` (render on the callback, hold the commit a refresh interval
//! past it), `now` (render on the callback and commit at once) or `timed` (render on the
//! callback, and commit asking the compositor, with `wp_commit_timing_v1`, not to show the frame
//! before a set time after the surface's last shown frame, by default the middle of the second
//! refresh interval, and `timed:X` X intervals; see [`Timing`]). The display's own account of
//! each frame, from presentation feedback, is counted by [`Truth`].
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
/// refresh interval after its surface's last shown frame: the middle of the second interval.
/// `SKYFALL_PRESENT=timed:X` sets it to X intervals, from 0.5 to 2. A compositor that renders
/// a commit when its time releases it shows the frame at the next vblank, two after the last;
/// but on Hyprland as modelled in the tests (from its source and the live run) a released commit
/// mostly waits for the next vblank to be rendered and shows a vblank later, three after the
/// last, and an aim under one interval does better. Not yet tried live.
const STAMP: u16 = 150;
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
    /// The mode `SKYFALL_PRESENT` names: unset is `wait`; `timed` may say where it aims,
    /// `timed:1.2`; anything else unknown is an error.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        let refused = |other: &str| {
            format!("SKYFALL_PRESENT={other} is not wait, hold, now, timed or timed:X (X 0.5 to 2)")
        };
        match value.map(str::trim) {
            None | Some("wait") => Ok(Self::Wait),
            Some("hold") => Ok(Self::Hold),
            Some("now") => Ok(Self::Now),
            Some("timed") => Ok(Self::Timed(STAMP)),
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
            Self::Timed(STAMP) => "timed".to_owned(),
            Self::Timed(at) => format!("timed:{:.2}", f64::from(at) / 100.0),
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
        }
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
        assert_eq!(Present::parse(None), Ok(Present::Wait));
        assert_eq!(Present::parse(Some("wait")), Ok(Present::Wait));
        assert_eq!(Present::parse(Some(" hold\n")), Ok(Present::Hold));
        assert_eq!(Present::parse(Some("now")), Ok(Present::Now));
        assert_eq!(Present::parse(Some("timed")), Ok(Present::Timed(150)));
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

    /// A compositor modelled on Hyprland's source (protocols/CommitTiming.cpp on its main
    /// branch, read 2026-12-23; not checked against the 0.57.2 tag) and the live run on the
    /// iMac, and one client driving the pacer as wayland.rs does. Frame callbacks are part of
    /// a commit's locked state, so none comes before its commit's not-before time.
    ///
    /// Compositor: a commit whose not-before time is still ahead is locked until a timer at that
    /// time, or until a flip after which the next flip is at or past it; commits apply in order.
    /// Applied content (or other damage) is rendered right after the pending flip if there is
    /// one; else at once, with chance `immediate`, or at the next vblank. A render takes 0.3 to
    /// 0.8 ms, sends the frame callbacks of the commits it took when it ends, and flips at the
    /// first vblank after, when the frame is shown. So a frame mostly shows one to two refresh
    /// intervals after its commit, and its callback one interval before it, as live. A commit
    /// applied over one not yet rendered replaces it, which is discarded. Other clients damage
    /// the output `other` times a second, at random.
    ///
    /// Client: a frame callback lets the pacer gate the next render; renders take lognormal
    /// times; a finished render commits when the gate and its surface's Timing allow, with its
    /// not-before time when Timing gives one still ahead.
    struct Model {
        base: Instant,
        /// Vblank interval, ns.
        r: i64,
        other: f64,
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
        /// The chance an idle compositor renders at once, and whether it waits for a vblank.
        immediate: f64,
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
        /// What the display showed: the last shown frame, gaps 1..=5+, latencies (ms).
        shown: Option<i64>,
        gaps: [u32; 5],
        latencies: Vec<f64>,
    }

    impl Model {
        fn new(present: Present, client: Client, other: f64, seed: u64) -> Self {
            let mut pacer = Pacer::new().presenting(present);
            pacer.set_refresh(Some(ms(VBLANK)));
            let mut model = Self {
                base: Instant::now(),
                r: (VBLANK * 1e6).round() as i64,
                other,
                events: std::collections::BinaryHeap::new(),
                seq: 0,
                rng: Renders(seed),
                queue: std::collections::VecDeque::new(),
                unrendered: None,
                callbacks: 0,
                flip: None,
                owed: false,
                immediate: 1.0,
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
                shown: None,
                gaps: [0; 5],
                latencies: Vec::new(),
            };
            model.push(0, Ev::RenderStart);
            if other > 0.0 {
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
            (-self.rng.unit().max(1e-12).ln() / self.other * 1e9) as i64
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
            let id = self.latest;
            match stamp {
                Some(s) => {
                    self.queue.push_back((id, Some(s), true));
                    self.push(s, Ev::Timer(id));
                }
                None => self.queue.push_back((id, None, false)),
            }
            self.drain(t);
        }

        /// Applies the commits at the front of the queue that are no longer locked.
        fn drain(&mut self, t: i64) {
            while self.queue.front().is_some_and(|state| !state.2) {
                let (id, _, _) = self.queue.pop_front().expect("a front");
                if let Some(old) = self.unrendered.replace(id) {
                    self.timing.discarded(old == self.latest);
                    self.try_commit(t);
                }
                self.callbacks += 1;
                self.damage(t);
            }
        }

        fn damage(&mut self, t: i64) {
            if self.flip.is_some() {
                self.owed = true;
            } else if self.scheduled {
            } else if self.rng.unit() < self.immediate {
                self.render(t);
            } else {
                self.scheduled = true;
                self.push((t / self.r + 1) * self.r, Ev::Render);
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
                self.timing.presented(id == self.latest, v, self.r as u32);
                self.try_commit(v);
            }
            let upcoming = v + self.r;
            for state in &mut self.queue {
                if state.1.is_some_and(|s| s <= upcoming) {
                    state.2 = false;
                }
            }
            self.drain(v);
            if std::mem::take(&mut self.owed) && self.flip.is_none() {
                self.render(v);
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

    /// Ten seconds to settle into half rate, then two minutes; what the display showed.
    fn modelled(
        present: Present,
        client: Client,
        immediate: f64,
        other: f64,
        renders: (f64, f64),
    ) -> (Shown, Shown) {
        let mut model = Model::new(present, client, other, 7);
        model.immediate = immediate;
        let settle = model.run(10.0, renders.0, renders.1);
        let shown = model.run(120.0, renders.0, renders.1);
        (settle, shown)
    }

    /// The model, an idle compositor rendering at once a fifth of the time and else at the next
    /// vblank, answers `wait` as Hyprland did on the iMac (1:15.2% 2:72.7% 3:12.0%, latency
    /// p10 10.5 p50 24.5 p90 32.5 ms); one that always renders at once does not.
    #[test]
    fn the_modelled_compositor_answers_as_hyprland_did_live() {
        let (_, wait) = modelled(Present::Wait, Client::Guarded, 0.2, 5.0, (20.0, 0.16));
        let [p10, p50, p90] = wait.latency;
        assert!((0.10..0.20).contains(&wait.share(1)), "{wait:?}");
        assert!((0.68..0.82).contains(&wait.share(2)), "{wait:?}");
        assert!((0.05..0.14).contains(&wait.share(3)), "{wait:?}");
        assert!(
            (5.0..15.0).contains(&p10)
                && (21.0..28.0).contains(&p50)
                && (28.0..34.0).contains(&p90),
            "{wait:?}"
        );
        let (_, eager) = modelled(Present::Wait, Client::Guarded, 1.0, 5.0, (20.0, 0.16));
        assert!(eager.latency[1] < 15.0, "{eager:?}");
    }

    /// Where a compositor renders a commit when its not-before time releases it, `timed` shows
    /// every frame two vblanks after the last, heavy renders and all.
    #[test]
    fn timed_shows_every_frame_two_vblanks_after_the_last_where_release_renders_at_once() {
        for (renders, even) in [((20.0, 0.16), 0.99), ((21.0, 0.40), 0.95)] {
            let (settle, shown) = modelled(Present::Timed(150), Client::Guarded, 1.0, 0.0, renders);
            let label = format!("{renders:?}: {settle:?} then {shown:?}");
            assert_eq!((settle.latches, settle.unlatches), (1, 0), "{label}");
            assert_eq!((shown.latches, shown.unlatches), (0, 0), "{label}");
            assert!(shown.share(2) >= even, "{label}");
            assert_eq!(shown.gaps[0], 0, "{label}");
        }
    }

    /// Where, as Hyprland's source and the live run say, a released commit mostly waits for the
    /// next vblank to be rendered and shows a vblank after that, aiming mid-way through the
    /// second interval shows frames three vblanks apart; aiming before the next vblank does
    /// better than `wait`, and is even when the compositor never renders at once.
    #[test]
    fn on_hyprland_as_modelled_timed_must_aim_before_the_next_vblank() {
        let renders = (20.0, 0.16);
        let (_, mid) = modelled(Present::Timed(150), Client::Guarded, 0.2, 5.0, renders);
        assert!(mid.share(3) > 0.75, "{mid:?}");
        let (_, wait) = modelled(Present::Wait, Client::Guarded, 0.2, 5.0, renders);
        let (_, early) = modelled(Present::Timed(75), Client::Guarded, 0.2, 5.0, renders);
        assert!(
            early.share(2) > wait.share(2) && early.share(3) < wait.share(3) * 0.6,
            "{early:?} against {wait:?}"
        );
        let (_, never) = modelled(Present::Timed(75), Client::Guarded, 0.0, 0.0, renders);
        assert!(never.share(2) > 0.99 && never.gaps[0] == 0, "{never:?}");
    }

    /// A finished render that commits before the display has answered its predecessor aims
    /// from a stale frame, at the vblank the predecessor aims at: one-vblank gaps.
    #[test]
    fn waiting_for_the_answer_keeps_two_frames_from_aiming_at_one_vblank() {
        let heavy = (21.0, 0.40);
        let (_, guarded) = modelled(Present::Timed(150), Client::Guarded, 1.0, 5.0, heavy);
        let (_, unguarded) = modelled(Present::Timed(150), Client::Unguarded, 1.0, 5.0, heavy);
        assert_eq!(guarded.gaps[0], 0, "{guarded:?}");
        assert!(unguarded.share(1) > 0.03, "{unguarded:?}");
        let (_, guarded) = modelled(Present::Timed(75), Client::Guarded, 0.1, 5.0, heavy);
        let (_, unguarded) = modelled(Present::Timed(75), Client::Unguarded, 0.1, 5.0, heavy);
        assert!(
            unguarded.share(1) > guarded.share(1) + 0.15,
            "{unguarded:?} against {guarded:?}"
        );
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
        assert!(line.contains("skyfall present end mode=timed: "), "{line}");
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
