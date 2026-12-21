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
//! past it) or `now` (render on the callback and commit at once). The display's own account of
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
}

impl Present {
    /// The mode `SKYFALL_PRESENT` names: unset is `wait`; anything else unknown is an error.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("wait") => Ok(Self::Wait),
            Some("hold") => Ok(Self::Hold),
            Some("now") => Ok(Self::Now),
            Some(other) => Err(format!("SKYFALL_PRESENT={other} is not wait, hold or now")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Wait => "wait",
            Self::Hold => "hold",
            Self::Now => "now",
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
            Present::Now => at_once,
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
    /// ema=…ms mean=…ms p10=… p50=… p90=… max=… wait=…ms held=…ms commit <1:…,1-2:…,2+:…
    /// callback 1:…,2:…,3:…,4+:…`. `ema` is the smoothed render time at the end and `mean` the
    /// run's; the percentiles are the tops of half-millisecond bins. `wait` is the mean wait
    /// before a half-rate render (`wait` only), `held` the mean wait of a half-rate commit after
    /// its render; `commit` counts commits by refresh intervals since their frame callback, and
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
             p50={} p90={} max={} wait={} held={} commit <1:{},1-2:{},2+:{} callback \
             1:{},2:{},3:{},4+:{}",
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
    /// p50=… p90=… max=… callback_to_present p10=… p50=… p90=…`. `true` counts each surface's
    /// presented frames by vblanks since its last.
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
             callback_to_present p10={} p50={} p90={}",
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
        for present in [Present::Wait, Present::Hold, Present::Now] {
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
                Present::Now => assert!(render == 0.0 && commit == 0.0, "{render} {commit}"),
            }
        }
    }

    #[test]
    fn skyfall_present_names_the_mode_and_refuses_anything_else() {
        assert_eq!(Present::parse(None), Ok(Present::Wait));
        assert_eq!(Present::parse(Some("wait")), Ok(Present::Wait));
        assert_eq!(Present::parse(Some(" hold\n")), Ok(Present::Hold));
        assert_eq!(Present::parse(Some("now")), Ok(Present::Now));
        for bad in ["", "30", "HOLD", "fifo"] {
            let error = Present::parse(Some(bad)).expect_err(bad);
            assert!(error.contains("not wait, hold or now"), "{error}");
        }
        for present in [Present::Wait, Present::Hold, Present::Now] {
            assert_eq!(Present::parse(Some(present.name())), Ok(present));
        }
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
            line.contains(" wait=- held=2.0ms commit <1:0,1-2:2,2+:0 "),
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
}
