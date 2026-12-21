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
    /// The first frame callback, and the latest from any surface.
    first_callback: Option<Instant>,
    last_callback: Option<Instant>,
    tally: Tally,
}

/// The run's pacing so far, for the end line.
#[derive(Default)]
struct Tally {
    /// Frame callbacks, from every surface.
    frames: u64,
    /// Each surface's callback gaps, in refresh intervals: 1, 2, 3, 4 or more.
    presented: [u64; 4],
    half_secs: f64,
    latches: u32,
    unlatches: u32,
    /// Seconds from the first callback to the first drop to half rate.
    first_latch: Option<f64>,
    /// Half-rate waits, summed in seconds, and how many.
    waited: f64,
    waits: u64,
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
            first_callback: None,
            last_callback: None,
            tally: Tally::default(),
        }
    }

    /// A pacer that tells each change of rate on stderr.
    pub fn logging() -> Self {
        Self {
            log: true,
            ..Self::new()
        }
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

    /// A frame callback arrived at `now`, `gap` after the same surface's last one: returns the
    /// earliest time to start the next render.
    pub fn frame_callback(&mut self, now: Instant, gap: Option<Duration>) -> Instant {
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
            self.tally.presented[intervals - 1] += 1;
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
        if self.half {
            let wait = (LAND * self.interval - self.render).max(0.0);
            self.tally.waited += wait;
            self.tally.waits += 1;
            now + Duration::from_secs_f64(wait)
        } else {
            now
        }
    }

    /// A frame took `took` to render.
    pub fn rendered(&mut self, took: Duration) {
        let took = took.as_secs_f64();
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

    /// Drops to half rate and back, so far.
    pub fn flips(&self) -> (u32, u32) {
        (self.tally.latches, self.tally.unlatches)
    }

    /// Each surface's callback gaps so far, in refresh intervals: 1, 2, 3, 4 or more.
    pub fn presented(&self) -> [u64; 4] {
        self.tally.presented
    }

    /// The run's pacing at `now`, for its end: `skyfall pace end t=…s: frames=… half=…s (…%)
    /// latches=… unlatches=… first=…s interval=…ms (output|learnt) render=…ms wait=…ms
    /// presented 1:…,2:…,3:…,4+:…`.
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
        let wait = if self.tally.waits > 0 {
            format!("{:.1}ms", self.tally.waited / self.tally.waits as f64 * 1e3)
        } else {
            "-".to_owned()
        };
        let p = self.tally.presented;
        format!(
            "skyfall pace end t={t:.1}s: frames={} half={half:.0}s ({:.0}%) latches={} unlatches={} \
             first={first} interval={:.2}ms ({}) render={:.1}ms wait={wait} presented \
             1:{},2:{},3:{},4+:{}",
            self.tally.frames,
            100.0 * half / t.max(1e-9),
            self.tally.latches,
            self.tally.unlatches,
            self.interval * 1e3,
            self.source(),
            self.render * 1e3,
            p[0],
            p[1],
            p[2],
            p[3],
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
                let after = pacer.frame_callback(self.at(cb), gap);
                let begin = after.saturating_duration_since(self.base).as_secs_f64() * 1000.0;
                let render = self.renders.next(mean, sd);
                pacer.rendered(ms(render));
                let commit = begin.max(cb) + render;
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
        let at = pacer.frame_callback(now, Some(ms(32.0)));
        let wait = at.duration_since(now).as_secs_f64() * 1000.0;
        assert!((wait - 4.0).abs() < 0.3, "waits {wait} ms");
        // A render longer than one and a half intervals starts at once.
        let now = run(&mut pacer, now, 16.0, 30.0, 60);
        assert_eq!(pacer.frame_callback(now, Some(ms(32.0))), now);
        // At full rate there is no wait.
        let mut fresh = Pacer::new();
        assert_eq!(fresh.frame_callback(now, None), now);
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
        let p = pacer.presented();
        let g = seen.gaps;
        assert_eq!(p.iter().sum::<u64>(), u64::from(seen.frames) - 1);
        assert!(p[0].abs_diff(u64::from(g[0])) <= 1 && p[1].abs_diff(u64::from(g[1])) <= 1);
        let end = display.at(display.callback);
        let line = pacer.end_line(end);
        let want = format!("frames={} ", seen.frames);
        assert!(line.starts_with("skyfall pace end t="), "{line}");
        for part in [
            want.as_str(),
            "latches=1 unlatches=1 ",
            "(output)",
            "presented 1:",
        ] {
            assert!(line.contains(part), "{part} not in {line}");
        }
        assert!(Pacer::new().end_line(Instant::now()).contains("first=- "));
    }
}
