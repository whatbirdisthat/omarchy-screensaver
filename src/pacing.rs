//! Frame pacing for machines that cannot keep up. When rendering takes most of a refresh
//! interval, frames land on alternating one and two vblanks, an uneven judder. The pacer then
//! drops to an even half rate: after each frame callback it waits until just before the next
//! vblank to start rendering, so every frame shows exactly two vblanks after the last. It
//! steps back up once rendering has been comfortably fast for a while.

use std::time::{Duration, Instant};

/// Drop to half rate when renders average more than this share of a refresh interval...
const SLOW: f64 = 0.92;
/// ...for this many renders in a row.
const SLOW_RENDERS: u32 = 30;
/// Come back to full rate when renders average less than this share...
const FAST: f64 = 0.70;
/// ...for this many renders in a row.
const FAST_RENDERS: u32 = 120;
/// How early, before the vblank it is aiming past, a half-rate render starts.
const MARGIN: Duration = Duration::from_millis(2);
/// Smoothing for the render time and the refresh interval.
const SMOOTHING: f64 = 0.1;

pub struct Pacer {
    /// The display's refresh interval, in seconds, learnt from frame callbacks.
    interval: f64,
    /// Recent render time, in seconds, smoothed.
    render: f64,
    half: bool,
    /// Renders in a row on the far side of the threshold that would switch rate.
    streak: u32,
    last_callback: Option<Instant>,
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
            render: 0.0,
            half: false,
            streak: 0,
            last_callback: None,
        }
    }

    /// Whether frames are being presented at half the refresh rate.
    pub fn half_rate(&self) -> bool {
        self.half
    }

    /// A frame callback arrived at `now`: returns the earliest time to start the next render.
    pub fn frame_callback(&mut self, now: Instant) -> Instant {
        if let Some(last) = self.last_callback {
            let gap = now.duration_since(last).as_secs_f64();
            // At half rate callbacks come two intervals apart; long pauses teach nothing.
            let gap = if self.half { gap / 2.0 } else { gap };
            if gap > 0.004 && gap < self.interval * 1.5 {
                self.interval += (gap - self.interval) * SMOOTHING;
            }
        }
        self.last_callback = Some(now);
        if self.half {
            let wait = Duration::from_secs_f64(self.interval).saturating_sub(MARGIN);
            now + wait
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: f64) -> Duration {
        Duration::from_secs_f64(n / 1000.0)
    }

    /// Callbacks every `interval` ms, each render taking `render` ms, for `frames` frames.
    fn run(pacer: &mut Pacer, start: Instant, interval: f64, render: f64, frames: u32) -> Instant {
        let mut now = start;
        for _ in 0..frames {
            pacer.frame_callback(now);
            pacer.rendered(ms(render));
            now += ms(if pacer.half_rate() {
                interval * 2.0
            } else {
                interval
            });
        }
        now
    }

    #[test]
    fn slow_renders_drop_to_half_rate_and_fast_ones_come_back_with_hysteresis() {
        let mut pacer = Pacer::new();
        let start = Instant::now();
        // Comfortably fast: stays at full rate.
        let now = run(&mut pacer, start, 16.7, 9.0, 200);
        assert!(!pacer.half_rate());
        // A little over the interval: half rate after the streak, not before.
        let now = run(&mut pacer, now, 16.7, 18.0, 20);
        assert!(!pacer.half_rate(), "switched too soon");
        let now = run(&mut pacer, now, 16.7, 18.0, 60);
        assert!(pacer.half_rate());
        // Hovering between the thresholds keeps half rate: no flapping.
        let now = run(&mut pacer, now, 16.7, 13.5, 400);
        assert!(pacer.half_rate(), "flapped back at 13.5 ms");
        // Comfortably fast again, for long enough: full rate.
        run(&mut pacer, now, 16.7, 8.0, 200);
        assert!(!pacer.half_rate());
    }

    #[test]
    fn at_half_rate_a_render_starts_just_before_the_next_vblank() {
        let mut pacer = Pacer::new();
        let start = Instant::now();
        let now = run(&mut pacer, start, 16.0, 20.0, 120);
        assert!(pacer.half_rate());
        let at = pacer.frame_callback(now);
        let wait = at.duration_since(now).as_secs_f64() * 1000.0;
        // The interval was learnt as 16 ms; the render starts 2 ms before the next vblank.
        assert!((wait - 14.0).abs() < 0.3, "waits {wait} ms");
        // At full rate there is no wait.
        let mut fresh = Pacer::new();
        assert_eq!(fresh.frame_callback(now), now);
    }
}
