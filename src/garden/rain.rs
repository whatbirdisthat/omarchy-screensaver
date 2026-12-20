//! Rain: fine, dim streaks falling through the clearing, slanted by the wind across the view,
//! as many as the rain is heavy. Each drop's place follows from the time alone, so nothing is
//! kept between frames and a drop moves on smoothly rather than flickering.

use super::{
    pool::Pool,
    render::{self, Buffers, View},
    sky::Light,
    weather::Reading,
};
use crate::skyfall::{
    palette::cap_luma,
    vector::{End, line},
};

/// The most drops on screen, in the heaviest rain.
pub const MAX_DROPS: usize = 700;
/// Rain this heavy (mm an hour) or more draws every drop.
const HEAVY: f32 = 12.0;
/// Drops fall this fast, m/s, and are seen for this long, seconds: a streak's length.
const FALL: f32 = 7.0;
const EXPOSURE: f32 = 0.035;
/// Drops are this near and far, metres.
const NEAREST: f32 = 3.0;
const FARTHEST: f32 = 24.0;
/// Rain's streaks are never brighter than this, as luma.
const CEILING: f32 = 0.22;
/// A few drops falling close past the eye, at most, this near and far, metres; very dim.
pub const MAX_NEAR: usize = 24;
const NEAR_FROM: f32 = 0.6;
const NEAR_DIM: f32 = 0.45;

/// How many drops `rain_mm_h` shows.
pub fn drops(rain_mm_h: f32) -> usize {
    ((MAX_DROPS as f32 * share(rain_mm_h)).ceil() as usize).min(MAX_DROPS)
}

/// How many drops `rain_mm_h` shows close past the eye.
pub fn near_drops(rain_mm_h: f32) -> usize {
    ((MAX_NEAR as f32 * share(rain_mm_h)).ceil() as usize).min(MAX_NEAR)
}

/// How much of the heaviest rain's drops `rain_mm_h` shows.
fn share(rain_mm_h: f32) -> f32 {
    if rain_mm_h <= 0.02 {
        return 0.0;
    }
    (rain_mm_h / HEAVY).clamp(0.0, 1.0).powf(0.6)
}

fn hash(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Draws the rain on the `width` x `height` canvas, behind whatever is nearer than each drop.
pub fn draw(
    (canvas, pool): (&mut [u8], &Pool),
    (width, height): (usize, usize),
    buffers: &Buffers,
    view: &View,
    light: &Light,
    reading: &Reading,
    time: f64,
) {
    let far = drops(reading.rain_mm_h).min(MAX_DROPS);
    let count = far + near_drops(reading.rain_mm_h);
    if count == 0 {
        return;
    }
    let none = End {
        x: 0.0,
        y: 0.0,
        depth: 0.0,
        colour: [0.0; 3],
    };
    let mut streaks = [(none, none); MAX_DROPS + MAX_NEAR];
    // The wind across the view, m/s: drops drift with it as they fall.
    let [east, north] = reading.wind_from;
    let wind = reading.wind_kmh.max(0.0) / 3.6;
    let across = -(east * view.right[0] + north * view.right[2]) * wind;
    // Canvas pixels per metre at a metre off.
    let focal = view.focal * 2.0;
    let (w, h) = (width as f32, height as f32);
    let longest = h / 20.0;
    // Dim streaks a little lighter than the air they fall through.
    let base = light.haze_colour.map(|c| c * 1.35 + 10.0);
    for i in 0..count as u32 {
        // The far drops, then the few close past the eye, each its own.
        let close = i as usize >= far;
        let seed = if close {
            hash((i - far as u32).wrapping_mul(0x9e37_79b9) ^ 0x4e45_4152)
        } else {
            hash(i.wrapping_mul(0x9e37_79b9) ^ 0x5241_494e)
        };
        let near = unit(seed);
        let d = if close {
            NEAR_FROM + (NEAREST - NEAR_FROM) * near
        } else {
            NEAREST + (FARTHEST - NEAREST) * near * near
        };
        let fall = FALL * (0.85 + 0.3 * unit(hash(seed ^ 1)));
        // Screen speed, pixels a second, and the streak's span.
        let (vx, vy) = (across * focal / d, fall * focal / d);
        // Each drop wraps round a band taller than the canvas, so drops enter evenly.
        let span = h + vy * EXPOSURE + 2.0;
        let t = time as f32;
        let y = (unit(hash(seed ^ 2)) * span + vy * t).rem_euclid(span) - vy * EXPOSURE;
        let x = (unit(hash(seed ^ 3)) * w + vx * t).rem_euclid(w);
        // Fine streaks: the nearest are cut to a twentieth of the frame's height.
        let cut = (longest / (vy * EXPOSURE)).min(1.0);
        let (dx, dy) = (vx * EXPOSURE * cut, vy * EXPOSURE * cut);
        let shade = if close { NEAR_DIM } else { 1.0 - 0.55 * near };
        let colour = cap_luma(
            std::array::from_fn(|c| {
                light.haze_colour[c] + (base[c] - light.haze_colour[c]) * shade
            }),
            CEILING,
        );
        let end = |x: f32, y: f32| End {
            x,
            y,
            depth: d,
            colour,
        };
        streaks[i as usize] = (end(x, y), end(x + dx, y + dy));
    }
    // The streaks in order, a band of rows a share: the same pixels however shared.
    let (hw, depth, streaks) = (buffers.fb.width, &buffers.depth, &streaks[..count]);
    render::dealt(canvas, (width, height), pool, &|band| {
        let visible = |x: usize, y: usize, d: f32| {
            let i = (y / 2) * hw + x / 2;
            d <= depth.get(i).copied().unwrap_or(f32::INFINITY)
        };
        for &(a, b) in streaks {
            line(band, a, b, &visible);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(rain_mm_h: f32, wind_kmh: f32, time: f64, near_wall: bool) -> Vec<u8> {
        frame_on(rain_mm_h, wind_kmh, time, near_wall.then_some(0.5), 1)
    }

    /// As `frame`, drawn by `threads`.
    fn frame_on(
        rain_mm_h: f32,
        wind_kmh: f32,
        time: f64,
        wall: Option<f32>,
        threads: usize,
    ) -> Vec<u8> {
        use super::super::{camera::Pose, sky::light};
        let light = light(30.0, 0.0);
        let mut buffers = Buffers::new();
        buffers.fit(640, 360);
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        if let Some(depth) = wall {
            // A wall `depth` off across the left half hides every drop behind it: at half a
            // metre, nearer than any drop, all of them.
            for y in 0..h {
                buffers.depth[y * w..y * w + w / 2].fill(depth);
            }
        }
        let pose = Pose {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            yaw: 0.0,
            pitch: 0.0,
        };
        let view = View::new(&pose, w, h);
        let reading = Reading {
            rain_mm_h,
            wind_kmh,
            wind_from: [-1.0, 0.0],
            ..Reading::default()
        };
        let mut canvas = vec![0u8; 640 * 360 * 4];
        draw(
            (&mut canvas, &crate::garden::pool::Pool::new(threads)),
            (640, 360),
            &buffers,
            &view,
            &light,
            &reading,
            time,
        );
        canvas
    }

    fn lit(canvas: &[u8]) -> Vec<usize> {
        (0..canvas.len() / 4)
            .filter(|&i| canvas[i * 4..i * 4 + 3] != [0, 0, 0])
            .collect()
    }

    #[test]
    fn the_rain_is_the_same_on_any_number_of_threads() {
        for (time, wall) in [(5.0, false), (8.5, true)] {
            let one = frame_on(10.0, 30.0, time, wall.then_some(0.5), 1);
            assert!(
                lit(&one).len() > 1000,
                "only {} pixels of rain",
                lit(&one).len()
            );
            for threads in [2, 3, 4] {
                assert!(
                    frame_on(10.0, 30.0, time, wall.then_some(0.5), threads) == one,
                    "{threads} threads drew other rain"
                );
            }
        }
    }

    #[test]
    fn rain_is_fine_dim_streaks_hidden_behind_nearer_things() {
        use crate::skyfall::palette::luma_stats;
        assert!(lit(&frame(0.0, 0.0, 5.0, false)).is_empty());
        let heavy = frame(10.0, 0.0, 5.0, false);
        let drawn = lit(&heavy).len();
        // Sparse even in heavy rain: about a tenth of the frame's pixels touched, at most 15 %.
        assert!(
            (2_000..640 * 360 * 15 / 100).contains(&drawn),
            "{drawn} pixels"
        );
        // Dim: under a quarter of full brightness, whatever the constant says.
        let max = luma_stats(&heavy).max as f32;
        assert!(max <= 0.23, "rain max luma {max}");
        // Behind a near wall, nothing.
        let walled = frame(10.0, 0.0, 5.0, true);
        assert!(lit(&walled).iter().all(|&i| i % 640 >= 320 - 1));
    }

    #[test]
    fn a_few_dim_drops_fall_close_past_the_eye() {
        use crate::skyfall::palette::luma_stats;
        assert_eq!(near_drops(0.0), 0);
        assert!((1..=MAX_NEAR).contains(&near_drops(1.0)));
        assert_eq!(near_drops(20.0), MAX_NEAR);
        // Past a wall a metre off, only drops nearer than it show: the close ones, over any
        // of the time they take to cross the frame.
        let close: usize = (0..8)
            .map(|k| {
                let walled = frame_on(10.0, 0.0, 5.0 + f64::from(k) * 0.3, Some(1.0), 1);
                lit(&walled).iter().filter(|&&i| i % 640 < 300).count()
            })
            .sum();
        assert!(close > 50, "{close} pixels of close drops");
        let walled = frame_on(10.0, 0.0, 5.0, Some(1.0), 1);
        assert!(luma_stats(&walled).max as f32 <= CEILING + 1.5 / 255.0);
    }

    #[test]
    fn rain_slants_downwind_and_moves_smoothly() {
        // With the wind from the west (blowing east, rightward here) streaks lean right: the
        // lit pixels' column drifts the same way as their row, frame to frame and along each.
        let still = frame(10.0, 0.0, 5.0, false);
        let windy = frame(10.0, 45.0, 5.0, false);
        let lean = |canvas: &[u8]| {
            // Mean column of each lit pixel minus that of the one above it, where there is one.
            let on = |x: usize, y: usize| canvas[(y * 640 + x) * 4 + 1] != 0;
            let (mut sum, mut n) = (0i64, 0i64);
            for y in 1..360 {
                for x in 2..638 {
                    if on(x, y) && !on(x, y - 1) {
                        continue;
                    }
                    if on(x, y) {
                        n += 1;
                    }
                    if on(x, y) && on(x + 1, y - 1) && !on(x - 1, y - 1) {
                        sum -= 1;
                    }
                    if on(x, y) && on(x - 1, y - 1) && !on(x + 1, y - 1) {
                        sum += 1;
                    }
                }
            }
            sum as f32 / n.max(1) as f32
        };
        assert!(
            lean(&windy) > lean(&still) + 0.05,
            "{} {}",
            lean(&windy),
            lean(&still)
        );
        // A sixtieth of a second on, most streaks have moved only a little: no flicker.
        let (a, b) = (
            lit(&frame(4.0, 10.0, 5.0, false)),
            lit(&frame(4.0, 10.0, 5.0 + 1.0 / 60.0, false)),
        );
        let shared = a.iter().filter(|i| b.binary_search(i).is_ok()).count();
        assert!(
            shared * 3 > a.len(),
            "{shared} of {} pixels stayed lit",
            a.len()
        );
    }

    #[test]
    fn more_rain_draws_more_drops_up_to_a_limit() {
        assert_eq!(drops(0.0), 0);
        let (light, heavy) = (drops(1.0), drops(8.0));
        assert!(light > 50 && light < heavy, "light {light}, heavy {heavy}");
        assert_eq!(drops(40.0), MAX_DROPS);
    }
}
