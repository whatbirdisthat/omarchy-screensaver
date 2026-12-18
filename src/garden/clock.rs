//! The garden's clock, drawn in Wu lines with no font: a 24-hour seven-segment readout, or a
//! small analog face with hour and minute hands. Small, dim, in the corner the settings name.

use std::f32::consts::TAU;

use super::config::{Clock, ClockSize, ClockStyle, Corner};
use crate::skyfall::vector::{Band, End, line};

/// Segments a..g of a seven-segment digit, as ends on a 0..1 by 0..2 cell (y down).
const SEGMENTS: [[(f32, f32); 2]; 7] = [
    [(0.0, 0.0), (1.0, 0.0)], // a: top
    [(1.0, 0.0), (1.0, 1.0)], // b: top right
    [(1.0, 1.0), (1.0, 2.0)], // c: bottom right
    [(0.0, 2.0), (1.0, 2.0)], // d: bottom
    [(0.0, 1.0), (0.0, 2.0)], // e: bottom left
    [(0.0, 0.0), (0.0, 1.0)], // f: top left
    [(0.0, 1.0), (1.0, 1.0)], // g: middle
];

/// Which segments each digit lights, a..g as bits 0..6.
pub const DIGITS: [u8; 10] = [
    0b011_1111, // 0
    0b000_0110, // 1
    0b101_1011, // 2
    0b100_1111, // 3
    0b110_0110, // 4
    0b110_1101, // 5
    0b111_1101, // 6
    0b000_0111, // 7
    0b111_1111, // 8
    0b110_1111, // 9
];

/// The clock's height in canvas pixels on a `height`-pixel canvas.
pub fn pixel_height(size: ClockSize, height: usize) -> f32 {
    let h = height as f32;
    match size {
        ClockSize::Small => (h * 0.026).max(12.0),
        ClockSize::Medium => (h * 0.042).max(18.0),
        ClockSize::Large => (h * 0.07).max(28.0),
        ClockSize::Pixels(px) => px as f32,
    }
}

/// The clock's box: left, top, width and height in canvas pixels.
pub fn frame(clock: &Clock, width: usize, height: usize) -> (f32, f32, f32, f32) {
    let h = pixel_height(clock.size, height);
    let w = match clock.style {
        // Four digits half as wide as tall, gaps, and the colon.
        ClockStyle::Digital => h * (4.0 * 0.5 + 3.0 * 0.22 + 0.3),
        ClockStyle::Analog => h,
    };
    let margin = (height as f32 * 0.03).max(8.0);
    let (w_px, h_px) = (width as f32, height as f32);
    let left = match clock.position {
        Corner::TopLeft | Corner::BottomLeft => margin,
        Corner::TopRight | Corner::BottomRight => w_px - margin - w,
    };
    let top = match clock.position {
        Corner::TopLeft | Corner::TopRight => margin,
        Corner::BottomLeft | Corner::BottomRight => h_px - margin - h,
    };
    (left, top, w, h)
}

fn stroke(band: &mut Band, a: (f32, f32), b: (f32, f32), colour: [f32; 3], weight: u32) {
    let end = |(x, y): (f32, f32)| End {
        x,
        y,
        depth: 0.0,
        colour,
    };
    let always = |_: usize, _: usize, _: f32| true;
    // A heavier stroke is parallel lines a pixel apart, across the line.
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len = dx.hypot(dy).max(1e-6);
    let (nx, ny) = (-dy / len, dx / len);
    for k in 0..weight {
        let off = k as f32 - (weight - 1) as f32 / 2.0;
        line(
            band,
            end((a.0 + nx * off, a.1 + ny * off)),
            end((b.0 + nx * off, b.1 + ny * off)),
            &always,
        );
    }
}

/// Draws the clock showing `hour`:`minute` (and `second`, for the analog face's minute hand
/// to creep) onto the whole canvas held in `band`.
pub fn draw(band: &mut Band, clock: &Clock, hour: u32, minute: u32, second: f32, colour: [f32; 3]) {
    let total_rows = band.first_row + band.rows;
    let (left, top, w, h) = frame(clock, band.width, total_rows);
    let weight = if h >= 40.0 { 2 } else { 1 };
    match clock.style {
        ClockStyle::Digital => {
            let digit_w = h * 0.5;
            let gap = h * 0.22;
            let scale = h / 2.0;
            let digits = [hour / 10, hour % 10, minute / 10, minute % 10];
            let mut x = left;
            for (k, d) in digits.into_iter().enumerate() {
                if k == 2 {
                    // The colon: two short ticks.
                    let cx = x + h * 0.15 - gap / 2.0;
                    for cy in [top + h * 0.33, top + h * 0.67] {
                        stroke(band, (cx, cy - 0.8), (cx, cy + 0.8), colour, weight);
                    }
                    x += h * 0.3;
                }
                let bits = DIGITS[d as usize % 10];
                // Segment ends are pulled in a little so segments don't touch at the corners.
                let inset = 0.08;
                for (s, seg) in SEGMENTS.iter().enumerate() {
                    if bits & (1 << s) == 0 {
                        continue;
                    }
                    let [(x0, y0), (x1, y1)] = *seg;
                    let (ix, iy) = (
                        if x0 == x1 { 0.0 } else { inset },
                        if y0 == y1 { 0.0 } else { inset },
                    );
                    stroke(
                        band,
                        (x + (x0 + ix) * digit_w, top + (y0 + iy) * scale),
                        (x + (x1 - ix) * digit_w, top + (y1 - iy) * scale),
                        colour,
                        weight,
                    );
                }
                x += digit_w + gap;
            }
            let _ = w;
        }
        ClockStyle::Analog => {
            let r = h / 2.0;
            let (cx, cy) = (left + r, top + r);
            let at = |angle: f32, radius: f32| {
                // Clock angles: 0 at twelve, clockwise; y is down.
                (cx + radius * angle.sin(), cy - radius * angle.cos())
            };
            const RIM: usize = 48;
            for k in 0..RIM {
                let (a, b) = (
                    k as f32 / RIM as f32 * TAU,
                    (k + 1) as f32 / RIM as f32 * TAU,
                );
                stroke(band, at(a, r), at(b, r), colour, 1);
            }
            for k in 0..12 {
                let a = k as f32 / 12.0 * TAU;
                let inner = if k % 3 == 0 { 0.78 } else { 0.86 };
                stroke(band, at(a, r * inner), at(a, r * 0.95), colour, 1);
            }
            let minutes = minute as f32 + second / 60.0;
            let hours = (hour % 12) as f32 + minutes / 60.0;
            stroke(
                band,
                (cx, cy),
                at(hours / 12.0 * TAU, r * 0.5),
                colour,
                weight + 1,
            );
            stroke(
                band,
                (cx, cy),
                at(minutes / 60.0 * TAU, r * 0.8),
                colour,
                weight,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canvas_with(clock: &Clock, hour: u32, minute: u32) -> (Vec<u8>, usize, usize) {
        let (w, h) = (640, 360);
        let mut pixels = vec![0u8; w * h * 4];
        let mut band = Band {
            pixels: &mut pixels,
            width: w,
            first_row: 0,
            rows: h,
        };
        draw(&mut band, clock, hour, minute, 0.0, [200.0, 200.0, 200.0]);
        (pixels, w, h)
    }

    fn lit(pixels: &[u8]) -> Vec<(usize, usize)> {
        pixels
            .chunks_exact(4)
            .enumerate()
            .filter(|(_, p)| p[0] > 40)
            .map(|(i, _)| (i % 640, i / 640))
            .collect()
    }

    #[test]
    fn draws_in_its_corner() {
        for position in [
            Corner::TopRight,
            Corner::TopLeft,
            Corner::BottomRight,
            Corner::BottomLeft,
        ] {
            for style in [ClockStyle::Digital, ClockStyle::Analog] {
                let clock = Clock {
                    style,
                    position,
                    size: ClockSize::Small,
                };
                let (pixels, w, h) = canvas_with(&clock, 18, 47);
                let points = lit(&pixels);
                assert!(!points.is_empty(), "{clock:?}");
                let right = matches!(position, Corner::TopRight | Corner::BottomRight);
                let bottom = matches!(position, Corner::BottomRight | Corner::BottomLeft);
                for (x, y) in points {
                    assert_eq!(x > w / 2, right, "{clock:?} {x}");
                    assert_eq!(y > h / 2, bottom, "{clock:?} {y}");
                }
            }
        }
    }

    #[test]
    fn each_digit_lights_its_own_segments() {
        // Digits are told apart by what they draw: every pair differs.
        let clock = Clock {
            style: ClockStyle::Digital,
            position: Corner::TopLeft,
            size: ClockSize::Pixels(60),
        };
        let mut seen = Vec::new();
        for d in 0..10 {
            let (pixels, _, _) = canvas_with(&clock, d, 0);
            // Only the second digit's box: it is the hour's units.
            let (left, top, _, h) = frame(&clock, 640, 360);
            let x0 = (left + h * 0.5 + h * 0.22 - 2.0) as usize;
            let x1 = (left + 2.0 * h * 0.5 + h * 0.22 + 2.0) as usize;
            let region: Vec<bool> = (top as usize..(top + h) as usize + 2)
                .flat_map(|y| (x0..x1).map(move |x| (x, y)))
                .map(|(x, y)| pixels[(y * 640 + x) * 4] > 40)
                .collect();
            assert!(region.iter().any(|&p| p), "digit {d} drew nothing");
            assert!(!seen.contains(&region), "digit {d} looks like another");
            seen.push(region);
        }
        // Eight lights every segment, one only two.
        assert_eq!(DIGITS[8].count_ones(), 7);
        assert_eq!(DIGITS[1].count_ones(), 2);
    }

    #[test]
    fn the_analog_hands_point_at_the_time() {
        let clock = Clock {
            style: ClockStyle::Analog,
            position: Corner::TopLeft,
            size: ClockSize::Pixels(120),
        };
        let (left, top, _, h) = frame(&clock, 640, 360);
        let (cx, cy) = (left + h / 2.0, top + h / 2.0);
        // At 3:00 the hour hand points right, the minute hand up.
        let (pixels, _, _) = canvas_with(&clock, 3, 0);
        let px = |x: f32, y: f32| pixels[(y as usize * 640 + x as usize) * 4] > 40;
        assert!(px(cx + h * 0.2, cy), "hour hand");
        // The hour hand is the short one: nothing between its tip and the three o'clock tick.
        assert!(!px(cx + h * 0.32, cy), "hour hand too long");
        assert!(px(cx, cy - h * 0.36), "minute hand reaches");
        assert!(px(cx, cy - h * 0.3), "minute hand");
        assert!(!px(cx - h * 0.3, cy), "nothing pointing left");
        assert!(!px(cx, cy + h * 0.3), "nothing pointing down");
    }

    #[test]
    fn sizes_scale_with_the_canvas_or_take_pixels() {
        assert!((pixel_height(ClockSize::Small, 1080) - 28.08).abs() < 0.01);
        assert!(pixel_height(ClockSize::Large, 1080) > pixel_height(ClockSize::Medium, 1080));
        assert_eq!(pixel_height(ClockSize::Pixels(77), 1080), 77.0);
    }
}
