//! Colour: sRGB transfer functions, the luminance cap, and ordered dithering.
//!
//! Colours are `[f32; 3]` in one of two spaces, named by the function that takes them: sRGB
//! values in 0..=255 (gradient stops and dither input), or linear light in 0..=1 (fades, the
//! cap, and luminance).

/// The brightest a scene pixel may be, as Rec. 709 relative luminance of linear light.
pub const LUMA_CAP: f32 = 0.35;

/// A colour written as `0xRRGGBB`, as sRGB values in 0..=255.
pub const fn hex(rgb: u32) -> [f32; 3] {
    [
        ((rgb >> 16) & 0xff) as f32,
        ((rgb >> 8) & 0xff) as f32,
        (rgb & 0xff) as f32,
    ]
}

/// One sRGB channel in 0..=255 to linear light in 0..=1.
pub fn srgb_to_linear(value: f32) -> f32 {
    let v = (value / 255.0).clamp(0.0, 1.0);
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// One linear-light channel in 0..=1 to sRGB in 0..=255.
pub fn linear_to_srgb(value: f32) -> f32 {
    let v = value.clamp(0.0, 1.0);
    let encoded = if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    encoded * 255.0
}

pub fn to_linear(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(srgb_to_linear)
}

pub fn to_srgb(rgb: [f32; 3]) -> [f32; 3] {
    rgb.map(linear_to_srgb)
}

/// Rec. 709 relative luminance of a linear-light colour.
pub fn luminance(linear: [f32; 3]) -> f32 {
    0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
}

/// The mean and the peak Rec. 709 luminance of a little-endian ARGB8888 canvas, each in 0..=1,
/// from its sRGB-decoded pixels.
pub fn luma_stats(canvas: &[u8]) -> (f64, f64) {
    let decode: [f32; 256] = std::array::from_fn(|byte| srgb_to_linear(byte as f32));
    let (mut sum, mut peak, mut count) = (0.0f64, 0.0f32, 0usize);
    for pixel in canvas.chunks_exact(4) {
        let luma = luminance([
            decode[usize::from(pixel[2])],
            decode[usize::from(pixel[1])],
            decode[usize::from(pixel[0])],
        ]);
        sum += f64::from(luma);
        peak = peak.max(luma);
        count += 1;
    }
    if count == 0 {
        return (0.0, 0.0);
    }
    (sum / count as f64, f64::from(peak))
}

/// The same colour, scaled down in linear light so its luminance is at most `cap`. Hue and
/// saturation are kept; a colour already under the cap is returned unchanged.
pub fn cap_luminance(linear: [f32; 3], cap: f32) -> [f32; 3] {
    let luma = luminance(linear);
    if luma <= cap || luma <= 0.0 {
        return linear;
    }
    let k = cap / luma;
    linear.map(|channel| channel * k)
}

/// The 8x8 Bayer matrix, values 0..64.
const BAYER8: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

/// The dither threshold for a pixel, in [0, 1).
pub fn bayer_threshold(x: usize, y: usize) -> f32 {
    (f32::from(BAYER8[y & 7][x & 7]) + 0.5) / 64.0
}

/// One sRGB channel in 0..=255 rounded to a byte by ordered dither: the result is always the
/// value's floor or ceiling, so it is never more than one step from the source.
pub fn dither_channel(value: f32, threshold: f32) -> u8 {
    (value + threshold).floor().clamp(0.0, 255.0) as u8
}

/// An sRGB colour in 0..=255 as an opaque `0xAARRGGBB` pixel, dithered with `threshold`.
pub fn dither_pixel(rgb: [f32; 3], threshold: f32) -> u32 {
    0xff00_0000
        | u32::from(dither_channel(rgb[0], threshold)) << 16
        | u32::from(dither_channel(rgb[1], threshold)) << 8
        | u32::from(dither_channel(rgb[2], threshold))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_round_trips_every_byte() {
        for byte in 0..=255u8 {
            let back = linear_to_srgb(srgb_to_linear(f32::from(byte)));
            assert!((back - f32::from(byte)).abs() < 1e-3, "{byte} -> {back}");
        }
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(255.0) - 1.0).abs() < 1e-6);
        assert!((srgb_to_linear(188.0) - 0.5).abs() < 0.003);
    }

    #[test]
    fn the_cap_scales_bright_colours_down_to_it_and_leaves_dim_ones() {
        let white = [1.0, 1.0, 1.0];
        let capped = cap_luminance(white, 0.35);
        assert!((luminance(capped) - 0.35).abs() < 1e-6);
        assert!(capped.iter().all(|c| (c - 0.35).abs() < 1e-6));

        let orange = [0.9, 0.3, 0.05];
        let capped = cap_luminance(orange, 0.2);
        assert!((luminance(capped) - 0.2).abs() < 1e-6);
        let ratio = capped[0] / orange[0];
        assert!(
            capped
                .iter()
                .zip(orange)
                .all(|(c, o)| (c / o - ratio).abs() < 1e-5)
        );

        // Only just over the cap is still brought down to it.
        let grey = [0.3, 0.3, 0.3];
        let capped = cap_luminance(grey, 0.25);
        assert!((luminance(capped) - 0.25).abs() < 1e-6, "{capped:?}");

        let dim = [0.01, 0.02, 0.03];
        assert_eq!(cap_luminance(dim, 0.35), dim);
        assert_eq!(cap_luminance([0.0; 3], 0.35), [0.0; 3]);
    }

    #[test]
    fn dither_stays_within_one_step_of_the_source() {
        let mut seen_floor = false;
        let mut seen_ceil = false;
        for step in 0..=2550 {
            let value = step as f32 / 10.0;
            for y in 0..8 {
                for x in 0..8 {
                    let out = f32::from(dither_channel(value, bayer_threshold(x, y)));
                    assert!((out - value).abs() <= 1.0, "{value} -> {out}");
                    assert!(
                        out == value.floor() || out == value.ceil(),
                        "{value} -> {out}"
                    );
                    seen_floor |= out < value;
                    seen_ceil |= out > value;
                }
            }
        }
        assert!(
            seen_floor && seen_ceil,
            "the dither never varies its rounding"
        );
    }

    #[test]
    fn dither_averages_to_the_source_over_a_tile() {
        let value = 10.3;
        let sum: u32 = (0..64)
            .map(|i| u32::from(dither_channel(value, bayer_threshold(i % 8, i / 8))))
            .sum();
        assert!((sum as f32 / 64.0 - value).abs() < 1.0 / 64.0 + 1e-4);
    }

    #[test]
    fn luma_stats_read_argb8888_pixels() {
        // Blue, green, red, alpha: one white pixel, one black, one pure red.
        let canvas = [255, 255, 255, 255, 0, 0, 0, 255, 0, 0, 255, 255];
        let (mean, peak) = luma_stats(&canvas);
        assert!((peak - 1.0).abs() < 1e-6);
        assert!((mean - (1.0 + 0.2126) / 3.0).abs() < 1e-6, "{mean}");
        let (mean, peak) = luma_stats(&[0, 0, 255, 255]);
        assert!((mean - 0.2126).abs() < 1e-6 && (peak - 0.2126).abs() < 1e-6);
        assert_eq!(luma_stats(&[]), (0.0, 0.0));
    }

    #[test]
    fn bayer_thresholds_are_a_permutation() {
        let mut seen = [false; 64];
        for row in BAYER8 {
            for value in row {
                assert!(!seen[value as usize]);
                seen[value as usize] = true;
            }
        }
    }
}
