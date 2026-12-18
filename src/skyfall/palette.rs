//! Colour: sRGB transfer functions, luma and its cap, and ordered dithering.
//!
//! Colours are `[f32; 3]` in one of two spaces, named by the function that takes them: sRGB
//! values in 0..=255 (gradients, compositing, the cap and dither input), or linear light in
//! 0..=1 (fades).
//!
//! Brightness limits are in luma, Y': the Rec. 709 weights applied to the sRGB values / 255,
//! with no linearising. That is how meteor-background's figures are measured.

/// The brightest a steady scene pixel may be, in Y'.
pub const LUMA_CAP: f32 = 0.35;
const LUMA_WEIGHTS: [f32; 3] = [0.2126, 0.7152, 0.0722];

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

/// The luma Y' of an sRGB colour in 0..=255, in 0..=1.
pub fn luma(srgb: [f32; 3]) -> f32 {
    weighted(srgb) / 255.0
}

/// The Rec. 709 weighted sum of sRGB values: luma times 255.
fn weighted(srgb: [f32; 3]) -> f32 {
    LUMA_WEIGHTS[0] * srgb[0] + LUMA_WEIGHTS[1] * srgb[1] + LUMA_WEIGHTS[2] * srgb[2]
}

/// The same sRGB colour, scaled down so its luma is at most `cap`. The channels keep their
/// ratios; a colour already under the cap is returned unchanged.
pub fn cap_luma(srgb: [f32; 3], cap: f32) -> [f32; 3] {
    // Branchless, so the per-pixel loop that calls it can vectorise: under the cap the factor
    // is exactly 1. A NaN colour stays NaN, which the dither turns black.
    let y = weighted(srgb);
    let k = below(cap * 255.0 / above(y, 1e-6), 1.0);
    srgb.map(|channel| channel * k)
}

/// `value`, or `floor` when it is not above it: NaN gives `floor`. One `maxss` on x86, where
/// `f32::max` has to treat NaN in either operand and costs several instructions more.
#[inline(always)]
fn above(value: f32, floor: f32) -> f32 {
    if value > floor { value } else { floor }
}

/// `value`, or `ceiling` when it is not below it: NaN gives `ceiling`. One `minss` on x86.
#[inline(always)]
fn below(value: f32, ceiling: f32) -> f32 {
    if value < ceiling { value } else { ceiling }
}

/// A canvas's luma: the mean, the 99.99th percentile (`peak`) and the maximum, each in 0..=1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LumaStats {
    pub mean: f64,
    pub peak: f64,
    pub max: f64,
}

/// [`LumaStats`] of a little-endian ARGB8888 canvas.
pub fn luma_stats(canvas: &[u8]) -> LumaStats {
    // Y' * 255 * 10000 is an integer for byte channels, so the histogram is exact.
    const SCALE: u32 = 10_000;
    let weights = LUMA_WEIGHTS.map(|w| (w * SCALE as f32).round() as u32);
    let mut histogram = vec![0u32; 255 * SCALE as usize + 1];
    let mut sum = 0u64;
    let mut count = 0u64;
    for pixel in canvas.chunks_exact(4) {
        let y = weights[0] * u32::from(pixel[2])
            + weights[1] * u32::from(pixel[1])
            + weights[2] * u32::from(pixel[0]);
        histogram[y as usize] += 1;
        sum += u64::from(y);
        count += 1;
    }
    if count == 0 {
        return LumaStats {
            mean: 0.0,
            peak: 0.0,
            max: 0.0,
        };
    }
    let full = f64::from(255 * SCALE);
    // The smallest value at or above which only 0.01% of pixels lie.
    let allowed_above = count / 10_000;
    let mut above = 0u64;
    let mut peak = 0;
    let mut max = None;
    for (y, &n) in histogram.iter().enumerate().rev() {
        if n == 0 {
            continue;
        }
        max.get_or_insert(y);
        above += u64::from(n);
        peak = y;
        if above > allowed_above {
            break;
        }
    }
    LumaStats {
        mean: sum as f64 / count as f64 / full,
        peak: peak as f64 / full,
        max: max.unwrap_or(0) as f64 / full,
    }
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
    // Rounding y + 2^23 leaves round(y) in the low mantissa bits, and round(v + t - 0.5) is
    // floor(v + t) but for exact halves, which may round up: still the floor or the ceiling.
    // This avoids a libm floor on CPUs without SSE4.1 and the branches of a saturating cast.
    // The floor first sends NaN to 0: a broken value shows black, never white. Not clamp,
    // which would pass NaN through, nor f32::max, whose NaN handling was a tenth of a frame.
    let y = above(below(above(value, 0.0), 255.0) + threshold - 0.5, 0.0);
    ((y + 8_388_608.0).to_bits() & 0xff) as u8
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
        let white = [255.0; 3];
        assert!((luma(white) - 1.0).abs() < 1e-6);
        let capped = cap_luma(white, 0.35);
        assert!((luma(capped) - 0.35).abs() < 1e-6);
        assert!(capped.iter().all(|c| (c - 0.35 * 255.0).abs() < 1e-3));

        let orange = [230.0, 76.0, 13.0];
        let capped = cap_luma(orange, 0.2);
        assert!((luma(capped) - 0.2).abs() < 1e-6);
        let ratio = capped[0] / orange[0];
        assert!(
            capped
                .iter()
                .zip(orange)
                .all(|(c, o)| (c / o - ratio).abs() < 1e-5)
        );

        // Only just over the cap is still brought down to it.
        let grey = [77.0; 3];
        let capped = cap_luma(grey, 0.25);
        assert!((luma(capped) - 0.25).abs() < 1e-6, "{capped:?}");

        let dim = [3.0, 5.0, 8.0];
        assert_eq!(cap_luma(dim, 0.35), dim);
        assert_eq!(cap_luma([0.0; 3], 0.35), [0.0; 3]);
        // Y' is not linear luminance: sRGB 128 grey is about 50% Y' but 22% luminance.
        assert!((luma([128.0; 3]) - 0.502).abs() < 1e-3);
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
    fn dither_sends_nan_and_out_of_range_values_to_the_ends() {
        assert_eq!(dither_channel(f32::NAN, 0.99), 0);
        assert_eq!(dither_channel(-40.0, 0.99), 0);
        assert_eq!(dither_channel(900.0, 0.99), 255);
        assert_eq!(dither_channel(f32::INFINITY, bayer_threshold(0, 0)), 255);
        assert_eq!(dither_pixel([f32::NAN; 3], 0.5), 0xff00_0000);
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
        let stats = luma_stats(&canvas);
        assert!((stats.max - 1.0).abs() < 1e-9);
        assert!(
            (stats.mean - (1.0 + 0.2126) / 3.0).abs() < 1e-9,
            "{stats:?}"
        );
        let stats = luma_stats(&[0, 0, 255, 255]);
        assert!((stats.mean - 0.2126).abs() < 1e-9 && (stats.peak - 0.2126).abs() < 1e-9);
        // Mid grey is 128/255 in Y', with no linearising.
        let stats = luma_stats(&[128, 128, 128, 255]);
        assert!((stats.mean - 128.0 / 255.0).abs() < 1e-9, "{stats:?}");
        let zero = luma_stats(&[]);
        assert_eq!((zero.mean, zero.peak, zero.max), (0.0, 0.0, 0.0));
    }

    #[test]
    fn the_peak_ignores_the_brightest_hundredth_of_a_percent() {
        // 10,001 pixels allow one above the 99.99th percentile: the white one, not the grey.
        let mut canvas = vec![0u8; 10_001 * 4];
        canvas[..4].copy_from_slice(&[255, 255, 255, 255]);
        canvas[4..8].copy_from_slice(&[128, 128, 128, 255]);
        let stats = luma_stats(&canvas);
        assert!((stats.max - 1.0).abs() < 1e-9);
        assert!((stats.peak - 128.0 / 255.0).abs() < 1e-9, "{stats:?}");
        // With only the white pixel left, the peak skips it.
        canvas[4..8].fill(0);
        assert_eq!(luma_stats(&canvas).peak, 0.0);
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
