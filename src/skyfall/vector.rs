//! Antialiased lines (Xiaolin Wu) drawn straight into a band of the ARGB8888 canvas, with a
//! depth test against the scenery, colour and depth varying along the line.

/// A line end on the full-resolution canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct End {
    pub x: f32,
    pub y: f32,
    /// Distance along the view, compared with the scenery's.
    pub depth: f32,
    /// Colour as sRGB values.
    pub colour: [f32; 3],
}

/// Where a line may draw: canvas rows `first_row..first_row + rows` of a `width`-pixel canvas,
/// held in `pixels` (whole rows, little-endian ARGB8888).
pub struct Band<'a> {
    pub pixels: &'a mut [u8],
    pub width: usize,
    pub first_row: usize,
    pub rows: usize,
}

/// Draws a Wu line from `a` to `b`. `visible(x, y, depth)` says whether the scenery at canvas
/// pixel (x, y) lets a line point at `depth` show.
pub fn line(band: &mut Band, a: End, b: End, visible: &impl Fn(usize, usize, f32) -> bool) {
    wu::<false>(band, a, b, visible);
}

/// Draws a Wu line from `a` to `b` that only lightens: each channel of each pixel it touches
/// moves towards the line's colour by its coverage only where that is brighter, so a streak
/// fading towards black fades into what is behind it, never darker than it.
pub fn streak(band: &mut Band, a: End, b: End, visible: &impl Fn(usize, usize, f32) -> bool) {
    wu::<true>(band, a, b, visible);
}

fn wu<const LIGHTEN: bool>(
    band: &mut Band,
    a: End,
    b: End,
    visible: &impl Fn(usize, usize, f32) -> bool,
) {
    let (mut a, mut b) = (a, b);
    let steep = (b.y - a.y).abs() > (b.x - a.x).abs();
    if steep {
        std::mem::swap(&mut a.x, &mut a.y);
        std::mem::swap(&mut b.x, &mut b.y);
    }
    if a.x > b.x {
        std::mem::swap(&mut a, &mut b);
    }
    let dx = b.x - a.x;
    if dx < 1e-6 {
        return;
    }
    let gradient = (b.y - a.y) / dx;
    // Canvas bounds in the major axis (x after the swap) and the minor one.
    let (major_limit, minor_lo, minor_hi) = if steep {
        ((band.first_row + band.rows) as f32, 0.0, band.width as f32)
    } else {
        (
            band.width as f32,
            band.first_row as f32,
            (band.first_row + band.rows) as f32,
        )
    };
    let lo = if steep { band.first_row as f32 } else { 0.0 };
    // Clip the major range to the band, and to where the minor coordinate stays inside it.
    let mut x0 = a.x.max(lo);
    let mut x1 = b.x.min(major_limit - 1.0);
    if gradient.abs() > 1e-9 {
        let at = |minor: f32| a.x + (minor - a.y) / gradient;
        // Each step plots rows floor(minor - 0.5) and the one after: the band's rows can be
        // reached from minor half a row past its end, and from a row before its start.
        let (m0, m1) = (at(minor_lo - 1.0), at(minor_hi + 0.5));
        let (m0, m1) = if m0 <= m1 { (m0, m1) } else { (m1, m0) };
        x0 = x0.max(m0);
        x1 = x1.min(m1);
    } else if a.y < minor_lo - 1.0 || a.y >= minor_hi + 0.5 {
        return;
    }
    if x1 < x0 {
        return;
    }
    let start = ceil(x0.max(0.0));
    let end = floor(x1);
    if end < start {
        return;
    }
    // Step along the major axis, adding per-step deltas rather than interpolating each pixel.
    // Each pixel's values come from its own position along the line, never from a running
    // sum, so a band that clips the line elsewhere draws exactly the same bytes.
    let inv_dx = 1.0 / dx;
    let run = Run {
        start,
        end,
        a_x: a.x,
        b_x: b.x,
        a_y: a.y,
        gradient,
        a_depth: a.depth,
        depth_step: (b.depth - a.depth) * inv_dx,
        a_colour: a.colour,
        colour_step: std::array::from_fn(|i| (b.colour[i] - a.colour[i]) * inv_dx),
    };
    if steep {
        run.steps::<true, LIGHTEN>(band, visible);
    } else {
        run.steps::<false, LIGHTEN>(band, visible);
    }
}

/// One clipped line, ready to step along its major axis.
struct Run {
    start: i64,
    end: i64,
    a_x: f32,
    b_x: f32,
    a_y: f32,
    gradient: f32,
    a_depth: f32,
    depth_step: f32,
    a_colour: [f32; 3],
    colour_step: [f32; 3],
}

impl Run {
    /// Steps the line; `STEEP` swaps the axes back, as its own copy of the loop.
    fn steps<const STEEP: bool, const LIGHTEN: bool>(
        self,
        band: &mut Band,
        visible: &impl Fn(usize, usize, f32) -> bool,
    ) {
        let Run {
            start,
            end,
            a_x,
            b_x,
            a_y,
            gradient,
            a_depth,
            depth_step,
            a_colour,
            colour_step,
        } = self;
        for major in start..=end {
            let at = major as f32;
            let along = at - a_x;
            let minor = a_y + gradient * along;
            let depth = a_depth + depth_step * along;
            let colour: [f32; 3] = std::array::from_fn(|i| a_colour[i] + colour_step[i] * along);
            // Ends fade by how much of the pixel the line reaches.
            let reach = if at < a_x + 0.5 {
                (at + 0.5 - a_x).clamp(0.0, 1.0)
            } else if at > b_x - 0.5 {
                (b_x - at + 0.5).clamp(0.0, 1.0)
            } else {
                1.0
            };
            // Blue, green, red as in memory, in whole steps, once for both pixels.
            let bgr = [colour[2], colour[1], colour[0]].map(|c| (c + 0.5).clamp(0.0, 255.0) as i32);
            let below = minor - 0.5;
            let whole = floor(below);
            let frac = below - whole as f32;
            for (offset, weight) in [(0i64, 1.0 - frac), (1, frac)] {
                let m = whole + offset;
                let (x, y) = if STEEP { (m, major) } else { (major, m) };
                plot::<LIGHTEN>(band, x, y, depth, bgr, weight * reach, visible);
            }
        }
    }
}

/// `x.floor()` as an integer without a libm call on CPUs lacking SSE4.1.
pub fn floor(x: f32) -> i64 {
    let truncated = x as i64;
    truncated - i64::from(x < truncated as f32)
}

/// `x.ceil()` as an integer, likewise.
pub fn ceil(x: f32) -> i64 {
    let truncated = x as i64;
    truncated + i64::from(x > truncated as f32)
}

#[inline(always)]
fn plot<const LIGHTEN: bool>(
    band: &mut Band,
    x: i64,
    y: i64,
    depth: f32,
    bgr: [i32; 3],
    cover: f32,
    visible: &impl Fn(usize, usize, f32) -> bool,
) {
    if cover <= 0.004 || x < 0 || y < band.first_row as i64 || x >= band.width as i64 {
        return;
    }
    let (x, y) = (x as usize, y as usize);
    if y >= band.first_row + band.rows || !visible(x, y, depth) {
        return;
    }
    let i = ((y - band.first_row) * band.width + x) * 4;
    let px = &mut band.pixels[i..i + 3];
    // Blend toward the line's colour by its coverage, in 1/256ths: the result always lies
    // between the old byte and the line's, so it needs no clamp.
    let a = (cover * 256.0) as i32;
    for (byte, c) in px.iter_mut().zip(bgr) {
        let v = i32::from(*byte);
        if LIGHTEN && c <= v {
            continue;
        }
        *byte = (v + (((c - v) * a + 128) >> 8)) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_streak_only_ever_lightens_what_is_behind_it() {
        let mut pixels = vec![0u8; 64 * 8 * 4];
        for px in pixels.chunks_exact_mut(4) {
            px.copy_from_slice(&[90, 60, 40, 255]);
        }
        let before = pixels.clone();
        // From a bright gold head to black: the dark end must leave the sky as it was.
        let end = |x: f32, colour: [f32; 3]| End {
            x,
            y: 4.0,
            depth: 1.0,
            colour,
        };
        let mut band = Band {
            pixels: &mut pixels,
            width: 64,
            first_row: 0,
            rows: 8,
        };
        streak(
            &mut band,
            end(2.0, [0.0, 0.0, 0.0]),
            end(60.0, [255.0, 200.0, 80.0]),
            &|_, _, _| true,
        );
        let mut lighter = 0;
        for (new, old) in pixels.iter().zip(&before) {
            assert!(new >= old, "{new} < {old}");
            lighter += usize::from(new > old);
        }
        assert!(lighter > 40, "{lighter}");
        // The plain line, by contrast, darkens towards its dark end.
        let mut plain = before.clone();
        let mut band = Band {
            pixels: &mut plain,
            width: 64,
            first_row: 0,
            rows: 8,
        };
        line(
            &mut band,
            end(2.0, [0.0, 0.0, 0.0]),
            end(60.0, [255.0, 200.0, 80.0]),
            &|_, _, _| true,
        );
        assert!(plain.iter().zip(&before).any(|(n, o)| n < o));
    }

    fn canvas(width: usize, rows: usize) -> Vec<u8> {
        vec![0u8; width * rows * 4]
    }

    fn green(width: usize, pixels: &[u8], x: usize, y: usize) -> u8 {
        pixels[(y * width + x) * 4 + 1]
    }

    fn end(x: f32, y: f32) -> End {
        End {
            x,
            y,
            depth: 1.0,
            colour: [0.0, 200.0, 0.0],
        }
    }

    #[test]
    fn floor_and_ceil_match_the_library() {
        for i in -400..400 {
            let x = i as f32 * 0.37 - 0.11;
            assert_eq!(floor(x), x.floor() as i64, "{x}");
            assert_eq!(ceil(x), x.ceil() as i64, "{x}");
        }
        for x in [-2.0f32, -1.0, 0.0, 1.0, 3.0, -0.0] {
            assert_eq!(floor(x), x.floor() as i64);
            assert_eq!(ceil(x), x.ceil() as i64);
        }
    }

    #[test]
    fn a_horizontal_line_on_a_pixel_row_is_solid() {
        let mut pixels = canvas(20, 10);
        let mut band = Band {
            pixels: &mut pixels,
            width: 20,
            first_row: 0,
            rows: 10,
        };
        line(&mut band, end(2.5, 4.5), end(15.5, 4.5), &|_, _, _| true);
        for x in 3..15 {
            assert_eq!(green(20, &pixels, x, 4), 200, "x={x}");
            assert_eq!(green(20, &pixels, x, 3), 0);
            assert_eq!(green(20, &pixels, x, 5), 0);
        }
    }

    #[test]
    fn a_line_between_rows_splits_its_coverage() {
        let mut pixels = canvas(20, 10);
        let mut band = Band {
            pixels: &mut pixels,
            width: 20,
            first_row: 0,
            rows: 10,
        };
        line(&mut band, end(2.5, 5.0), end(15.5, 5.0), &|_, _, _| true);
        for x in 3..15 {
            assert_eq!(green(20, &pixels, x, 4), 100, "x={x}");
            assert_eq!(green(20, &pixels, x, 5), 100, "x={x}");
        }
    }

    #[test]
    fn steep_lines_and_reversed_ends_draw_the_same() {
        let draw = |a: End, b: End| {
            let mut pixels = canvas(16, 16);
            let mut band = Band {
                pixels: &mut pixels,
                width: 16,
                first_row: 0,
                rows: 16,
            };
            line(&mut band, a, b, &|_, _, _| true);
            pixels
        };
        assert_eq!(
            draw(end(3.2, 1.0), end(7.7, 14.0)),
            draw(end(7.7, 14.0), end(3.2, 1.0))
        );
        let steep = draw(end(5.5, 1.5), end(5.5, 13.5));
        assert!((2..13).all(|y| green(16, &steep, 5, y) == 200));
    }

    #[test]
    fn a_band_only_draws_its_rows_and_bands_add_up_to_the_whole() {
        let (a, b) = (end(1.3, 0.7), end(30.2, 19.4));
        let mut whole = canvas(32, 20);
        let mut band = Band {
            pixels: &mut whole,
            width: 32,
            first_row: 0,
            rows: 20,
        };
        line(&mut band, a, b, &|_, _, _| true);
        let mut split = canvas(32, 20);
        let (top, bottom) = split.split_at_mut(32 * 7 * 4);
        for (pixels, first_row, rows) in [(top, 0, 7), (bottom, 7, 13)] {
            let mut band = Band {
                pixels,
                width: 32,
                first_row,
                rows,
            };
            line(&mut band, a, b, &|_, _, _| true);
        }
        assert_eq!(whole, split);
        assert!(whole.iter().any(|&v| v > 0));
    }

    #[test]
    fn any_split_into_bands_draws_the_same_bytes_as_one_band() {
        let (width, height) = (64usize, 48usize);
        let mut rng = crate::skyfall::noise::Rng::new(5);
        let lines: Vec<(End, End)> = (0..60)
            .map(|_| {
                let mut end = || End {
                    x: rng.range(-20.0, 84.0),
                    y: rng.range(-20.0, 68.0),
                    depth: 1.0,
                    colour: [
                        rng.range(0.0, 255.0),
                        rng.range(0.0, 255.0),
                        rng.range(0.0, 255.0),
                    ],
                };
                (end(), end())
            })
            .collect();
        let draw = |cuts: &[usize]| {
            let mut pixels = canvas(width, height);
            let mut rest = &mut pixels[..];
            let mut first_row = 0;
            for &cut in cuts.iter().chain([&height]) {
                let rows = cut - first_row;
                let (this, after) = std::mem::take(&mut rest).split_at_mut(rows * width * 4);
                rest = after;
                let mut band = Band {
                    pixels: this,
                    width,
                    first_row,
                    rows,
                };
                for &(a, b) in &lines {
                    line(&mut band, a, b, &|_, _, _| true);
                }
                first_row = cut;
            }
            pixels
        };
        let whole = draw(&[]);
        assert!(whole.iter().filter(|&&v| v > 0).count() > 500);
        for cuts in [
            vec![1],
            vec![17],
            vec![24],
            vec![7, 8, 9],
            vec![2, 13, 31, 46],
        ] {
            assert_eq!(draw(&cuts), whole, "cuts {cuts:?}");
        }
    }

    #[test]
    fn hidden_points_and_off_canvas_ends_draw_nothing_out_of_place() {
        let mut pixels = canvas(10, 10);
        let mut band = Band {
            pixels: &mut pixels,
            width: 10,
            first_row: 0,
            rows: 10,
        };
        line(&mut band, end(-50.0, 5.5), end(60.0, 5.5), &|x, _, _| x < 5);
        for x in 0..10 {
            assert_eq!(
                green(10, &pixels, x, 5),
                if x < 5 { 200 } else { 0 },
                "x={x}"
            );
        }
    }
}
