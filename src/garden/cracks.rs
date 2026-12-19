//! The cracked earth drawn: every crack a few crisp full-resolution lines, nothing smeared.
//! A dark line is the crack's shadowed wall, as wide as the crack, so a run is widest in its
//! middle and a hairline at its ends; beside it, on the side facing the key light (the moon at
//! night, the low sun), a one-pixel line is the lit lip of the far wall; and down the middle
//! a one-pixel teal line is the glow deep inside, with the network's pulse travelling through
//! it. On a moonless night the glow is most of what shows; by day the dark lines and lit lips.
//!
//! The cracks are drawn over the doubled frame, behind whatever stands nearer, thinner and
//! fainter with distance until they are gone into the dark ground before they would crowd
//! into a blur, and veiled as the fog veils the ground under them. Nothing allocates per
//! frame: the list of pieces in view is kept between frames.

use super::{
    fog::Fog,
    lights,
    mycelium::{self, Mycelium, Thread},
    pool::Pool,
    render::{self, Buffers, LINE_CEILING, NEAR, View},
    sky::Light,
};
use crate::skyfall::{palette::cap_luma, vector::Band};

/// The teal light deep in a crack, at its full strength.
pub(super) const GLOW: [f32; 3] = [46.0, 160.0, 148.0];
/// How much of the ground's light a crack's shadowed wall takes away, at its widest.
const DARK: f32 = 0.85;
/// How much of the key light the lit lip takes, and how much of the glow from below.
const LIT: f32 = 1.3;
const SPILL: f32 = 0.12;
/// A crack's half-width at its widest on a canvas 1080 rows high, pixels, within NEAR_WIDTH
/// metres; it narrows with distance beyond. Every width scales with the canvas's height, so a
/// crack is as wide a share of the frame on any screen.
const MOST_WIDTH: f32 = 1.6;
const NEAR_WIDTH: f32 = 3.5;
/// How dark the shadowed walls are by day, of the night's: the dark lines and lips stay, the
/// glow goes with the dark.
const DAY_DARK: f32 = 0.85;

/// One straight piece of crack on the canvas, for this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Piece {
    /// Its ends on the canvas, and their depths.
    a: [f32; 2],
    b: [f32; 2],
    z: [f32; 2],
    /// The crack's half-width on the canvas at each end, pixels.
    r: [f32; 2],
    /// The unit vector across it on the canvas toward its lit lip.
    lit: [f32; 2],
    /// How much shows at each end, fading with distance; the glow at each end, with the pulse;
    /// and the key light on the lip.
    fade: [f32; 2],
    glow: [f32; 2],
    key: [f32; 2],
}

pub struct Cracks {
    pieces: Vec<Piece>,
    /// The key light's colour on a lit lip this frame, and how dark a shadowed wall is.
    key: [f32; 3],
    dark: f32,
    /// The canvas's height against 1080 rows: what every width scales by.
    scale: f32,
}

impl Cracks {
    pub fn new(net: &Mycelium) -> Self {
        Self {
            pieces: Vec::with_capacity(net.threads.len()),
            key: [0.0; 3],
            dark: 0.0,
            scale: 1.0,
        }
    }

    /// The pieces in view this frame, on the canvas (twice the buffer's resolution).
    pub fn prepare(&mut self, view: &View, light: &Light, net: &Mycelium, time: f64) {
        self.pieces.clear();
        let emit = lights::share(light.altitude);
        let time = time.rem_euclid(10_000.0) as f32;
        // The key light: the sun or the moon over the ground, by how strong its direct light
        // is. Without one the lips are lit only faintly, by the glow.
        let direct = luma(light.direct) * 255.0;
        let keyed = smoothstep(4.0, 12.0, direct);
        self.key = light.direct.map(|c| c * LIT * keyed);
        self.dark = DARK * (DAY_DARK + (1.0 - DAY_DARK) * emit);
        self.scale = 4.0 * view.centre_y / 1080.0;
        let toward = {
            let (x, z) = (light.towards_sun[0], light.towards_sun[2]);
            let l = x.hypot(z).max(1e-4);
            [x / l, z / l]
        };
        for row in net.around(view.eye[0], view.eye[2], mycelium::REACH) {
            for thread in row {
                let Some(ends) = Mycelium::near(view, thread) else {
                    continue;
                };
                let light = (emit, time, toward);
                if let Some(piece) = piece(view, thread, ends, light, self.scale) {
                    self.pieces.push(piece);
                }
            }
        }
    }

    /// The cracks over the canvas: the shadowed walls, the glow, the lit lips.
    pub fn draw(
        &self,
        canvas: &mut [u8],
        size: (usize, usize),
        (buffers, fog): (&Buffers, &Fog),
        pool: &Pool,
    ) {
        if self.pieces.is_empty() {
            return;
        }
        let (key, dark, thin) = (self.key, self.dark, 0.5 * self.scale);
        render::dealt(canvas, size, pool, &|band| {
            let (hw, depth) = (buffers.fb.width, &buffers.depth);
            let visible = |x: usize, y: usize, d: f32| {
                let i = (y / 2) * hw + x / 2;
                d <= depth.get(i).copied().unwrap_or(f32::INFINITY) * 1.03 + 0.06
            };
            let veil = |x: usize, y: usize| fog.keep(x / 2, y / 2);
            for p in &self.pieces {
                draw_piece(band, p, (key, dark, thin), (&visible, &veil));
            }
        });
    }

    /// How many crack pieces are in view this frame.
    pub fn in_view(&self) -> usize {
        self.pieces.len()
    }
}

/// `thread` as a piece on the canvas from its camera-frame ends, or nothing if it is behind
/// the eye, off the frame or too far to show.
fn piece(
    view: &View,
    thread: &Thread,
    (mut ca, mut cb): ([f32; 3], [f32; 3]),
    (emit, time, toward): (f32, f32, [f32; 2]),
    scale: f32,
) -> Option<Piece> {
    let (mut sa, mut sb) = (thread.s[0], thread.s[1]);
    let (mut wa, mut wb) = (thread.w[0], thread.w[1]);
    if ca[2] < NEAR || cb[2] < NEAR {
        let t = (NEAR - ca[2]) / (cb[2] - ca[2]);
        let cut: [f32; 3] = std::array::from_fn(|i| ca[i] + (cb[i] - ca[i]) * t);
        let (s, w) = (sa + (sb - sa) * t, wa + (wb - wa) * t);
        if ca[2] < NEAR {
            (ca, sa, wa) = (cut, s, w);
        } else {
            (cb, sb, wb) = (cut, s, w);
        }
    }
    let fade = |c: [f32; 3]| {
        ((mycelium::REACH - c[2]) / (mycelium::REACH - mycelium::FULL)).clamp(0.0, 1.0)
    };
    let (fa, fb) = (fade(ca), fade(cb));
    if fa.max(fb) <= 0.0 {
        return None;
    }
    let on_canvas = |c: [f32; 3]| {
        let (x, y) = view.screen(c);
        [2.0 * x, 2.0 * y]
    };
    let (a, b) = (on_canvas(ca), on_canvas(cb));
    let (frame, rows) = (4.0 * view.centre_x, 4.0 * view.centre_y);
    let margin = 2.0 * MOST_WIDTH * scale + 2.0;
    if a[0].max(b[0]) < -margin
        || a[0].min(b[0]) > frame + margin
        || a[1].max(b[1]) < -margin
        || a[1].min(b[1]) > rows + margin
    {
        return None;
    }
    // Across the crack on the canvas, and which way across is its lit lip: the far wall from
    // the key light faces it, so the lip on the side away from the light is lit.
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l = dx.hypot(dy);
    let left = if l > 1e-4 {
        [dy / l, -dx / l]
    } else {
        [0.0, -1.0]
    };
    let (wx, wz) = (thread.b[0] - thread.a[0], thread.b[2] - thread.a[2]);
    let lw = wx.hypot(wz).max(1e-6);
    let n = [-wz / lw, wx / lw];
    let mid = [
        0.5 * (thread.a[0] + thread.b[0]),
        thread.a[1].max(thread.b[1]),
        0.5 * (thread.a[2] + thread.b[2]),
    ];
    let over = |c: [f32; 3]| {
        let c = view.camera(c);
        on_canvas([c[0], c[1], c[2].max(NEAR)])
    };
    let (m, e) = (
        over(mid),
        over([mid[0] + 0.05 * n[0], mid[1], mid[2] + 0.05 * n[1]]),
    );
    let plus_left = (e[0] - m[0]) * left[0] + (e[1] - m[1]) * left[1] >= 0.0;
    let plus_lit = n[0] * toward[0] + n[1] * toward[1] < 0.0;
    let lit = if plus_lit == plus_left {
        left
    } else {
        [-left[0], -left[1]]
    };
    let width = |w: f32, c: [f32; 3]| {
        MOST_WIDTH * (w / mycelium::WIDTH.1) * (NEAR_WIDTH / c[2].max(NEAR_WIDTH))
    };
    Some(Piece {
        a,
        b,
        z: [ca[2], cb[2]],
        r: [scale * width(wa, ca), scale * width(wb, cb)],
        lit,
        fade: [fa, fb],
        glow: [
            emit * Mycelium::pulse(sa, thread.phase, time) * fa,
            emit * Mycelium::pulse(sb, thread.phase, time) * fb,
        ],
        key: [fa, fb],
    })
}

/// One piece into one band of canvas rows: its shadowed wall, its glow and its lip, all three
/// anti-aliased lines walked together, a step along the piece at a time. The wall is as wide
/// as the crack, a little to the side away from the lip; the glow, down the middle, and the
/// lip, just beyond the wall on the lit side, are a pixel wide. Narrower than a pixel, a line
/// covers its pixels only in part: a hairline. A piece's ends cover half, so pieces joined end
/// to end paint their joint once. Hidden where the scenery stands nearer, and veiled by the
/// fog.
fn draw_piece(
    band: &mut Band,
    p: &Piece,
    (key, dark, thin): ([f32; 3], f32, f32),
    (visible, veil): (
        &impl Fn(usize, usize, f32) -> bool,
        &impl Fn(usize, usize) -> f32,
    ),
) {
    let widest = p.r[0].max(p.r[1]);
    let (top, bottom) = (band.first_row as f32, (band.first_row + band.rows) as f32);
    if p.a[1].max(p.b[1]) + widest + 3.0 < top || p.a[1].min(p.b[1]) - widest - 3.0 > bottom {
        return;
    }
    if dark * p.fade[0].max(p.fade[1]) < 0.01 {
        return;
    }
    // What adds less than about half a level is left out.
    let glows = GLOW[1] * p.glow[0].max(p.glow[1]) > 0.5;
    let brightest = key.iter().fold(0.0f32, |m, &c| m.max(c));
    // The lip shows only under a key light: on a moonless night the glow is what shows.
    let lips = brightest * p.key[0].max(p.key[1]) > 0.5;
    let lerp2 = |v: [f32; 2], t: f32| v[0] + (v[1] - v[0]) * t;
    let (dx, dy) = (p.b[0] - p.a[0], p.b[1] - p.a[1]);
    let steep = dy.abs() > dx.abs();
    let major_run = dx.abs().max(dy.abs());
    let steps = major_run.ceil().max(1.0) as usize;
    // Across the piece, a distance stretches along the minor axis by how slanted it is; and
    // which way along the minor axis is the lit side.
    let slant = if major_run > 1e-4 {
        dx.hypot(dy) / major_run
    } else {
        1.0
    };
    let side = if steep { p.lit[0] } else { p.lit[1] };
    let side = if side < 0.0 { -slant } else { slant };
    // Only the steps that reach the band's rows.
    let reach = (widest + 2.0) * slant + 1.0;
    let (first, last) = if dy.abs() > 1e-6 {
        let (t0, t1) = ((top - reach - p.a[1]) / dy, (bottom + reach - p.a[1]) / dy);
        let (lo, hi) = (t0.min(t1), t0.max(t1));
        (
            (lo * steps as f32).floor().max(0.0) as usize,
            ((hi * steps as f32).ceil().max(0.0) as usize).min(steps),
        )
    } else {
        (0, steps)
    };
    let width = band.width as f32;
    // The glow and the lip: a pixel wide on a canvas 1080 rows high.
    let thin = thin * slant;
    for k in first..=last {
        let t = k as f32 / steps as f32;
        let (x, y) = (p.a[0] + dx * t, p.a[1] + dy * t);
        let r = lerp2(p.r, t);
        let depth = lerp2(p.z, t);
        let end = if k == 0 || k == steps { 0.5 } else { 1.0 };
        // The fog over the crack, once a step: it changes slowly across the frame.
        let v = end * veil(x.max(0.0) as usize, y.max(0.0) as usize);
        let (major, minor) = if steep { (y, x) } else { (x, y) };
        let major = major.floor();
        let (wall, wall_half) = (minor - side * 0.3 * r.min(1.0), r * slant);
        let lip = minor + side * (r.max(thin / slant) + thin / slant);
        let mut lo = wall - wall_half;
        let mut hi = wall + wall_half;
        if glows {
            (lo, hi) = (lo.min(minor - thin), hi.max(minor + thin));
        }
        if lips {
            (lo, hi) = (lo.min(lip - thin), hi.max(lip + thin));
        }
        let shade = dark * lerp2(p.fade, t) * v;
        let glow = lerp2(p.glow, t) * v;
        let glow_rgb = GLOW.map(|c| c * glow);
        let k_lip = lerp2(p.key, t) * v;
        let lip_rgb: [f32; 3] = std::array::from_fn(|c| key[c] * k_lip + GLOW[c] * SPILL * glow);
        for m in lo.floor() as i32..=hi.floor() as i32 {
            let (m0, m1) = (m as f32, m as f32 + 1.0);
            let cover = |c: f32, h: f32| ((c + h).min(m1) - (c - h).max(m0)).clamp(0.0, 1.0);
            // Too little of the wall to darken a pixel by a visible step is left out.
            let in_wall = cover(wall, wall_half);
            let in_wall = if in_wall * shade < 1.0 / 64.0 {
                0.0
            } else {
                in_wall
            };
            let in_glow = if glows { cover(minor, thin) } else { 0.0 };
            let in_lip = if lips { cover(lip, thin) } else { 0.0 };
            if in_wall + in_glow + in_lip <= 0.0 {
                continue;
            }
            let (px, py) = if steep { (m0, major) } else { (major, m0) };
            if px < 0.0 || px >= width || py < top || py >= bottom {
                continue;
            }
            let (px, py) = (px as usize, py as usize);
            if !visible(px, py, depth) {
                continue;
            }
            let i = ((py - band.first_row) * band.width + px) * 4;
            let pixel = &mut band.pixels[i..i + 4];
            if in_wall > 0.0 {
                // In eighths of a level: what is kept of the ground, rounded.
                let keep = 256 - (shade * in_wall * 256.0) as u32;
                for c in &mut pixel[..3] {
                    *c = ((u32::from(*c) * keep + 128) >> 8) as u8;
                }
            }
            if in_glow + in_lip > 0.0 {
                add(
                    pixel,
                    std::array::from_fn(|c| glow_rgb[c] * in_glow + lip_rgb[c] * in_lip),
                );
            }
        }
    }
}

/// The line ceiling in the fixed point `add` sums luma in: 8.8 levels weighted 77, 150, 29.
const CEILING_FIXED: i32 = (LINE_CEILING * 255.0 * 65_536.0) as i32;

/// Adds light `rgb` (sRGB values) to the canvas pixel `px` (BGRA), under the line ceiling: a
/// crack's light never takes a pixel past it, nor darkens one already past it. In fixed point,
/// but for a pixel the light would take near or past the ceiling.
#[inline]
fn add(px: &mut [u8], rgb: [f32; 3]) {
    let sum = |c: usize, v: f32| (i32::from(px[c]) << 8) + (v * 256.0) as i32;
    let (r, g, b) = (sum(2, rgb[0]), sum(1, rgb[1]), sum(0, rgb[2]));
    // Under the ceiling, with a margin for the weights' rounding: a sum of 8.8 levels.
    if 77 * r + 150 * g + 29 * b < CEILING_FIXED - (1 << 16) {
        px[2] = ((r + 128) >> 8).min(255) as u8;
        px[1] = ((g + 128) >> 8).min(255) as u8;
        px[0] = ((b + 128) >> 8).min(255) as u8;
        return;
    }
    add_capped(px, rgb);
}

/// As `add`, in floating point, capped at the ceiling.
fn add_capped(px: &mut [u8], rgb: [f32; 3]) {
    let was = [f32::from(px[2]), f32::from(px[1]), f32::from(px[0])];
    let sum: [f32; 3] = std::array::from_fn(|c| was[c] + rgb[c]);
    let out = if luma(sum) > LINE_CEILING {
        cap_luma(sum, LINE_CEILING.max(luma(was)))
    } else {
        sum
    };
    // Rounded half up (they are not negative), as `round` would, without its call; the cast
    // saturates at 255.
    px[2] = (out[0] + 0.5) as u8;
    px[1] = (out[1] + 0.5) as u8;
    px[0] = (out[2] + 0.5) as u8;
}

fn luma(rgb: [f32; 3]) -> f32 {
    (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0
}

fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 80;
    const H: usize = 40;
    /// A night-dark ground, under the line ceiling.
    const BACK: u8 = 40;

    fn canvas() -> Vec<u8> {
        let mut c = vec![0u8; W * H * 4];
        for px in c.chunks_mut(4) {
            px.copy_from_slice(&[BACK, BACK, BACK, 255]);
        }
        c
    }

    /// A level crack across the canvas at row 20.5, its lit lip below it (+y).
    fn level(r: f32, glow: f32, key: f32) -> Piece {
        Piece {
            a: [5.0, 20.5],
            b: [75.0, 20.5],
            z: [2.0, 2.0],
            r: [r, r],
            lit: [0.0, 1.0],
            fade: [1.0, 1.0],
            glow: [glow, glow],
            key: [key, key],
        }
    }

    fn drawn(pieces: &[Piece], key: [f32; 3], dark: f32, veil: f32) -> Vec<u8> {
        let mut pixels = canvas();
        let mut band = Band {
            pixels: &mut pixels,
            width: W,
            first_row: 0,
            rows: H,
        };
        for p in pieces {
            draw_piece(
                &mut band,
                p,
                (key, dark, 0.5),
                (&|_, _, _| true, &|_, _| veil),
            );
        }
        pixels
    }

    fn at(c: &[u8], x: usize, y: usize) -> [u8; 3] {
        let i = (y * W + x) * 4;
        [c[i + 2], c[i + 1], c[i]]
    }

    fn lum(p: [u8; 3]) -> f32 {
        luma(p.map(f32::from))
    }

    #[test]
    fn a_crack_is_a_dark_wall_beside_a_lit_lip_and_nothing_spreads_beyond() {
        let c = drawn(&[level(1.5, 0.0, 1.0)], [60.0; 3], DARK, 1.0);
        let back = lum([BACK; 3]);
        // The shadowed wall over the axis and a little away from the lip.
        assert!(lum(at(&c, 40, 20)) < 0.5 * back, "{:?}", at(&c, 40, 20));
        assert!(lum(at(&c, 40, 19)) < 0.75 * back, "{:?}", at(&c, 40, 19));
        // The lip just beyond on the lit side, brighter than the ground.
        let lip = (20..25).map(|y| lum(at(&c, 40, y))).fold(0.0, f32::max);
        assert!(lip > 1.2 * back, "lip {lip} against {back}");
        // Crisp: a few pixels off the crack the ground is untouched.
        for y in (0..16).chain(25..H) {
            assert_eq!(at(&c, 40, y), [BACK; 3], "row {y}");
        }
    }

    #[test]
    fn the_glow_runs_down_the_middle_one_pixel_wide() {
        let c = drawn(&[level(1.5, 1.0, 0.0)], [0.0; 3], DARK, 1.0);
        let g = |y| at(&c, 40, y)[1];
        let column: Vec<u8> = (16..25).map(g).collect();
        // The brightest green on the axis's row, well over the walls either side.
        let middle = g(20);
        assert!(middle > BACK, "{column:?}");
        assert!(middle > g(18) + 30 && middle > g(23) + 10, "{column:?}");
        // One pixel wide: the glow's light lands on the axis's row alone.
        let dark = drawn(&[level(1.5, 0.0, 0.0)], [0.0; 3], DARK, 1.0);
        for y in 0..H {
            let lit = (0..W).any(|x| at(&c, x, y) != at(&dark, x, y));
            assert_eq!(lit, y == 20, "row {y}");
        }
        // By day, no glow: only the wall's dark.
        let day = drawn(&[level(1.5, 0.0, 0.0)], [0.0; 3], DARK * DAY_DARK, 1.0);
        assert!(at(&day, 40, 20)[1] < BACK / 2);
        assert!(day.chunks(4).all(|p| p[1] <= BACK));
    }

    #[test]
    fn widest_in_its_middle_a_hairline_at_its_ends() {
        // Half a run each way: hairline at the ends, widest where they meet.
        let (mut l, mut r) = (level(0.15, 0.0, 0.0), level(1.5, 0.0, 0.0));
        (l.b, l.r) = ([40.0, 20.5], [0.15, 1.5]);
        (r.a, r.r) = ([40.0, 20.5], [1.5, 0.15]);
        let c = drawn(&[l, r], [0.0; 3], DARK, 1.0);
        let darkness = |x: usize| {
            (0..H)
                .map(|y| f32::from(BACK) - f32::from(at(&c, x, y)[1]))
                .sum::<f32>()
        };
        let (d8, d24, d39, d40, d41) = (
            darkness(8),
            darkness(24),
            darkness(39),
            darkness(40),
            darkness(41),
        );
        assert!(d40 > 3.0 * d8, "{d40} {d8}");
        assert!(d24 > darkness(10) && d40 > d24);
        // The joint is painted once, as the pieces either side: no dark tick.
        assert!(d40 < 1.15 * d39.max(d41), "{d39} {d40} {d41}");
    }

    #[test]
    fn the_fog_veils_a_crack_and_nothing_passes_the_ceiling() {
        // Under the ceiling, a quarter of the crack shows through a fog that keeps a quarter.
        let crack = level(1.5, 0.3, 1.0);
        let veiled = drawn(&[crack], [30.0; 3], DARK, 0.25);
        let clear = drawn(&[crack], [30.0; 3], DARK, 1.0);
        let change = |c: &[u8]| {
            c.iter()
                .zip(canvas())
                .map(|(&a, b)| (i32::from(a) - i32::from(b)).abs())
                .sum::<i32>()
        };
        assert!(change(&veiled) * 3 < change(&clear));
        let clear = drawn(&[level(1.5, 1.0, 1.0)], [200.0; 3], DARK, 1.0);
        let most = clear
            .chunks(4)
            .map(|p| lum([p[2], p[1], p[0]]))
            .fold(0.0, f32::max);
        assert!(
            most <= LINE_CEILING.max(lum([BACK; 3])) + 1.5 / 255.0,
            "peak {most}"
        );
        assert!(most > lum([BACK; 3]) + 0.05);
    }

    #[test]
    fn a_steep_crack_draws_as_crisply_as_a_level_one() {
        let mut p = level(1.5, 0.0, 1.0);
        (p.a, p.b, p.lit) = ([40.5, 2.0], [40.5, 38.0], [1.0, 0.0]);
        let c = drawn(&[p], [60.0; 3], DARK, 1.0);
        assert!(lum(at(&c, 40, 20)) < 0.5 * lum([BACK; 3]));
        for x in (0..36).chain(45..W) {
            assert_eq!(at(&c, x, 20), [BACK; 3], "column {x}");
        }
    }

    /// The cracks a view looking down over the clearing sees, at night, on a canvas 1080 rows
    /// high.
    fn in_view(time: f64) -> (Cracks, View) {
        seen(time, 540, -25.0)
    }

    /// As `in_view`, on a canvas twice `half_height` rows high, the sun at `altitude`.
    fn seen(time: f64, half_height: usize, altitude: f32) -> (Cracks, View) {
        let ground = super::super::scene::Ground::new(5);
        let net = Mycelium::new(5, &ground);
        let pose = super::super::camera::Pose {
            x: 0.0,
            y: ground.surface(0.0, 0.0) + 1.6,
            z: 0.0,
            yaw: 0.3,
            pitch: -0.25,
        };
        let view = View::new(&pose, half_height * 16 / 9, half_height);
        let mut cracks = Cracks::new(&net);
        cracks.prepare(&view, &super::super::sky::light(altitude, 30.0), &net, time);
        (cracks, view)
    }

    #[test]
    fn the_cracks_in_view_thin_and_fade_with_distance() {
        let (cracks, _) = in_view(3.0);
        let pieces = &cracks.pieces;
        assert!(pieces.len() > 200, "{}", pieces.len());
        assert!(pieces.iter().any(|p| p.glow[0] > 0.2));
        assert!(
            pieces
                .iter()
                .all(|p| p.r[0] <= MOST_WIDTH + 1e-4 && p.fade[0] <= 1.0)
        );
        let mean = |near: bool, g: &dyn Fn(&Piece) -> f32| {
            let v: Vec<f32> = pieces
                .iter()
                .filter(|p| if near { p.z[0] < 4.0 } else { p.z[0] > 9.0 })
                .map(g)
                .collect();
            assert!(v.len() > 20, "{} pieces", v.len());
            v.iter().sum::<f32>() / v.len() as f32
        };
        assert!(mean(false, &|p| p.r[0]) < 0.6 * mean(true, &|p| p.r[0]));
        assert!(mean(false, &|p| p.fade[0]) < 0.7 * mean(true, &|p| p.fade[0]));
        // By day no crack glows, and the walls are still dark.
        let (day, _) = seen(3.0, 540, 40.0);
        assert!(day.pieces.iter().all(|p| p.glow == [0.0, 0.0]));
        assert!(day.dark > 0.5 * DARK);
    }

    #[test]
    fn the_cracks_are_as_wide_a_share_of_any_frame() {
        // A third of the rows: a third the width, on average over much the same pieces.
        let (full, _) = seen(3.0, 540, -25.0);
        let (small, _) = seen(3.0, 180, -25.0);
        let mean =
            |c: &Cracks| c.pieces.iter().map(|p| p.r[0]).sum::<f32>() / c.pieces.len() as f32;
        let ratio = mean(&full) / mean(&small);
        assert!((ratio - 3.0).abs() < 0.1, "{ratio}");
    }

    #[test]
    #[ignore = "a probe: prints what drawing a view's cracks costs on one thread"]
    fn probe_draw_cost() {
        let (cracks, _) = in_view(3.0);
        let (w, h) = (1920, 1080);
        let mut pixels = vec![30u8; w * h * 4];
        let mut best = f64::MAX;
        for _ in 0..30 {
            let start = std::time::Instant::now();
            // In bands of rows, as the frame's threads take them.
            for (k, rows) in pixels.chunks_mut(48 * w * 4).enumerate() {
                let mut band = Band {
                    rows: rows.len() / (w * 4),
                    pixels: rows,
                    width: w,
                    first_row: k * 48,
                };
                for p in &cracks.pieces {
                    draw_piece(
                        &mut band,
                        p,
                        ([20.0; 3], DARK, 0.5),
                        (&|_, _, _| true, &|_, _| 1.0),
                    );
                }
            }
            best = best.min(start.elapsed().as_secs_f64() * 1e3);
        }
        let (mut steps, mut visits) = (0.0f32, 0.0f32);
        for p in &cracks.pieces {
            let (dx, dy) = ((p.b[0] - p.a[0]).abs(), (p.b[1] - p.a[1]).abs());
            let n = dx.max(dy).ceil() + 1.0;
            let slant = dx.hypot(dy) / dx.max(dy).max(1e-4);
            steps += n;
            visits += n * (2.0 * (p.r[0].max(p.r[1]) + 1.5) * slant + 1.0);
        }
        eprintln!(
            "{} pieces drawn in {best:.3} ms: {steps:.0} steps, about {visits:.0} pixels",
            cracks.pieces.len()
        );
    }
}
