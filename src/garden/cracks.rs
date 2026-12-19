//! The mycelium's cracks drawn with depth: each a narrow fissure in the dark earth, tapering
//! along its length and with distance. The wall facing the key light (the moon at night, the
//! low sun at dusk, or, on a moonless night, the crack's own glow, which lights the far wall)
//! is lit along its lip; the wall opposite falls into shadow, a thin dark band; and the teal
//! light comes from deep inside, brightest at the bottom, with the network's pulse travelling
//! through it.
//!
//! The walls, the shadow and the inner glow are half-resolution fills, threaded over row
//! chunks; the lit lips are full-resolution anti-aliased lines. Far cracks, too fine for a
//! fill, are drawn as a glowing hairline. Nothing allocates per frame: the list of cracks in
//! view is kept between frames, as long as the network.

use std::sync::Mutex;

use super::{
    lights,
    mycelium::{self, Mycelium, Thread},
    pool::Pool,
    render::{self, Buffers, LINE_CEILING, MAX_THREADS, NEAR, View, take},
    sky::Light,
};
use crate::skyfall::{
    palette::{bayer_threshold, cap_luma, dither_pixel},
    vector::End,
};

/// The teal light deep in a crack, at its full strength.
pub(super) const GLOW: [f32; 3] = [22.0, 112.0, 104.0];
/// How narrow the glow at a crack's bottom is, across it: it is gone this far (squared) from
/// the middle, in half-widths.
const DEPTH: f32 = 0.2;
/// How far the dark comes into a crack: what is left of the earth's colour inside it, and in
/// the shadowed wall's band.
const INSIDE: f32 = 0.32;
const SHADOW: f32 = 0.1;
/// How much of the key light the lit wall takes, and how much of the inner glow it catches
/// near its lip.
const LIT: f32 = 1.8;
const SPILL: f32 = 0.35;
/// How much of a crack's width shows however edge-on the ground is seen.
const OPEN: f32 = 1.0;
/// How open the cracks are by day, of their width at night.
const DAY_OPEN: f32 = 0.35;
/// A crack narrower than this many half-resolution pixels at both ends is a hairline.
const HAIRLINE: f32 = 0.45;
/// Half-resolution rows per chunk of the threaded fill, at least, and the most chunks.
const CHUNK_ROWS: usize = 16;
const MOST_CHUNKS: usize = 96;

/// One crack piece on the half-resolution buffer, for this frame.
#[derive(Clone, Copy, Debug, Default)]
struct Piece {
    /// Its axis from `a` along `d`, and `d`'s inverse squared length (0 for a point).
    a: [f32; 2],
    d: [f32; 2],
    inv: f32,
    /// Half-widths across the axis on the buffer, and depths, at each end.
    r: [f32; 2],
    z: [f32; 2],
    /// Which side of the axis (+1 left of `d`, -1 right) the lit wall is on.
    lit: f32,
    /// The inner glow at each end: the dark's share, the pulse, the fading with distance.
    glow: [f32; 2],
    /// How much of the key light reaches the lit wall: fades with distance like the glow.
    key: [f32; 2],
    /// Inclusive-exclusive pixel bounds: x0, y0, x1, y1.
    bounds: [i32; 4],
    /// Where it gives way to its neighbours: a pixel is its own if it lies ahead of the line
    /// through `a` across `ends[0]` and short of the line through the far end across `ends[1]`.
    /// Along the axis on their own; at a joint, the bend's bisector, which the two pieces share
    /// so that every pixel there is shaded once, neither twice nor not at all.
    ends: [[f32; 2]; 2],
}

impl Piece {
    fn hairline(&self) -> bool {
        self.r[0].max(self.r[1]) < HAIRLINE
    }
}

/// A chunk of the buffer's rows, pixels and depths, waiting for a share.
type Slot<'a> = Mutex<Option<(&'a mut [u32], &'a [f32])>>;

pub struct Cracks {
    pieces: Vec<Piece>,
    /// The key light's colour on a lit wall this frame.
    key: [f32; 3],
}

impl Cracks {
    pub fn new(net: &Mycelium) -> Self {
        Self {
            pieces: Vec::with_capacity(net.threads.len()),
            key: [0.0; 3],
        }
    }

    /// The pieces in view this frame, on the half-resolution buffer.
    pub fn prepare(&mut self, view: &View, light: &Light, net: &Mycelium, time: f64) {
        self.pieces.clear();
        let emit = lights::share(light.altitude);
        let time = time.rem_euclid(10_000.0) as f32;
        // By day the cracks close to fine grooves: they open, and glow, as the dark comes on.
        let open = DAY_OPEN + (1.0 - DAY_OPEN) * emit;
        // The key light: the sun or the moon over the ground, by how strong its direct light
        // is; without one, the crack's own glow lights the wall facing the eye.
        let direct = luma(light.direct) * 255.0;
        let keyed = smoothstep(4.0, 12.0, direct);
        self.key = light.direct.map(|c| c * LIT);
        let toward = {
            let (x, z) = (light.towards_sun[0], light.towards_sun[2]);
            let l = x.hypot(z).max(1e-4);
            [x / l, z / l]
        };
        for thread in &net.threads {
            let Some((ca, cb)) = Mycelium::near(view, thread) else {
                continue;
            };
            if let Some(mut piece) =
                piece(view, thread, (ca, cb), (emit, time), (toward, keyed), open)
            {
                if let Some(last) = self.pieces.last_mut() {
                    mitre(last, &mut piece);
                }
                self.pieces.push(piece);
            }
        }
    }

    /// The fissures' walls, shadow and inner glow, into the half-resolution buffer.
    pub fn fill(&self, buffers: &mut Buffers, light: &Light, pool: &Pool) {
        let width = buffers.fb.width;
        let height = buffers.fb.height;
        if self.pieces.is_empty() || width == 0 {
            return;
        }
        let rows = CHUNK_ROWS.max(height.div_ceil(MOST_CHUNKS));
        let ceiling = light.peak.min(LINE_CEILING);
        let mut pixels = buffers.fb.pixels.chunks_mut(rows * width);
        let mut depths = buffers.depth.chunks(rows * width);
        let chunks: [Slot<'_>; MOST_CHUNKS] =
            std::array::from_fn(|_| Mutex::new(pixels.next().zip(depths.next())));
        let shares = pool.shares().clamp(1, MAX_THREADS);
        let key = self.key;
        pool.run(&|k| {
            // Round-robin, so the cracks crowding the foreground share out evenly.
            for c in (k..MOST_CHUNKS).step_by(shares) {
                if let Some((px, dp)) = take(&chunks, c) {
                    let first = c * rows;
                    for piece in self.pieces.iter().filter(|p| !p.hairline()) {
                        shade(piece, (px, dp), (first, width), key, ceiling);
                    }
                }
            }
        });
    }

    /// The lit lips, and the hairlines of cracks too far to fill, as full-resolution lines.
    pub fn lips(&self, canvas: &mut [u8], size: (usize, usize), buffers: &Buffers, pool: &Pool) {
        if self.pieces.is_empty() {
            return;
        }
        let key = self.key;
        render::dealt(canvas, size, pool, &|band| {
            let (hw, depth) = (buffers.fb.width, &buffers.depth);
            let visible = |x: usize, y: usize, d: f32| {
                let i = (y / 2) * hw + x / 2;
                d <= depth.get(i).copied().unwrap_or(f32::INFINITY) * 1.03 + 0.06
            };
            for p in &self.pieces {
                let (top, bottom) = (2 * p.bounds[1] - 2, 2 * p.bounds[3] + 2);
                if bottom < band.first_row as i32 || top > (band.first_row + band.rows) as i32 {
                    continue;
                }
                let b = [p.a[0] + p.d[0], p.a[1] + p.d[1]];
                let end = |at: [f32; 2], i: usize, colour: [f32; 3]| End {
                    x: at[0] * 2.0,
                    y: at[1] * 2.0,
                    depth: p.z[i],
                    colour,
                };
                if p.hairline() {
                    if p.glow[0].max(p.glow[1]) < 0.02 {
                        continue;
                    }
                    let glow = |i: usize| GLOW.map(|c| c * 0.8 * p.glow[i]);
                    render::glow_line(band, end(p.a, 0, glow(0)), end(b, 1, glow(1)), &visible);
                    continue;
                }
                // The lip of the lit wall: the edge on its side, catching the key light and a
                // little of the glow from below.
                let side = across(p.d).map(|v| v * p.lit);
                let lip = |at: [f32; 2], i: usize| {
                    let r = (p.r[i] - 0.5).max(0.0);
                    let colour = std::array::from_fn(|c| {
                        key[c] * p.key[i] * 0.9 + GLOW[c] * SPILL * p.glow[i]
                    });
                    end([at[0] + side[0] * r, at[1] + side[1] * r], i, colour)
                };
                render::glow_line(band, lip(p.a, 0), lip(b, 1), &visible);
            }
        });
    }

    /// How many crack pieces are in view this frame, and how many of them are filled.
    pub fn in_view(&self) -> (usize, usize) {
        let filled = self.pieces.iter().filter(|p| !p.hairline()).count();
        (self.pieces.len(), filled)
    }
}

/// `thread` as a piece on the buffer from its camera-frame ends, or nothing if it is behind
/// the eye or off the frame.
fn piece(
    view: &View,
    thread: &Thread,
    (mut ca, mut cb): ([f32; 3], [f32; 3]),
    (emit, time): (f32, f32),
    (toward, keyed): ([f32; 2], f32),
    open: f32,
) -> Option<Piece> {
    let (mut sa, mut sb) = (thread.s[0], thread.s[1]);
    let (mut wa, mut wb) = (thread.w[0], thread.w[1]);
    // The world's across: square to the crack on the ground.
    let (dx, dz) = (thread.b[0] - thread.a[0], thread.b[2] - thread.a[2]);
    let l = dx.hypot(dz).max(1e-6);
    let n = [-dz / l, dx / l];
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
    let (ax, ay) = view.screen(ca);
    let (bx, by) = view.screen(cb);
    let d = [bx - ax, by - ay];
    let len2 = d[0] * d[0] + d[1] * d[1];
    // The axis's left on the buffer; for a crack seen end on, any square to the world's across.
    let unit = if len2 > 1e-6 {
        let l = len2.sqrt();
        [d[0] / l, d[1] / l]
    } else {
        [1.0, 0.0]
    };
    let left = [unit[1], -unit[0]];
    // Each end's half-width across the axis on the buffer: where its +n edge lands.
    let n_camera = [
        n[0] * view.right[0] + n[1] * view.right[2],
        0.0,
        n[0] * view.forward[0] + n[1] * view.forward[2],
    ];
    let edge = |c: [f32; 3], w: f32, at: (f32, f32)| {
        let e = [c[0] + n_camera[0] * w, c[1], c[2] + n_camera[2] * w];
        let (ex, ey) = view.screen([e[0], e[1], e[2].max(NEAR)]);
        (ex - at.0) * left[0] + (ey - at.1) * left[1]
    };
    let (ea, eb) = (edge(ca, wa, (ax, ay)), edge(cb, wb, (bx, by)));
    // Seen from eye height the ground is foreshortened, which would squash every crack to a
    // hairline; so a crack keeps at least part of its width as if seen square on, tapering
    // with distance as its depth grows.
    let r = [
        ea.abs().max(OPEN * wa * view.scale(ca)) * open,
        eb.abs().max(OPEN * wb * view.scale(cb)) * open,
    ];
    // The lit wall faces the key light: it is the one on the far side from it. Without a key
    // light, the one facing the eye, lit from below.
    let mid = [
        0.5 * (thread.a[0] + thread.b[0]),
        0.5 * (thread.a[2] + thread.b[2]),
    ];
    let eye = {
        let (x, z) = (view.eye[0] - mid[0], view.eye[2] - mid[1]);
        let l = x.hypot(z).max(1e-4);
        [x / l, z / l]
    };
    let towards = [
        toward[0] * keyed + eye[0] * (1.0 - keyed),
        toward[1] * keyed + eye[1] * (1.0 - keyed),
    ];
    let plus_lit = n[0] * towards[0] + n[1] * towards[1] < 0.0;
    let plus_left = if ea.abs() >= eb.abs() { ea } else { eb } >= 0.0;
    let lit = if plus_lit == plus_left { 1.0 } else { -1.0 };
    let fade = |c: [f32; 3]| {
        ((mycelium::REACH - c[2]) / (mycelium::REACH - mycelium::FULL)).clamp(0.0, 1.0)
    };
    let (fa, fb) = (fade(ca), fade(cb));
    let glow = [
        emit * Mycelium::pulse(sa, thread.phase, time) * fa,
        emit * Mycelium::pulse(sb, thread.phase, time) * fb,
    ];
    let reach = r[0].max(r[1]) + 1.5;
    let bounds = [
        (ax.min(bx) - reach).floor() as i32,
        (ay.min(by) - reach).floor() as i32,
        (ax.max(bx) + reach).ceil() as i32,
        (ay.max(by) + reach).ceil() as i32,
    ];
    let frame = (2.0 * view.centre_x) as i32;
    let rows = (2.0 * view.centre_y) as i32;
    if bounds[2] < 0 || bounds[0] > frame || bounds[3] < 0 || bounds[1] > rows {
        return None;
    }
    Some(Piece {
        a: [ax, ay],
        d,
        inv: if len2 > 1e-6 { 1.0 / len2 } else { 0.0 },
        r,
        z: [ca[2], cb[2]],
        lit,
        glow,
        key: [fa, fb],
        bounds,
        ends: {
            let l = d[0].hypot(d[1]);
            let u = if l > 1e-3 {
                [d[0] / l, d[1] / l]
            } else {
                [1.0, 0.0]
            };
            [u, u]
        },
    })
}

/// `piece` shaded into one chunk of rows starting at buffer row `first`.
fn shade(
    p: &Piece,
    (pixels, depths): (&mut [u32], &[f32]),
    (first, width): (usize, usize),
    key: [f32; 3],
    ceiling: f32,
) {
    let rows = pixels.len() / width;
    let y0 = p.bounds[1].max(first as i32);
    let y1 = p.bounds[3].min((first + rows) as i32);
    let x0 = p.bounds[0].max(0);
    let x1 = p.bounds[2].min(width as i32);
    if y0 >= y1 || x0 >= x1 {
        return;
    }
    let left = if p.inv > 0.0 {
        let l = p.inv.sqrt();
        [p.d[1] * l, -p.d[0] * l]
    } else {
        [0.0, 1.0]
    };
    // Each row's span of the band round the axis, rather than the whole box: a slanting
    // crack's box is mostly empty.
    let reach = p.r[0].max(p.r[1]) + 1.0;
    let length = if p.inv > 0.0 { 1.0 / p.inv.sqrt() } else { 0.0 };
    let steep = p.d[1].abs() > 0.5 * length;
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        let row = (y as usize - first) * width;
        let (from, to) = if steep {
            let xa = p.a[0] + p.d[0] * (py - p.a[1]) / p.d[1];
            let spread = reach * length / p.d[1].abs();
            (
                ((xa - spread).floor() as i32).max(x0),
                ((xa + spread).ceil() as i32 + 1).min(x1),
            )
        } else {
            (x0, x1)
        };
        for x in from..to {
            let px = x as f32 + 0.5;
            let rel = [px - p.a[0], py - p.a[1]];
            // No caps: pieces meet end to end, mitred, and a joint shaded twice would show
            // as a dark tick.
            let t = (rel[0] * p.d[0] + rel[1] * p.d[1]) * p.inv;
            if p.inv > 0.0 {
                let ahead = rel[0] * p.ends[0][0] + rel[1] * p.ends[0][1];
                let (bx, by) = (rel[0] - p.d[0], rel[1] - p.d[1]);
                if ahead < 0.0 || bx * p.ends[1][0] + by * p.ends[1][1] >= 0.0 {
                    continue;
                }
            }
            let t = t.clamp(0.0, 1.0);
            let off = [rel[0] - p.d[0] * t, rel[1] - p.d[1] * t];
            let r = p.r[0] + (p.r[1] - p.r[0]) * t;
            let far = off[0] * off[0] + off[1] * off[1];
            if far >= (r + 0.5) * (r + 0.5) {
                continue;
            }
            let dist = far.sqrt();
            let cover = (r - dist + 0.5).min(1.0);
            let i = row + x as usize;
            let z = p.z[0] + (p.z[1] - p.z[0]) * t;
            // Forgiving with distance, where the ground's facets and the crack's straight
            // pieces part by more.
            if z > depths[i] * 1.06 + 0.1 {
                continue;
            }
            // Across the fissure from its shadowed lip (-1) to its lit one (+1).
            let side = if off[0] * left[0] + off[1] * left[1] >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let v = (side * p.lit * dist / r.max(1e-3)).clamp(-1.0, 1.0);
            let glow = p.glow[0] + (p.glow[1] - p.glow[0]) * t;
            let keyed = p.key[0] + (p.key[1] - p.key[0]) * t;
            let was = unpack(pixels[i]);
            // Dark inside, darker in the shadowed wall's band; the glow deep at the bottom;
            // the lit wall toward its lip, catching the key light and a little of the glow.
            // Far off, the walls' dark fades out with the glow, as the cracks close to nothing.
            let dark = SHADOW + (INSIDE - SHADOW) * smoothstep(-0.75, -0.3, v);
            let dark = 1.0 - (1.0 - dark) * keyed;
            let bump = (1.0 - v * v * (1.0 / DEPTH)).max(0.0);
            let deep = glow * bump * bump;
            let wall = smoothstep(0.25, 0.95, v);
            let colour: [f32; 3] = std::array::from_fn(|c| {
                was[c] * dark + GLOW[c] * deep + (key[c] * keyed + GLOW[c] * SPILL * glow) * wall
            });
            let colour = cap_luma(colour, ceiling.max(luma(was)));
            let mixed: [f32; 3] = std::array::from_fn(|c| was[c] + (colour[c] - was[c]) * cover);
            pixels[i] = dither_pixel(mixed, bayer_threshold(x as usize, y as usize));
        }
    }
}

/// Joins two pieces at a shared end, if `b` goes on from `a` with a gentle bend.
fn mitre(a: &mut Piece, b: &mut Piece) {
    let end = [a.a[0] + a.d[0], a.a[1] + a.d[1]];
    if (end[0] - b.a[0]).abs() > 0.01 || (end[1] - b.a[1]).abs() > 0.01 {
        return;
    }
    let (ua, ub) = (a.ends[1], b.ends[0]);
    if ua[0] * ub[0] + ua[1] * ub[1] < 0.5 {
        return;
    }
    let m = [ua[0] + ub[0], ua[1] + ub[1]];
    let l = m[0].hypot(m[1]);
    a.ends[1] = [m[0] / l, m[1] / l];
    b.ends[0] = a.ends[1];
}

/// The buffer's left of a direction `d` on it, as a unit vector.
fn across(d: [f32; 2]) -> [f32; 2] {
    let l = d[0].hypot(d[1]);
    if l > 1e-3 {
        [d[1] / l, -d[0] / l]
    } else {
        [0.0, 1.0]
    }
}

fn unpack(p: u32) -> [f32; 3] {
    [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff].map(|v| v as f32)
}

/// Luma (0..1) of an sRGB colour in 0..255.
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
    use crate::garden::{camera::Drift, scene::Ground, sky};

    const W: usize = 64;
    const H: usize = 40;
    const BACK: u32 = 40;

    /// A piece from `a` to `b` on a 64 x 40 buffer, `r` pixels each side, lit on `lit`.
    fn piece(a: [f32; 2], b: [f32; 2], r: f32, lit: f32, (glow, key): (f32, f32)) -> Piece {
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = d[0].hypot(d[1]);
        let u = [d[0] / l, d[1] / l];
        Piece {
            a,
            d,
            inv: 1.0 / (l * l),
            r: [r, r],
            z: [5.0, 5.0],
            lit,
            glow: [glow, glow],
            key: [key, key],
            bounds: [0, 0, W as i32, H as i32],
            ends: [u, u],
        }
    }

    /// The pieces shaded over a flat grey frame, under a key light of `key`.
    fn shaded(pieces: &[Piece], key: [f32; 3]) -> Vec<u32> {
        let mut pixels = vec![(BACK << 16) | (BACK << 8) | BACK; W * H];
        let depths = vec![10.0; W * H];
        for p in pieces {
            shade(p, (&mut pixels, &depths), (0, W), key, 0.33);
        }
        pixels
    }

    fn green(pixels: &[u32], x: usize, y: usize) -> u32 {
        (pixels[y * W + x] >> 8) & 0xff
    }

    fn straight(r: f32, lit: f32, glow: f32, key: f32) -> Piece {
        piece([0.0, 20.5], [64.0, 20.5], r, lit, (glow, key))
    }

    #[test]
    fn the_lit_wall_catches_the_light_and_the_other_lies_in_shadow() {
        // Running to +x along y 20.5, its left (lit, +1) is toward -y.
        for lit in [1.0, -1.0] {
            let px = shaded(&[straight(8.0, lit, 0.0, 1.0)], [60.0, 60.0, 60.0]);
            let (lit_y, shadow_y) = if lit > 0.0 { (14, 26) } else { (26, 14) };
            let (bright, dark) = (green(&px, 30, lit_y), green(&px, 30, shadow_y));
            assert!(bright > BACK, "lit wall {bright}");
            assert!(dark < BACK / 4, "shadowed wall {dark}");
        }
    }

    #[test]
    fn the_glow_lies_deep_in_the_middle_and_is_gone_by_day() {
        let night = shaded(&[straight(8.0, 1.0, 0.8, 1.0)], [0.0; 3]);
        let middle = green(&night, 30, 20);
        assert!(middle > BACK + 20, "middle {middle}");
        assert!(middle > green(&night, 30, 17) && middle > green(&night, 30, 23));
        // By day, nothing in a crack is brighter than the ground round it.
        let day = shaded(&[straight(8.0, 1.0, 0.0, 1.0)], [0.0; 3]);
        assert!(day.iter().all(|&p| (p >> 8) & 0xff <= BACK + 1));
        assert!(green(&day, 30, 20) < BACK / 2);
    }

    #[test]
    fn nothing_in_a_crack_is_brighter_than_the_ceiling() {
        let px = shaded(&[straight(8.0, 1.0, 1.0, 1.0)], [255.0; 3]);
        let most = px.iter().map(|&p| luma(unpack(p))).fold(0.0f32, f32::max);
        assert!(most > 0.3, "peak {most}");
        assert!(most <= 0.33 + 1.5 / 255.0, "peak {most}");
    }

    #[test]
    fn far_off_a_crack_fades_away() {
        let px = shaded(&[straight(8.0, 1.0, 0.0, 0.0)], [60.0; 3]);
        // Untouched but for the dither's level.
        assert!(
            px.iter()
                .all(|&p| unpack(p).iter().all(|&c| (c - BACK as f32).abs() <= 1.0))
        );
    }

    #[test]
    fn a_bend_is_shaded_once_with_no_dark_tick() {
        // With no light, the lit half of a crack is the ground darkened once, by INSIDE: a
        // pixel shaded twice is darker, and one left out is not darkened at all.
        for (lit, bend) in [(1.0, 8.0), (1.0, -8.0), (-1.0, 8.0), (-1.0, -8.0)] {
            let mut a = piece([0.0, 20.5], [32.0, 20.5], 6.0, lit, (0.0, 1.0));
            let mut b = piece([32.0, 20.5], [64.0, 20.5 + bend], 6.0, lit, (0.0, 1.0));
            mitre(&mut a, &mut b);
            let px = shaded(&[a, b], [0.0; 3]);
            let least = (BACK as f32 * INSIDE).floor() as u32 - 1;
            let side = if lit > 0.0 { -1.0 } else { 1.0 };
            for x in 26..38 {
                let rise = if x > 32 {
                    bend * (x - 32) as f32 / 32.0
                } else {
                    0.0
                };
                for k in 1..4 {
                    let y = (20.5 + rise + side * k as f32) as usize;
                    let g = green(&px, x, y);
                    assert!(
                        g >= least,
                        "lit {lit} bend {bend} at {x},{y}: {g} < {least}"
                    );
                    assert!(g < BACK, "lit {lit} bend {bend}: unshaded at {x},{y}");
                }
            }
        }
    }

    #[test]
    fn pieces_in_line_shade_as_one() {
        let one = shaded(&[straight(6.0, 1.0, 0.5, 1.0)], [20.0; 3]);
        let mut a = piece([0.0, 20.5], [30.0, 20.5], 6.0, 1.0, (0.5, 1.0));
        let mut b = piece([30.0, 20.5], [64.0, 20.5], 6.0, 1.0, (0.5, 1.0));
        mitre(&mut a, &mut b);
        assert!(one == shaded(&[a, b], [20.0; 3]));
    }

    #[test]
    fn the_cracks_glow_at_night_only_and_close_by_day() {
        let ground = Ground::new(5);
        let drift = Drift::along(5, f64::from(ground.contour_bearing()));
        let net = Mycelium::new(5, &ground);
        let pose = drift.pose(41.0, |x, z| ground.land(x, z));
        let view = View::new(&pose, 960, 540);
        let mut night = Cracks::new(&net);
        night.prepare(&view, &sky::light(-25.0, 30.0), &net, 0.0);
        let mut day = Cracks::new(&net);
        day.prepare(&view, &sky::light(40.0, 30.0), &net, 0.0);
        assert!(night.pieces.len() > 50, "{}", night.pieces.len());
        assert_eq!(night.pieces.len(), day.pieces.len());
        assert!(night.pieces.iter().any(|p| p.glow[0] > 0.1));
        assert!(day.pieces.iter().all(|p| p.glow == [0.0, 0.0]));
        let width = |c: &Cracks| c.pieces.iter().map(|p| p.r[0]).sum::<f32>();
        assert!(width(&day) < 0.5 * width(&night));
        // Most joints are mitred.
        let mitred = night
            .pieces
            .iter()
            .filter(|p| p.ends[0] != p.ends[1])
            .count();
        assert!(mitred * 2 > night.pieces.len(), "{mitred}");
    }
}
