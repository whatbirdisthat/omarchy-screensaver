//! Glass: the faerie garden's plants, each a few chains of glass tubes built once from the
//! seed. Every frame the chains sway in the smoothed wind and each segment is drawn as a
//! tapered capsule at half resolution: the thickness through it, t = sqrt(1 - (d/r)^2), and
//! a fake normal (d/r, t) shade a fresnel rim in the outer colour, sap that pulses slowly up
//! the tube, a glowing heart in the bulbs, a small glint of the sun or moon, and the frame
//! behind showing through, bent by the normal and tinted. The glow follows the dark: it is
//! faint by day and full at night. Nothing allocates per frame.

use std::{f32::consts::TAU, sync::Mutex};

use super::{
    camera::Drift,
    flora::{Ash, near_any},
    materials::{self, Material},
    pool::Pool,
    render::{self, Buffers, NEAR, View},
    scene::{self, Ground, Wall},
    sky::Light,
    wind::Wind,
};
use crate::skyfall::{
    fb::{MAX_BANDS, costed_starts, split_bands},
    noise::{Perlin, Rng},
    palette::{bayer_threshold, cap_luma, dither_channel, luma},
};

/// Plants grow within this far of the clearing's middle, metres.
const GLASS_RANGE: f32 = 70.0;
/// Plants stand beside the camera's path about this often, metres.
const PATH_EVERY: f32 = 9.0;
/// And are drawn out to here.
const DRAW_RANGE: f32 = 60.0;
/// A segment thinner than this, in half-resolution pixels, is not drawn.
const LEAST_RADIUS: f32 = 0.3;
/// The brightest any glass may be, luma: under the 33-35 % peak rule even at golden hour.
const GLASS_CEILING: f32 = 0.33;
/// The glow by day, of its full strength at night.
const DAY_EMIT: f32 = 0.22;
/// The sap's pulses: a table over one period, the pulses per metre, and periods a second.
const PULSES: usize = 64;
const PULSE_PER_METRE: f32 = 0.7;
const PULSE_SPEED: f64 = 0.18;

/// The three forms of plant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A branching glass tree, 2 to 4 m.
    Tree,
    /// A cluster of tall stems curling into fiddleheads.
    Fiddlehead,
    /// Bulbs with glowing hearts, knee high.
    Bulb,
    /// Puffy glowing mushroom caps on clear stems.
    Mushroom,
    /// Foamy pods hanging from a curved stalk.
    Pod,
    /// A clump of candy-glass reeds.
    Reed,
    /// Vines alone: swagged between two ash trunks, or spilling over the ruin.
    Vine,
}

/// How a tube looks: colours in sRGB 0..=255 at full glow; `tint` scales what shows through.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Look {
    pub material: Material,
    pub rim: [f32; 3],
    pub sap: [f32; 3],
    pub tint: [f32; 3],
    pub body: [f32; 3],
    pub heart: [f32; 3],
}

/// A point of a tube's chain, relative to its plant's root: its radius, its distance along
/// the tube from the tube's start, and how much of the plant's sway it takes.
#[derive(Clone, Copy, Debug)]
struct Node {
    p: [f32; 3],
    r: f32,
    s: f32,
    sway: f32,
}

/// A chain of nodes, `first..first + count`, drawn as the segments between them.
#[derive(Clone, Copy, Debug)]
struct Tube {
    first: u32,
    count: u32,
    /// Distance along the sap's path where the tube starts: the limb's own distance at the
    /// point a branch grows from it, so the pulses flow on into the branch without a step.
    start: f32,
    length: f32,
    look: Look,
}

/// One plant: where it stands, its form and size, and its tubes.
#[derive(Clone, Copy, Debug)]
pub struct Plant {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub kind: Kind,
    pub height: f32,
    /// How far it spreads from its root, metres.
    pub reach: f32,
    phase: f32,
    tubes: (u32, u32),
}

/// One segment on the half-resolution screen, ready to draw.
#[derive(Clone, Copy, Debug, Default)]
struct Seg {
    a: [f32; 2],
    ab: [f32; 2],
    inv: f32,
    /// Radii at its ends in pixels, and in metres.
    r: [f32; 2],
    wr: [f32; 2],
    z: [f32; 2],
    /// Distance along the tube at its ends, metres, and as a share of the tube.
    s: [f32; 2],
    v: [f32; 2],
    bounds: [i32; 4],
    look: Look,
    phase: f32,
    /// What the haze leaves of its own light.
    own: f32,
}

/// What every segment shares in one frame.
#[derive(Clone, Copy, Debug)]
struct Shading {
    emit: f32,
    ambient: f32,
    glint: f32,
    /// The half vector between the light and the eye, screen axes: right, up, out.
    half: [f32; 3],
    cap: f32,
    flow: f32,
    pulses: [f32; PULSES],
    /// A sap cascade climbing the plants: how far up its front is, metres along the sap's
    /// path, and how strong, 0 when none.
    cascade: [f32; 2],
    /// How wet the glass is with rain, 0..=1, and the drops' clock, seconds.
    wet: f32,
    drip: f32,
}

/// How much brighter the glass shows through a raindrop's lens, and how far over the glass's
/// cap it may stand.
const LENS: f32 = 0.9;
const LENS_OVER: f32 = 0.05;
/// A drop's trail, of its lens's light; its glint's colour at full, and how far over the
/// glass's cap a glint may stand: a small core's limit.
const TRAIL_LIGHT: f32 = 0.35;
const SPEC_RGB: [f32; 3] = [220.0, 228.0, 240.0];
const SPEC_CAP: f32 = 0.48;
/// A drop on a thin tube, all glint, of a near drop's.
const FAR_GLINT: f32 = 0.6;
/// The drops' clock wraps after this long, seconds.
const DRIP_PERIOD: f64 = 3600.0;
/// Each plant wakes up to this many degrees of the sun's height before or after the rest.
const WAKE_SPREAD: f32 = 5.0;
/// At night each plant's glow swells and settles by this share, over this many seconds.
const SWELL: f32 = 0.08;
const SWELL_PERIOD: f64 = 240.0;

/// A plant's own offset to the sun's height it wakes at, degrees, from its `phase`.
fn wake_offset(phase: f32) -> f32 {
    ((phase * 7.31).fract() - 0.5) * 2.0 * WAKE_SPREAD
}

/// A plant of `phase`'s own share of the glass's glow with the sun at `altitude` degrees, at
/// `time` seconds: it wakes at dusk, and sleeps at dawn, at its own height of the sun, and at
/// night swells and settles slowly, out of step with the rest. 1 by day.
fn plant_glow(phase: f32, altitude: f32, time: f32) -> f32 {
    let wake = emission(altitude + wake_offset(phase)) / emission(altitude);
    let night = ((-4.0 - altitude) / 8.0).clamp(0.0, 1.0);
    let swell = 1.0 + SWELL * night * (TAU * time / SWELL_PERIOD as f32 + phase).sin();
    wake * swell
}

/// How strongly the glass glows with the sun at `altitude` degrees: DAY_EMIT by day, rising
/// through the gloaming to full once it is dark.
pub fn emission(altitude: f32) -> f32 {
    // Waking from 14 degrees, so the glass is plainly alight at golden hour, and full by
    // nautical dusk.
    let t = ((14.0 - altitude) / 24.0).clamp(0.0, 1.0);
    DAY_EMIT + (1.0 - DAY_EMIT) * t * t * (3.0 - 2.0 * t)
}

pub struct Glass {
    pub plants: Vec<Plant>,
    /// A sap cascade for the frames to come: its front, metres up the sap's path, and its
    /// strength; strength 0 for none. Set by the creatures' events.
    pub cascade: [f32; 2],
    /// How wet the rain has left the glass, 0 (dry) to 1: set by the garden from the weather.
    pub wet: f32,
    tubes: Vec<Tube>,
    nodes: Vec<Node>,
    /// This frame's nodes on the screen: column, row, depth, pixels per metre; and whether
    /// in front of the eye.
    placed: Vec<([f32; 4], bool)>,
    segs: Vec<Seg>,
    /// The frame as it was before the glass, to see through.
    behind: Vec<u32>,
    /// About what each half-resolution row of glass costs, for splitting it between threads.
    row_cost: Vec<f32>,
    shading: Shading,
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f32; 3], k: f32) -> [f32; 3] {
    a.map(|c| c * k)
}

fn normalise(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-6);
    scale(a, 1.0 / l)
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `d` turned by `angle` towards the side at `azimuth` round it.
fn turn(d: [f32; 3], angle: f32, azimuth: f32) -> [f32; 3] {
    let side = if d[1].abs() > 0.95 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalise(cross(d, side));
    let v = cross(d, u);
    let perp = add(scale(u, azimuth.cos()), scale(v, azimuth.sin()));
    normalise(add(scale(d, angle.cos()), scale(perp, angle.sin())))
}

/// A colour from `choices`, varied a little.
fn pick(rng: &mut Rng, choices: &[[f32; 3]]) -> [f32; 3] {
    let c = choices[rng.below(choices.len())];
    let k = rng.range(0.92, 1.08);
    c.map(|v| (v * k).min(255.0))
}

const TREE_RIMS: [[f32; 3]; 3] = [
    [92.0, 48.0, 150.0],
    [110.0, 52.0, 140.0],
    [76.0, 46.0, 138.0],
];
const TREE_SAPS: [[f32; 3]; 3] = [
    [236.0, 150.0, 44.0],
    [240.0, 172.0, 64.0],
    [226.0, 128.0, 40.0],
];
const FERN_RIMS: [[f32; 3]; 3] = [
    [40.0, 160.0, 150.0],
    [48.0, 140.0, 168.0],
    [36.0, 170.0, 132.0],
];
const FERN_SAPS: [[f32; 3]; 3] = [
    [236.0, 104.0, 140.0],
    [244.0, 132.0, 160.0],
    [226.0, 96.0, 168.0],
];
const BULB_RIMS: [[f32; 3]; 2] = [[48.0, 184.0, 104.0], [40.0, 170.0, 120.0]];
const VINE_RIMS: [[f32; 3]; 3] = [
    [44.0, 176.0, 110.0],
    [40.0, 160.0, 150.0],
    [70.0, 180.0, 90.0],
];
const VINE_SAPS: [[f32; 3]; 3] = [
    [236.0, 110.0, 140.0],
    [240.0, 160.0, 60.0],
    [226.0, 120.0, 170.0],
];
const CAP_RIMS: [[f32; 3]; 3] = [
    [200.0, 120.0, 60.0],
    [190.0, 90.0, 120.0],
    [150.0, 90.0, 170.0],
];
const CAP_GLOWS: [[f32; 3]; 3] = [
    [250.0, 170.0, 90.0],
    [244.0, 130.0, 150.0],
    [200.0, 140.0, 230.0],
];
const POD_RIMS: [[f32; 3]; 3] = [
    [50.0, 170.0, 170.0],
    [110.0, 80.0, 190.0],
    [60.0, 150.0, 200.0],
];
const CANDY: [[f32; 3]; 4] = [
    [220.0, 50.0, 110.0],
    [230.0, 120.0, 30.0],
    [140.0, 50.0, 200.0],
    [40.0, 170.0, 120.0],
];
const BULB_HEARTS: [[f32; 3]; 3] = [
    [255.0, 214.0, 120.0],
    [236.0, 255.0, 150.0],
    [255.0, 190.0, 140.0],
];

/// Builds a plant's tubes into the shared tables.
struct Builder<'a> {
    nodes: &'a mut Vec<Node>,
    tubes: &'a mut Vec<Tube>,
    height: f32,
}

impl Builder<'_> {
    /// A tube through `points` (position, radius), swaying more the higher and wider it is.
    fn tube(&mut self, points: &[([f32; 3], f32)], look: Look, start: f32) {
        if points.len() < 2 {
            return;
        }
        let first = self.nodes.len() as u32;
        let mut s = start;
        for (k, &(p, r)) in points.iter().enumerate() {
            if k > 0 {
                let q = points[k - 1].0;
                s += ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
            }
            let up = (p[1] / self.height).clamp(0.0, 1.0);
            let out = (p[0].hypot(p[2]) / self.height).min(1.0);
            self.nodes.push(Node {
                p,
                r,
                s,
                sway: (up * up.sqrt() + 0.5 * out).min(1.2),
            });
        }
        self.tubes.push(Tube {
            first,
            count: points.len() as u32,
            start,
            length: s - start,
            look,
        });
    }

    /// A vine hanging between `a` and `c` as a catenary-like curve sagging `sag` metres below
    /// the lower end, held still at both ends and swaying most in the middle.
    /// `ends` are the sway weights of what holds each end.
    fn swag(
        &mut self,
        (a, c): ([f32; 3], [f32; 3]),
        ends: [f32; 2],
        start: f32,
        sag: f32,
        radius: f32,
        look: Look,
    ) {
        const STEPS: usize = 12;
        let mut points = [([0.0f32; 3], 0.0f32); STEPS];
        for (k, point) in points.iter_mut().enumerate() {
            let f = k as f32 / (STEPS - 1) as f32;
            let dip = sag * 4.0 * f * (1.0 - f);
            *point = (
                [
                    a[0] + (c[0] - a[0]) * f,
                    a[1] + (c[1] - a[1]) * f - dip,
                    a[2] + (c[2] - a[2]) * f,
                ],
                radius * (1.0 - 0.3 * 4.0 * f * (1.0 - f)),
            );
        }
        let first = self.nodes.len();
        self.tube(&points, look, start);
        for (k, node) in self.nodes[first..].iter_mut().enumerate() {
            let f = k as f32 / (STEPS - 1) as f32;
            node.sway = ends[0] + (ends[1] - ends[0]) * f + 1.4 * 4.0 * f * (1.0 - f);
        }
    }

    /// A vine strand hanging `drop` metres from `a`, curling a little at its free end and
    /// swaying more the further down it hangs.
    fn strand(
        &mut self,
        rng: &mut Rng,
        (a, held): ([f32; 3], f32),
        start: f32,
        drop: f32,
        radius: f32,
        look: Look,
    ) {
        const STEPS: usize = 8;
        let (curl, at) = (rng.range(0.05, 0.15), rng.range(0.0, TAU));
        let mut points = [([0.0f32; 3], 0.0f32); STEPS];
        for (k, point) in points.iter_mut().enumerate() {
            let f = k as f32 / (STEPS - 1) as f32;
            let out = curl * f * f;
            *point = (
                [
                    a[0] + out * at.cos(),
                    a[1] - drop * f,
                    a[2] + out * at.sin(),
                ],
                radius * (1.0 - 0.5 * f),
            );
        }
        let first = self.nodes.len();
        self.tube(&points, look, start);
        for (k, node) in self.nodes[first..].iter_mut().enumerate() {
            let f = k as f32 / (STEPS - 1) as f32;
            node.sway = held + 0.9 * f;
        }
    }

    /// A branch from `start` along `dir`, bending upward, with children while `depth` lasts.
    #[allow(clippy::too_many_arguments)]
    fn branch(
        &mut self,
        rng: &mut Rng,
        start: [f32; 3],
        dir: [f32; 3],
        length: f32,
        radius: f32,
        depth: u32,
        look: Look,
        start_s: f32,
    ) {
        const STEPS: usize = 4;
        let mut points = [([0.0f32; 3], 0.0f32); STEPS];
        let (mut p, mut d) = (start, dir);
        for (k, point) in points.iter_mut().enumerate() {
            let f = k as f32 / (STEPS - 1) as f32;
            *point = (p, radius * (1.0 - 0.55 * f));
            d = normalise(add(
                add(d, [0.0, 0.28, 0.0]),
                [rng.range(-0.15, 0.15), 0.0, rng.range(-0.15, 0.15)],
            ));
            p = add(p, scale(d, length / (STEPS - 1) as f32));
        }
        let first = self.nodes.len();
        self.tube(&points, look, start_s);
        if depth == 0 {
            return;
        }
        for (k, &(at, r)) in points.iter().enumerate().take(STEPS - 1).skip(1) {
            let s = self.nodes[first + k].s;
            for _ in 0..2 {
                if rng.unit() < 0.6 {
                    let child = turn(dir, rng.range(0.5, 0.95), rng.range(0.0, TAU));
                    let shorter = length * rng.range(0.5, 0.7);
                    self.branch(rng, at, child, shorter, r * 0.7, depth - 1, look, s);
                }
            }
        }
    }
}

/// A branching glass tree, 2 to 4 m: a dark violet rim and amber sap. Gives its height and
/// reach.
fn tree(rng: &mut Rng, nodes: &mut Vec<Node>, tubes: &mut Vec<Tube>) -> (f32, f32) {
    let height = rng.range(2.0, 4.0);
    let look = Look {
        material: Material::Glass,
        rim: pick(rng, &TREE_RIMS),
        sap: pick(rng, &TREE_SAPS),
        tint: [0.78, 0.7, 0.95],
        body: [18.0, 8.0, 28.0],
        heart: [0.0; 3],
    };
    let mut b = Builder {
        nodes,
        tubes,
        height,
    };
    let (lean, lean_at) = (rng.range(0.0, 0.12), rng.range(0.0, TAU));
    let radius = 0.075 * height / 3.0;
    let trunk_top = 0.6 * height;
    const TRUNK: usize = 6;
    let mut trunk = [([0.0f32; 3], 0.0f32); TRUNK];
    for (k, point) in trunk.iter_mut().enumerate() {
        let f = k as f32 / (TRUNK - 1) as f32;
        let y = trunk_top * f - 0.08;
        let bend = lean * y + 0.03 * (f * 5.0 + lean_at).sin();
        *point = (
            [bend * lean_at.cos(), y, bend * lean_at.sin()],
            radius * (1.0 - 0.45 * f),
        );
    }
    let first = b.nodes.len();
    b.tube(&trunk, look, 0.0);
    // Main boughs from the upper trunk, and the leader going on up.
    for (k, &(at, r)) in trunk.iter().enumerate().take(TRUNK - 1).skip(2) {
        let s = b.nodes[first + k].s;
        let boughs = 1 + usize::from(rng.unit() < 0.5);
        for _ in 0..boughs {
            let dir = turn([0.0, 1.0, 0.0], rng.range(0.6, 1.1), rng.range(0.0, TAU));
            let length = height * rng.range(0.25, 0.38);
            b.branch(rng, at, dir, length, r * 0.7, 2, look, s);
        }
    }
    let (top, r) = trunk[TRUNK - 1];
    let s = b.nodes[first + TRUNK - 1].s;
    b.branch(rng, top, [0.0, 1.0, 0.0], height * 0.32, r, 2, look, s);
    // Vines draped from bough to bough, and a strand or two hanging free.
    let vine = vine_look(rng);
    let last = b.nodes.len();
    let high: [usize; 2] = [first, last];
    for _ in 0..1 + rng.below(3) {
        let i = high[0] + rng.below(high[1] - high[0]);
        let j = high[0] + rng.below(high[1] - high[0]);
        let (a, c) = (b.nodes[i].p, b.nodes[j].p);
        let held = [b.nodes[i].sway, b.nodes[j].sway];
        let from = b.nodes[i].s;
        let span = (a[0] - c[0]).hypot(a[2] - c[2]);
        if a[1] < 0.45 * height || c[1] < 0.45 * height {
            continue;
        }
        if (0.5..2.2).contains(&span) {
            let sag = span * rng.range(0.25, 0.6);
            b.swag((a, c), held, from, sag, 0.012, vine);
        } else {
            let drop = rng.range(0.4, 1.1) * height / 3.0;
            b.strand(rng, (a, held[0]), from, drop, 0.01, vine);
        }
    }
    (height, 0.45 * height)
}

/// A vine's look: a thin neon rim in emerald or teal, rose or amber sap.
fn vine_look(rng: &mut Rng) -> Look {
    Look {
        material: Material::Neon,
        rim: pick(rng, &VINE_RIMS),
        sap: pick(rng, &VINE_SAPS),
        tint: [0.7, 0.9, 0.8],
        body: [6.0, 18.0, 12.0],
        heart: [0.0; 3],
    }
}

/// A cluster of tall stems curling into fiddleheads: a teal rim and rose sap.
fn fiddleheads(rng: &mut Rng, nodes: &mut Vec<Node>, tubes: &mut Vec<Tube>) -> (f32, f32) {
    let size = rng.range(0.8, 1.25);
    let material = if rng.unit() < 0.5 {
        Material::Neon
    } else {
        Material::Glass
    };
    let look = Look {
        material,
        rim: pick(rng, &FERN_RIMS),
        sap: pick(rng, &FERN_SAPS),
        tint: [0.7, 0.94, 0.92],
        body: [8.0, 24.0, 22.0],
        heart: [0.0; 3],
    };
    let stems = 4 + rng.below(5);
    let tallest = 2.3 * size;
    let mut b = Builder {
        nodes,
        tubes,
        height: tallest,
    };
    const MOST: usize = 64;
    let mut points = [([0.0f32; 3], 0.0f32); MOST];
    for _ in 0..stems {
        let (r0, a0) = (rng.range(0.0, 0.3), rng.range(0.0, TAU));
        let base = [r0 * a0.cos(), -0.05, r0 * a0.sin()];
        let height = rng.range(0.9, 2.2) * size;
        let away = rng.range(0.0, TAU);
        let (ex, ez) = (away.cos(), away.sin());
        let lean = rng.range(0.05, 0.2);
        let thick = 0.028 * size;
        // Up the stem, leaning out a little more as it rises.
        let mut n = 0;
        let rise = 6;
        for k in 0..=rise {
            let f = k as f32 / rise as f32;
            let y = height * f;
            let out = lean * y * f;
            points[n] = ([base[0] + ex * out, base[1] + y, base[2] + ez * out], thick);
            n += 1;
        }
        // Then the coil: a curve whose bend tightens as it goes, outward and over.
        let (mut p, mut heading) = (points[n - 1].0, (2.0 * lean).atan());
        let mut bend = 1.0 / (rng.range(0.25, 0.4) * size);
        let (turns, ds) = (rng.range(1.1, 1.8) * TAU, 0.05 * size);
        let start = heading;
        while heading - start < turns && n < MOST {
            p = [
                p[0] + ds * heading.sin() * ex,
                p[1] + ds * heading.cos(),
                p[2] + ds * heading.sin() * ez,
            ];
            points[n] = (p, 0.0);
            n += 1;
            heading += bend * ds;
            bend *= (2.6 * ds / size).exp();
        }
        // Thinning from the stem to the coil's tip.
        let coil_from = rise + 1;
        for (k, point) in points[..n].iter_mut().enumerate() {
            let f = if k < coil_from {
                0.0
            } else {
                (k - coil_from + 1) as f32 / (n - coil_from).max(1) as f32
            };
            point.1 = thick * (1.0 - 0.6 * f);
        }
        b.tube(&points[..n], look, 0.0);
    }
    (tallest, 0.6 * size)
}

/// Low bulbs: a translucent emerald body with a glowing heart, and a few curled leaves.
fn bulbs(rng: &mut Rng, nodes: &mut Vec<Node>, tubes: &mut Vec<Tube>) -> (f32, f32) {
    let rim = pick(rng, &BULB_RIMS);
    let look = Look {
        material: Material::Translucent,
        rim,
        sap: scale(rim, 0.5),
        tint: [0.55, 0.95, 0.68],
        body: [18.0, 64.0, 34.0],
        heart: pick(rng, &BULB_HEARTS),
    };
    let leaf = Look {
        material: Material::Glass,
        heart: [0.0; 3],
        body: [6.0, 20.0, 10.0],
        ..look
    };
    let count = 1 + rng.below(3);
    let mut b = Builder {
        nodes,
        tubes,
        height: 1.6,
    };
    let mut tallest = 0.0f32;
    for k in 0..count {
        let (r0, a0) = if k == 0 {
            (0.0, 0.0)
        } else {
            (rng.range(0.35, 0.8), rng.range(0.0, TAU))
        };
        let (bx, bz) = (r0 * a0.cos(), r0 * a0.sin());
        // Two and a half times the first bulbs, so the heart reads from the path.
        let stem = rng.range(0.12, 0.6);
        let big = rng.range(0.22, 0.38);
        let tilt = rng.range(-0.1, 0.1);
        let bulb = [
            ([bx, -0.05, bz], 0.035),
            ([bx, stem, bz], 0.045),
            ([bx + tilt, stem + 0.6 * big, bz], big),
            ([bx + 1.6 * tilt, stem + 1.7 * big, bz], 0.25 * big),
            ([bx + 2.0 * tilt, stem + 2.2 * big, bz], 0.02),
        ];
        tallest = tallest.max(stem + 2.2 * big);
        b.tube(&bulb, look, 0.0);
        for _ in 0..2 {
            let a = rng.range(0.0, TAU);
            let (ex, ez) = (a.cos(), a.sin());
            let reach = rng.range(0.35, 0.7);
            let curl = [
                ([bx, 0.0, bz], 0.028),
                (
                    [bx + ex * 0.4 * reach, 0.6 * reach, bz + ez * 0.4 * reach],
                    0.024,
                ),
                ([bx + ex * reach, 0.8 * reach, bz + ez * reach], 0.018),
                (
                    [bx + ex * 1.2 * reach, 0.55 * reach, bz + ez * 1.2 * reach],
                    0.012,
                ),
            ];
            b.tube(&curl, leaf, 0.0);
        }
    }
    (tallest, 1.2)
}

/// Puffy glowing mushroom caps, each a soft cluster of spheres on a clear stem.
fn mushrooms(rng: &mut Rng, nodes: &mut Vec<Node>, tubes: &mut Vec<Tube>) -> (f32, f32) {
    let cap = Look {
        material: Material::Puffy,
        rim: pick(rng, &CAP_RIMS),
        sap: pick(rng, &CAP_GLOWS),
        tint: [0.9, 0.75, 0.7],
        body: pick(rng, &CAP_GLOWS).map(|c| c * 0.3),
        heart: [0.0; 3],
    };
    let stem_look = Look {
        material: Material::Translucent,
        rim: scale(cap.rim, 0.6),
        sap: cap.sap,
        tint: [0.9, 0.85, 0.8],
        body: [10.0, 8.0, 6.0],
        heart: [0.0; 3],
    };
    let count = 1 + rng.below(4);
    let mut b = Builder {
        nodes,
        tubes,
        height: 0.8,
    };
    let mut tallest = 0.0f32;
    for k in 0..count {
        let (r0, a0) = if k == 0 {
            (0.0, 0.0)
        } else {
            (rng.range(0.25, 0.6), rng.range(0.0, TAU))
        };
        let (bx, bz) = (r0 * a0.cos(), r0 * a0.sin());
        let tall = rng.range(0.2, 0.7);
        let size = rng.range(0.1, 0.22);
        let lean = [rng.range(-0.08, 0.08), rng.range(-0.08, 0.08)];
        let top = [bx + lean[0], tall, bz + lean[1]];
        b.tube(
            &[
                ([bx, -0.05, bz], 0.03 + 0.1 * size),
                (
                    [bx + 0.5 * lean[0], 0.5 * tall, bz + 0.5 * lean[1]],
                    0.025 + 0.08 * size,
                ),
                (top, 0.02 + 0.06 * size),
            ],
            stem_look,
            0.0,
        );
        // The cap: a middle puff and a ring of smaller ones round and a little below it.
        let puff = |b: &mut Builder, at: [f32; 3], r: f32| {
            b.tube(
                &[(at, r), ([at[0], at[1] + 0.3 * r, at[2]], 0.92 * r)],
                cap,
                0.0,
            );
        };
        puff(&mut b, [top[0], top[1] + 0.3 * size, top[2]], size);
        let ring = 4 + rng.below(3);
        for j in 0..ring {
            let a = j as f32 / ring as f32 * TAU + rng.range(-0.3, 0.3);
            let out = size * rng.range(0.8, 1.05);
            puff(
                &mut b,
                [top[0] + out * a.cos(), top[1], top[2] + out * a.sin()],
                size * rng.range(0.5, 0.7),
            );
        }
        tallest = tallest.max(tall + 1.6 * size);
    }
    (tallest, 0.9)
}

/// Foamy pods: plump bubbling glass hanging from the tip of a curved stalk.
fn pods(rng: &mut Rng, nodes: &mut Vec<Node>, tubes: &mut Vec<Tube>) -> (f32, f32) {
    let pod = Look {
        material: Material::Foamy,
        rim: pick(rng, &POD_RIMS),
        sap: pick(rng, &TREE_SAPS),
        tint: [0.75, 0.85, 0.95],
        body: pick(rng, &POD_RIMS).map(|c| c * 0.25),
        heart: [0.0; 3],
    };
    let stalk = Look {
        material: Material::Glass,
        body: [8.0, 14.0, 20.0],
        ..pod
    };
    let height = rng.range(0.7, 1.3);
    let mut b = Builder {
        nodes,
        tubes,
        height,
    };
    let (away, lean) = (rng.range(0.0, TAU), rng.range(0.15, 0.35));
    let (ex, ez) = (away.cos(), away.sin());
    const STEPS: usize = 6;
    let mut points = [([0.0f32; 3], 0.0f32); STEPS];
    for (k, point) in points.iter_mut().enumerate() {
        let f = k as f32 / (STEPS - 1) as f32;
        let out = lean * height * f * f;
        *point = (
            [
                ex * out,
                height * (f - 0.05) - 0.04 * f * f * height,
                ez * out,
            ],
            0.03 * (1.0 - 0.5 * f),
        );
    }
    b.tube(&points, stalk, 0.0);
    let tip = points[STEPS - 1].0;
    for _ in 0..1 + rng.below(3) {
        let a = rng.range(0.0, TAU);
        let (px, pz) = (0.12 * a.cos(), 0.12 * a.sin());
        let long = rng.range(0.28, 0.5);
        let fat = rng.range(0.08, 0.13);
        b.tube(
            &[
                (tip, 0.015),
                (
                    [tip[0] + 0.5 * px, tip[1] - 0.1 * long, tip[2] + 0.5 * pz],
                    0.6 * fat,
                ),
                ([tip[0] + px, tip[1] - 0.45 * long, tip[2] + pz], fat),
                (
                    [tip[0] + 1.1 * px, tip[1] - 0.85 * long, tip[2] + 1.1 * pz],
                    0.7 * fat,
                ),
                ([tip[0] + 1.1 * px, tip[1] - long, tip[2] + 1.1 * pz], 0.02),
            ],
            pod,
            0.0,
        );
    }
    (height, 0.5)
}

/// A clump of candy-glass reeds: saturated, nearly opaque, glinting.
fn reeds(rng: &mut Rng, nodes: &mut Vec<Node>, tubes: &mut Vec<Tube>) -> (f32, f32) {
    let colour = pick(rng, &CANDY);
    let look = Look {
        material: Material::Candy,
        rim: colour.map(|c| (c * 1.2).min(255.0)),
        sap: pick(rng, &TREE_SAPS),
        tint: [0.9, 0.7, 0.8],
        body: colour.map(|c| c * 0.45),
        heart: [0.0; 3],
    };
    let tallest = rng.range(0.9, 1.8);
    let mut b = Builder {
        nodes,
        tubes,
        height: tallest,
    };
    for _ in 0..6 + rng.below(9) {
        let (r0, a0) = (rng.range(0.0, 0.35), rng.range(0.0, TAU));
        let base = [r0 * a0.cos(), -0.05, r0 * a0.sin()];
        let tall = tallest * rng.range(0.5, 1.0);
        let (lx, lz) = (rng.range(-0.15, 0.15), rng.range(-0.15, 0.15));
        let thick = rng.range(0.014, 0.024);
        let points: [([f32; 3], f32); 4] = std::array::from_fn(|k| {
            let f = k as f32 / 3.0;
            (
                [
                    base[0] + lx * f * f,
                    base[1] + tall * f,
                    base[2] + lz * f * f,
                ],
                thick * (1.0 - 0.6 * f),
            )
        });
        b.tube(&points, look, 0.0);
    }
    (tallest, 0.45)
}

/// How far a plant of `kind` keeps from the camera's path, metres.
fn room(kind: Kind) -> f32 {
    match kind {
        Kind::Tree => 2.6,
        Kind::Fiddlehead => 2.0,
        Kind::Bulb | Kind::Mushroom | Kind::Pod => 1.6,
        Kind::Reed => 1.4,
        Kind::Vine => 0.0,
    }
}

/// A plant of `kind` at `at` on the ground, built into the tables.
fn grow(
    rng: &mut Rng,
    ground: &Ground,
    kind: Kind,
    [x, z]: [f32; 2],
    (plants, tubes, nodes): (&mut Vec<Plant>, &mut Vec<Tube>, &mut Vec<Node>),
) {
    let first = tubes.len() as u32;
    let (height, reach) = match kind {
        Kind::Tree => tree(rng, nodes, tubes),
        Kind::Fiddlehead => fiddleheads(rng, nodes, tubes),
        Kind::Bulb => bulbs(rng, nodes, tubes),
        Kind::Mushroom => mushrooms(rng, nodes, tubes),
        Kind::Pod => pods(rng, nodes, tubes),
        Kind::Reed => reeds(rng, nodes, tubes),
        Kind::Vine => unreachable!("vines are grown where they hang"),
    };
    plants.push(Plant {
        x,
        y: ground.land(x, z),
        z,
        kind,
        height,
        reach,
        phase: rng.range(0.0, TAU),
        tubes: (first, tubes.len() as u32),
    });
}

/// Vines grown where they hang: swagged between neighbouring ash trunks at the clearing's
/// edge, a few metres up and sagging to head height, thick enough to read from the path, and spilling over the ruin's blocks to the ground.
fn vines(
    rng: &mut Rng,
    ground: &Ground,
    (path, wall, ash): (&[[f32; 2]], &Wall, &[Ash]),
    (plants, tubes, nodes): (&mut Vec<Plant>, &mut Vec<Tube>, &mut Vec<Node>),
) {
    let mut add =
        |rng: &mut Rng, [x, z]: [f32; 2], height: f32, reach: f32, first: u32, tubes_now: u32| {
            plants.push(Plant {
                x,
                y: ground.land(x, z),
                z,
                kind: Kind::Vine,
                height,
                reach,
                phase: rng.range(0.0, TAU),
                tubes: (first, tubes_now),
            });
        };
    // Between ash trunks.
    for (i, a) in ash.iter().enumerate() {
        for b in &ash[i + 1..] {
            let span = (a.x - b.x).hypot(a.z - b.z);
            let mid = [(a.x + b.x) * 0.5, (a.z + b.z) * 0.5];
            if !(3.5..16.0).contains(&span)
                || !near_any(path, mid[0], mid[1], 60.0)
                || rng.unit() > 0.9
            {
                continue;
            }
            let y = ground.land(mid[0], mid[1]);
            let (ux, uz) = ((b.x - a.x) / span, (b.z - a.z) / span);
            let (ha, hb) = (rng.range(4.0, 7.0), rng.range(4.0, 7.0));
            let pa = [
                a.x + ux * a.radius - mid[0],
                a.y + ha - y,
                a.z + uz * a.radius - mid[1],
            ];
            let pb = [
                b.x - ux * b.radius - mid[0],
                b.y + hb - y,
                b.z - uz * b.radius - mid[1],
            ];
            // Down to about head height, or a little lower.
            let low = rng.range(1.7, 3.0);
            let sag = (pa[1].min(pb[1]) - low).max(0.5);
            let first = tubes.len() as u32;
            let mut builder = Builder {
                nodes,
                tubes,
                height: ha.max(hb),
            };
            let look = vine_look(rng);
            builder.swag((pa, pb), [0.0, 0.0], 0.0, sag, 0.06, look);
            // A strand or two hanging from the low middle of the swag.
            let lowest = [
                (pa[0] + pb[0]) * 0.5,
                (pa[1] + pb[1]) * 0.5 - sag,
                (pa[2] + pb[2]) * 0.5,
            ];
            for _ in 0..rng.below(3) {
                let along = rng.range(-0.25, 0.25);
                let at = [
                    lowest[0] + (pb[0] - pa[0]) * along,
                    lowest[1] + sag * 4.0 * along * along,
                    lowest[2] + (pb[2] - pa[2]) * along,
                ];
                let drop = rng.range(0.4, 1.0);
                builder.strand(rng, (at, 1.2), 0.0, drop, 0.04, look);
            }
            let now = tubes.len() as u32;
            add(rng, mid, ha.max(hb), 0.5 * span, first, now);
        }
    }
    // Over the ruin.
    for stone in &wall.stones {
        if rng.unit() > 0.18 {
            continue;
        }
        let [cx, _, cz] = stone.centre;
        let y = ground.land(cx, cz);
        let top = stone.corners.iter().map(|c| c[1]).fold(f32::MIN, f32::max) - y;
        let first = tubes.len() as u32;
        let mut builder = Builder {
            nodes,
            tubes,
            height: top.max(0.3),
        };
        let look = vine_look(rng);
        let reach = 0.8 * stone.reach;
        for _ in 0..2 + rng.below(2) {
            let a = rng.range(0.0, TAU);
            let (ex, ez) = (a.cos(), a.sin());
            let o = rng.range(-0.15, 0.15) * reach;
            let points = [
                ([-ez * o, top + 0.02, ex * o], 0.012),
                (
                    [
                        ex * 0.7 * reach - ez * o,
                        top + 0.01,
                        ez * 0.7 * reach + ex * o,
                    ],
                    0.012,
                ),
                (
                    [ex * (reach + 0.06), 0.65 * top, ez * (reach + 0.06)],
                    0.011,
                ),
                ([ex * (reach + 0.1), 0.3 * top, ez * (reach + 0.1)], 0.01),
                ([ex * (reach + 0.22), 0.0, ez * (reach + 0.22)], 0.008),
            ];
            let from = builder.nodes.len();
            builder.tube(&points, look, 0.0);
            for (k, node) in builder.nodes[from..].iter_mut().enumerate() {
                node.sway = 0.05 + 0.08 * k as f32;
            }
        }
        let now = tubes.len() as u32;
        add(rng, [cx, cz], top + 0.1, reach + 0.3, first, now);
    }
}

impl Glass {
    /// The plants for `seed`: trees and fiddleheads at the clearing's shaded edges where the
    /// tree ferns stood, bulbs out in the clearing, clear of the path and the wall.
    pub fn new(seed: u64, ground: &Ground, drift: &Drift, wall: &Wall, ash: &[Ash]) -> Self {
        let mut rng = Rng::new(seed ^ 0x9e37_79b9);
        let clumps = Perlin::new(rng.next_u64());
        let path = scene::path_points(drift);
        let (mut plants, mut tubes, mut nodes) = (Vec::new(), Vec::new(), Vec::new());
        let mut spots = Vec::new();
        let cell = 2.6;
        let n = (GLASS_RANGE / cell).ceil() as i32;
        for j in -n..=n {
            for i in -n..=n {
                let x = i as f32 * cell + rng.range(-1.1, 1.1);
                let z = j as f32 * cell + rng.range(-1.1, 1.1);
                let roll = rng.unit();
                let pick = rng.unit();
                if x.hypot(z) > GLASS_RANGE {
                    continue;
                }
                let b = ground.bush_at(x, z);
                let edge = (0.03..0.97).contains(&b);
                let share = if edge {
                    0.3
                } else if b < 0.03 {
                    0.06
                } else {
                    0.0
                };
                let clump =
                    (0.75 + 1.5 * clumps.fbm2(x / 18.0, z / 18.0, 2, 2.0, 0.5)).clamp(0.15, 1.0);
                if roll >= share * clump {
                    continue;
                }
                let kind = match (edge, pick) {
                    (true, p) if p < 0.38 => Kind::Tree,
                    (true, p) if p < 0.62 => Kind::Fiddlehead,
                    (true, p) if p < 0.76 => Kind::Reed,
                    (true, p) if p < 0.9 => Kind::Pod,
                    (true, _) => Kind::Mushroom,
                    (false, p) if p < 0.2 => Kind::Fiddlehead,
                    (false, p) if p < 0.5 => Kind::Bulb,
                    (false, p) if p < 0.75 => Kind::Mushroom,
                    (false, p) if p < 0.88 => Kind::Reed,
                    (false, _) => Kind::Pod,
                };
                if near_any(&path, x, z, room(kind)) || near_any(&wall.line, x, z, 1.6) {
                    continue;
                }
                spots.push([x, z]);
                grow(
                    &mut rng,
                    ground,
                    kind,
                    [x, z],
                    (&mut plants, &mut tubes, &mut nodes),
                );
            }
        }
        // And beside the camera's path every PATH_EVERY metres or so, so the eye passes close
        // by some of each form.
        let mut k = 0;
        while k + 1 < path.len() {
            let ([px, pz], [qx, qz]) = (path[k], path[k + 1]);
            k += (PATH_EVERY / 0.1) as usize;
            let (tx, tz) = (qx - px, qz - pz);
            let l = tx.hypot(tz).max(1e-6);
            let side = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
            let off = rng.range(2.8, 5.5);
            let (x, z) = (px - side * tz / l * off, pz + side * tx / l * off);
            let pick = rng.unit();
            let kind = match pick {
                p if p < 0.3 => Kind::Tree,
                p if p < 0.48 => Kind::Fiddlehead,
                p if p < 0.66 => Kind::Bulb,
                p if p < 0.78 => Kind::Mushroom,
                p if p < 0.89 => Kind::Pod,
                _ => Kind::Reed,
            };
            if rng.unit() > 0.75
                || near_any(&path, x, z, room(kind))
                || near_any(&wall.line, x, z, 1.6)
                || near_any(&spots, x, z, 2.0)
            {
                continue;
            }
            spots.push([x, z]);
            grow(
                &mut rng,
                ground,
                kind,
                [x, z],
                (&mut plants, &mut tubes, &mut nodes),
            );
        }
        vines(
            &mut rng,
            ground,
            (&path, wall, ash),
            (&mut plants, &mut tubes, &mut nodes),
        );
        let segments = tubes.iter().map(|t: &Tube| t.count as usize - 1).sum();
        let pulses = std::array::from_fn(|k| {
            let w = 0.5 - 0.5 * (TAU * k as f32 / PULSES as f32).cos();
            w * w * w
        });
        Self {
            cascade: [0.0; 2],
            wet: 0.0,
            placed: vec![([0.0; 4], false); nodes.len()],
            plants,
            tubes,
            nodes,
            segs: Vec::with_capacity(segments),
            behind: Vec::new(),
            row_cost: Vec::new(),
            shading: Shading {
                emit: 0.0,
                ambient: 0.0,
                glint: 0.0,
                half: [0.0, 0.0, 1.0],
                cap: 0.3,
                flow: 0.0,
                pulses,
                cascade: [0.0; 2],
                wet: 0.0,
                drip: 0.0,
            },
        }
    }

    /// Where the plants stand on the ground (x, z), but for the vines, which hang.
    pub fn plant_spots(&self) -> impl Iterator<Item = [f32; 2]> + '_ {
        self.plants
            .iter()
            .filter(|p| p.kind != Kind::Vine)
            .map(|p| [p.x, p.z])
    }

    /// The colour of plant `k`'s sap, sRGB at full glow: its pollen floats in it.
    pub fn sap_of(&self, k: usize) -> [f32; 3] {
        let p = &self.plants[k];
        self.tubes
            .get(p.tubes.0 as usize)
            .map_or([200.0, 160.0, 90.0], |t| t.look.sap)
    }

    /// The segments made ready last frame.
    pub fn ready(&self) -> usize {
        self.segs.len()
    }

    /// The segments the plants were built with.
    pub fn segment_count(&self) -> usize {
        self.segs.capacity()
    }

    /// This frame's segments made ready, swayed by `wind` at `time` and culled to `view`
    /// on a `rows`-high frame `columns` wide. Allocates nothing once the frame's size is set.
    pub fn prepare(
        &mut self,
        view: &View,
        light: &Light,
        wind: &Wind,
        time: f64,
        (columns, rows): (usize, usize),
    ) {
        if self.row_cost.len() != rows + 1 {
            // Only when the frame's size changes.
            self.row_cost = vec![0.0; rows + 1];
        }
        self.row_cost.fill(0.0);
        let capacity = self.segs.capacity();
        self.segs.clear();
        // The light: the sun's, or the moon's once it has gone.
        let t = light.towards_sun;
        let towards = normalise([
            t[0] * view.right[0] + t[2] * view.right[2],
            t[1],
            -(t[0] * view.forward[0] + t[2] * view.forward[2]),
        ]);
        let shining = if t[1] > -0.05 {
            luma(light.direct).min(1.0)
        } else {
            0.0
        };
        self.shading = Shading {
            emit: emission(light.altitude),
            ambient: (luma(light.ambient) / 0.25).min(1.0),
            glint: shining,
            half: normalise(add(towards, [0.0, 0.0, 1.0])),
            // Never above the rule's peaks, however bright the frame's own light may go.
            cap: light.peak.min(GLASS_CEILING),
            flow: (time * PULSE_SPEED).rem_euclid(1.0) as f32,
            pulses: self.shading.pulses,
            cascade: self.cascade,
            wet: self.wet.clamp(0.0, 1.0),
            drip: time.rem_euclid(DRIP_PERIOD) as f32,
        };
        let altitude = light.altitude;
        let tw = time.rem_euclid(SWELL_PERIOD * 64.0) as f32;
        let (w, h) = (columns as f32, rows as f32);
        for plant in &self.plants {
            let (dx, dz) = (plant.x - view.eye[0], plant.z - view.eye[2]);
            let distance = dx.hypot(dz);
            if distance > DRAW_RANGE {
                continue;
            }
            let middle = view.camera([plant.x, plant.y + 0.5 * plant.height, plant.z]);
            let size = plant.reach + plant.height;
            if middle[2] < -size || middle[0].abs() > middle[2].max(0.0) * view.half_field() + size
            {
                continue;
            }
            let (hz, reach) = match plant.kind {
                Kind::Tree => (0.35, 0.06 * plant.height),
                Kind::Fiddlehead => (0.5, 0.1 * plant.height),
                Kind::Bulb => (0.8, 0.05),
                Kind::Mushroom => (0.9, 0.03),
                Kind::Pod => (0.6, 0.08 * plant.height),
                Kind::Reed => (0.7, 0.08 * plant.height),
                Kind::Vine => (0.3, 0.25),
            };
            let [sx, sz] = wind.sway(plant.x, plant.z, reach, hz, plant.phase);
            let haze = (1.0 - (-distance / light.haze).exp()) * light.haze_most;
            // Each plant wakes at dusk, and sleeps at dawn, at its own height of the sun; at
            // night each swells and settles slowly, out of step with the rest.
            let own = (1.0 - haze) * plant_glow(plant.phase, altitude, tw);
            for tube in &self.tubes[plant.tubes.0 as usize..plant.tubes.1 as usize] {
                let range = tube.first as usize..(tube.first + tube.count) as usize;
                for k in range.clone() {
                    let node = &self.nodes[k];
                    let p = [
                        plant.x + node.p[0] + sx * node.sway,
                        plant.y + node.p[1],
                        plant.z + node.p[2] + sz * node.sway,
                    ];
                    let c = view.camera(p);
                    if c[2] < NEAR {
                        self.placed[k].1 = false;
                        continue;
                    }
                    let (px, py) = view.screen(c);
                    self.placed[k] = ([px, py, c[2], view.scale(c)], true);
                }
                for k in range.start..range.end - 1 {
                    let ((a, a_in), (b, b_in)) = (self.placed[k], self.placed[k + 1]);
                    if !(a_in && b_in) || self.segs.len() == capacity {
                        continue;
                    }
                    let (na, nb) = (&self.nodes[k], &self.nodes[k + 1]);
                    let r = [na.r * a[3], nb.r * b[3]];
                    if r[0].max(r[1]) < LEAST_RADIUS {
                        continue;
                    }
                    let pad = r[0].max(r[1]) + 1.0;
                    let x0 = (a[0].min(b[0]) - pad).max(0.0);
                    let x1 = (a[0].max(b[0]) + pad).min(w);
                    let y0 = (a[1].min(b[1]) - pad).max(0.0);
                    let y1 = (a[1].max(b[1]) + pad).min(h);
                    if x0 >= x1 || y0 >= y1 {
                        continue;
                    }
                    let ab = [b[0] - a[0], b[1] - a[1]];
                    let bounds = [x0 as i32, y0 as i32, x1.ceil() as i32, y1.ceil() as i32];
                    let cost = (bounds[2] - bounds[0]) as f32;
                    self.row_cost[bounds[1] as usize] += cost;
                    self.row_cost[bounds[3] as usize] -= cost;
                    self.segs.push(Seg {
                        a: [a[0], a[1]],
                        ab,
                        inv: 1.0 / (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-6),
                        r,
                        wr: [na.r, nb.r],
                        z: [a[2], b[2]],
                        s: [na.s, nb.s],
                        v: [
                            (na.s - tube.start) / tube.length.max(1e-3),
                            (nb.s - tube.start) / tube.length.max(1e-3),
                        ],
                        bounds,
                        look: tube.look,
                        phase: plant.phase / TAU,
                        own,
                    });
                }
            }
        }
        // The cost of each row, from its changes.
        let mut running = 0.0;
        for c in &mut self.row_cost {
            running += *c;
            *c = running.max(0.0) + 1.0;
        }
    }

    /// The segments made ready, drawn over `buffers` in bands of rows, one a share of `pool`.
    pub fn draw(&mut self, buffers: &mut Buffers, pool: &Pool) {
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        if self.segs.is_empty() {
            return;
        }
        if self.behind.len() != w * h {
            // Only when the frame's size changes.
            self.behind = vec![0; w * h];
        }
        self.behind.copy_from_slice(&buffers.fb.pixels[..w * h]);
        let frame = Frame {
            segs: &self.segs,
            behind: &self.behind,
            shading: &self.shading,
            width: w,
            height: h,
        };
        if pool.shares() <= 1 {
            frame.band(
                &mut buffers.fb.pixels[..w * h],
                &mut buffers.depth[..w * h],
                0,
            );
            return;
        }
        let row_cost = &self.row_cost;
        // More bands than shares, dealt as the shares come free.
        let starts = costed_starts(h, MAX_BANDS, |y| row_cost[y]);
        let mut bands = split_bands(&mut buffers.fb.pixels[..w * h], w, &starts)
            .into_iter()
            .zip(split_bands(&mut buffers.depth[..w * h], w, &starts))
            .enumerate()
            .map(|(b, (pixels, depth))| (pixels, depth, starts[b]));
        let bands: [_; MAX_BANDS] = std::array::from_fn(|_| Mutex::new(bands.next()));
        pool.deal(MAX_BANDS, &|_, b| {
            if let Some((pixels, depth, first)) =
                render::take(&bands, b).filter(|band| !band.0.is_empty())
            {
                frame.band(pixels, depth, first);
            }
        });
    }
}

/// What the bands share while the glass is drawn.
struct Frame<'a> {
    segs: &'a [Seg],
    behind: &'a [u32],
    shading: &'a Shading,
    width: usize,
    height: usize,
}

fn unpack(p: u32) -> [f32; 3] {
    [
        ((p >> 16) & 0xff) as f32,
        ((p >> 8) & 0xff) as f32,
        (p & 0xff) as f32,
    ]
}

impl Frame<'_> {
    /// Draws every segment that reaches the rows of `pixels` and `depths`, from `first_row`.
    fn band(&self, pixels: &mut [u32], depths: &mut [f32], first_row: usize) {
        let w = self.width;
        let rows = pixels.len() / w.max(1);
        let (top, bottom) = (first_row as i32, (first_row + rows) as i32);
        let sh = self.shading;
        for seg in self.segs {
            let [x0, y0, x1, y1] = seg.bounds;
            let (from, to) = (y0.max(top), y1.min(bottom));
            for y in from..to {
                let py = y as f32 + 0.5;
                let row = (y - top) as usize * w;
                for x in x0..x1 {
                    let px = x as f32 + 0.5;
                    let (dx, dy) = (px - seg.a[0], py - seg.a[1]);
                    let along = (dx * seg.ab[0] + dy * seg.ab[1]) * seg.inv;
                    // No start caps: the segment before, or the limb a branch grows from,
                    // covers the joint with its own round end, so no seam rings the knuckle.
                    if along < 0.0 {
                        continue;
                    }
                    let along = along.clamp(0.0, 1.0);
                    let r = seg.r[0] + (seg.r[1] - seg.r[0]) * along;
                    let (qx, qy) = (dx - seg.ab[0] * along, dy - seg.ab[1] * along);
                    let d2 = qx * qx + qy * qy;
                    let edge = r + 0.5;
                    if d2 >= edge * edge {
                        continue;
                    }
                    let d = d2.sqrt();
                    let u = (d / r.max(1e-3)).min(1.0);
                    let t = (1.0 - u * u).sqrt();
                    let wr = seg.wr[0] + (seg.wr[1] - seg.wr[0]) * along;
                    let z = seg.z[0] + (seg.z[1] - seg.z[0]) * along - t * wr;
                    let i = row + x as usize;
                    if z > depths[i] + 0.02 {
                        continue;
                    }
                    self.shade(
                        seg,
                        sh,
                        (x, y),
                        (qx, qy, d),
                        (u, t, along, r),
                        z,
                        &mut pixels[i],
                        &mut depths[i],
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn shade(
        &self,
        seg: &Seg,
        sh: &Shading,
        (x, y): (i32, i32),
        (qx, qy, d): (f32, f32, f32),
        (u, t, along, r): (f32, f32, f32, f32),
        z: f32,
        pixel: &mut u32,
        depth: &mut f32,
    ) {
        let look = &seg.look;
        // The normal across the tube on the screen: out from its axis, as far as the rim.
        let (nx, ny) = if d > 1e-4 {
            (qx / d * u, qy / d * u)
        } else {
            (0.0, 0.0)
        };
        // What shows through, bent by the normal and tinted, the thick middle darker.
        let bent = |dx: f32, dy: f32| {
            let sx = (x as f32 + dx).clamp(0.0, (self.width - 1) as f32) as usize;
            let sy = (y as f32 + dy).clamp(0.0, (self.height - 1) as f32) as usize;
            unpack(self.behind[sy * self.width + sx])
        };
        let m = look.material.params();
        let back = bent(nx * m.refract * r, ny * m.refract * r);
        let through = m.through - m.thick * t;
        let mut c = [
            back[0] * look.tint[0] * through,
            back[1] * look.tint[1] * through,
            back[2] * look.tint[2] * through,
        ];
        // Its own light: the rim, the body, the sap pulsing up, the heart, the glint.
        let fresnel = (1.0 - t).powi(m.rim_power);
        let rim = fresnel * (0.6 * sh.ambient + m.rim * sh.emit) * (1.0 + 0.35 * sh.wet);
        let s = seg.s[0] + (seg.s[1] - seg.s[0]) * along;
        let f = (s * PULSE_PER_METRE - sh.flow + seg.phase).rem_euclid(1.0);
        let pulse = sh.pulses[((f * PULSES as f32) as usize).min(PULSES - 1)];
        // The sap is a thin bright thread down the middle, not the whole body.
        let t2 = t * t;
        let core = t2 * t2 * t2 * t2;
        let mut sap = core * (0.15 + 0.85 * pulse) * sh.emit * m.sap;
        let mut body = (0.15 + 0.35 * t) * sh.emit * m.body;
        // Rain beads on wet glass and catches its own glow and the sky's light.
        let (mut bead, mut rim_dark, mut spec) = (0.0, 0.0, 0.0);
        if sh.wet > 0.0 {
            // Measured straight across the tube and straight on past its end, in radii, so
            // the drops carry on over a round end, a dome's top, as over the tube.
            let length = seg.ab[0].hypot(seg.ab[1]);
            let radius = (seg.wr[0] + (seg.wr[1] - seg.wr[0]) * along).max(0.005);
            let pixels = (seg.r[0] + (seg.r[1] - seg.r[0]) * along).max(0.5);
            // A piece shorter than it is wide, a dome or a bulb, has no way along to speak
            // of: there the drops are measured up the screen, sliding down it.
            let (along_x, along_y) = if length >= pixels {
                (seg.ab[0] / length, seg.ab[1] / length)
            } else {
                (0.0, -1.0)
            };
            // Out from the axis: across it, and on past the end where a round end has the
            // pixel; on the tube itself that second part is nothing.
            let across = (qx * along_y - qy * along_x) / pixels;
            let beyond = (qx * along_x + qy * along_y) / pixels;
            let way = s / radius + beyond;
            // On a wide tube the drops keep to about a near stem's size on the screen.
            let fine = (pixels / 12.0).max(1.0);
            let drop = materials::droplets(way * fine, across * fine, seg.phase, sh.drip, sh.wet);
            bead = drop.core + TRAIL_LIGHT * drop.trail;
            // The dark rims and the glints' points only where a drop spans pixels enough to
            // show them: on a near tube. On a thin one a drop is a pixel or two, and all glint.
            let near = ((pixels - 3.0) / 4.0).clamp(0.0, 1.0);
            rim_dark = drop.rim * near;
            spec = drop.spec * near + FAR_GLINT * drop.core * (1.0 - near);
        }
        if sh.cascade[1] > 0.0 {
            // The cascade's bright front, half a metre deep, lighting the sap and the glass.
            let d = (s - sh.cascade[0]) * 2.0;
            let wave = sh.cascade[1] * (-(d * d)).exp();
            // The thread swells to fill the tube as the front passes.
            sap = sap * (1.0 + 2.0 * wave) + wave * t2 * t2 * sh.emit * m.sap * 0.8;
            body *= 1.0 + 1.5 * wave;
        }
        if m.foam > 0.0 {
            // Bubbles ride along the tube: which side of the axis, from the cross product.
            let side = if qx * seg.ab[1] - qy * seg.ab[0] >= 0.0 {
                1.0
            } else {
                -1.0
            };
            body += m.foam * materials::bubbles(s, side * u) * (0.4 + 0.6 * t) * sh.emit;
        }
        let v = seg.v[0] + (seg.v[1] - seg.v[0]) * along - 0.5;
        let t4 = t2 * t2;
        let heart = t4 * t4 * t4 * t4 * sh.emit * (-(v * v) / 0.02).exp();
        // The fake normal in screen axes, up being minus the row.
        let n = [nx, -ny, t];
        let facing = n[0] * sh.half[0] + n[1] * sh.half[1] + n[2] * sh.half[2];
        let glint = if sh.glint > 0.0 && facing > 0.9 {
            let g = (facing - 0.9) * 10.0;
            g * g * g * g * sh.glint * 160.0 * m.glint
        } else {
            0.0
        };
        for (k, c) in c.iter_mut().enumerate() {
            *c += seg.own
                * (look.rim[k] * rim
                    + look.body[k] * body
                    + look.sap[k] * sap
                    + look.heart[k] * heart
                    + glint);
        }
        let c = if rim_dark > 0.0 {
            c.map(|v| v * (1.0 - 0.6 * rim_dark))
        } else {
            c
        };
        let c = cap_luma(c, sh.cap);
        // A drop is a lens: the glass's own light through it, brighter, a little over the
        // cap; and the faint wet trail above it the same, fainter.
        let c = if bead > 0.0 {
            let brighter = c.map(|v| v * (1.0 + LENS * bead));
            cap_luma(brighter, sh.cap + LENS_OVER * bead)
        } else {
            c
        };
        // A drop's glint stands over the glass's cap, as far as a small core may, where the
        // moon, the garden's light or the plant's own catches it.
        let c = if spec > 0.0 {
            let catch = (0.4 * sh.emit + 0.6 * sh.ambient + 2.0 * sh.glint).min(1.0);
            let lit: [f32; 3] = std::array::from_fn(|k| c[k] + SPEC_RGB[k] * spec * catch);
            // Only a glint's very middle stands as high as a small core.
            cap_luma(lit, sh.cap + (SPEC_CAP - sh.cap) * spec * spec * spec)
        } else {
            c
        };
        // The edge, anti-aliased over what was there; a soft material fades out over its
        // whole radius, like a puff of glowing fog.
        let mut cover = (r + 0.5 - d).clamp(0.0, 1.0);
        if m.soft {
            cover *= (1.6 * t).min(1.0);
        }
        let c = if cover < 1.0 {
            let was = unpack(*pixel);
            std::array::from_fn(|k| was[k] + (c[k] - was[k]) * cover)
        } else {
            c
        };
        let threshold = bayer_threshold(x as usize, y as usize);
        *pixel = 0xff00_0000
            | u32::from(dither_channel(c[0], threshold)) << 16
            | u32::from(dither_channel(c[1], threshold)) << 8
            | u32::from(dither_channel(c[2], threshold));
        if cover >= 0.5 {
            *depth = z.min(*depth);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{camera::Pose, scene::Ground, sky};

    fn place(seed: u64) -> (Ground, Drift, Wall, Glass) {
        let ground = Ground::new(seed);
        let drift = Drift::along(seed, f64::from(ground.contour_bearing()));
        let wall = Wall::new(seed, &ground, &drift);
        let flora = crate::garden::flora::Flora::new(seed, &ground);
        let glass = Glass::new(seed, &ground, &drift, &wall, &flora.ash);
        (ground, drift, wall, glass)
    }

    #[test]
    fn the_glow_follows_the_dark() {
        assert!((emission(30.0) - DAY_EMIT).abs() < 1e-6);
        assert!((emission(-20.0) - 1.0).abs() < 1e-6);
        let gloaming = emission(-2.0);
        assert!(gloaming > DAY_EMIT + 0.2 && gloaming < 0.95, "{gloaming}");
        // At golden hour, the sun 5 degrees up, the glass is plainly awake but restrained.
        let golden = emission(5.0);
        assert!((0.4..0.7).contains(&golden), "golden hour {golden}");
        // Never falling as the sun goes down.
        let mut last = 0.0;
        for a in (-200..=400).rev() {
            let e = emission(a as f32 / 10.0);
            assert!(e >= last - 1e-6);
            last = e;
        }
    }

    #[test]
    fn three_forms_grow_round_the_clearing_clear_of_the_path_and_the_wall() {
        for seed in [1, 7, 42] {
            let (ground, drift, wall, glass) = place(seed);
            let count = |k: Kind| glass.plants.iter().filter(|p| p.kind == k).count();
            let kinds = [
                Kind::Tree,
                Kind::Fiddlehead,
                Kind::Bulb,
                Kind::Mushroom,
                Kind::Pod,
                Kind::Reed,
                Kind::Vine,
            ];
            let counts = kinds.map(count);
            eprintln!(
                "seed {seed}: {counts:?} (tree, fiddlehead, bulb, mushroom, pod, reed, vine), {} segments",
                glass.segment_count()
            );
            assert!(
                counts[..2].iter().all(|&n| n >= 12) && counts[2..].iter().all(|&n| n >= 4),
                "{seed}: {counts:?}"
            );
            // Vines swagged between ash trunks: they hang high.
            let swags = glass
                .plants
                .iter()
                .filter(|p| p.kind == Kind::Vine && p.height > 3.0)
                .count();
            eprintln!("seed {seed}: {swags} swags");
            // The ash stand back from the clearing, so only a few pairs are near enough.
            assert!(swags >= 1, "{seed}: {swags} swags");
            let path = scene::path_points(&drift);
            for p in glass.plants.iter().filter(|p| p.kind != Kind::Vine) {
                assert!(!near_any(&path, p.x, p.z, 1.1), "{seed}: {p:?} on the path");
                assert!(
                    !near_any(&wall.line, p.x, p.z, 1.5),
                    "{seed}: {p:?} on the wall"
                );
                // Trees and fiddleheads at the edge, none deep in the bush.
                assert!(ground.bush_at(p.x, p.z) < 0.97, "{seed}: {p:?}");
            }
            // Beside the path, so the eye passes close by each form: within 6 m of it.
            let beside = |k: Kind| {
                glass
                    .plants
                    .iter()
                    .filter(|p| p.kind == k && near_any(&path, p.x, p.z, 6.0))
                    .count()
            };
            let near: [usize; 6] = std::array::from_fn(|k| beside(kinds[k]));
            eprintln!("seed {seed}: beside the path {near:?}");
            // Without the path pass no tree stands this close, and few plants of any kind.
            assert!(
                near[0] >= 1 && near.iter().sum::<usize>() >= 8,
                "{seed}: beside the path {near:?}"
            );
            // Sizes as briefed: trees 2 to 4 m, bulbs low.
            for p in &glass.plants {
                match p.kind {
                    Kind::Tree => assert!((2.0..=4.0).contains(&p.height)),
                    // Knee high: two and a half times the first bulbs.
                    Kind::Bulb => assert!((0.4..1.6).contains(&p.height), "{p:?}"),
                    Kind::Fiddlehead => assert!(p.height < 3.0),
                    Kind::Mushroom => assert!(p.height < 1.2, "{p:?}"),
                    Kind::Pod => assert!(p.height < 1.5, "{p:?}"),
                    Kind::Reed => assert!(p.height < 2.0, "{p:?}"),
                    Kind::Vine => assert!(p.height < 8.0, "{p:?}"),
                }
            }
        }
    }

    #[test]
    fn the_bulbs_glow_from_a_heart() {
        // At night a bulb glows from its heart: without it the bulb is clearly dimmer (its rim
        // already reaches the ceiling, so the mean tells, not the brightest pixel).
        let (lit, _) = one_plant(Kind::Bulb, -25.0, 1.6);
        let (dark, drawn) = one_plant_with(Kind::Bulb, -25.0, 1.6, |glass| {
            for tube in &mut glass.tubes {
                tube.look.heart = [0.0; 3];
            }
        });
        assert!(drawn > 40, "{drawn} pixels");
        let (with, without) = (glass_mean(&lit), glass_mean(&dark));
        assert!(with > without * 1.08, "heart {with} against none {without}");
    }

    /// A straight horizontal segment of `material`, radius `r` pixels, across an 80x40 frame.
    fn lone_segment(material: Material, r: f32) -> Seg {
        Seg {
            a: [6.0, 20.0],
            ab: [68.0, 0.0],
            inv: 1.0 / (68.0 * 68.0),
            r: [r, r],
            wr: [0.05, 0.05],
            z: [5.0, 5.0],
            s: [0.0, 3.0],
            v: [0.0, 1.0],
            bounds: [0, 0, 80, 40],
            look: Look {
                material,
                rim: [90.0, 160.0, 150.0],
                sap: [230.0, 150.0, 50.0],
                tint: [0.8, 0.85, 0.9],
                body: [30.0, 60.0, 70.0],
                heart: [0.0; 3],
            },
            phase: 0.0,
            own: 1.0,
        }
    }

    /// `seg` drawn alone at night over a frame of `behind`.
    fn draw_alone(seg: Seg, behind: u32) -> Vec<u32> {
        draw_alone_with(seg, behind, [0.0; 2])
    }

    /// `seg` drawn alone at night over a frame of `behind`, with a sap `cascade`.
    fn draw_alone_with(seg: Seg, behind: u32, cascade: [f32; 2]) -> Vec<u32> {
        draw_alone_wet(seg, behind, cascade, (0.0, 0.0))
    }

    /// The same, the glass `wet` at the drops' clock `drip`.
    fn draw_alone_wet(
        seg: Seg,
        behind: u32,
        cascade: [f32; 2],
        (wet, drip): (f32, f32),
    ) -> Vec<u32> {
        let shading = Shading {
            emit: 1.0,
            ambient: 0.1,
            glint: 0.0,
            half: [0.0, 0.0, 1.0],
            cap: 0.33,
            flow: 0.0,
            pulses: [0.5; PULSES],
            cascade,
            wet,
            drip,
        };
        let (w, h) = (80, 40);
        let back = vec![behind; w * h];
        let frame = Frame {
            segs: std::slice::from_ref(&seg),
            behind: &back,
            shading: &shading,
            width: w,
            height: h,
        };
        let mut pixels = back.clone();
        let mut depth = vec![f32::INFINITY; w * h];
        frame.band(&mut pixels, &mut depth, 0);
        pixels
    }

    #[test]
    fn a_cascade_lights_the_sap_at_its_front_and_nowhere_else() {
        // Along a tube 3 m of sap long, a front 1.5 m up: the middle of the tube brightens
        // well, its ends hardly at all, and nothing passes the ceiling.
        let seg = || Seg {
            own: 0.4,
            ..lone_segment(Material::Glass, 8.0)
        };
        let (plain, lit) = (
            draw_alone(seg(), 0xff08_0a10),
            draw_alone_with(seg(), 0xff08_0a10, [1.5, 1.2]),
        );
        let mean = |px: &[u32], xs: std::ops::Range<usize>| {
            let n = xs.len() as f32;
            xs.map(|x| (12..29).map(|y| luma(unpack(px[y * 80 + x]))).sum::<f32>())
                .sum::<f32>()
                / n
        };
        let (front, front_plain) = (mean(&lit, 36..44), mean(&plain, 36..44));
        let (end, end_plain) = (mean(&lit, 8..12), mean(&plain, 8..12));
        assert!(
            front > 1.4 * front_plain,
            "front {front} against {front_plain}"
        );
        assert!(
            end < 1.05 * end_plain + 0.5,
            "end {end} against {end_plain}"
        );
        let most = lit.iter().map(|&p| luma(unpack(p))).fold(0.0, f32::max);
        assert!(most <= 0.33 * 255.0 + 1.5, "{most}");
    }

    #[test]
    fn each_plant_wakes_at_its_own_height_of_the_sun_and_swells_slowly_at_night() {
        let phases: Vec<f32> = (0..40).map(|k| k as f32 * 0.157).collect();
        let spread = |altitude: f32, time: f32| {
            let glows: Vec<f32> = phases
                .iter()
                .map(|&p| plant_glow(p, altitude, time))
                .collect();
            let lo = glows.iter().copied().fold(f32::MAX, f32::min);
            let hi = glows.iter().copied().fold(0.0, f32::max);
            (lo, hi)
        };
        // By day all glow alike.
        let (lo, hi) = spread(40.0, 100.0);
        assert!(
            (lo - 1.0).abs() < 1e-6 && (hi - 1.0).abs() < 1e-6,
            "{lo}..{hi}"
        );
        // At dusk some are well awake while others still sleep.
        let (lo, hi) = spread(2.0, 100.0);
        assert!(hi > 1.3 * lo, "at dusk {lo}..{hi}");
        // At night all are awake, each a little over or under: never by more than SWELL.
        let (lo, hi) = spread(-30.0, 100.0);
        assert!(
            lo >= 1.0 - SWELL - 1e-4 && hi <= 1.0 + SWELL + 1e-4 && hi - lo > SWELL,
            "{lo}..{hi}"
        );
        // And slowly: hardly a step from one frame to the next.
        let most = (0..9000)
            .map(|f| {
                let (a, b) = (f as f32 / 30.0, (f + 1) as f32 / 30.0);
                (plant_glow(1.0, -30.0, b) - plant_glow(1.0, -30.0, a)).abs()
            })
            .fold(0.0, f32::max);
        assert!(most < 0.003, "{most} in a frame");
    }

    #[test]
    fn rain_beads_on_the_glass_and_the_beads_slide_down() {
        let seg = || Seg {
            own: 0.4,
            ..lone_segment(Material::Glass, 8.0)
        };
        let behind = 0xff08_0a10;
        let dry = draw_alone(seg(), behind);
        // Dry, the drops' clock changes nothing.
        assert!(draw_alone_wet(seg(), behind, [0.0; 2], (0.0, 7.0)) == dry);
        let beads = |wet: f32, drip: f32| {
            let px = draw_alone_wet(seg(), behind, [0.0; 2], (wet, drip));
            let lit: Vec<usize> = (0..px.len())
                .filter(|&i| luma(unpack(px[i])) > luma(unpack(dry[i])) + 0.02)
                .collect();
            let most = px.iter().map(|&p| luma(unpack(p))).fold(0.0, f32::max);
            (lit, most)
        };
        let glass = dry.iter().filter(|&&p| p != behind).count();
        let (soaked, most) = beads(1.0, 5.0);
        assert!(
            soaked.len() * 8 > glass,
            "{} beads of {glass}",
            soaked.len()
        );
        // A glint's middle stands over the glass's cap, no higher than a small core.
        assert!(most <= SPEC_CAP + 1.5 / 255.0, "{most}");
        let (damp, _) = beads(0.3, 5.0);
        assert!(
            damp.len() * 2 < soaked.len(),
            "damp {} soaked {}",
            damp.len(),
            soaked.len()
        );
        // Three seconds on, the beads have moved.
        let (later, _) = beads(1.0, 8.0);
        let kept = later.iter().filter(|i| soaked.contains(i)).count();
        assert!(
            kept * 10 < later.len() * 7,
            "{kept} of {} in place",
            later.len()
        );
    }

    #[test]
    fn a_dome_beads_all_over_not_in_bands() {
        // A ball, a piece shorter than it is wide, like a mushroom's dome: the drops on it
        // are drops, a few pixels each and scattered, and they reach over its top.
        let seg = || Seg {
            a: [40.0, 20.0],
            ab: [1.0, 0.0],
            inv: 1.0,
            ..lone_segment(Material::Glass, 16.0)
        };
        let behind = 0xff08_0a10;
        let dry = draw_alone(seg(), behind);
        // Wet, a minute apart: only the drops have moved.
        let wet = draw_alone_wet(seg(), behind, [0.0; 2], (1.0, 5.0));
        let later = draw_alone_wet(seg(), behind, [0.0; 2], (1.0, 65.0));
        let changed: Vec<(usize, usize)> = (0..dry.len())
            .filter(|&i| (luma(unpack(wet[i])) - luma(unpack(later[i]))).abs() > 0.02)
            .map(|i| (i % 80, i / 80))
            .collect();
        let ball = (0..dry.len()).filter(|&i| dry[i] != behind).count();
        assert!(
            changed.len() * 30 > ball && changed.len() * 2 < ball,
            "{} of {ball}",
            changed.len()
        );
        // Over its top half and across it, and in no column from top to bottom.
        assert!(changed.iter().filter(|p| p.1 < 14).count() >= 5);
        let mut columns: Vec<usize> = changed.iter().map(|p| p.0).collect();
        columns.sort_unstable();
        columns.dedup();
        assert!(columns.len() >= 6, "in {} columns", columns.len());
        let tallest = (0..80)
            .map(|x| changed.iter().filter(|p| p.0 == x).count())
            .max()
            .unwrap();
        assert!(tallest < 20, "a band {tallest} tall");
    }

    #[test]
    fn on_a_thin_tube_the_drops_are_glints() {
        // Too thin for a rim, a drop is a pixel or two of glint over the glass's cap.
        let seg = || Seg {
            own: 0.4,
            ..lone_segment(Material::Glass, 2.5)
        };
        let behind = 0xff08_0a10;
        let dry = draw_alone(seg(), behind);
        let wet = draw_alone_wet(seg(), behind, [0.0; 2], (1.0, 5.0));
        // A glint is pale light on the tube's colour: whiter, where the lens only brightens.
        let pale = |c: [f32; 3]| c[0].min(c[1]).min(c[2]) / c[0].max(c[1]).max(c[2]).max(1.0);
        let glints = (0..dry.len())
            .filter(|&i| {
                let (d, w) = (unpack(dry[i]), unpack(wet[i]));
                luma(w) > luma(d) + 0.05 && pale(w) > pale(d) + 0.1
            })
            .count();
        let darker = (0..dry.len())
            .filter(|&i| luma(unpack(wet[i])) < luma(unpack(dry[i])) - 0.02)
            .count();
        assert!(glints >= 4, "{glints} glints");
        assert_eq!(darker, 0);
    }

    #[test]
    fn near_beads_have_dark_rims_and_far_ones_do_not() {
        // A wide tube's drops each sit in a darker ring, so they read as beads; on a thin far
        // tube a ring would be under a pixel, so it is left out and nothing darkens.
        let behind = 0xff08_0a10;
        let darkened = |radius: f32| {
            let seg = || Seg {
                own: 0.4,
                ..lone_segment(Material::Glass, radius)
            };
            let dry = draw_alone(seg(), behind);
            let wet = draw_alone_wet(seg(), behind, [0.0; 2], (1.0, 5.0));
            (0..dry.len())
                .filter(|&i| luma(unpack(wet[i])) < luma(unpack(dry[i])) - 0.02)
                .count()
        };
        let near = darkened(12.0);
        assert!(near >= 20, "{near} rim pixels on a near tube");
        assert_eq!(darkened(2.5), 0);
    }

    #[test]
    fn foam_bubbles_mottle_the_glow() {
        // Along a foamy tube the glow rises and falls over bubble skins; clear glass along
        // the same row is even.
        let spread = |material: Material| {
            let px = draw_alone(lone_segment(material, 12.0), 0xff08_0a10);
            let row: Vec<f32> = (16..64).map(|x| luma(unpack(px[23 * 80 + x]))).collect();
            let mean = row.iter().sum::<f32>() / row.len() as f32;
            row.iter().map(|l| (l - mean).powi(2)).sum::<f32>() / row.len() as f32
        };
        let (foamy, clear) = (spread(Material::Foamy), spread(Material::Glass));
        assert!(
            foamy > 4.0 * clear + 1e-6,
            "foamy {foamy} against clear {clear}"
        );
    }

    #[test]
    fn a_puffy_edge_is_soft() {
        // Near its edge a puffy tube lets what is behind show through much more than clear
        // glass does, against how much each shows at its middle.
        let leak = |material: Material, row: usize| {
            let (a, b) = (
                draw_alone(lone_segment(material, 10.0), 0xff60_2010),
                draw_alone(lone_segment(material, 10.0), 0xff10_2060),
            );
            let (pa, pb) = (unpack(a[row * 80 + 40]), unpack(b[row * 80 + 40]));
            (pa[0] - pb[0]).abs()
        };
        // Row 29 is 0.9 radii from the axis at row 20.
        let soft = leak(Material::Puffy, 29) / leak(Material::Puffy, 20).max(1.0);
        let hard = leak(Material::Glass, 29) / leak(Material::Glass, 20).max(1.0);
        assert!(soft > hard + 0.3, "puffy {soft} against glass {hard}");
    }

    #[test]
    fn glass_keeps_under_the_peak_rule_at_golden_hour() {
        for kind in [Kind::Tree, Kind::Bulb, Kind::Mushroom, Kind::Reed] {
            let distance = if kind == Kind::Tree { 5.0 } else { 1.6 };
            let (buffers, drawn) = one_plant(kind, 3.0, distance);
            assert!(drawn > 40, "{kind:?}: {drawn}");
            let top = brightest(&buffers);
            assert!(top <= GLASS_CEILING + 0.01, "{kind:?}: {top}");
        }
    }

    #[test]
    fn vines_sag_between_their_holds_and_sway_most_in_the_middle() {
        let (_, _, _, glass) = place(1);
        let mut swags = 0;
        for tube in &glass.tubes {
            let nodes = &glass.nodes[tube.first as usize..(tube.first + tube.count) as usize];
            if tube.look.material != Material::Neon || nodes.len() != 12 {
                continue;
            }
            let (a, b, mid) = (nodes[0], nodes[11], nodes[5]);
            let span = (a.p[0] - b.p[0]).hypot(a.p[2] - b.p[2]);
            // Below the straight line between its holds, at the same way along.
            let f = 5.0 / 11.0;
            let chord = a.p[1] + (b.p[1] - a.p[1]) * f;
            assert!(
                mid.p[1] < chord - 0.05 * span,
                "a vine that does not sag: {:?} {:?} {:?}",
                a.p,
                mid.p,
                b.p
            );
            assert!(mid.sway > a.sway.max(b.sway) + 0.5);
            swags += 1;
        }
        assert!(swags > 10, "only {swags} swags");
    }

    #[test]
    fn no_seam_rings_a_joint() {
        // One tapering tube drawn as two segments looks the same as drawn as one: the second
        // segment's start cap must not paint a dark rim over the first at the knuckle.
        let look = Look {
            material: Material::Glass,
            rim: [90.0, 50.0, 150.0],
            sap: [230.0, 150.0, 50.0],
            tint: [0.8, 0.7, 0.9],
            body: [18.0, 8.0, 28.0],
            heart: [0.0; 3],
        };
        let seg = |a: [f32; 2], b: [f32; 2], r: [f32; 2], s: [f32; 2]| {
            let ab = [b[0] - a[0], b[1] - a[1]];
            Seg {
                a,
                ab,
                inv: 1.0 / (ab[0] * ab[0] + ab[1] * ab[1]),
                r,
                wr: [0.01, 0.01],
                z: [5.0, 5.0],
                s,
                v: s,
                bounds: [0, 0, 80, 40],
                look,
                phase: 0.0,
                own: 1.0,
            }
        };
        let shading = Shading {
            emit: 1.0,
            ambient: 0.1,
            glint: 0.0,
            half: [0.0, 0.0, 1.0],
            cap: 0.35,
            flow: 0.0,
            pulses: [0.5; PULSES],
            cascade: [0.0; 2],
            wet: 0.0,
            drip: 0.0,
        };
        let (w, h) = (80, 40);
        let behind = vec![0xff10_1420u32; w * h];
        let draw = |segs: &[Seg]| {
            let frame = Frame {
                segs,
                behind: &behind,
                shading: &shading,
                width: w,
                height: h,
            };
            let mut pixels = behind.clone();
            let mut depth = vec![f32::INFINITY; w * h];
            frame.band(&mut pixels, &mut depth, 0);
            pixels
        };
        let one = draw(&[seg([10.0, 20.0], [70.0, 20.0], [8.0, 4.0], [0.0, 1.0])]);
        let two = draw(&[
            seg([10.0, 20.0], [40.0, 20.0], [8.0, 6.0], [0.0, 0.5]),
            seg([40.0, 20.0], [70.0, 20.0], [6.0, 4.0], [0.5, 1.0]),
        ]);
        let mut worst = 0.0f32;
        for y in 10..30 {
            for x in 25..55 {
                let (a, b) = (unpack(one[y * w + x]), unpack(two[y * w + x]));
                worst = worst.max((luma(a) - luma(b)).abs() * 255.0);
            }
        }
        // The anti-aliased silhouette is blended twice where the segments meet, a few levels
        // at most; a start cap's rim across the knuckle is tens of levels.
        assert!(worst <= 8.0, "the joint differs by {worst} levels");
        // Control: the tube was drawn at all.
        assert!(one.iter().filter(|&&p| p != 0xff10_1420).count() > 300);
    }

    #[test]
    fn the_sap_flows_on_from_a_limb_into_its_branches() {
        // A branch starts its distance where its limb is at the joint, so the pulses climb on
        // into it without a step in the glow.
        let (_, _, _, glass) = place(3);
        let mut branches = 0;
        for plant in glass.plants.iter().filter(|p| p.kind == Kind::Tree) {
            let tubes = &glass.tubes[plant.tubes.0 as usize..plant.tubes.1 as usize];
            for (i, tube) in tubes.iter().enumerate().skip(1) {
                let root = glass.nodes[tube.first as usize];
                let limb = tubes[..i]
                    .iter()
                    .flat_map(|t| &glass.nodes[t.first as usize..(t.first + t.count) as usize]);
                let joint = limb
                    .filter(|n| n.p == root.p)
                    .any(|n| (n.s - root.s).abs() < 1e-5);
                assert!(joint, "a branch starting at s={} has no limb there", root.s);
                assert!(root.s > 0.0);
                branches += 1;
            }
        }
        assert!(branches > 100, "only {branches} branches");
    }

    #[test]
    fn every_tube_is_a_chain_tapering_from_its_root() {
        let (_, _, _, glass) = place(3);
        for tube in &glass.tubes {
            assert!(tube.count >= 2);
            let nodes = &glass.nodes[tube.first as usize..(tube.first + tube.count) as usize];
            assert_eq!(nodes[0].s, tube.start);
            assert!((nodes[nodes.len() - 1].s - tube.start - tube.length).abs() < 1e-4);
            assert!(nodes.iter().all(|n| n.r > 0.0 && n.r < 0.4));
            assert!(nodes.windows(2).all(|w| w[1].s > w[0].s));
        }
        // The fiddleheads coil: some stem's tip turns back down below its highest point.
        let curled = glass
            .plants
            .iter()
            .filter(|p| p.kind == Kind::Fiddlehead)
            .any(|p| {
                glass.tubes[p.tubes.0 as usize..p.tubes.1 as usize]
                    .iter()
                    .any(|t| {
                        let nodes = &glass.nodes[t.first as usize..(t.first + t.count) as usize];
                        let top = nodes.iter().map(|n| n.p[1]).fold(f32::MIN, f32::max);
                        nodes[nodes.len() - 1].p[1] < top - 0.05
                    })
            });
        assert!(curled);
    }

    /// A frame of plain sky colour with every plant of `kind` but one moved away, looked at
    /// from `distance` m off at `altitude` degrees of sun: the frame, the depths, and how many
    /// pixels the glass drew.
    fn one_plant(kind: Kind, altitude: f32, distance: f32) -> (Buffers, usize) {
        one_plant_with(kind, altitude, distance, |_| {})
    }

    /// One plant of `kind` drawn alone, after `change` has had its way with the glass.
    fn one_plant_with(
        kind: Kind,
        altitude: f32,
        distance: f32,
        change: impl Fn(&mut Glass),
    ) -> (Buffers, usize) {
        let (_, _, _, mut glass) = place(5);
        change(&mut glass);
        let k = glass
            .plants
            .iter()
            .position(|p| p.kind == kind)
            .expect("a plant");
        let mut plant = glass.plants[k];
        plant.x = 0.0;
        plant.y = 0.0;
        plant.z = distance;
        glass.plants.clear();
        glass.plants.push(plant);
        let pose = Pose {
            x: 0.0,
            y: 0.5 * plant.height,
            z: 0.0,
            yaw: 0.0,
            pitch: 0.0,
        };
        let mut buffers = Buffers::new();
        buffers.fit(480, 270);
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        buffers.fb.pixels.fill(0xff10_1420);
        buffers.depth.fill(f32::INFINITY);
        let view = View::new(&pose, w, h);
        let light = sky::light(altitude, 90.0);
        glass.prepare(&view, &light, &Wind::still(), 10.0, (w, h));
        glass.draw(&mut buffers, &Pool::new(1));
        let drawn = buffers.depth.iter().filter(|d| d.is_finite()).count();
        (buffers, drawn)
    }

    fn brightest(buffers: &Buffers) -> f32 {
        buffers
            .fb
            .pixels
            .iter()
            .map(|&p| luma(unpack(p)))
            .fold(0.0, f32::max)
    }

    /// The mean luma of the pixels the glass drew.
    #[test]
    fn a_whole_plant_beads_in_the_rain_and_wakes_at_its_own_dusk() {
        // Wet, a near tree's glass shows beads the dry one has not.
        let (dry, drawn) = one_plant(Kind::Tree, -25.0, 2.5);
        let (wet, _) = one_plant_with(Kind::Tree, -25.0, 2.5, |glass| glass.wet = 1.0);
        assert!(drawn > 200, "{drawn} pixels");
        let beads = dry
            .fb
            .pixels
            .iter()
            .zip(&wet.fb.pixels)
            .filter(|(a, b)| luma(unpack(**b)) > luma(unpack(**a)) + 0.02)
            .count();
        assert!(beads > 20, "{beads} beads");
        // At dusk, the same plant waking early glows well over one waking late.
        let woken = |phase: f32| {
            let (buffers, _) = one_plant_with(Kind::Tree, 2.0, 2.5, |glass| {
                for plant in &mut glass.plants {
                    plant.phase = phase;
                }
            });
            glass_mean(&buffers)
        };
        // Offsets of -5 and +4.5 degrees.
        let (early, late) = (woken(0.0), woken(0.95 / 7.31));
        assert!(early > 1.1 * late, "early {early} late {late}");
    }

    fn glass_mean(buffers: &Buffers) -> f32 {
        let (sum, n) = buffers
            .fb
            .pixels
            .iter()
            .zip(&buffers.depth)
            .filter(|(_, d)| d.is_finite())
            .fold((0.0, 0), |(s, n), (&p, _)| (s + luma(unpack(p)), n + 1));
        sum / n.max(1) as f32
    }

    #[test]
    fn each_form_draws_glass_that_glows_brighter_at_night_under_the_ceiling() {
        for kind in [Kind::Tree, Kind::Fiddlehead, Kind::Bulb] {
            let distance = if kind == Kind::Bulb { 1.5 } else { 5.0 };
            let (day, drawn) = one_plant(kind, 40.0, distance);
            let (night, night_drawn) = one_plant(kind, -25.0, distance);
            assert!(drawn > 40, "{kind:?}: {drawn} pixels");
            assert_eq!(drawn, night_drawn);
            // Over the glass, the night's glow outshines the day's reflections.
            let (d, n) = (glass_mean(&day), glass_mean(&night));
            assert!(n > 1.3 * d, "{kind:?}: night {n} day {d}");
            // Each under its frame's ceiling.
            let (bd, bn) = (brightest(&day), brightest(&night));
            assert!(bn <= sky::light(-25.0, 90.0).peak + 0.01, "{kind:?}: {bn}");
            assert!(bd <= sky::light(40.0, 90.0).peak + 0.01, "{kind:?}: {bd}");
        }
    }

    #[test]
    fn the_glass_is_the_same_on_any_number_of_threads() {
        let (_, _, _, glass_one) = place(9);
        let (_, _, _, glass_four) = place(9);
        let (ground, drift, ..) = place(9);
        let pose = drift.pose(30.0, |x, z| ground.land(x, z));
        let mut frames = Vec::new();
        for (mut glass, threads) in [(glass_one, 1), (glass_four, 4)] {
            let mut buffers = Buffers::new();
            buffers.fit(640, 360);
            let (w, h) = (buffers.fb.width, buffers.fb.height);
            for (k, p) in buffers.fb.pixels.iter_mut().enumerate() {
                *p = 0xff00_0000 | ((k as u32).wrapping_mul(2_654_435_761) >> 8) & 0x003f_3f3f;
            }
            buffers.depth.fill(f32::INFINITY);
            let view = View::new(&pose, w, h);
            glass.prepare(&view, &sky::light(-20.0, 0.0), &Wind::still(), 3.0, (w, h));
            assert!(!glass.segs.is_empty());
            glass.draw(&mut buffers, &Pool::new(threads));
            frames.push((buffers.fb.pixels.clone(), buffers.depth.clone()));
        }
        assert!(frames[0].0 == frames[1].0 && frames[0].1 == frames[1].1);
    }

    #[test]
    fn nearer_things_hide_the_glass() {
        let (_, drawn) = one_plant(Kind::Tree, -25.0, 5.0);
        assert!(drawn > 0);
        // A wall of depth 1 m in front: nothing of the glass shows.
        let (_, _, _, mut glass) = place(5);
        let k = glass
            .plants
            .iter()
            .position(|p| p.kind == Kind::Tree)
            .unwrap();
        let mut plant = glass.plants[k];
        (plant.x, plant.y, plant.z) = (0.0, 0.0, 5.0);
        glass.plants.clear();
        glass.plants.push(plant);
        let pose = Pose {
            x: 0.0,
            y: 1.5,
            z: 0.0,
            yaw: 0.0,
            pitch: 0.0,
        };
        let mut buffers = Buffers::new();
        buffers.fit(480, 270);
        let (w, h) = (buffers.fb.width, buffers.fb.height);
        buffers.fb.pixels.fill(0xff10_1420);
        buffers.depth.fill(1.0);
        let view = View::new(&pose, w, h);
        glass.prepare(&view, &sky::light(-25.0, 0.0), &Wind::still(), 1.0, (w, h));
        glass.draw(&mut buffers, &Pool::new(1));
        assert!(buffers.fb.pixels.iter().all(|&p| p == 0xff10_1420));
    }
}
