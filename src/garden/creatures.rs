//! The garden's creatures: small bodies of otherworldly geometry living round the eye, and the
//! attention events that now and then gather them. Five kinds:
//! - glimmers, rotating projections of a tesseract, that dart and pause;
//! - hoppers, superformula shells hopping from plant to plant;
//! - drifters, spirograph rings tumbling in loose flocks;
//! - wisps, Lorenz attractor trails drawn as they unwind;
//! - moths, whose rose-curve wings flutter them to the plants to rest.
//!
//! Each is drawn crisp, in full-resolution lines over the doubled frame, round a soft core in the
//! half-resolution frame that the bloom gathers. More come out, and glow more, as it grows dark.
//!
//! The events: a swarm of drifters blooming open; a glimmer crossing close in front of the eye; a
//! cascade of light climbing the glass plants' sap; and a fall of glowing spores. Every
//! brightness eases in and out over a second or more, so nothing blinks. `GARDEN_SHOWCASE=1`
//! brings all four within the first minute. A fixed pool: nothing allocates per frame.

use std::f32::consts::{PI, TAU};

use super::{
    fog::Fog,
    glass::{self, Glass, Kind as Form},
    lights,
    pool::Pool,
    render::{self, Buffers, NEAR, View},
    scene::Ground,
    sky::Light,
    wind::Wind,
};
use crate::skyfall::{
    noise::Rng,
    vector::{Band, floor},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Glimmer,
    Hopper,
    Drifter,
    Wisp,
    Moth,
}

pub const KINDS: [Kind; 5] = [
    Kind::Glimmer,
    Kind::Hopper,
    Kind::Drifter,
    Kind::Wisp,
    Kind::Moth,
];
/// The most of each kind out at once, at night.
pub const COUNTS: [usize; 5] = [6, 8, 18, 4, 10];
const TOTAL: usize = 46;
/// The drifters keep to this many flocks.
const FLOCKS: usize = 3;
/// A wisp's trail: the points it keeps, and how often it takes one, seconds.
const TRAIL: usize = 28;
const TRAIL_EVERY: f32 = 1.0 / 30.0;
pub const SPORES: usize = 48;
/// They come out this near to this far ahead of the eye, and go beyond FAR.
const NEAR_SPAWN: f32 = 2.0;
const FAR_SPAWN: f32 = 11.0;
const FAR: f32 = 18.0;
const HOPPER_POINTS: usize = 20;
const RING_POINTS: usize = 40;
const MOTH_POINTS: usize = 28;
/// The tesseract's 32 edges: its 16 corners joined where they differ in one place.
const EDGES: [(usize, usize); 32] = tesseract_edges();
/// The most lines a frame draws: every body's whole shape.
const MOST_LINES: usize = COUNTS[0] * EDGES.len()
    + COUNTS[1] * HOPPER_POINTS
    + COUNTS[2] * RING_POINTS
    + COUNTS[3] * (TRAIL - 1)
    + COUNTS[4] * MOTH_POINTS;
/// A line's light at full glow, of its colour.
const LINE_GAIN: f32 = 0.6;
/// The brightest a core may be, luma.
const CORE: f32 = 0.34;
/// Their colours, sRGB at full glow, a kind each: violet, amber, emerald, rose and teal.
const COLOURS: [[f32; 3]; 5] = [
    [170.0, 110.0, 255.0],
    [255.0, 165.0, 70.0],
    [80.0, 230.0, 170.0],
    [255.0, 110.0, 170.0],
    [110.0, 200.0, 255.0],
];
/// Their sizes, metres across, least and most; and their cores' halos, metres.
const SIZES: [(f32, f32); 5] = [
    (0.08, 0.12),
    (0.06, 0.09),
    (0.05, 0.07),
    (0.18, 0.26),
    (0.05, 0.07),
];
const HALOS: [f32; 5] = [0.05, 0.04, 0.03, 0.035, 0.03];
/// The spores' colours: pale gold and pale green.
const SPORE_COLOURS: [[f32; 3]; 2] = [[255.0, 220.0, 150.0], [190.0, 255.0, 170.0]];

const fn tesseract_edges() -> [(usize, usize); 32] {
    let mut edges = [(0, 0); 32];
    let (mut n, mut i) = (0, 0);
    while i < 16 {
        let mut bit = 0;
        while bit < 4 {
            let j = i ^ (1 << bit);
            if j > i {
                edges[n] = (i, j);
                n += 1;
            }
            bit += 1;
        }
        i += 1;
    }
    edges
}

/// The attention events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// The drifters gather ahead and bloom open together, brighter.
    Swarm,
    /// A glimmer crosses close in front of the eye.
    Crossing,
    /// A cascade of light climbs the glass plants' sap.
    Cascade,
    /// Glowing spores fall slowly through the air ahead.
    Spores,
}

pub const EVENTS: [Event; 4] = [Event::Swarm, Event::Crossing, Event::Cascade, Event::Spores];
/// How long each lasts, seconds.
const LENGTHS: [f32; 4] = [13.0, 7.0, 10.0, 14.0];
/// A showcase's first event, seconds in, and the gaps between them.
const SHOWCASE_FIRST: f64 = 4.0;
const SHOWCASE_GAP: f64 = 3.0;
/// When a showcase's last event is over, seconds in, and a little after: the eye stays down
/// until then.
pub const SHOWCASE_LENGTH: f64 = SHOWCASE_FIRST
    + (LENGTHS[0] + LENGTHS[1] + LENGTHS[2] + LENGTHS[3]) as f64
    + 3.0 * SHOWCASE_GAP
    + 5.0;

/// An event under way.
#[derive(Clone, Copy, Debug)]
pub struct Happening {
    pub event: Event,
    pub start: f64,
    pub length: f32,
    /// Where it happens; and for a crossing, the way across.
    at: [f32; 3],
    across: [f32; 3],
}

impl Happening {
    /// How strongly it shows at `time`, 0..=1: easing in over its first seconds, out over its
    /// last.
    pub fn strength(&self, time: f64) -> f32 {
        let t = (time - self.start) as f32;
        if !(0.0..=self.length).contains(&t) {
            return 0.0;
        }
        ease(t / 2.5) * ease((self.length - t) / 3.0)
    }

    /// How far through it is at `time`, 0..=1.
    fn through(&self, time: f64) -> f32 {
        ((time - self.start) as f32 / self.length).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Copy, Debug)]
struct Body {
    kind: Kind,
    alive: bool,
    p: [f32; 3],
    v: [f32; 3],
    goal: [f32; 3],
    /// Seconds left resting: perched, or pausing between darts and hops.
    rest: f32,
    /// A hop under way: from, to, how far through (0..1), and how high.
    hop: Option<([f32; 3], [f32; 3], f32, f32)>,
    age: f32,
    life: f32,
    size: f32,
    /// Its own clock's offset, 0..1, and its shape's parameter, 0..1.
    phase: f32,
    shape: f32,
    heading: f32,
    flock: usize,
    /// A wisp's attractor, and the trail it leaves: world points, the newest at `trail_head`.
    lorenz: [f32; 3],
    trail: [[f32; 3]; TRAIL],
    trail_len: usize,
    trail_head: usize,
    trail_due: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Spore {
    alive: bool,
    p: [f32; 3],
    v: [f32; 3],
    age: f32,
    life: f32,
    phase: f32,
    colour: [f32; 3],
}

/// One line on the canvas, ready to draw: its ends, their depths, its light, and the rows it
/// spans.
#[derive(Clone, Copy, Debug, Default)]
struct Line {
    a: [f32; 2],
    b: [f32; 2],
    z: [f32; 2],
    rgb: [f32; 3],
    rows: [f32; 2],
}

pub struct Creatures {
    bodies: Vec<Body>,
    spores: Vec<Spore>,
    rng: Rng,
    last: Option<f64>,
    allowed: [usize; 5],
    /// The dark's share of their glow.
    glow: f32,
    showcase: bool,
    next_event: f64,
    /// Events begun, of each kind.
    begun: [u32; 4],
    happening: Option<Happening>,
    flock_goals: [[f32; 3]; FLOCKS],
    lines: Vec<Line>,
    /// How much rain and wind keep each kind in shelter: the share of them that stay out.
    out: [f32; 5],
    /// Whether it rains enough that no spores fall.
    raining: bool,
}

fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// A point on the ground `d` metres from the eye, `a` radians off its heading.
fn ahead(view: &View, d: f32, a: f32) -> (f32, f32) {
    let (f, r) = (view.forward, view.right);
    (
        view.eye[0] + d * (f[0] * a.cos() + r[0] * a.sin()),
        view.eye[2] + d * (f[2] * a.cos() + r[2] * a.sin()),
    )
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn length(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

impl Creatures {
    /// The pool, from `seed`; with `showcase`, every event within the first minute.
    pub fn new(seed: u64, showcase: bool) -> Self {
        let body = |kind, flock| Body {
            kind,
            alive: false,
            p: [0.0; 3],
            v: [0.0; 3],
            goal: [0.0; 3],
            rest: 0.0,
            hop: None,
            age: 0.0,
            life: 1.0,
            size: 0.1,
            phase: 0.0,
            shape: 0.0,
            heading: 0.0,
            flock,
            lorenz: [1.0, 1.0, 25.0],
            trail: [[0.0; 3]; TRAIL],
            trail_len: 0,
            trail_head: 0,
            trail_due: 0.0,
        };
        let mut bodies = Vec::with_capacity(TOTAL);
        for (kind, &n) in KINDS.iter().zip(&COUNTS) {
            bodies.extend((0..n).map(|i| body(*kind, i % FLOCKS)));
        }
        let mut rng = Rng::new(seed ^ 0x5c3e_a7d1);
        let next_event = if showcase {
            SHOWCASE_FIRST
        } else {
            f64::from(rng.range(60.0, 150.0))
        };
        Self {
            bodies,
            spores: vec![Spore::default(); SPORES],
            rng,
            last: None,
            allowed: [0; 5],
            glow: 0.0,
            showcase,
            next_event,
            begun: [0; 4],
            happening: None,
            flock_goals: [[0.0; 3]; FLOCKS],
            lines: Vec::with_capacity(MOST_LINES),
            out: [1.0; 5],
            raining: false,
        }
    }

    /// Keeps some of them in shelter from `rain` (mm an hour) and `wind` (km an hour): the moths
    /// and the drifters most, the hoppers hardly at all.
    pub fn shelter(&mut self, rain: f32, wind: f32) {
        let r = 1.0 - (-rain.max(0.0) / 1.2).exp();
        let w = ((wind - 15.0) / 30.0).clamp(0.0, 1.0);
        // Glimmers, hoppers, drifters, wisps, moths.
        let (by_rain, by_wind) = ([0.3, 0.2, 0.6, 0.3, 0.7], [0.3, 0.0, 0.5, 0.6, 0.6]);
        self.out = std::array::from_fn(|k| (1.0 - by_rain[k] * r - by_wind[k] * w).max(0.1));
        self.raining = rain > 0.3;
    }

    /// Runs every event in turn from `time`, as a showcase does from its start.
    pub fn showcase_from(&mut self, time: f64) {
        self.showcase = true;
        self.begun = [0; 4];
        self.happening = None;
        self.next_event = time;
    }

    /// How many are out, of each kind.
    pub fn alive(&self) -> [usize; 5] {
        let mut n = [0; 5];
        for b in self.bodies.iter().filter(|b| b.alive) {
            n[b.kind as usize] += 1;
        }
        n
    }

    /// How many events of each kind have begun.
    pub fn begun(&self) -> [u32; 4] {
        self.begun
    }

    /// The event under way, if any.
    pub fn happening(&self) -> Option<Happening> {
        self.happening
    }

    /// The sap cascade for the glass at `time`: its front, metres up the sap's path, and its
    /// strength.
    pub fn cascade(&self, time: f64) -> [f32; 2] {
        match self.happening {
            Some(h) if h.event == Event::Cascade => [
                -0.3 + 0.35 * (time - h.start) as f32,
                1.2 * h.strength(time),
            ],
            _ => [0.0; 2],
        }
    }

    /// Moves them on to garden `time` round `view`'s eye, and runs the events.
    pub fn update(
        &mut self,
        time: f64,
        view: &View,
        light: &Light,
        wind: &Wind,
        (ground, glass, gazing): (&Ground, &Glass, bool),
    ) {
        let first = self.last.is_none();
        let dt = self
            .last
            .map_or(0.0, |last| (time - last).clamp(0.0, 0.25) as f32);
        self.last = Some(time);
        let share = lights::share(light.altitude);
        self.glow = glass::emission(light.altitude);
        // A few by day, all of them at night.
        let presence = 0.2 + 0.8 * share;
        let out = self.out;
        self.allowed =
            std::array::from_fn(|k| (COUNTS[k] as f32 * presence * out[k]).round() as usize);
        self.schedule(time, view, ground, (share, gazing));
        let tw = time.rem_euclid(10_000.0) as f32;
        for f in 0..FLOCKS {
            let a = 0.6 * (tw * 0.05 + f as f32 * 2.1).sin();
            let (x, z) = ahead(view, 4.0 + 2.5 * f as f32, a);
            self.flock_goals[f] = [
                x,
                ground.surface(x, z) + 1.3 + 0.4 * (tw * 0.3 + f as f32).sin(),
                z,
            ];
        }
        let Self {
            bodies,
            spores,
            rng,
            allowed,
            happening,
            flock_goals,
            showcase,
            ..
        } = self;
        // The flocks' middles and headings, and how each drifter keeps off its neighbours.
        let mut centre = [[0.0f32; 3]; FLOCKS];
        let mut heading = [[0.0f32; 3]; FLOCKS];
        let mut count = [0usize; FLOCKS];
        let mut apart = [[0.0f32; 3]; TOTAL];
        for (i, b) in bodies.iter().enumerate() {
            if !b.alive || b.kind != Kind::Drifter {
                continue;
            }
            count[b.flock] += 1;
            for k in 0..3 {
                centre[b.flock][k] += b.p[k];
                heading[b.flock][k] += b.v[k];
            }
            for o in bodies.iter().filter(|o| o.alive && o.kind == Kind::Drifter) {
                let d = sub(b.p, o.p);
                let l = length(d);
                if l > 1e-4 && l < 0.4 {
                    for k in 0..3 {
                        apart[i][k] += d[k] / l * (0.4 - l) * 6.0;
                    }
                }
            }
        }
        for f in 0..FLOCKS {
            let n = count[f].max(1) as f32;
            centre[f] = centre[f].map(|c| c / n);
            heading[f] = heading[f].map(|c| c / n);
        }
        let swarm = happening.filter(|h| h.event == Event::Swarm);
        let crossing = happening.filter(|h| h.event == Event::Crossing);
        let eye = view.eye;
        let mut seen = [0usize; 5];
        for (i, b) in bodies.iter_mut().enumerate() {
            let kind = b.kind as usize;
            let index = seen[kind];
            seen[kind] += 1;
            let swarming = swarm.is_some() && b.kind == Kind::Drifter;
            let crosser = crossing.is_some() && b.kind == Kind::Glimmer && index == 0;
            let room = index < allowed[kind] || swarming || crosser;
            if b.alive {
                b.age += dt;
                let (dx, dz) = (b.p[0] - eye[0], b.p[2] - eye[2]);
                // Left behind, or no room for it now: it fades out over two seconds.
                if (dx * dx + dz * dz > FAR * FAR || !room) && b.life - b.age > 2.0 {
                    b.life = b.age + 2.0;
                }
                if b.age >= b.life {
                    b.alive = false;
                }
            }
            if b.alive {
                if let (Some(h), true) = (crossing, crosser) {
                    cross(b, &h, time);
                    continue;
                }
                let swarm_goal = swarm.filter(|_| swarming).map(|h| {
                    // A sphere of them round the swarm's middle, opening as it goes on.
                    let k = i as f32 + 0.5;
                    let y = 1.0 - 2.0 * (k % 18.0) / 18.0;
                    let r = (1.0 - y * y).max(0.0).sqrt();
                    let a = k * 2.399_963;
                    let open = 0.25 + 2.2 * ease(h.through(time) * 1.4);
                    [
                        h.at[0] + open * r * a.cos(),
                        h.at[1] + 0.6 * open * y,
                        h.at[2] + open * r * a.sin(),
                    ]
                });
                let flock = (centre[b.flock], heading[b.flock], apart[i]);
                let goal = swarm_goal.unwrap_or(flock_goals[b.flock]);
                step(b, dt, rng, (view, ground, glass, wind), (tw, goal, flock));
                continue;
            }
            if !room {
                continue;
            }
            // A garden starts already alive; later they come out a few at a time.
            let now =
                first || (*showcase && time < 2.0) || swarming || crosser || rng.unit() < dt * 0.4;
            if now {
                let goal = match swarm.filter(|_| swarming) {
                    Some(h) => h.at,
                    None => flock_goals[b.flock],
                };
                spawn(b, rng, (view, ground, glass), goal);
                if crosser && let Some(h) = crossing {
                    cross(b, &h, time);
                }
            }
        }
        // The spores fall, swaying, and fade.
        for s in spores.iter_mut().filter(|s| s.alive) {
            s.age += dt;
            if s.age >= s.life {
                s.alive = false;
                continue;
            }
            let [ex, ez] = wind.drift(s.p[0], s.p[2]);
            let sway = (tw * 0.8 + s.phase * TAU).sin();
            s.p[0] += (s.v[0] + 0.15 * ex + 0.06 * sway) * dt;
            s.p[1] += s.v[1] * dt;
            s.p[2] += (s.v[2] + 0.15 * ez + 0.06 * (tw * 0.6 + s.phase * 5.0).cos()) * dt;
            let floor = ground.surface(s.p[0], s.p[2]) + 0.05;
            if s.p[1] < floor {
                s.p[1] = floor;
                s.v[1] = 0.0;
            }
        }
    }

    /// Begins the next event when it is due: in turn in a showcase, else at random, only once it
    /// grows dark, minutes apart.
    fn schedule(&mut self, time: f64, view: &View, ground: &Ground, (share, gazing): (f32, bool)) {
        if let Some(h) = self.happening {
            if time <= h.start + f64::from(h.length) {
                return;
            }
            self.happening = None;
        }
        // Not while the eye looks up at the sky: it would miss it.
        if time < self.next_event || gazing {
            return;
        }
        if !self.showcase && share < 0.3 {
            self.next_event = time + 60.0;
            return;
        }
        let shown: u32 = self.begun.iter().sum();
        let k = if self.showcase && (shown as usize) < EVENTS.len() {
            shown as usize
        } else if self.raining {
            // No spores fall in the rain.
            self.rng.below(EVENTS.len() - 1)
        } else {
            self.rng.below(EVENTS.len())
        };
        let event = EVENTS[k];
        let length = LENGTHS[k];
        let (d, up) = match event {
            Event::Swarm => (5.0, 1.4),
            Event::Crossing => (1.8, 1.35),
            Event::Cascade => (6.0, 0.0),
            Event::Spores => (5.0, 3.6),
        };
        let (x, z) = ahead(view, d, 0.0);
        let at = [x, ground.surface(x, z) + up, z];
        let at = if event == Event::Crossing {
            [x, view.eye[1] - 0.25, z]
        } else {
            at
        };
        self.happening = Some(Happening {
            event,
            start: time,
            length,
            at,
            across: view.right,
        });
        self.begun[k] += 1;
        if event == Event::Spores {
            for (n, s) in self.spores.iter_mut().enumerate() {
                let (a, r) = (self.rng.range(0.0, TAU), 2.5 * self.rng.unit().sqrt());
                *s = Spore {
                    alive: true,
                    p: [
                        at[0] + r * a.cos(),
                        at[1] + self.rng.range(-0.6, 0.9),
                        at[2] + r * a.sin(),
                    ],
                    v: [0.0, -self.rng.range(0.12, 0.24), 0.0],
                    // Born over the first few seconds, gone by the event's end.
                    age: -self.rng.range(0.0, 4.0),
                    life: length - 1.0,
                    phase: self.rng.unit(),
                    colour: SPORE_COLOURS[n % 2],
                };
            }
        }
        let gap = if self.showcase && (shown as usize) + 1 < EVENTS.len() {
            SHOWCASE_GAP
        } else if self.showcase {
            f64::from(self.rng.range(40.0, 80.0))
        } else {
            f64::from(self.rng.range(90.0, 240.0))
        };
        self.next_event = time + f64::from(length) + gap;
    }

    /// The soft cores of the bodies and the spores, into the half-resolution frame where the
    /// bloom will gather them, behind what stands nearer.
    pub fn draw_cores(&self, buffers: &mut Buffers, view: &View, light: &Light, time: f64) {
        let ceiling = CORE.min(light.peak + 0.03);
        let boost = self.boost(time);
        for b in self.bodies.iter().filter(|b| b.alive) {
            let bright = brightness(b, self.glow, boost);
            if bright < 0.003 {
                continue;
            }
            let at = if b.kind == Kind::Wisp && b.trail_len > 0 {
                b.trail[b.trail_head]
            } else {
                b.p
            };
            let c = view.camera(at);
            if c[2] < NEAR + 0.05 {
                continue;
            }
            let (sx, sy) = view.screen(c);
            let r = (view.scale(c) * HALOS[b.kind as usize]).clamp(0.8, 3.0);
            let near = (1.0 - c[2] / FAR).clamp(0.0, 1.0);
            let colour = COLOURS[b.kind as usize].map(|v| v * 0.8 * bright * (0.35 + 0.65 * near));
            lights::dot(buffers, (sx, sy, r, c[2]), colour, ceiling);
        }
        for s in self.spores.iter().filter(|s| s.alive && s.age > 0.0) {
            let bright = ease(s.age / 1.5) * ease((s.life - s.age) / 2.5) * self.glow.max(0.5);
            let c = view.camera(s.p);
            if c[2] < NEAR + 0.05 {
                continue;
            }
            let (sx, sy) = view.screen(c);
            let r = (view.scale(c) * 0.02).clamp(0.7, 2.0);
            let near = (1.0 - c[2] / FAR).clamp(0.0, 1.0);
            let colour = s.colour.map(|v| v * 0.7 * bright * (0.4 + 0.6 * near));
            lights::dot(buffers, (sx, sy, r, c[2]), colour, ceiling);
        }
    }

    /// The drifters' brightening in a swarm.
    fn boost(&self, time: f64) -> f32 {
        match self.happening {
            Some(h) if h.event == Event::Swarm => 1.0 + 0.7 * h.strength(time),
            _ => 1.0,
        }
    }

    /// The bodies' shapes as lines on the `width` x `height` canvas, for `draw`.
    pub fn prepare(&mut self, view: &View, (width, height): (usize, usize), time: f64) {
        self.lines.clear();
        let boost = self.boost(time);
        let tw = time.rem_euclid(10_000.0) as f32;
        let (w, h) = (width as f32, height as f32);
        for b in self.bodies.iter().filter(|b| b.alive) {
            let swarmed = if b.kind == Kind::Drifter { boost } else { 1.0 };
            let bright = brightness(b, self.glow, swarmed);
            if bright < 0.003 {
                continue;
            }
            let c = view.camera(b.p);
            let reach = b.size + 0.3;
            if c[2] < NEAR + 0.05 - reach
                || c[2] > FAR + 4.0
                || c[0].abs() > c[2].max(0.0) * view.half_field() + reach
            {
                continue;
            }
            let near = (1.0 - c[2] / FAR).clamp(0.0, 1.0);
            let rgb = COLOURS[b.kind as usize].map(|v| v * LINE_GAIN * bright * (0.4 + 0.6 * near));
            let lines = &mut self.lines;
            let mut push = |p: [f32; 3], q: [f32; 3], rgb: [f32; 3]| {
                let (cp, cq) = (view.camera(p), view.camera(q));
                if cp[2] < NEAR || cq[2] < NEAR || lines.len() >= MOST_LINES {
                    return;
                }
                let ((ax, ay), (bx, by)) = (view.screen(cp), view.screen(cq));
                let (a, b) = ([2.0 * ax, 2.0 * ay], [2.0 * bx, 2.0 * by]);
                let rows = [a[1].min(b[1]), a[1].max(b[1])];
                if rows[1] < -2.0
                    || rows[0] > h + 2.0
                    || a[0].max(b[0]) < -2.0
                    || a[0].min(b[0]) > w + 2.0
                {
                    return;
                }
                lines.push(Line {
                    a,
                    b,
                    z: [cp[2], cq[2]],
                    rgb,
                    rows,
                });
            };
            let t = tw + b.phase * 50.0;
            match b.kind {
                Kind::Glimmer => {
                    let corners = tesseract(t, b.phase);
                    let place = |k: usize| orient(b, corners[k], t * 0.4, 0.0);
                    for &(i, j) in &EDGES {
                        push(place(i), place(j), rgb);
                    }
                }
                Kind::Hopper => {
                    let squash = match b.hop {
                        Some((_, _, f, _)) => 1.0 + 0.25 * (PI * f).sin(),
                        None => 1.0 - 0.15 * (1.0 - (b.rest * 4.0).min(1.0)),
                    };
                    let yaw = b.heading + PI / 2.0 + 0.4 * (t * 0.5).sin();
                    let point = |k: usize| {
                        let phi = TAU * k as f32 / HOPPER_POINTS as f32;
                        let r = superformula(phi, b.shape);
                        orient(
                            b,
                            [0.5 * r * phi.cos(), 0.5 * r * phi.sin() * squash, 0.0],
                            yaw,
                            0.0,
                        )
                    };
                    for k in 0..HOPPER_POINTS {
                        push(point(k), point((k + 1) % HOPPER_POINTS), rgb);
                    }
                }
                Kind::Drifter => {
                    let d = 1.3 + 1.0 * b.shape;
                    let scale = 0.5 / (3.0 + d);
                    let point = |k: usize| {
                        let u = 2.0 * TAU * k as f32 / RING_POINTS as f32;
                        let (x, y) = (
                            3.0 * u.cos() + d * (1.5 * u).cos(),
                            3.0 * u.sin() - d * (1.5 * u).sin(),
                        );
                        orient(b, [x * scale, y * scale, 0.0], t * 0.35, t * 0.6)
                    };
                    for k in 0..RING_POINTS {
                        push(point(k), point((k + 1) % RING_POINTS), rgb);
                    }
                }
                Kind::Wisp => {
                    // Older points dimmer, to nothing at the tail.
                    let n = b.trail_len;
                    for k in 1..n {
                        let (i, j) = (
                            (b.trail_head + TRAIL - k + 1) % TRAIL,
                            (b.trail_head + TRAIL - k) % TRAIL,
                        );
                        let fade = 1.0 - k as f32 / n as f32;
                        push(b.trail[i], b.trail[j], rgb.map(|c| c * fade * fade));
                    }
                }
                Kind::Moth => {
                    let rate = if b.rest > 0.0 { 3.0 } else { 15.0 };
                    let flap = 0.9 * (t * rate).sin();
                    let point = |k: usize| {
                        let th = TAU * k as f32 / MOTH_POINTS as f32;
                        let r = (2.0 * th).cos();
                        let (x, z) = (0.5 * r * th.cos(), 0.35 * r * th.sin());
                        orient(b, [x * flap.cos(), x.abs() * flap.sin(), z], b.heading, 0.0)
                    };
                    for k in 0..MOTH_POINTS {
                        push(point(k), point((k + 1) % MOTH_POINTS), rgb);
                    }
                }
            }
        }
    }

    /// How many lines this frame draws.
    pub fn lines(&self) -> usize {
        self.lines.len()
    }

    /// Draws the lines crisp over the doubled frame, behind what stands nearer and veiled by the
    /// fog, each pixel's light under the line ceiling.
    pub fn draw(
        &self,
        canvas: &mut [u8],
        size: (usize, usize),
        (buffers, fog): (&Buffers, &Fog),
        pool: &Pool,
    ) {
        if self.lines.is_empty() {
            return;
        }
        render::dealt(canvas, size, pool, &|band| {
            let (hw, depth) = (buffers.fb.width, &buffers.depth);
            let visible = |x: usize, y: usize, d: f32| {
                let i = (y / 2) * hw + x / 2;
                d <= depth.get(i).copied().unwrap_or(f32::INFINITY) * 1.02 + 0.05
            };
            let veil = |x: usize, y: usize| fog.keep(x / 2, y / 2);
            for line in &self.lines {
                glow_line(band, line, (&visible, &veil));
            }
        });
    }
}

/// How bright a body is now, 0..: easing in as it comes out and out as it goes, by the dark's
/// share `glow`, times `boost`.
fn brightness(b: &Body, glow: f32, boost: f32) -> f32 {
    ease(b.age / 2.0) * ease((b.life - b.age) / 2.0) * glow * boost
}

/// A body's local point (metres, x across, y up, z along, of its size) in the world: turned
/// `yaw` about the upright and tipped `tip` about its across axis first.
fn orient(b: &Body, p: [f32; 3], yaw: f32, tip: f32) -> [f32; 3] {
    let (st, ct) = tip.sin_cos();
    let (y, z) = (p[1] * ct - p[2] * st, p[1] * st + p[2] * ct);
    let (sy, cy) = yaw.sin_cos();
    let (x, z) = (p[0] * cy + z * sy, -p[0] * sy + z * cy);
    [
        b.p[0] + x * b.size,
        b.p[1] + y * b.size,
        b.p[2] + z * b.size,
    ]
}

/// The tesseract's 16 corners turning in three planes at time `t`, seen in three dimensions by
/// perspective from the fourth: within about half a unit of the middle, as a body of size one.
fn tesseract(t: f32, phase: f32) -> [[f32; 3]; 16] {
    let (a, b, c) = (t * 0.7 + phase * TAU, t * 0.45, t * 0.31 + phase * 3.0);
    let turn = |u: f32, v: f32, angle: f32| {
        let (s, co) = angle.sin_cos();
        (u * co - v * s, u * s + v * co)
    };
    std::array::from_fn(|k| {
        let sign = |bit: usize| if k & (1 << bit) != 0 { 1.0 } else { -1.0 };
        let (x, y, z, w) = (sign(0), sign(1), sign(2), sign(3));
        let (x, w) = turn(x, w, a);
        let (y, z) = turn(y, z, b);
        let (z, w) = turn(z, w, c);
        let k = 0.45 / (2.6 - w);
        [x * k, y * k, z * k]
    })
}

/// The superformula's radius at angle `phi`, for a shell of 5 to 7 lobes by `shape`: within
/// about one.
fn superformula(phi: f32, shape: f32) -> f32 {
    let m = 5.0 + (shape * 3.0).floor().min(2.0);
    let n1 = 0.5 + 0.5 * shape;
    let q = m * phi / 4.0;
    // One on the lobes' tips, less between them.
    (q.cos().abs().powf(0.6) + q.sin().abs().powf(0.6)).powf(-1.0 / n1)
}

/// One step of the Lorenz attractor's flow, `dt` of its own time.
fn lorenz(s: [f32; 3], dt: f32) -> [f32; 3] {
    let (sigma, rho, beta) = (10.0, 28.0, 8.0 / 3.0);
    [
        s[0] + sigma * (s[1] - s[0]) * dt,
        s[1] + (s[0] * (rho - s[2]) - s[1]) * dt,
        s[2] + (s[0] * s[1] - beta * s[2]) * dt,
    ]
}

/// A wisp's attractor point in the world: the attractor's span about the body's size.
fn wisp_point(b: &Body) -> [f32; 3] {
    let k = b.size / 25.0;
    let (s, c) = b.heading.sin_cos();
    let (x, z) = (b.lorenz[0] * k, b.lorenz[1] * k);
    [
        b.p[0] + x * c - z * s,
        b.p[1] + (b.lorenz[2] - 25.0) * k,
        b.p[2] + x * s + z * c,
    ]
}

/// A plant near (`x`, `z`) within `reach`, chosen at random: where to go, and its height.
fn plant_near(
    rng: &mut Rng,
    glass: &Glass,
    (x, z): (f32, f32),
    reach: f32,
) -> Option<([f32; 3], f32)> {
    let mut chosen = None;
    let mut seen = 0;
    for p in glass.plants.iter().filter(|p| p.kind != Form::Vine) {
        let (dx, dz) = (p.x - x, p.z - z);
        if dx * dx + dz * dz > reach * reach || dx * dx + dz * dz < 0.25 {
            continue;
        }
        seen += 1;
        if rng.below(seen) == 0 {
            chosen = Some(([p.x, p.y, p.z], p.height));
        }
    }
    chosen
}

fn spawn(
    b: &mut Body,
    rng: &mut Rng,
    (view, ground, glass): (&View, &Ground, &Glass),
    goal: [f32; 3],
) {
    let d = NEAR_SPAWN + (FAR_SPAWN - NEAR_SPAWN) * rng.unit();
    let (x, z) = ahead(view, d, rng.range(-0.65, 0.65));
    let g = ground.surface(x, z);
    let (lo, hi) = SIZES[b.kind as usize];
    b.size = rng.range(lo, hi);
    b.phase = rng.unit();
    b.shape = rng.unit();
    b.heading = rng.range(0.0, TAU);
    b.v = [0.0; 3];
    b.rest = 0.0;
    b.hop = None;
    b.age = 0.0;
    b.life = rng.range(40.0, 120.0);
    b.alive = true;
    b.trail_len = 0;
    b.p = match b.kind {
        Kind::Glimmer => [x, g + rng.range(0.6, 2.0), z],
        Kind::Hopper => [x, g + b.size * 0.5, z],
        Kind::Drifter => [
            goal[0] + rng.range(-1.0, 1.0),
            goal[1] + rng.range(-0.5, 0.5),
            goal[2] + rng.range(-1.0, 1.0),
        ],
        Kind::Wisp => [x, g + rng.range(0.9, 2.0), z],
        Kind::Moth => [x, g + rng.range(0.4, 1.6), z],
    };
    b.goal = b.p;
    if b.kind == Kind::Hopper
        && let Some((at, _)) = plant_near(rng, glass, (x, z), 6.0)
    {
        b.goal = at;
    }
    if b.kind == Kind::Wisp {
        // Settled onto the attractor before it shows.
        b.lorenz = [1.0 + rng.unit(), 1.0, 25.0];
        for _ in 0..400 {
            b.lorenz = lorenz(b.lorenz, 0.005);
        }
    }
}

/// The crossing glimmer's place at `time`: along a fixed path across the eye's view, bobbing.
fn cross(b: &mut Body, h: &Happening, time: f64) {
    let u = h.through(time);
    let s = 2.4 * (2.0 * u - 1.0);
    let bob = 0.12 * (u * 9.0).sin();
    b.p = [
        h.at[0] + s * h.across[0],
        h.at[1] + bob,
        h.at[2] + s * h.across[2],
    ];
    b.goal = b.p;
    b.v = [0.0; 3];
    b.rest = 0.0;
    // Lit as it crosses, then left to fade or carry on.
    b.age = b.age.max(2.0);
    b.life = b.life.max(b.age + 3.0);
}

/// A drifter's flock as it steers by: the flock's middle, its heading, and the push off its
/// neighbours.
type Flock = ([f32; 3], [f32; 3], [f32; 3]);

/// Moves a body on by `dt`: in steps of a frame's length at the most, so the springs hold.
fn step(
    b: &mut Body,
    dt: f32,
    rng: &mut Rng,
    (view, ground, glass, wind): (&View, &Ground, &Glass, &Wind),
    (tw, goal, (centre, heading, apart)): (f32, [f32; 3], Flock),
) {
    if dt <= 0.0 {
        return;
    }
    let n = (dt / 0.034).ceil().max(1.0) as usize;
    let h = dt / n as f32;
    for s in 0..n {
        let t = tw + h * s as f32 + b.phase * 50.0;
        let g = ground.surface(b.p[0], b.p[2]);
        match b.kind {
            Kind::Glimmer => {
                if b.rest > 0.0 {
                    // Hovering, with a small bob.
                    b.rest -= h;
                    b.v = b.v.map(|v| v * (1.0 - 6.0 * h).max(0.0));
                    b.v[1] += 0.25 * (t * 3.0).sin() * h;
                } else {
                    let d = sub(b.goal, b.p);
                    for (v, d) in b.v.iter_mut().zip(d) {
                        *v += (9.0 * d - 4.5 * *v) * h;
                    }
                    clamp_speed(&mut b.v, 2.2);
                    if length(d) < 0.12 {
                        b.rest = rng.range(0.4, 1.6);
                        b.goal = wander(rng, view, b.p, (0.6, 1.6));
                        b.goal[1] = ground.surface(b.goal[0], b.goal[2]) + rng.range(0.5, 2.2);
                    }
                }
            }
            Kind::Hopper => {
                if let Some((from, to, f, high)) = b.hop {
                    let f = (f + h / 0.45).min(1.0);
                    let lift = 4.0 * high * f * (1.0 - f);
                    let x = from[0] + (to[0] - from[0]) * f;
                    let z = from[2] + (to[2] - from[2]) * f;
                    b.p = [x, ground.surface(x, z) + b.size * 0.5 + lift, z];
                    b.hop = (f < 1.0).then_some((from, to, f, high));
                    if f >= 1.0 {
                        b.rest = rng.range(0.5, 2.0);
                    }
                } else {
                    b.p[1] = g + b.size * 0.5;
                    b.rest -= h;
                    if b.rest <= 0.0 {
                        let d = sub(b.goal, b.p);
                        let far = d[0].hypot(d[2]);
                        if far < 0.5 {
                            b.goal = match plant_near(rng, glass, (b.p[0], b.p[2]), 6.0) {
                                Some((at, _)) => at,
                                None => wander(rng, view, b.p, (2.0, 4.0)),
                            };
                        }
                        let d = sub(b.goal, b.p);
                        let heading = d[2].atan2(d[0]) + rng.range(-0.5, 0.5);
                        let reach = rng.range(0.4, 0.9).min(far.max(0.2));
                        let to = [
                            b.p[0] + reach * heading.cos(),
                            0.0,
                            b.p[2] + reach * heading.sin(),
                        ];
                        b.heading = heading;
                        b.hop = Some((b.p, to, 0.0, rng.range(0.25, 0.4)));
                    }
                }
            }
            Kind::Drifter => {
                let [ex, ez] = wind.drift(b.p[0], b.p[2]);
                let air = [ex, 0.0, ez];
                // Each circles the flock's goal on its own slow orbit, so the flock churns.
                let o = b.phase * TAU;
                let orbit = [
                    0.7 * (t * 0.45 + o).cos(),
                    0.25 * (t * 0.7 + 2.0 * o).sin(),
                    0.7 * (t * 0.45 + o).sin(),
                ];
                for k in 0..3 {
                    let a = 0.6 * (goal[k] + orbit[k] - b.p[k])
                        + 0.5 * (centre[k] - b.p[k])
                        + 1.0 * (heading[k] - b.v[k])
                        + apart[k]
                        + 0.3 * (air[k] - b.v[k]);
                    b.v[k] += (a - 0.4 * b.v[k]) * h;
                }
                clamp_speed(&mut b.v, 1.4);
                if b.p[1] < g + 0.3 {
                    b.v[1] = b.v[1].max(0.2);
                }
            }
            Kind::Wisp => {
                b.heading += h * 0.5 * (t * 0.23).sin();
                let speed = 0.25;
                b.v = [speed * b.heading.cos(), b.v[1], speed * b.heading.sin()];
                b.v[1] += ((g + 1.5 - b.p[1]) * 0.5 - b.v[1]) * (h * 1.2).min(1.0);
                // Keep near the eye: turn back toward a point ahead when far.
                let (x, z) = ahead(view, 6.0, 0.0);
                if (b.p[0] - x).hypot(b.p[2] - z) > 9.0 {
                    let want = (z - b.p[2]).atan2(x - b.p[0]);
                    b.heading += (want - b.heading).sin() * h;
                }
                let sub_steps = 4;
                for _ in 0..sub_steps {
                    b.lorenz = lorenz(b.lorenz, h * 0.6 / sub_steps as f32);
                }
                b.trail_due -= h;
            }
            Kind::Moth => {
                if b.rest > 0.0 {
                    b.rest -= h;
                    b.v = [0.0; 3];
                    if b.rest <= 0.0 {
                        b.goal = match plant_near(rng, glass, (b.p[0], b.p[2]), 6.0) {
                            Some((at, height)) => {
                                [at[0], at[1] + height * rng.range(0.4, 0.9), at[2]]
                            }
                            None => {
                                let mut w = wander(rng, view, b.p, (1.5, 4.0));
                                w[1] = ground.surface(w[0], w[2]) + rng.range(0.4, 1.6);
                                w
                            }
                        };
                    }
                } else {
                    let d = sub(b.goal, b.p);
                    let jitter = [
                        2.0 * (t * 3.1 + b.phase * 7.0).sin(),
                        1.5 * (t * 4.3 + b.phase * 3.0).sin(),
                        2.0 * (t * 2.7 + b.phase * 5.0).cos(),
                    ];
                    for k in 0..3 {
                        b.v[k] += (2.5 * d[k] - 1.6 * b.v[k] + jitter[k]) * h;
                    }
                    clamp_speed(&mut b.v, 1.1);
                    if b.v[0].abs() + b.v[2].abs() > 0.05 {
                        b.heading = b.v[2].atan2(b.v[0]) - PI / 2.0;
                    }
                    if length(d) < 0.15 {
                        b.rest = rng.range(2.0, 6.0);
                        b.p = b.goal;
                    }
                }
            }
        }
        if b.kind != Kind::Hopper {
            for k in 0..3 {
                b.p[k] += b.v[k] * h;
            }
            let floor = ground.surface(b.p[0], b.p[2]) + 0.08;
            if b.p[1] < floor {
                b.p[1] = floor;
                b.v[1] = b.v[1].max(0.0);
            }
        }
        if b.kind == Kind::Wisp && b.trail_due <= 0.0 {
            b.trail_due += TRAIL_EVERY;
            b.trail_head = (b.trail_head + 1) % TRAIL;
            b.trail[b.trail_head] = wisp_point(b);
            b.trail_len = (b.trail_len + 1).min(TRAIL);
        }
    }
}

fn clamp_speed(v: &mut [f32; 3], most: f32) {
    let l = length(*v);
    if l > most {
        *v = v.map(|c| c * most / l);
    }
}

/// A place `reach` metres from `from` across the ground, drawn back toward the view's middle
/// distance if it strays far from the eye.
fn wander(rng: &mut Rng, view: &View, from: [f32; 3], (lo, hi): (f32, f32)) -> [f32; 3] {
    let (a, d) = (rng.range(0.0, TAU), rng.range(lo, hi));
    let (mut x, mut z) = (from[0] + d * a.cos(), from[2] + d * a.sin());
    let (ax, az) = ahead(view, 6.0, rng.range(-0.5, 0.5));
    if (x - view.eye[0]).hypot(z - view.eye[2]) > 12.0 {
        (x, z) = ((x + ax) * 0.5, (z + az) * 0.5);
    }
    [x, from[1], z]
}

/// Adds light `rgb` (sRGB values) to canvas pixel `px` (BGRA) under the line ceiling: never past
/// it, however many lines cross the pixel, and nothing to a pixel already there.
fn add_light(px: &mut [u8], rgb: [f32; 3]) {
    let was = [f32::from(px[2]), f32::from(px[1]), f32::from(px[0])];
    let lit: [f32; 3] = std::array::from_fn(|c| was[c] + rgb[c]);
    let ceiling = render::LINE_CEILING * 255.0;
    let luma = |c: [f32; 3]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    let out = if luma(lit) <= ceiling - 1.0 {
        // Well under: rounded.
        lit.map(|c| c + 0.5)
    } else if luma(was) >= ceiling {
        return;
    } else {
        // Up to the ceiling and no further: scaled down to it, and rounded down.
        let k = (ceiling / luma(lit)).min(1.0);
        lit.map(|c| c * k)
    };
    px[2] = out[0].min(255.0) as u8;
    px[1] = out[1].min(255.0) as u8;
    px[0] = out[2].min(255.0) as u8;
}

/// Draws a line's part in `band`, antialiased as Xiaolin Wu's are: its light added to each pixel
/// it covers by how much, where nothing nearer stands, as much as the fog leaves.
fn glow_line(
    band: &mut Band,
    l: &Line,
    (visible, veil): (
        &impl Fn(usize, usize, f32) -> bool,
        &impl Fn(usize, usize) -> f32,
    ),
) {
    let (top, bottom) = (band.first_row as f32, (band.first_row + band.rows) as f32);
    if l.rows[1] + 2.0 < top || l.rows[0] - 2.0 > bottom {
        return;
    }
    let (mut a, mut b, mut za, mut zb) = (l.a, l.b, l.z[0], l.z[1]);
    let steep = (b[1] - a[1]).abs() > (b[0] - a[0]).abs();
    if steep {
        a.swap(0, 1);
        b.swap(0, 1);
    }
    if a[0] > b[0] {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut za, &mut zb);
    }
    let dx = b[0] - a[0];
    let gradient = if dx > 1e-4 { (b[1] - a[1]) / dx } else { 0.0 };
    let width = band.width as i64;
    let (lo, hi) = if steep {
        (
            band.first_row as i64,
            (band.first_row + band.rows) as i64 - 1,
        )
    } else {
        (0, width - 1)
    };
    let mut plot = |x: i64, y: i64, depth: f32, weight: f32| {
        if weight <= 0.004
            || x < 0
            || x >= width
            || y < band.first_row as i64
            || y >= (band.first_row + band.rows) as i64
        {
            return;
        }
        let (x, y) = (x as usize, y as usize);
        if !visible(x, y, depth) {
            return;
        }
        let k = weight * veil(x, y);
        let i = ((y - band.first_row) * band.width + x) * 4;
        add_light(&mut band.pixels[i..i + 4], l.rgb.map(|c| c * k));
    };
    let (start, end) = (floor(a[0] + 0.5).max(lo), floor(b[0] + 0.5).min(hi));
    if end < start {
        return;
    }
    for major in start..=end {
        let at = major as f32;
        let along = (at - a[0]).clamp(0.0, dx);
        let minor = a[1] + gradient * along;
        let depth = if dx > 1e-4 {
            za + (zb - za) * along / dx
        } else {
            za
        };
        // The ends cover only as much of their pixels as the line reaches.
        let reach = ((b[0].min(at + 0.5) - a[0].max(at - 0.5)).clamp(0.0, 1.0)).max(if dx < 1.0 {
            0.5
        } else {
            0.0
        });
        let below = minor - 0.5;
        let whole = floor(below);
        let frac = below - whole as f32;
        for (o, w) in [(0, 1.0 - frac), (1, frac)] {
            let m = whole + o;
            let (x, y) = if steep { (m, major) } else { (major, m) };
            plot(x, y, depth, w * reach);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{
        camera::{Drift, Pose},
        flora::Flora,
        scene::Wall,
        sky,
    };

    fn world() -> (Ground, Glass) {
        let ground = Ground::new(5);
        let drift = Drift::along(5, f64::from(ground.contour_bearing()));
        let wall = Wall::new(5, &ground, &drift);
        let flora = Flora::new(5, &ground);
        let glass = Glass::new(5, &ground, &drift, &wall, &flora.ash);
        (ground, glass)
    }

    fn view_over(ground: &Ground) -> View {
        let pose = Pose {
            x: 0.0,
            y: ground.surface(0.0, 0.0) + 1.6,
            z: 0.0,
            yaw: 0.0,
            pitch: -0.1,
        };
        View::new(&pose, 480, 270)
    }

    /// Runs the creatures for `seconds` at the sun's `altitude`, calling `each` every frame.
    fn run(
        altitude: f32,
        seconds: f32,
        showcase: bool,
        mut each: impl FnMut(&Creatures, f64),
    ) -> Creatures {
        let (ground, glass) = world();
        let view = view_over(&ground);
        let mut creatures = Creatures::new(5, showcase);
        let light = sky::light(altitude, 90.0);
        let wind = Wind::still();
        let mut t = 0.0;
        while t < f64::from(seconds) {
            creatures.update(t, &view, &light, &wind, (&ground, &glass, false));
            each(&creatures, t);
            t += 1.0 / 30.0;
        }
        creatures
    }

    #[test]
    fn at_night_every_kind_is_out_and_by_day_only_a_few() {
        let night = run(-25.0, 20.0, false, |_, _| ());
        let out = night.alive();
        for (k, (&n, &most)) in out.iter().zip(&COUNTS).enumerate() {
            assert!(n >= most / 2 && n <= most, "kind {k}: {n} of {most}");
        }
        let day = run(50.0, 20.0, false, |_, _| ());
        let out: usize = day.alive().iter().sum();
        assert!(out > 0 && out <= TOTAL / 4, "{out} out by day");
        // And dim by day: the glow follows the dark.
        assert!(
            day.glow < 0.5 * night.glow,
            "{} against {}",
            day.glow,
            night.glow
        );
    }

    /// Runs the creatures for `seconds` at night in `rain` and `wind`, `steps` updates a second.
    fn sheltering(rain: f32, wind: f32, seconds: f32, steps: f32) -> Creatures {
        let (ground, glass) = world();
        let view = view_over(&ground);
        let mut creatures = Creatures::new(5, false);
        let light = sky::light(-25.0, 90.0);
        let mut t = 0.0;
        while t < f64::from(seconds) {
            creatures.shelter(rain, wind);
            creatures.update(t, &view, &light, &Wind::still(), (&ground, &glass, false));
            t += f64::from(1.0 / steps);
        }
        creatures
    }

    #[test]
    fn rain_and_wind_send_the_moths_and_drifters_to_shelter_and_keep_the_spores_away() {
        let fair = sheltering(0.0, 5.0, 20.0, 30.0).alive();
        let wet = sheltering(4.0, 5.0, 20.0, 30.0).alive();
        let windy = sheltering(0.0, 45.0, 20.0, 30.0).alive();
        let (moths, drifters, hoppers) = (
            Kind::Moth as usize,
            Kind::Drifter as usize,
            Kind::Hopper as usize,
        );
        for (name, out) in [("rain", wet), ("wind", windy)] {
            assert!(
                2 * out[moths] < fair[moths],
                "{name}: moths {} of {}",
                out[moths],
                fair[moths]
            );
            assert!(
                3 * out[drifters] < 2 * fair[drifters],
                "{name}: drifters {} of {}",
                out[drifters],
                fair[drifters]
            );
        }
        // The hoppers hardly mind.
        assert!(
            10 * wet[hoppers] >= 7 * fair[hoppers] && windy[hoppers] + 1 >= fair[hoppers],
            "hoppers {fair:?} {wet:?} {windy:?}"
        );
        // Over an hour of rain, events come but never the spores.
        let hour = sheltering(4.0, 5.0, 3600.0, 4.0);
        let begun = hour.begun();
        assert!(begun.iter().sum::<u32>() >= 10, "{begun:?}");
        assert_eq!(begun[Event::Spores as usize], 0, "{begun:?}");
        // And in fair weather they do come.
        let fair_hour = sheltering(0.0, 5.0, 3600.0, 4.0).begun();
        assert!(fair_hour[Event::Spores as usize] > 0, "{fair_hour:?}");
    }

    #[test]
    fn the_shapes_are_a_tesseract_a_shell_a_ring_and_a_rose() {
        // The tesseract: 32 edges, four at every corner, all of one length before the turn.
        let mut at = [0; 16];
        for &(i, j) in &EDGES {
            assert_eq!((i ^ j).count_ones(), 1);
            at[i] += 1;
            at[j] += 1;
        }
        assert!(at.iter().all(|&n| n == 4));
        // And no edge twice.
        for (k, e) in EDGES.iter().enumerate() {
            assert!(!EDGES[k + 1..].contains(e), "{e:?} twice");
        }
        let corners = tesseract(0.0, 0.0);
        let spread = corners.iter().map(|c| length(*c)).fold(0.0, f32::max);
        assert!(spread > 0.1 && spread < 0.6, "{spread}");
        // And it turns.
        assert!(tesseract(1.0, 0.0) != corners);
        // The shell: bounded and lobed.
        let radii: Vec<f32> = (0..360)
            .map(|k| superformula((k as f32).to_radians(), 0.2))
            .collect();
        let (lo, hi) = radii
            .iter()
            .fold((f32::MAX, 0.0f32), |(l, h), &r| (l.min(r), h.max(r)));
        assert!(hi <= 1.2 && lo > 0.2 && hi > 1.3 * lo, "{lo}..{hi}");
        // The Lorenz flow stays on its attractor.
        let mut s = [1.0, 1.0, 25.0];
        for _ in 0..20_000 {
            s = lorenz(s, 0.005);
            assert!(
                s[0].abs() < 30.0 && s[1].abs() < 35.0 && (0.0..60.0).contains(&s[2]),
                "{s:?}"
            );
        }
    }

    #[test]
    fn hoppers_keep_to_the_ground_between_hops_and_rise_in_them() {
        let (ground, _) = world();
        let (mut down, mut up) = (0, 0);
        run(-25.0, 30.0, false, |c, _| {
            for b in c
                .bodies
                .iter()
                .filter(|b| b.alive && b.kind == Kind::Hopper)
            {
                let above = b.p[1] - (ground.surface(b.p[0], b.p[2]) + b.size * 0.5);
                assert!(above > -1e-3 && above < 0.45, "{above}");
                if above < 1e-3 {
                    down += 1;
                } else if above > 0.1 {
                    up += 1;
                }
            }
        });
        assert!(down > 100 && up > 100, "{down} down, {up} up");
    }

    #[test]
    fn the_drifters_flock_close_but_never_crowd() {
        let c = run(-25.0, 40.0, false, |_, _| ());
        for f in 0..FLOCKS {
            let flock: Vec<&Body> = c
                .bodies
                .iter()
                .filter(|b| b.alive && b.kind == Kind::Drifter && b.flock == f && b.age > 5.0)
                .collect();
            assert!(flock.len() >= 3, "flock {f}: {}", flock.len());
            let mut widest = 0.0f32;
            let mut nearest = f32::MAX;
            for (i, a) in flock.iter().enumerate() {
                for b in &flock[i + 1..] {
                    let d = length(sub(a.p, b.p));
                    widest = widest.max(d);
                    nearest = nearest.min(d);
                }
            }
            assert!(widest < 1.25, "flock {f} spread {widest} m");
            assert!(nearest > 0.08, "flock {f}: two {nearest} m apart");
        }
    }

    #[test]
    fn a_showcase_brings_every_event_within_the_first_minute() {
        let mut order = Vec::new();
        let c = run(-25.0, 60.0, true, |c, _| {
            if let Some(h) = c.happening()
                && order.last() != Some(&h.event)
            {
                order.push(h.event);
            }
        });
        assert_eq!(order, EVENTS.to_vec());
        assert_eq!(c.begun(), [1; 4]);
        // Left alone, none so soon.
        let quiet = run(-25.0, 59.0, false, |_, _| ());
        assert_eq!(quiet.begun(), [0; 4]);
    }

    #[test]
    fn nothing_blinks() {
        // Each body's brightness, the events' strength and the cascade change slowly, frame to
        // frame, through a showcase's every event.
        let mut last: Option<(Vec<f32>, f32, f32)> = None;
        let mut most = 0.0f32;
        run(-25.0, 60.0, true, |c, t| {
            let now: Vec<f32> = c
                .bodies
                .iter()
                .map(|b| {
                    if b.alive {
                        brightness(b, c.glow, c.boost(t))
                    } else {
                        0.0
                    }
                })
                .collect();
            let strength = c.happening().map_or(0.0, |h| h.strength(t));
            let cascade = c.cascade(t)[1];
            if let Some((before, s, k)) = &last {
                for (a, b) in now.iter().zip(before) {
                    most = most.max((a - b).abs());
                }
                most = most.max((strength - s).abs()).max((cascade - k).abs());
            }
            last = Some((now, strength, cascade));
        });
        assert!(most < 0.05, "a step of {most} in one frame");
    }

    #[test]
    fn the_cascade_climbs_and_the_spores_fall() {
        let mut fronts = Vec::new();
        let mut spore_heights: Vec<f32> = Vec::new();
        run(-25.0, 60.0, true, |c, t| {
            let [front, strength] = c.cascade(t);
            if strength > 0.5 {
                fronts.push(front);
            }
            if c.happening().is_some_and(|h| h.event == Event::Spores) {
                let alive: Vec<f32> = c
                    .spores
                    .iter()
                    .filter(|s| s.alive && s.age > 0.0)
                    .map(|s| s.p[1])
                    .collect();
                if !alive.is_empty() {
                    spore_heights.push(alive.iter().sum::<f32>() / alive.len() as f32);
                }
            }
        });
        assert!(
            fronts.len() > 30 && fronts.windows(2).all(|w| w[1] > w[0]),
            "{fronts:?}"
        );
        assert!(fronts.last().unwrap() - fronts[0] > 2.0);
        assert!(spore_heights.len() > 60);
        assert!(
            spore_heights[spore_heights.len() - 1] < spore_heights[0] - 1.0,
            "{spore_heights:?}"
        );
    }

    #[test]
    fn the_glimmer_crosses_close_in_front() {
        let (ground, _) = world();
        let view = view_over(&ground);
        let mut path = Vec::new();
        run(-25.0, 30.0, true, |c, t| {
            if c.happening()
                .is_some_and(|h| h.event == Event::Crossing && h.strength(t) > 0.5)
            {
                let b = c.bodies.iter().find(|b| b.kind == Kind::Glimmer).unwrap();
                assert!(b.alive);
                path.push(view.camera(b.p));
            }
        });
        assert!(path.len() > 20);
        assert!(path.iter().all(|c| (1.0..3.0).contains(&c[2])), "{path:?}");
        let (first, last) = (path[0][0], path[path.len() - 1][0]);
        assert!(last - first > 1.5, "across {first} to {last}");
    }

    /// The lines of a night's creatures, drawn over a dark canvas.
    fn drawn(threads: usize) -> (Vec<u8>, usize) {
        drawn_behind(threads, f32::INFINITY)
    }

    /// The same, with something standing `near` metres off over the whole frame.
    fn drawn_behind(threads: usize, near: f32) -> (Vec<u8>, usize) {
        let (ground, glass) = world();
        let view = view_over(&ground);
        let mut creatures = Creatures::new(5, false);
        let light = sky::light(-25.0, 90.0);
        let wind = Wind::still();
        let mut t = 0.0;
        while t < 10.0 {
            creatures.update(t, &view, &light, &wind, (&ground, &glass, false));
            t += 1.0 / 30.0;
        }
        let (w, h) = (960, 540);
        creatures.prepare(&view, (w, h), t);
        let mut buffers = Buffers::new();
        buffers.fit(w, h);
        buffers.depth.fill(near);
        let fog = Fog::new(5, &ground, std::iter::empty());
        let mut canvas = vec![12u8; w * h * 4];
        creatures.draw(&mut canvas, (w, h), (&buffers, &fog), &Pool::new(threads));
        (canvas, creatures.lines())
    }

    #[test]
    fn the_creatures_are_drawn_crisp_and_dim_the_same_on_any_number_of_threads() {
        let (one, lines) = drawn(1);
        assert!(lines > 200, "{lines} lines");
        let lit = one.chunks(4).filter(|p| p[..3] != [12, 12, 12]).count();
        assert!(lit > 1000, "{lit} pixels lit");
        let most = one
            .chunks(4)
            .map(|p| {
                (0.299 * f32::from(p[2]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[0]))
                    / 255.0
            })
            .fold(0.0, f32::max);
        let brightest = one
            .chunks(4)
            .enumerate()
            .max_by_key(|(_, p)| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]))
            .map(|(i, p)| (i % 960, i / 960, p.to_vec()));
        assert!(
            most <= render::LINE_CEILING + 1.5 / 255.0,
            "{most} at {brightest:?}"
        );
        for threads in [2, 4] {
            assert!(
                drawn(threads).0 == one,
                "{threads} threads drew other creatures"
            );
        }
    }

    #[test]
    fn the_creatures_hide_behind_what_stands_nearer() {
        // A wall half a metre off hides every one; one past the farthest hides none.
        let (hidden, lines) = drawn_behind(1, 0.5);
        assert!(lines > 200);
        let lit = hidden.chunks(4).filter(|p| p[..3] != [12, 12, 12]).count();
        assert_eq!(lit, 0, "{lit} pixels drawn through the wall");
        assert!(drawn_behind(1, FAR + 10.0).0 == drawn(1).0);
    }
}
