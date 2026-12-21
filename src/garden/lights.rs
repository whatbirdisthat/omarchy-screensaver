//! Floating lights: embers rising from the ground, pollen puffed up from it in a few warm and
//! rose colours, and fireflies wandering low among them. A fixed pool of small
//! masses, moved by the real wind; a few dozen of each at night, fewer at gloaming, none by
//! day. Each is drawn as a soft dot with a tiny core at half resolution, every brightness
//! change slow: nothing blinks. Nothing allocates per frame.

use std::f32::consts::TAU;

use super::{
    render::{Buffers, NEAR, View},
    scene::Ground,
    sky::Light,
    wind::Wind,
};
use crate::skyfall::{
    noise::Rng,
    palette::{bayer_threshold, cap_luma, dither_channel, luma},
};

/// How many of each kind the pool holds: the most that ever float at once.
pub const EMBERS: usize = 36;
pub const POLLEN: usize = 48;
pub const FIREFLIES: usize = 32;
const TOTAL: usize = EMBERS + POLLEN + FIREFLIES;
/// They live round the eye: spawned this far ahead, and let go beyond FAR.
const NEAR_SPAWN: f32 = 1.5;
const FAR_SPAWN: f32 = 16.0;
const FAR: f32 = 22.0;
/// A dot's halo, metres, and its brightest core, luma.
const HALO: f32 = 0.05;
const CORE: f32 = 0.45;
const EMBER: [f32; 3] = [255.0, 150.0, 60.0];
const FIREFLY: [f32; 3] = [200.0, 255.0, 120.0];
/// Pollen's colours: amber, rose, gold and violet, the old glass saps'.
pub const POLLEN_COLOURS: [[f32; 3]; 4] = [
    [236.0, 150.0, 44.0],
    [236.0, 104.0, 140.0],
    [250.0, 170.0, 90.0],
    [200.0, 140.0, 230.0],
];
/// What still glows by day, of the night's glow.
const DAY_EMIT: f32 = 0.22;

/// How strongly what glows does, with the sun at `altitude` degrees: DAY_EMIT by day, rising
/// through the gloaming to full once it is dark.
pub fn emission(altitude: f32) -> f32 {
    // Waking from 14 degrees, so it is plainly alight at golden hour, and full by nautical
    // dusk.
    let t = ((14.0 - altitude) / 24.0).clamp(0.0, 1.0);
    DAY_EMIT + (1.0 - DAY_EMIT) * t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Ember,
    Pollen,
    Firefly,
}

#[derive(Clone, Copy, Debug)]
struct Mote {
    kind: Kind,
    alive: bool,
    p: [f32; 3],
    v: [f32; 3],
    age: f32,
    life: f32,
    colour: [f32; 3],
    /// Fireflies: their glow's period and phase, seconds; and their heading, radians.
    period: f32,
    phase: f32,
    heading: f32,
}

pub struct Lights {
    motes: Vec<Mote>,
    rng: Rng,
    /// The garden time last moved to.
    last: Option<f64>,
    /// Seconds until the next puff of pollen.
    puff_in: f32,
    /// How many of each kind may float now, as the dark allows.
    allowed: [usize; 3],
}

/// How much of the pool the dark allows: none by day, some at gloaming, all at night.
pub fn share(altitude: f32) -> f32 {
    let e = emission(altitude);
    let n = ((e - emission(90.0)) / (1.0 - emission(90.0))).clamp(0.0, 1.0);
    n * n.sqrt()
}

impl Lights {
    pub fn new(seed: u64) -> Self {
        let mote = |kind| Mote {
            kind,
            alive: false,
            p: [0.0; 3],
            v: [0.0; 3],
            age: 0.0,
            life: 1.0,
            colour: [0.0; 3],
            period: 2.0,
            phase: 0.0,
            heading: 0.0,
        };
        let mut motes = Vec::with_capacity(TOTAL);
        motes.extend((0..EMBERS).map(|_| mote(Kind::Ember)));
        motes.extend((0..POLLEN).map(|_| mote(Kind::Pollen)));
        motes.extend((0..FIREFLIES).map(|_| mote(Kind::Firefly)));
        Self {
            motes,
            rng: Rng::new(seed ^ 0x1f83_d9ab),
            last: None,
            puff_in: 1.0,
            allowed: [0; 3],
        }
    }

    /// How many are floating now, of each kind.
    pub fn alive(&self) -> [usize; 3] {
        let mut n = [0; 3];
        for m in self.motes.iter().filter(|m| m.alive) {
            n[m.kind as usize] += 1;
        }
        n
    }

    /// Moves the pool on to garden `time`, round `view`'s eye.
    pub fn update(&mut self, time: f64, view: &View, light: &Light, wind: &Wind, ground: &Ground) {
        let dt = self
            .last
            .map_or(0.0, |last| (time - last).clamp(0.0, 0.25) as f32);
        self.last = Some(time);
        let k = share(light.altitude);
        self.allowed = [EMBERS, POLLEN, FIREFLIES].map(|n| (n as f32 * k).round() as usize);
        let eye = view.eye;
        let mut seen = [0usize; 3];
        // Pollen comes in puffs from one place at a time.
        self.puff_in -= dt;
        let puff = if self.puff_in <= 0.0 {
            self.puff_in = self.rng.range(1.5, 4.0);
            Some(self.pick_spot(view, ground))
        } else {
            None
        };
        let mut puffed = 0;
        for i in 0..self.motes.len() {
            let kind = self.motes[i].kind;
            let index = seen[kind as usize];
            seen[kind as usize] += 1;
            let room = index < self.allowed[kind as usize];
            let m = &mut self.motes[i];
            if m.alive {
                m.age += dt;
                let (dx, dz) = (m.p[0] - eye[0], m.p[2] - eye[2]);
                // Left behind by the eye: fade out over the next two seconds, not at once.
                if dx * dx + dz * dz > FAR * FAR && m.life - m.age > 2.0 {
                    m.life = m.age + 2.0;
                }
                if m.age >= m.life {
                    m.alive = false;
                }
            }
            if m.alive {
                step(m, dt, wind, ground, time as f32);
                continue;
            }
            if !room {
                continue;
            }
            match kind {
                Kind::Pollen => {
                    if let Some((at, colour)) = puff.filter(|_| puffed < 8) {
                        spawn_pollen(m, &mut self.rng, at, colour);
                        puffed += 1;
                    }
                }
                Kind::Ember => {
                    // A few at a time, not all at once.
                    if self.rng.unit() < dt * 1.5 {
                        spawn_near(m, &mut self.rng, view, ground, kind);
                    }
                }
                Kind::Firefly => {
                    if self.rng.unit() < dt * 0.8 {
                        spawn_near(m, &mut self.rng, view, ground, kind);
                    }
                }
            }
        }
    }

    /// A place on the ground near the eye and ahead of it to puff pollen from: where, and its
    /// colour.
    fn pick_spot(&mut self, view: &View, ground: &Ground) -> ([f32; 3], [f32; 3]) {
        let d = self.rng.range(NEAR_SPAWN + 1.0, FAR_SPAWN * 0.6);
        let a = self.rng.range(-0.7, 0.7);
        let (f, r) = (view.forward, view.right);
        let l = f[0].hypot(f[2]).max(1e-3);
        let x = view.eye[0] + d * (f[0] / l * a.cos() + r[0] * a.sin());
        let z = view.eye[2] + d * (f[2] / l * a.cos() + r[2] * a.sin());
        let colour = POLLEN_COLOURS[self.rng.below(POLLEN_COLOURS.len())];
        (
            [x, ground.surface(x, z) + self.rng.range(0.4, 1.2), z],
            colour,
        )
    }

    /// Draws the floating lights into the half-resolution frame, behind what stands nearer.
    pub fn draw(&self, buffers: &mut Buffers, view: &View, light: &Light, time: f64) {
        // Many dots, so even their cores keep near the frame's own peak.
        let ceiling = CORE.min(light.peak + 0.03).min(0.34);
        let time = time as f32;
        for m in self.motes.iter().filter(|m| m.alive) {
            let b = brightness(m, time);
            if b <= 0.002 {
                continue;
            }
            let c = view.camera(m.p);
            if c[2] < NEAR {
                continue;
            }
            let (sx, sy) = view.screen(c);
            let r = (view.scale(c) * HALO).clamp(0.9, 3.5);
            // Further away, fainter; and the whole dot's light under the ceiling.
            let near = (1.0 - c[2] / FAR).clamp(0.0, 1.0);
            let colour = m.colour.map(|v| v * b * (0.35 + 0.65 * near));
            dot(buffers, (sx, sy, r, c[2]), colour, ceiling);
        }
    }
}

/// A soft dot of light `colour` round half-resolution point (`sx`, `sy`), `r` pixels across
/// its halo, at distance `z` along the view: behind what stands nearer, and the light it adds
/// under `ceiling`.
pub(super) fn dot(
    buffers: &mut Buffers,
    (sx, sy, r, z): (f32, f32, f32, f32),
    colour: [f32; 3],
    ceiling: f32,
) {
    let (w, h) = (buffers.fb.width, buffers.fb.height);
    let (x0, x1) = (
        (sx - r - 1.0).max(0.0) as usize,
        ((sx + r + 1.0).max(0.0) as usize).min(w),
    );
    let (y0, y1) = (
        (sy - r - 1.0).max(0.0) as usize,
        ((sy + r + 1.0).max(0.0) as usize).min(h),
    );
    for y in y0..y1 {
        for x in x0..x1 {
            let i = y * w + x;
            if z > buffers.depth[i] + 0.05 {
                continue;
            }
            let (dx, dy) = (x as f32 + 0.5 - sx, y as f32 + 0.5 - sy);
            let d2 = (dx * dx + dy * dy) / (r * r);
            if d2 >= 1.6 {
                continue;
            }
            let weight = (-2.5 * d2).exp();
            let p = buffers.fb.pixels[i];
            let was = [(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff].map(|v| v as f32);
            let mixed: [f32; 3] = std::array::from_fn(|k| was[k] + colour[k] * weight);
            let capped = if luma(mixed) > ceiling {
                cap_luma(mixed, ceiling)
            } else {
                mixed
            };
            let t = bayer_threshold(x, y);
            buffers.fb.pixels[i] = 0xff00_0000
                | u32::from(dither_channel(capped[0], t)) << 16
                | u32::from(dither_channel(capped[1], t)) << 8
                | u32::from(dither_channel(capped[2], t));
        }
    }
}

/// How bright a mote is now, 0..=1: every change eases in and out over a second or more.
fn brightness(m: &Mote, time: f32) -> f32 {
    let ease = |x: f32| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    let fade_in = ease(m.age / 1.6);
    let fade_out = ease((m.life - m.age) / 2.0);
    match m.kind {
        // Embers cool as they rise.
        Kind::Ember => fade_in * fade_out * (1.0 - 0.5 * (m.age / m.life)),
        Kind::Pollen => 0.7 * fade_in * fade_out,
        // Fireflies glow up and down over their period, never off and never sudden.
        Kind::Firefly => {
            let w = 0.5 - 0.5 * (TAU * (time / m.period + m.phase)).cos();
            fade_in * fade_out * (0.12 + 0.88 * w)
        }
    }
}

fn spawn_near(m: &mut Mote, rng: &mut Rng, view: &View, ground: &Ground, kind: Kind) {
    let d = rng.range(NEAR_SPAWN, FAR_SPAWN) * rng.unit().sqrt().max(0.3);
    let a = rng.range(-0.9, 0.9);
    let (f, r) = (view.forward, view.right);
    let (fx, fz) = (f[0], f[2]);
    let l = fx.hypot(fz).max(1e-3);
    let (fx, fz) = (fx / l, fz / l);
    let (rx, rz) = (r[0], r[2]);
    let x = view.eye[0] + d * (fx * a.cos() + rx * a.sin());
    let z = view.eye[2] + d * (fz * a.cos() + rz * a.sin());
    let ground_y = ground.surface(x, z);
    m.kind = kind;
    m.alive = true;
    m.age = 0.0;
    match kind {
        Kind::Ember => {
            m.p = [x, ground_y + rng.range(0.05, 0.6), z];
            m.v = [0.0, rng.range(0.2, 0.45), 0.0];
            m.life = rng.range(3.0, 6.0);
            m.colour = EMBER.map(|c| c * rng.range(0.85, 1.0));
        }
        _ => {
            m.p = [x, ground_y + rng.range(0.3, 1.4), z];
            m.v = [0.0; 3];
            m.life = rng.range(10.0, 24.0);
            m.colour = FIREFLY;
            m.period = rng.range(1.6, 3.0);
            m.phase = rng.unit();
            m.heading = rng.range(0.0, TAU);
        }
    }
}

fn spawn_pollen(m: &mut Mote, rng: &mut Rng, at: [f32; 3], colour: [f32; 3]) {
    let a = rng.range(0.0, TAU);
    let out = rng.range(0.05, 0.2);
    m.alive = true;
    m.age = 0.0;
    m.p = [
        at[0] + rng.range(-0.1, 0.1),
        at[1],
        at[2] + rng.range(-0.1, 0.1),
    ];
    m.v = [out * a.cos(), rng.range(0.02, 0.1), out * a.sin()];
    m.life = rng.range(6.0, 10.0);
    m.colour = colour;
}

/// One step of a mote's flight.
fn step(m: &mut Mote, dt: f32, wind: &Wind, ground: &Ground, time: f32) {
    let [ex, ez] = wind.drift(m.p[0], m.p[2]);
    match m.kind {
        Kind::Ember => {
            // Rising, slowing a little, carried by the air.
            m.v[0] += (ex - m.v[0]) * (dt * 1.5).min(1.0);
            m.v[2] += (ez - m.v[2]) * (dt * 1.5).min(1.0);
            m.v[1] *= 1.0 - 0.08 * dt;
        }
        Kind::Pollen => {
            // Drifting lazily: drag towards the air, a slow sink and a gentle bob.
            let k = (dt * 0.8).min(1.0);
            m.v[0] += (0.6 * ex - m.v[0]) * k;
            m.v[2] += (0.6 * ez - m.v[2]) * k;
            m.v[1] += (-0.03 + 0.04 * (time * 0.9 + m.p[0]).sin() - m.v[1]) * k;
        }
        Kind::Firefly => {
            // Wandering: a heading that turns smoothly, and a spring holding it low.
            m.heading += dt * 0.9 * (time * 0.37 + m.phase * TAU).sin();
            let speed = 0.35;
            m.v[0] = speed * m.heading.cos() + 0.3 * ex;
            m.v[2] = speed * m.heading.sin() + 0.3 * ez;
            let low = ground.surface(m.p[0], m.p[2]) + 0.8;
            m.v[1] += ((low - m.p[1]) * 0.6 - m.v[1]) * (dt * 1.2).min(1.0);
        }
    }
    for k in 0..3 {
        m.p[k] += m.v[k] * dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::garden::{camera::Pose, sky};

    fn world() -> Ground {
        Ground::new(5)
    }

    fn run(altitude: f32, seconds: f32) -> (Lights, View, Light) {
        let ground = world();
        let mut lights = Lights::new(5);
        let pose = Pose {
            x: 0.0,
            y: ground.surface(0.0, 0.0) + 1.6,
            z: 0.0,
            yaw: 0.0,
            pitch: 0.0,
        };
        let view = View::new(&pose, 480, 270);
        let light = sky::light(altitude, 90.0);
        let wind = Wind::still();
        let mut t = 0.0;
        while t < seconds as f64 {
            lights.update(t, &view, &light, &wind, &ground);
            t += 1.0 / 30.0;
        }
        (lights, view, light)
    }

    #[test]
    fn a_few_dozen_by_night_fewer_at_gloaming_none_by_day() {
        let (night, ..) = run(-25.0, 40.0);
        let (gloaming, ..) = run(3.0, 40.0);
        let (day, ..) = run(40.0, 40.0);
        let n = night.alive();
        let g = gloaming.alive();
        assert_eq!(day.alive(), [0, 0, 0]);
        assert!(n.iter().all(|&k| k >= 12), "night {n:?}");
        assert!(n.iter().sum::<usize>() <= TOTAL);
        let (ns, gs) = (n.iter().sum::<usize>(), g.iter().sum::<usize>());
        assert!(gs > 0 && gs * 2 < ns, "gloaming {g:?} against night {n:?}");
        assert!(share(3.0) > 0.0 && share(3.0) < 0.5 && share(-25.0) == 1.0);
    }

    #[test]
    fn nothing_blinks() {
        // Every mote's brightness changes little from one frame to the next.
        let (mut lights, ..) = run(-25.0, 20.0);
        let ground = world();
        let view = View::new(
            &Pose {
                x: 0.0,
                y: ground.surface(0.0, 0.0) + 1.6,
                z: 0.0,
                yaw: 0.0,
                pitch: 0.0,
            },
            480,
            270,
        );
        let light = sky::light(-25.0, 90.0);
        let wind = Wind::still();
        let mut t = 20.0;
        let mut before: Vec<(bool, f32)> = lights
            .motes
            .iter()
            .map(|m| (m.alive, brightness(m, t as f32)))
            .collect();
        let mut worst = 0.0f32;
        for k in 0..1200 {
            t += 1.0 / 30.0;
            // Standing, then walking briskly on, so motes are left behind out of range: they
            // fade, they do not pop.
            let walked = 0.4 * (k as f32 - 600.0).max(0.0);
            let view = if walked > 0.0 {
                View::new(
                    &Pose {
                        x: 0.0,
                        y: ground.surface(0.0, walked) + 1.6,
                        z: walked,
                        yaw: 0.0,
                        pitch: 0.0,
                    },
                    480,
                    270,
                )
            } else {
                view
            };
            lights.update(t, &view, &light, &wind, &ground);
            for (m, b) in lights.motes.iter().zip(before.iter_mut()) {
                let now = if m.alive {
                    brightness(m, t as f32)
                } else {
                    0.0
                };
                if m.alive && b.0 {
                    worst = worst.max((now - b.1).abs());
                }
                *b = (m.alive, now);
            }
        }
        assert!(worst < 0.1, "a mote changed by {worst} in a frame");
    }

    #[test]
    fn embers_rise_and_pollen_takes_its_colours() {
        let (lights, ..) = run(-25.0, 30.0);
        let embers: Vec<_> = lights
            .motes
            .iter()
            .filter(|m| m.alive && m.kind == Kind::Ember)
            .collect();
        assert!(!embers.is_empty());
        assert!(embers.iter().all(|m| m.v[1] > 0.0));
        let pollen: Vec<_> = lights
            .motes
            .iter()
            .filter(|m| m.alive && m.kind == Kind::Pollen)
            .collect();
        assert!(!pollen.is_empty());
        assert!(pollen.iter().all(|m| POLLEN_COLOURS.contains(&m.colour)));
    }

    #[test]
    fn the_dots_are_soft_and_their_cores_small() {
        let (mut lights, view, light) = run(-25.0, 20.0);
        let ground = world();
        let wind = Wind::still();
        let mut buffers = Buffers::new();
        buffers.fit(480, 270);
        // Over twenty frames two seconds apart: how many pixels the dots lit, how many of those
        // under half their frame's brightest, and the brightest of all.
        let (mut lit, mut dim, mut brightest) = (0, 0, 0.0f32);
        let mut t = 20.0;
        for _ in 0..20 {
            for _ in 0..60 {
                t += 1.0 / 30.0;
                lights.update(t, &view, &light, &wind, &ground);
            }
            buffers.fb.pixels.fill(0xff08_0a10);
            buffers.depth.fill(f32::INFINITY);
            lights.draw(&mut buffers, &view, &light, t);
            let frame: Vec<f32> = buffers
                .fb
                .pixels
                .iter()
                .filter(|&&p| p != 0xff08_0a10)
                .map(|&p| luma([(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff].map(|v| v as f32)))
                .collect();
            let top = frame.iter().copied().fold(0.0, f32::max);
            lit += frame.len();
            dim += frame.iter().filter(|&&l| l < 0.5 * top).count();
            brightest = brightest.max(top);
        }
        assert!(lit > 300, "{lit} lit pixels");
        // Small cores, and never above the frame's own peaks.
        assert!(brightest <= CORE + 0.01, "core {brightest}");
        assert!(
            brightest <= light.peak.min(0.31) + 0.04,
            "core {brightest} over the peak"
        );
        // Soft: most of what they light is dimmer than half their frame's brightest.
        assert!(dim * 2 > lit, "{dim} of {lit} dim");
        // Over something already bright, a dot adds light only up to the ceiling.
        buffers.fb.pixels.fill(0xff50_4840);
        buffers.depth.fill(f32::INFINITY);
        lights.draw(&mut buffers, &view, &light, 30.0);
        let top = buffers
            .fb
            .pixels
            .iter()
            .map(|&p| luma([(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff].map(|v| v as f32)))
            .fold(0.0, f32::max);
        assert!(top <= 0.345, "over a bright ground {top}");
    }
}
