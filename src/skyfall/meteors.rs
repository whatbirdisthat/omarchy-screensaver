//! The meteor shower the planet is passing through. Meteors stream from a radiant high in the
//! sky: most burn up high as gold-headed streaks; some burst in the air on their way towards
//! the ship; some strike the mountains, the prairie behind them, or the sea, where they raise
//! ring waves the ship rides. Everything is simulated with the scene's ticks from the seed,
//! in fixed pools, and drawn each frame from a list of lines, squares and glows.

use super::{
    mood::Mood,
    noise::Rng,
    palette::{hex, luma},
    ship,
    terrain::{self, Terrain},
    vector::{Band, End, line},
};

pub const MAX_EVENTS: usize = 24;
pub const MAX_PARTICLES: usize = 1024;
pub const MAX_RINGS: usize = 4;
/// Draw items a frame can hold; more are dropped.
pub const MAX_DRAW: usize = 3072;

/// The radiant: where the shower's meteors seem to come from, as a world direction.
const RADIANT_AZIMUTH: f32 = -0.7;
const RADIANT_ELEVATION: f32 = 1.05;
/// Pacing, in seconds: burn-ups several a minute, impacts every 20-40 s, an ocean impact
/// every 1-2 min, airbursts now and then.
const BURN_GAP: (f32, f32) = (4.0, 16.0);
const IMPACT_GAP: (f32, f32) = (20.0, 40.0);
const OCEAN_GAP: (f32, f32) = (60.0, 120.0);
const AIR_GAP: (f32, f32) = (50.0, 100.0);
/// The first minutes show every kind: (time, kind).
const FIRST_CYCLE: [(f64, Kind); 4] = [
    (32.0, Kind::Airburst),
    (55.0, Kind::Mountain),
    (88.0, Kind::Ocean),
    (130.0, Kind::Prairie),
];
/// The eye follows notable events no more often than this, in seconds.
const LOOK_GAP: f64 = 12.0;
/// A flash rises over this long, then decays over the next, in seconds: never a strobe.
const FLASH_RISE: f32 = 0.25;
const FLASH_FALL: f32 = 0.4;
/// Ring waves: speed (m/s), wavelength and train length (m), life (s), and the most they
/// lift the sea (m). Deep water carries a 150 m wave at about 15 m/s, a 10 s period: long and
/// slow enough for a 140 m hull to answer, near its roll period, where shorter waves average
/// out along it.
const RING_SPEED: f32 = 15.0;
const RING_WAVELENGTH: f32 = 150.0;
const RING_TRAIN: f32 = 450.0;
const RING_LIFE: f32 = 110.0;
pub const RING_PEAK: f32 = 7.0;
/// A ring crest this high, in metres, lights the sea's lines as fully as the shockwave does.
pub const RING_GLOW_HEIGHT: f32 = 2.5;
const GRAVITY: f32 = 9.8;
/// Crests drawn per ring, and segments per crest circle.
const RING_CRESTS: usize = 3;
const RING_SEGMENTS: usize = 72;
/// A scheduled impact that found nowhere to land tries again this much later, in seconds.
const RETRY: f64 = 0.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    BurnUp,
    Airburst,
    Mountain,
    Prairie,
    Ocean,
}

impl Kind {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "burnup" | "burn-up" => Self::BurnUp,
            "airburst" => Self::Airburst,
            "mountain" => Self::Mountain,
            "prairie" => Self::Prairie,
            "ocean" => Self::Ocean,
            _ => return None,
        })
    }

    fn strikes_ground(self) -> bool {
        matches!(self, Self::Mountain | Self::Prairie | Self::Ocean)
    }

    /// How long after its strike an event's glow and particles last, in seconds.
    fn aftermath(self) -> f64 {
        match self {
            Self::BurnUp => 0.0,
            Self::Airburst => 3.0,
            Self::Mountain | Self::Prairie => 16.0,
            Self::Ocean => 12.0,
        }
    }
}

/// A world point: metres east (x) and north (z) in full precision, and up (y).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f32,
    pub z: f64,
}

impl Point {
    fn lerp(self, other: Self, t: f32) -> Self {
        let t64 = f64::from(t);
        Self {
            x: self.x + (other.x - self.x) * t64,
            y: self.y + (other.y - self.y) * t,
            z: self.z + (other.z - self.z) * t64,
        }
    }

    fn offset(self, d: [f32; 3]) -> Self {
        Self {
            x: self.x + f64::from(d[0]),
            y: self.y + d[1],
            z: self.z + f64::from(d[2]),
        }
    }
}

/// One meteor: it streaks from `from` to `to` between `start` and `strike`, then bursts,
/// lands or burns out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event {
    pub kind: Kind,
    pub start: f64,
    pub strike: f64,
    pub from: Point,
    pub to: Point,
    /// Brightness and heft, about 0.5 to 1.
    pub size: f32,
    struck: bool,
}

/// A ring wave spreading from an ocean impact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ring {
    pub x: f64,
    pub z: f64,
    pub time: f64,
    pub amplitude: f32,
}

/// How far a ring lifts the sea at (x, z) at `time`: a train of crests behind a front
/// spreading at `RING_SPEED`, thinning with distance and fading over its life.
pub fn ring_height(ring: &Ring, x: f64, z: f64, time: f64) -> f32 {
    let age = (time - ring.time) as f32;
    if !(0.0..RING_LIFE).contains(&age) {
        return 0.0;
    }
    let (dx, dz) = ((x - ring.x) as f32, (z - ring.z) as f32);
    let r = (dx * dx + dz * dz).sqrt();
    let behind = RING_SPEED * age - r;
    if !(0.0..RING_TRAIN).contains(&behind) {
        return 0.0;
    }
    // Rising over the first wavelength behind the front, thinning towards the train's end.
    let envelope = (behind / RING_WAVELENGTH).min(1.0) * (1.0 - behind / RING_TRAIN);
    let spread = 600.0 / (600.0 + r);
    let fade = 1.0 - age / RING_LIFE;
    ring.amplitude
        * envelope
        * spread
        * fade
        * (behind * std::f32::consts::TAU / RING_WAVELENGTH).sin()
}

/// What a particle is: how it moves and looks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Part {
    #[default]
    Dead,
    /// Glowing rock on a ballistic arc.
    Debris,
    /// Dust rising, slowing, spreading.
    Dust,
    /// A fragment of an airburst, streaking.
    Spark,
    /// Water thrown up.
    Splash,
    /// Steam, rising slowly and fading.
    Steam,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Particle {
    part: Part,
    pos: Point,
    vel: [f32; 3],
    age: f32,
    life: f32,
    /// Canvas pixels across, at 1080p.
    size: f32,
}

/// An event a development hook asked for: kind, place (azimuth, distance), and when to start.
type Pending = (Kind, Option<(f32, f32)>, f64);

/// The shower: its schedule, its events, their particles and the ocean's rings.
pub struct Shower {
    rng: Rng,
    events: [Option<Event>; MAX_EVENTS],
    particles: Vec<Particle>,
    pub rings: [Option<Ring>; MAX_RINGS],
    next_burn: f64,
    next_air: f64,
    next_impact: f64,
    next_ocean: f64,
    first: usize,
    /// Whether to schedule meteors at all; a development hook turns it off to show one.
    pub scheduled: bool,
    last_look: f64,
    /// Strikes this tick, for the scene: kind, place.
    pub strikes: [Option<(Kind, Point)>; 4],
    /// The eye's next look, for the scene: azimuth, elevation, until.
    pub look: Option<(f32, f32, f64)>,
    /// Events asked for by a development hook: kind, place, and when to start.
    pending: [Option<Pending>; 16],
}

/// The unit vector towards the radiant.
fn radiant() -> [f32; 3] {
    let (sa, ca) = RADIANT_AZIMUTH.sin_cos();
    let (se, ce) = RADIANT_ELEVATION.sin_cos();
    [ce * sa, se, ce * ca]
}

/// The camera's world position at `time`.
fn eye(time: f64, heave: f32) -> Point {
    let (x, z) = terrain::ship_position(time);
    Point {
        x,
        y: terrain::CAMERA_HEIGHT + heave,
        z,
    }
}

/// A world direction as azimuth and elevation, from `from` to `to`.
fn direction(from: Point, to: Point) -> (f32, f32) {
    let (dx, dy, dz) = (
        (to.x - from.x) as f32,
        to.y - from.y,
        (to.z - from.z) as f32,
    );
    (dx.atan2(dz), dy.atan2((dx * dx + dz * dz).sqrt()))
}

impl Shower {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x4d45_5445);
        let mut gap = |range: (f32, f32)| f64::from(rng.range(range.0, range.1));
        let (next_burn, next_air, next_impact, next_ocean) = (
            4.0 + gap((0.0, 4.0)),
            FIRST_CYCLE[3].0 + gap(AIR_GAP),
            FIRST_CYCLE[3].0 + gap(IMPACT_GAP),
            FIRST_CYCLE[3].0 + gap(OCEAN_GAP),
        );
        Self {
            rng,
            events: [None; MAX_EVENTS],
            particles: vec![Particle::default(); MAX_PARTICLES],
            rings: [None; MAX_RINGS],
            next_burn,
            next_air,
            next_impact,
            next_ocean,
            first: 0,
            scheduled: true,
            last_look: f64::MIN,
            strikes: [None; 4],
            look: None,
            pending: [None; 16],
        }
    }

    /// The events under way.
    pub fn events(&self) -> impl Iterator<Item = &Event> {
        self.events.iter().flatten()
    }

    /// Advances the shower from `time` by `dt`: schedules, moves, strikes.
    pub fn step(&mut self, time: f64, dt: f64, terrain: &Terrain, heave: f32) {
        self.strikes = [None; 4];
        self.look = None;
        let now = time + dt;
        if self.scheduled {
            self.schedule(now, terrain, heave);
        }
        for slot in 0..self.pending.len() {
            if let Some((kind, place, due)) = self.pending[slot]
                && now >= due
            {
                self.pending[slot] = None;
                self.spawn(kind, now, place, terrain, heave);
            }
        }
        // Strikes.
        let mut struck = [None; MAX_EVENTS];
        for (slot, event) in self.events.iter_mut().enumerate() {
            if let Some(event) = event
                && !event.struck
                && now >= event.strike
            {
                event.struck = true;
                struck[slot] = Some(*event);
            }
        }
        for event in struck.into_iter().flatten() {
            self.strike(&event, now);
        }
        // Retire finished events.
        for slot in &mut self.events {
            if slot.is_some_and(|e| now > e.strike + e.kind.aftermath()) {
                *slot = None;
            }
        }
        for ring in &mut self.rings {
            if ring.is_some_and(|r| (now - r.time) as f32 > RING_LIFE) {
                *ring = None;
            }
        }
        self.move_particles(dt as f32);
    }

    fn schedule(&mut self, now: f64, terrain: &Terrain, heave: f32) {
        // The first cycle's events wait for somewhere to happen, tick by tick.
        while self.first < FIRST_CYCLE.len() && now >= FIRST_CYCLE[self.first].0 {
            if !self.spawn(FIRST_CYCLE[self.first].1, now, None, terrain, heave) {
                break;
            }
            self.first += 1;
        }
        if now >= self.next_burn {
            self.spawn(Kind::BurnUp, now, None, terrain, heave);
            self.next_burn = now + f64::from(self.rng.range(BURN_GAP.0, BURN_GAP.1));
        }
        if self.first < FIRST_CYCLE.len() {
            return;
        }
        if now >= self.next_air {
            self.spawn(Kind::Airburst, now, None, terrain, heave);
            self.next_air = now + f64::from(self.rng.range(AIR_GAP.0, AIR_GAP.1));
        }
        if now >= self.next_impact {
            let ocean = now >= self.next_ocean;
            let kind = if ocean {
                Kind::Ocean
            } else if self.rng.unit() < 0.5 {
                Kind::Mountain
            } else {
                Kind::Prairie
            };
            if self.spawn(kind, now, None, terrain, heave) {
                self.next_impact = now + f64::from(self.rng.range(IMPACT_GAP.0, IMPACT_GAP.1));
                if ocean {
                    self.next_ocean = now + f64::from(self.rng.range(OCEAN_GAP.0, OCEAN_GAP.1));
                }
            } else {
                // Nowhere this time: try again in a moment, somewhere else.
                self.next_impact = now + RETRY;
            }
        }
    }

    /// Starts an event of `kind` at `now`: at a random place in view, or at `place`
    /// (azimuth off the eye's resting direction in radians, distance in metres). Returns
    /// whether it found somewhere to happen.
    pub fn spawn(
        &mut self,
        kind: Kind,
        now: f64,
        place: Option<(f32, f32)>,
        terrain: &Terrain,
        heave: f32,
    ) -> bool {
        let Some(slot) = self.events.iter().position(Option::is_none) else {
            return false;
        };
        let at = eye(now, heave);
        let rest = ship::rest_azimuth(now);
        let r = radiant();
        let mut rng = Rng::new(self.rng.next_u64());
        // The sea opens towards the bow, away from the coast the eye rests on.
        let spread = if kind == Kind::Ocean {
            (0.1, 0.6)
        } else {
            (-0.55, 0.55)
        };
        let azimuth = rest + place.map_or_else(|| rng.range(spread.0, spread.1), |p| p.0);
        let (sa, ca) = azimuth.sin_cos();
        // A world point `distance` metres out along the azimuth, `height` up.
        let out = |distance: f32, height: f32| Point {
            x: at.x + f64::from(sa * distance),
            y: height,
            z: at.z + f64::from(ca * distance),
        };
        let size = rng.range(0.55, 1.0);
        let event = match kind {
            Kind::BurnUp => {
                let elevation = rng.range(0.1, 0.6);
                let range = 95_000.0 / elevation.sin();
                let (se, ce) = elevation.sin_cos();
                let end = at.offset([sa * ce * range, se * range, ca * ce * range]);
                let length = rng.range(18_000.0, 45_000.0);
                Event {
                    kind,
                    start: now,
                    strike: now + f64::from(rng.range(0.5, 1.1)),
                    from: end.offset(r.map(|c| c * length)),
                    to: end,
                    size,
                    struck: false,
                }
            }
            Kind::Airburst => {
                let distance = place.map_or_else(|| rng.range(3500.0, 7000.0), |p| p.1);
                let burst = out(distance, rng.range(700.0, 1600.0));
                // Coming in along the line of sight, from far beyond and above.
                let away = [
                    (burst.x - at.x) as f32 * 5.0,
                    (burst.y - at.y) * 5.0 + 9000.0,
                    (burst.z - at.z) as f32 * 5.0,
                ];
                Event {
                    kind,
                    start: now,
                    strike: now + 1.6,
                    from: burst.offset(away),
                    to: burst,
                    size,
                    struck: false,
                }
            }
            Kind::Mountain | Kind::Prairie | Kind::Ocean => {
                let target = match place {
                    Some((_, distance)) => {
                        let [height, _] = terrain.ground_at(
                            at.x + f64::from(sa * distance),
                            at.z + f64::from(ca * distance),
                        );
                        Some(out(distance, height))
                    }
                    None => find_target(kind, at, sa, ca, terrain, &mut rng),
                };
                let Some(target) = target else {
                    return false;
                };
                Event {
                    kind,
                    start: now,
                    strike: now + 1.3,
                    from: target.offset(r.map(|c| c * 26_000.0)),
                    to: target,
                    size: size.max(0.8),
                    struck: false,
                }
            }
        };
        self.events[slot] = Some(event);
        // The eye follows what deserves it: impacts, airbursts, big streaks overhead.
        let notable = match kind {
            Kind::BurnUp => size > 0.9 && direction(at, event.to).1 > 0.8,
            _ => true,
        };
        if notable && now - self.last_look >= LOOK_GAP {
            self.last_look = now;
            let (azimuth, elevation) = direction(at, event.to);
            let hold = event.strike + if kind == Kind::BurnUp { 1.0 } else { 4.0 };
            self.look = Some((azimuth, elevation.max(0.02), hold));
        }
        true
    }

    /// Asks for an event of `kind` that strikes at `strike` (place: azimuth off the eye's
    /// rest in radians, distance in metres), and stops the shower's own schedule: a
    /// development hook, to show one event at a known moment.
    pub fn inject(&mut self, kind: Kind, place: Option<(f32, f32)>, strike: f64) {
        self.scheduled = false;
        let lead = match kind {
            Kind::BurnUp => 0.8,
            Kind::Airburst => 1.6,
            _ => 1.3,
        };
        if let Some(slot) = self.pending.iter().position(Option::is_none) {
            self.pending[slot] = Some((kind, place, strike - lead));
        }
    }

    /// An event lands or bursts: particles, and the scene's strikes.
    fn strike(&mut self, event: &Event, now: f64) {
        if (event.kind.strikes_ground() || event.kind == Kind::Airburst)
            && let Some(slot) = self.strikes.iter().position(Option::is_none)
        {
            self.strikes[slot] = Some((event.kind, event.to));
        }
        let mut rng = Rng::new(self.rng.next_u64());
        let at = event.to;
        match event.kind {
            Kind::BurnUp => {}
            Kind::Airburst => {
                // Fragments rush on along the meteor's line, spreading.
                let along = [
                    (event.to.x - event.from.x) as f32,
                    event.to.y - event.from.y,
                    (event.to.z - event.from.z) as f32,
                ];
                let norm = (along[0] * along[0] + along[1] * along[1] + along[2] * along[2])
                    .sqrt()
                    .max(1.0);
                for _ in 0..70 {
                    let speed = rng.range(250.0, 700.0);
                    let vel =
                        std::array::from_fn(|i| along[i] / norm * speed + rng.range(-260.0, 260.0));
                    self.emit(Part::Spark, at, vel, rng.range(0.7, 1.6), 2.0);
                }
            }
            Kind::Mountain => {
                for _ in 0..48 {
                    let vel = [
                        rng.range(-60.0, 60.0),
                        rng.range(40.0, 140.0),
                        rng.range(-60.0, 60.0),
                    ];
                    self.emit(
                        Part::Debris,
                        at,
                        vel,
                        rng.range(3.0, 7.0),
                        rng.range(3.0, 5.0),
                    );
                }
                for _ in 0..70 {
                    let vel = [
                        rng.range(-25.0, 25.0),
                        rng.range(25.0, 70.0),
                        rng.range(-25.0, 25.0),
                    ];
                    self.emit(
                        Part::Dust,
                        at,
                        vel,
                        rng.range(7.0, 13.0),
                        rng.range(4.0, 8.0),
                    );
                }
            }
            Kind::Prairie => {
                // A column that climbs above the peaks.
                for _ in 0..110 {
                    let vel = [
                        rng.range(-20.0, 20.0),
                        rng.range(150.0, 420.0),
                        rng.range(-20.0, 20.0),
                    ];
                    self.emit(
                        Part::Dust,
                        at,
                        vel,
                        rng.range(9.0, 15.0),
                        rng.range(5.0, 9.0),
                    );
                }
            }
            Kind::Ocean => {
                for _ in 0..170 {
                    let vel = [
                        rng.range(-12.0, 12.0),
                        rng.range(30.0, 95.0),
                        rng.range(-12.0, 12.0),
                    ];
                    self.emit(
                        Part::Splash,
                        at,
                        vel,
                        rng.range(2.5, 5.0),
                        rng.range(2.5, 4.0),
                    );
                }
                for _ in 0..40 {
                    let vel = [
                        rng.range(-6.0, 6.0),
                        rng.range(6.0, 20.0),
                        rng.range(-6.0, 6.0),
                    ];
                    self.emit(
                        Part::Steam,
                        at,
                        vel,
                        rng.range(6.0, 11.0),
                        rng.range(8.0, 14.0),
                    );
                }
                let slot = self
                    .rings
                    .iter()
                    .position(Option::is_none)
                    .unwrap_or_else(|| {
                        (0..MAX_RINGS)
                            .min_by(|&a, &b| {
                                let t = |i: usize| self.rings[i].map_or(f64::MAX, |r| r.time);
                                t(a).total_cmp(&t(b))
                            })
                            .unwrap_or(0)
                    });
                self.rings[slot] = Some(Ring {
                    x: at.x,
                    z: at.z,
                    time: now,
                    amplitude: RING_PEAK * event.size,
                });
            }
        }
    }

    fn emit(&mut self, part: Part, pos: Point, vel: [f32; 3], life: f32, size: f32) {
        if let Some(p) = self.particles.iter_mut().find(|p| p.part == Part::Dead) {
            *p = Particle {
                part,
                pos,
                vel,
                age: 0.0,
                life,
                size,
            };
        }
    }

    fn move_particles(&mut self, dt: f32) {
        for p in &mut self.particles {
            if p.part == Part::Dead {
                continue;
            }
            p.age += dt;
            if p.age >= p.life {
                p.part = Part::Dead;
                continue;
            }
            let (gravity, drag) = match p.part {
                Part::Debris | Part::Splash => (GRAVITY, 0.05),
                Part::Spark => (GRAVITY * 0.5, 0.6),
                Part::Dust => (-1.0, 0.45),
                Part::Steam => (-2.0, 0.3),
                Part::Dead => (0.0, 0.0),
            };
            p.vel[1] -= gravity * dt;
            let keep = 1.0 - drag * dt;
            p.vel = p.vel.map(|v| v * keep);
            p.pos = p.pos.offset(p.vel.map(|v| v * dt));
            // Rock and water stop at the ground or the sea.
            if matches!(p.part, Part::Debris | Part::Splash) && p.pos.y < 0.0 && p.vel[1] < 0.0 {
                p.part = Part::Dead;
            }
        }
    }

    /// The sea's extra height from the rings at (x, z), `time`.
    pub fn sea_lift(&self, x: f64, z: f64, time: f64) -> f32 {
        self.rings
            .iter()
            .flatten()
            .map(|ring| ring_height(ring, x, z, time))
            .sum()
    }

    /// This frame's draw list: each event's streak, flash and glow, and every live particle,
    /// placed by `place` (a world point to canvas x, y and depth, if in front).
    pub fn draw_list(
        &self,
        time: f64,
        mood: &Mood,
        scale: f32,
        place: &impl Fn(Point) -> Option<(f32, f32, f32)>,
        out: &mut Vec<Draw>,
    ) {
        out.clear();
        let push = |out: &mut Vec<Draw>, item: Draw| {
            if out.len() < MAX_DRAW {
                out.push(item);
            }
        };
        let (head, trail, flash, ember, dust, water) = (
            hex(mood.meteor_head),
            hex(mood.meteor_trail),
            hex(mood.flash),
            hex(mood.ember),
            hex(mood.dust),
            hex(mood.water),
        );
        for event in self.events() {
            let t = (time - event.start) as f32;
            let span = (event.strike - event.start) as f32;
            if t >= 0.0 && t < span {
                // The streak: its head, and a trail behind.
                let s = t / span;
                let bright = match event.kind {
                    Kind::BurnUp => (s * std::f32::consts::PI).sin(),
                    _ => 0.35 + 0.65 * s,
                } * event.size;
                let tail = (s - 0.35).max(0.0);
                let (from, to) = (
                    event.from.lerp(event.to, tail),
                    event.from.lerp(event.to, s),
                );
                if let (Some(a), Some(b)) = (place(from), place(to)) {
                    push(
                        out,
                        Draw::Line(
                            End {
                                x: a.0,
                                y: a.1,
                                depth: a.2,
                                colour: trail.map(|c| c * 0.1 * bright),
                            },
                            End {
                                x: b.0,
                                y: b.1,
                                depth: b.2,
                                colour: trail.map(|c| c * bright),
                            },
                        ),
                    );
                    push(
                        out,
                        Draw::Square {
                            x: b.0,
                            y: b.1,
                            size: 4.0 * scale,
                            colour: head,
                            alpha: bright.min(1.0),
                            depth: b.2,
                        },
                    );
                    push(
                        out,
                        Draw::Glow {
                            x: b.0,
                            y: b.1,
                            core: 2.5 * scale,
                            radius: 12.0 * scale,
                            colour: head,
                            strength: 0.35 * bright,
                            depth: b.2,
                        },
                    );
                }
            }
            let after = (time - event.strike) as f32;
            if after >= 0.0 && event.kind != Kind::BurnUp {
                let Some(p) = place(event.to) else {
                    continue;
                };
                // The flash: up over FLASH_RISE, down over FLASH_FALL, never a step.
                let rise = (after / FLASH_RISE).min(1.0);
                let fall = ((after - FLASH_RISE) / FLASH_FALL).clamp(0.0, 1.0);
                let level = rise * rise * (3.0 - 2.0 * rise) * (1.0 - fall) * (1.0 - fall);
                if level > 0.0 {
                    let reach = match event.kind {
                        Kind::Airburst => 90.0,
                        Kind::Ocean => 70.0,
                        _ => 110.0,
                    };
                    push(
                        out,
                        Draw::Glow {
                            x: p.0,
                            y: p.1,
                            core: 10.0 * scale,
                            radius: reach * scale,
                            colour: flash,
                            strength: 0.8 * level * event.size,
                            depth: p.2,
                        },
                    );
                }
                // Fire on the prairie lights the sky above it, behind the ridge, for seconds.
                if event.kind == Kind::Prairie {
                    let cool = 1.0 - after / 8.0;
                    if cool > 0.0
                        && let Some(q) = place(Point {
                            y: event.to.y + 350.0,
                            ..event.to
                        })
                    {
                        push(
                            out,
                            Draw::Glow {
                                x: q.0,
                                y: q.1,
                                core: 30.0 * scale,
                                radius: 140.0 * scale,
                                colour: ember,
                                strength: 0.7 * cool * cool * rise,
                                depth: q.2,
                            },
                        );
                    }
                }
                // A crater cools over the aftermath.
                if event.kind == Kind::Mountain {
                    let cool = 1.0 - after / Kind::Mountain.aftermath() as f32;
                    if cool > 0.0 {
                        push(
                            out,
                            Draw::Glow {
                                x: p.0,
                                y: p.1,
                                core: 3.0 * scale,
                                radius: 14.0 * scale,
                                colour: ember,
                                strength: 0.8 * cool * cool,
                                depth: p.2,
                            },
                        );
                    }
                }
            }
        }
        // Ring crests: a circle per crest behind each front, lit by its height.
        for ring in self.rings.iter().flatten() {
            let age = (time - ring.time) as f32;
            let front = RING_SPEED * age;
            for crest in 0..RING_CRESTS {
                // The first crest rides just behind a young front.
                let radius = (front - (crest as f32 + 0.25) * RING_WAVELENGTH).max(if crest == 0 {
                    0.6 * front
                } else {
                    0.0
                });
                if radius <= 0.0 {
                    break;
                }
                let at = |k: usize| {
                    let (s, c) =
                        (k as f32 * std::f32::consts::TAU / RING_SEGMENTS as f32).sin_cos();
                    let (x, z) = (
                        ring.x + f64::from(radius * s),
                        ring.z + f64::from(radius * c),
                    );
                    let height = ring_height(ring, x, z, time);
                    (Point { x, y: height, z }, height)
                };
                let mut last = place_crest(at(0), place);
                for k in 1..=RING_SEGMENTS {
                    let next = place_crest(at(k), place);
                    if let (Some((a, ha)), Some((b, hb))) = (last, next) {
                        let lit = |h: f32| (h / RING_GLOW_HEIGHT).clamp(0.0, 1.0);
                        push(
                            out,
                            Draw::Line(
                                End {
                                    x: a.0,
                                    y: a.1,
                                    depth: a.2,
                                    colour: water.map(|c| c * lit(ha)),
                                },
                                End {
                                    x: b.0,
                                    y: b.1,
                                    depth: b.2,
                                    colour: water.map(|c| c * lit(hb)),
                                },
                            ),
                        );
                    }
                    last = next;
                }
            }
        }
        for particle in &self.particles {
            if particle.part == Part::Dead {
                continue;
            }
            let Some(p) = place(particle.pos) else {
                continue;
            };
            let left = 1.0 - particle.age / particle.life;
            let (colour, alpha) = match particle.part {
                Part::Debris => {
                    // Rock cools from ember to dark.
                    let hot = left * left;
                    (ember.map(|c| c * (0.35 + 0.65 * hot)), 0.9)
                }
                Part::Dust => (dust, 0.55 * left),
                Part::Splash => (water, 0.6 * left),
                Part::Steam => (water, 0.4 * left),
                Part::Spark => (head, left),
                Part::Dead => continue,
            };
            if particle.part == Part::Spark {
                let back = particle.pos.offset(particle.vel.map(|v| v * -0.06));
                if let Some(q) = place(back) {
                    push(
                        out,
                        Draw::Line(
                            End {
                                x: q.0,
                                y: q.1,
                                depth: q.2,
                                colour: colour.map(|c| c * 0.2 * alpha),
                            },
                            End {
                                x: p.0,
                                y: p.1,
                                depth: p.2,
                                colour: colour.map(|c| c * alpha),
                            },
                        ),
                    );
                }
                continue;
            }
            // Particles shrink with distance, but stay chunky: at least two pixels.
            let size = (particle.size * scale * 1500.0 / p.2.max(1.0)).clamp(2.0, 10.0 * scale);
            push(
                out,
                Draw::Square {
                    x: p.0,
                    y: p.1,
                    size,
                    colour,
                    alpha,
                    depth: p.2,
                },
            );
        }
    }
}

/// A crest point placed on the canvas, with its height, if it is in front of the eye.
fn place_crest(
    (point, height): (Point, f32),
    place: &impl Fn(Point) -> Option<(f32, f32, f32)>,
) -> Option<((f32, f32, f32), f32)> {
    place(point).map(|p| (p, height))
}

/// Somewhere for a ground strike of `kind` along the azimuth with sine `sa` and cosine `ca`
/// from the eye: high on a mountain, out on the prairie, or on open sea in front of the coast.
fn find_target(
    kind: Kind,
    at: Point,
    sa: f32,
    ca: f32,
    terrain: &Terrain,
    rng: &mut Rng,
) -> Option<Point> {
    let probe = |distance: f32| {
        let (x, z) = (
            at.x + f64::from(sa * distance),
            at.z + f64::from(ca * distance),
        );
        let [height, land] = terrain.ground_at(x, z);
        (Point { x, y: height, z }, land)
    };
    match kind {
        Kind::Ocean => {
            let distance = rng.range(450.0, 900.0);
            let (point, land) = probe(distance);
            // Open water all round, so the rings have sea to spread on.
            let open = (0..8).all(|i| {
                let (s, c) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                let (x, z) = (
                    point.x + f64::from(250.0 * s),
                    point.z + f64::from(250.0 * c),
                );
                terrain.ground_at(x, z)[1] == 0.0
            });
            (land == 0.0 && open).then_some(Point { y: 0.0, ..point })
        }
        Kind::Mountain => (0..160)
            .map(|i| probe(1500.0 + i as f32 * 50.0))
            .find(|(p, land)| *land > 0.99 && p.y > 220.0)
            .map(|(p, _)| p),
        Kind::Prairie => (0..160)
            .map(|i| probe(7000.0 + i as f32 * 60.0))
            .find(|(p, land)| *land > 0.99 && p.y < 90.0)
            .map(|(p, _)| p),
        _ => None,
    }
}

/// Something to draw this frame, in canvas pixels; `depth` is metres along the view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Draw {
    /// A Wu line, as the wireframe's.
    Line(End, End),
    /// A chunky square sprite laid over the scene.
    Square {
        x: f32,
        y: f32,
        size: f32,
        colour: [f32; 3],
        alpha: f32,
        depth: f32,
    },
    /// Light added round a point: bright within about `core`, a dim halo out to `radius`.
    Glow {
        x: f32,
        y: f32,
        core: f32,
        radius: f32,
        colour: [f32; 3],
        strength: f32,
        depth: f32,
    },
}

/// Draws the list into a band of canvas rows. `visible(x, y, depth)` says whether the scenery
/// lets a point at `depth` show at canvas pixel (x, y); no pixel ends brighter than `cap` Y'.
pub fn draw(
    items: &[Draw],
    band: &mut Band,
    visible: &impl Fn(usize, usize, f32) -> bool,
    cap: f32,
) {
    let (top, bottom) = (band.first_row as f32, (band.first_row + band.rows) as f32);
    let width = band.width;
    for item in items {
        match *item {
            Draw::Line(a, b) => {
                if (a.y < top - 2.0 && b.y < top - 2.0)
                    || (a.y > bottom + 2.0 && b.y > bottom + 2.0)
                {
                    continue;
                }
                line(band, a, b, visible);
            }
            Draw::Square {
                x,
                y,
                size,
                colour,
                alpha,
                depth,
            } => {
                let half = size * 0.5;
                each_pixel(
                    band,
                    x - half,
                    y - half,
                    x + half,
                    y + half,
                    |px, py, pixel| {
                        if visible(px, py, depth) {
                            blend(pixel, colour, alpha, 0.0, cap);
                        }
                    },
                );
            }
            Draw::Glow {
                x,
                y,
                core,
                radius,
                colour,
                strength,
                depth,
            } => {
                let inv_r = 1.0 / (radius * radius).max(1e-3);
                let inv_c = 1.0 / (core * core).max(1e-3);
                each_pixel(
                    band,
                    x - radius,
                    y - radius,
                    x + radius,
                    y + radius,
                    |px, py, pixel| {
                        let (dx, dy) = (px as f32 + 0.5 - x, py as f32 + 0.5 - y);
                        let r2 = dx * dx + dy * dy;
                        let edge = 1.0 - r2 * inv_r;
                        if edge > 0.0 && visible(px, py, depth) {
                            let near = 1.0 / (1.0 + r2 * inv_c);
                            let w = strength * near * near * edge * edge;
                            blend(pixel, colour, 0.0, w, cap);
                        }
                    },
                );
            }
        }
    }
    let _ = width;
}

/// Calls `f` for each canvas pixel of this band inside the box.
fn each_pixel(
    band: &mut Band,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    mut f: impl FnMut(usize, usize, &mut [u8]),
) {
    let first = band.first_row as f32;
    let rows = (
        y0.max(first) as usize,
        (y1.min(first + band.rows as f32 - 1.0)).max(-1.0),
    );
    if y1 < first || rows.1 < 0.0 {
        return;
    }
    let (xa, xb) = (x0.max(0.0) as usize, x1.min(band.width as f32 - 1.0));
    if xb < 0.0 {
        return;
    }
    for py in rows.0..=rows.1 as usize {
        for px in xa..=xb as usize {
            let i = ((py - band.first_row) * band.width + px) * 4;
            f(px, py, &mut band.pixels[i..i + 3]);
        }
    }
}

/// Lays `colour` over a BGR pixel at `alpha`, adds `add` of it on top, and keeps the result
/// at or under `cap` Y'.
fn blend(pixel: &mut [u8], colour: [f32; 3], alpha: f32, add: f32, cap: f32) {
    let old = [pixel[2], pixel[1], pixel[0]].map(f32::from);
    let mut rgb: [f32; 3] = std::array::from_fn(|i| {
        (old[i] + (colour[i] - old[i]) * alpha + colour[i] * add).clamp(0.0, 255.0)
    });
    let y = luma(rgb);
    let cap = cap - 0.5 / 255.0;
    if y > cap {
        let k = cap / y;
        rgb = rgb.map(|c| c * k);
    }
    let byte = |c: f32| (c + 0.5).clamp(0.0, 255.0) as u8;
    pixel[2] = byte(rgb[0]);
    pixel[1] = byte(rgb[1]);
    pixel[0] = byte(rgb[2]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_waves_spread_crest_and_fade_within_their_cap() {
        let ring = Ring {
            x: 0.0,
            z: 0.0,
            time: 10.0,
            amplitude: RING_PEAK,
        };
        assert_eq!(ring_height(&ring, 50.0, 0.0, 9.0), 0.0, "before the impact");
        // Twenty seconds on, nothing beyond the front, crests behind it.
        let front = f64::from(RING_SPEED) * 20.0;
        assert_eq!(ring_height(&ring, front + 5.0, 0.0, 30.0), 0.0);
        let crest_at = |time: f64| {
            let front = f64::from(RING_SPEED) * (time - 10.0);
            (0..400)
                .map(|i| ring_height(&ring, front - i as f64, 0.0, time).abs())
                .fold(0.0f32, f32::max)
        };
        let crest = crest_at(30.0);
        assert!(crest > 0.5 && crest <= RING_PEAK, "crest {crest}");
        // Later and farther, lower.
        let later = crest_at(90.0);
        assert!(later < crest, "{later} vs {crest}");
        assert_eq!(
            ring_height(&ring, 0.0, 0.0, 10.0 + f64::from(RING_LIFE)),
            0.0
        );
    }

    #[test]
    fn a_flash_rises_and_falls_without_a_step() {
        // The flash level, as draw_list works it out, a 60 Hz frame apart.
        let level = |after: f32| {
            let rise = (after / FLASH_RISE).min(1.0);
            let fall = ((after - FLASH_RISE) / FLASH_FALL).clamp(0.0, 1.0);
            rise * rise * (3.0 - 2.0 * rise) * (1.0 - fall) * (1.0 - fall)
        };
        let mut peak: f32 = 0.0;
        for i in 0..60 {
            let (a, b) = (level(i as f32 / 60.0), level((i + 1) as f32 / 60.0));
            assert!((b - a).abs() < 0.2, "frame {i}: {a} -> {b}");
            peak = peak.max(b);
        }
        assert!(peak > 0.99);
        assert!(level(FLASH_RISE + FLASH_FALL) < 1e-6);
    }

    /// Ten minutes of shower over the real terrain at 30 Hz: when each kind first strikes, and
    /// every ground strike's time and kind.
    fn shower_run() -> ([Option<f64>; 5], Vec<(f64, Kind)>, usize) {
        let terrain = Terrain::new(1);
        let mut shower = Shower::new(1);
        let kinds = [
            Kind::BurnUp,
            Kind::Airburst,
            Kind::Mountain,
            Kind::Prairie,
            Kind::Ocean,
        ];
        let (mut first, mut strikes, mut burns) = ([None; 5], Vec::new(), 0);
        let dt = 1.0 / 30.0;
        for i in 0..18_000 {
            let time = i as f64 * dt;
            let before: Vec<Event> = shower.events().copied().collect();
            shower.step(time, dt, &terrain, 0.0);
            for event in shower.events() {
                if event.kind == Kind::BurnUp && !before.iter().any(|e| e == event) {
                    burns += 1;
                }
            }
            for (kind, _) in shower.strikes.into_iter().flatten() {
                strikes.push((time + dt, kind));
            }
            for event in shower.events() {
                let k = kinds.iter().position(|&k| k == event.kind).unwrap_or(0);
                first[k].get_or_insert(time + dt);
            }
        }
        (first, strikes, burns)
    }

    #[test]
    fn the_shower_shows_every_kind_in_three_minutes_then_keeps_its_pace() {
        let (first, strikes, burns) = shower_run();
        for (k, at) in first.iter().enumerate() {
            assert!(at.is_some_and(|t| t < 180.0), "kind {k} first at {at:?}");
        }
        // After the first cycle: impacts every 20-40 s, the sea every 1-2 minutes.
        let later: Vec<f64> = strikes
            .iter()
            .filter(|(t, k)| *t > 180.0 && *k != Kind::Airburst)
            .map(|(t, _)| *t)
            .collect();
        for pair in later.windows(2) {
            let gap = pair[1] - pair[0];
            assert!((15.0..=45.0).contains(&gap), "impact gap {gap}: {later:?}");
        }
        let oceans: Vec<f64> = strikes
            .iter()
            .filter(|(t, k)| *t > 180.0 && *k == Kind::Ocean)
            .map(|(t, _)| *t)
            .collect();
        assert!(oceans.len() >= 3, "{oceans:?}");
        for pair in oceans.windows(2) {
            assert!(pair[1] - pair[0] <= 130.0, "{oceans:?}");
        }
        // Several burn-ups a minute.
        assert!(burns >= 3 * 10, "{burns} burn-ups in ten minutes");
    }

    #[test]
    fn a_rings_crests_are_drawn_as_lit_lines_on_the_sea() {
        let mut shower = Shower::new(1);
        shower.rings[0] = Some(Ring {
            x: 0.0,
            z: 600.0,
            time: 0.0,
            amplitude: RING_PEAK,
        });
        // A pinhole at the eye, 30 m up, looking north.
        let place = |p: Point| {
            let (x, y, z) = (p.x as f32, p.y - 30.0, p.z as f32);
            (z > 1.0).then(|| (960.0 + 1371.0 * x / z, 756.0 - 1371.0 * y / z, z))
        };
        let mut out = Vec::with_capacity(MAX_DRAW);
        let count = |out: &Vec<Draw>| {
            out.iter()
                .filter(|d| matches!(d, Draw::Line(a, _) if a.colour.iter().sum::<f32>() > 1.0))
                .count()
        };
        for (time, at_least) in [(2.0, 1), (8.0, 1), (20.0, 2)] {
            shower.draw_list(time, &crate::skyfall::mood::NIGHT, 1.0, &place, &mut out);
            let lit = count(&out);
            eprintln!("RINGDRAW t={time}: {} items, {lit} lit lines", out.len());
            assert!(
                lit >= at_least * RING_SEGMENTS / 2,
                "t={time}: {lit} lit lines"
            );
        }
    }

    #[test]
    fn blending_holds_to_the_cap() {
        let mut pixel = [200u8, 200, 200];
        blend(&mut pixel, [255.0, 255.0, 255.0], 1.0, 1.0, 0.5);
        let y = luma([pixel[2], pixel[1], pixel[0]].map(f32::from));
        assert!(y <= 0.5 + 0.01, "{y}");
    }
}
