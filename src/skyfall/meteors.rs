//! The meteor shower the planet is passing through. Meteors stream from a radiant high in the
//! north-west, a few from the south: most burn up high as gold-headed streaks; some burst in
//! the air on their way towards the ship; some strike the mountains round the cove, the
//! prairie behind them, or the cove's water, where they raise ring waves the ship rides and
//! the shore breaks; the few from the south come down on the open sea. Everything is simulated with the scene's ticks from the seed,
//! in fixed pools, and drawn each frame from a list of lines, squares and glows.

use super::{
    breakup::{self, Fragments, Landing, Ripples},
    camera::wrap_angle,
    clouds::{CloudLight, MAX_LIGHTS},
    king::Kings,
    mood::Mood,
    noise::Rng,
    palette::{hex, luma},
    ship,
    splash::{self, Splashes},
    surf::{self, Surf},
    terrain::{self, Terrain},
    vector::{Band, End, line, streak},
    world::{Sea, TODAY},
};

pub const MAX_EVENTS: usize = 24;
pub const MAX_PARTICLES: usize = 1024;
pub const MAX_RINGS: usize = 8;
/// Draw items a frame can hold; more are dropped.
pub const MAX_DRAW: usize = 6144;
/// A king wave's crest line: its points across the cove (m either side of the ship's line),
/// how bright it is against the foam at full height (`KING_LINE_FULL` m), and how far short
/// of the shore it stops (m).
const KING_LINE_POINTS: usize = 96;
/// A king wave's break is drawn in a grey this share of the mood's luma cap at most.
const KING_BREAK_CAP: f32 = 0.92;
const KING_LINE_HALF: f32 = 2400.0;
const KING_LINE: f32 = 0.55;
const KING_LINE_FULL: f32 = 3.0;
const KING_LINE_SHORE: f64 = 20.0;

/// The radiants: where the shower's meteors seem to come from, as world directions. Most
/// come from high in the north-west; `SOUTH_SHARE` of them from lower in the south. Each
/// meteor's own direction is its radiant's, turned up to `RADIANT_JITTER` either way.
const RADIANT_AZIMUTH: f32 = -0.75;
const RADIANT_ELEVATION: f32 = 1.05;
const SOUTH_AZIMUTH: f32 = std::f32::consts::PI;
const SOUTH_ELEVATION: f32 = 0.7;
pub const SOUTH_SHARE: f32 = 0.1;
const RADIANT_JITTER: f32 = 0.35;
/// Pacing: notable events come as a Poisson process, on average every `NOTABLE_GAP` seconds
/// (each gap held to `NOTABLE_CLAMP`), burn-ups every `BURN_MEAN`; both quicken and slacken
/// together with the shower's slow swell, so it has flurries and lulls. The first notable
/// event comes within `FIRST_NOTABLE` seconds; an ocean strike follows another's no sooner
/// than `OCEAN_COOL` seconds after it.
const NOTABLE_GAP: f32 = 28.0;
const NOTABLE_CLAMP: (f32, f32) = (6.0, 90.0);
const BURN_MEAN: f32 = 7.0;
const BURN_CLAMP: (f32, f32) = (1.0, 25.0);
const FIRST_NOTABLE: (f32, f32) = (12.0, 45.0);
const OCEAN_COOL: f64 = 60.0;
/// The shower's swell: two slow waves (periods in seconds), moving the rate between these
/// multiples of its mean.
const SWELL_PERIODS: (f64, f64) = (170.0, 67.0);
const SWELL_RATE: (f32, f32) = (0.35, 1.65);
/// A notable event, and how often each comes: weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Mountain,
    Prairie,
    Ocean,
    Coast,
    Airburst,
    Bolide,
    DoubleOcean,
    Earthgrazer,
    LowGrazer,
}
pub const PICKS: usize = 9;
/// Most of the action is in front of the land round the cove: its mountains and cliffs, its
/// water and its shore.
const MIX: [(Pick, u32); PICKS] = [
    (Pick::Mountain, 24),
    (Pick::Prairie, 8),
    (Pick::Ocean, 20),
    (Pick::Coast, 12),
    (Pick::Airburst, 12),
    (Pick::Bolide, 8),
    (Pick::DoubleOcean, 5),
    (Pick::Earthgrazer, 6),
    (Pick::LowGrazer, 7),
];

impl Pick {
    fn is_ocean(self) -> bool {
        matches!(self, Self::Ocean | Self::Coast | Self::DoubleOcean)
    }
}
/// A fragmenting bolide strikes a mountain this many more times, these seconds apart, within
/// this azimuth of the first (radians).
const BOLIDE_MORE: (f32, f32) = (1.0, 4.99);
const BOLIDE_GAP: (f32, f32) = (0.4, 1.4);
const BOLIDE_SPREAD: f32 = 0.035;
/// A double ocean strike's second meteor strikes this much later (s).
const DOUBLE_GAP: (f32, f32) = (5.0, 12.0);
/// An earthgrazer skims the upper air for this long (s), between points this far off (m),
/// this high (m), this far either side of its bearing (radians).
const GRAZER_TIME: f64 = 9.0;
const GRAZER_REACH: f32 = 400_000.0;
const GRAZER_HEIGHT: f32 = 100_000.0;
const GRAZER_SWEEP: f32 = 1.2;
/// A low grazer skims through the cloud layers' heights for `LOW_GRAZER_TIME` seconds, in
/// from its radiant across the eye's rest bearing: its path's nearest point is `LOW_NEAR`
/// metres out, `LOW_HEIGHT` up, and it runs `LOW_REACH` metres either side, sinking
/// `LOW_SINK` metres over its run.
const LOW_GRAZER_TIME: f64 = 8.0;
const LOW_NEAR: (f32, f32) = (4000.0, 9000.0);
const LOW_HEIGHT: (f32, f32) = (1500.0, 4500.0);
const LOW_REACH: f32 = 25_000.0;
const LOW_SINK: f32 = 1200.0;
/// A meteor lights the clouds while its head is between these heights (m).
const LIGHTS_CLOUDS: (f32, f32) = (300.0, 7000.0);
/// Strikes in the cove land on a bearing within `COVE_SPREAD` (radians) of the eye's rest,
/// towards the land, at least `STRIKE_NEAR` metres from the ship: an ocean strike
/// `COVE_SHORT` metres short of the shore along it, so its rings reach the cliffs and beaches
/// 20-60 s later, a coast strike `COAST_SHORT`. The eye watches a coast strike's ring to the
/// shore for up to `COAST_CAP` seconds, lingering `COAST_LINGER` once it breaks there; an
/// ocean strike's to the ship and then, while its waves are still breaking, to the shore.
const COVE_SPREAD: f32 = 0.9;
/// A mountain or prairie strike with no ground of its kind on its bearing looks this far
/// (radians) at a time either side, up to `TARGET_STEPS` steps, never past `TARGET_REACH` of
/// the eye's rest: in view, as the strikes the shower aims are.
const TARGET_STEP: f32 = 0.08;
const TARGET_STEPS: usize = 7;
const TARGET_REACH: f32 = 0.55;
const STRIKE_NEAR: f32 = 250.0;
const COVE_SHORT: (f32, f32) = (300.0, 850.0);
const COAST_SHORT: (f32, f32) = (250.0, 500.0);
const SHIP_FIRST: f32 = 150.0;
const COAST_CAP: f64 = 150.0;
const COAST_LINGER: f64 = 10.0;
const COAST_REACH: f32 = 40.0;
/// The showcase reel's end (s): the shower's notable events start after it.
const SHOWCASE_END: f64 = 112.0;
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
pub const RING_LIFE: f32 = 110.0;
pub const RING_PEAK: f32 = 9.0;
/// A ring crest this high, in metres, lights the sea's lines as fully as the shockwave does.
pub const RING_GLOW_HEIGHT: f32 = 2.5;
const GRAVITY: f32 = 9.8;
/// Crests drawn per ring, and segments per crest circle.
const RING_CRESTS: usize = 3;
const RING_SEGMENTS: usize = 72;
/// A scheduled impact that found nowhere to land tries again this much later, in seconds.
const RETRY: f64 = 0.5;
/// An ocean meteor comes in low from its radiant, from `ENTRY_DISTANCE` metres out along a
/// flight path `PATH_ANGLE` up, clearing the ground under it by `PATH_CLEAR` metres. One from
/// the south strikes the open sea on a world bearing in `SOUTH_SECTOR`, `OCEAN_RANGE` metres
/// out, its whole path over the sea. It shows `APPROACH` seconds before it strikes, slowing
/// as it nears the water.
const SOUTH_SECTOR: (f32, f32) = (2.62, 4.36);
const OCEAN_RANGE: (f32, f32) = (300.0, 900.0);
const ENTRY_DISTANCE: f32 = 25_000.0;
const PATH_CLEAR: f32 = 150.0;
/// Bearings an ocean strike tries before it gives up for this tick.
const OCEAN_TRIES: usize = 8;
const PATH_ANGLE: (f32, f32) = (0.14, 0.35);
/// From the north-west a cove strike comes over the land, so it comes in steeper.
const COVE_PATH_ANGLE: (f32, f32) = (0.2, 0.45);
pub const APPROACH: f64 = 11.0;
/// How much of its speed an ocean meteor loses over its approach.
const SLOWING: f32 = 0.75;
/// The eye stays on an ocean strike this long after it, in seconds, aiming `TRACK_LEAD`
/// seconds ahead of the meteor on the way in, then this high over the splash (m).
const OCEAN_HOLD: f64 = 15.0;
const TRACK_LEAD: f64 = 1.2;
const SPLASH_SIGHT: f32 = 50.0;
/// After an ocean strike the eye holds on the splash this long (s), then follows the leading
/// ring crest in towards the ship, looking no nearer than `NEAR_WATER` metres; the crest has
/// reached the hull within `HULL` metres. It looks back to rest once the ship's motion has
/// peaked and fallen to `SETTLE.1` of its peak at least `SETTLE.0` s later, or `SETTLE.2` s
/// after the crest arrived, and in any case by `WATCH_CAP` s after the strike: a ring takes
/// 20-60 s to cross 300-900 m of deep water.
const SPLASH_HOLD: f64 = 6.0;
const NEAR_WATER: f32 = 120.0;
const HULL: f32 = 70.0;
const SETTLE: (f64, f32, f64) = (4.0, 0.6, 25.0);
const WATCH_CAP: f64 = 80.0;
/// The ship's motion is smoothed over this long (s) before its peak is judged.
const MOTION_SMOOTHING: f32 = 2.0;
/// The displaced water's upswell, as the cavity collapses, sends a second ring this long after
/// the first, at this share of its height.
const UPSWELL: (f64, f32) = (1.8, 0.6);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    BurnUp,
    Airburst,
    Mountain,
    Prairie,
    Ocean,
    /// An ocean strike towards the shore, whose rings break on the coast.
    Coast,
    /// A meteor skimming the upper air across the whole sky.
    Earthgrazer,
    /// A meteor skimming low, through the clouds, lighting them as it goes.
    LowGrazer,
    /// A meteor grazing the upper air far off, swelling at its lowest, climbing back out.
    Skip,
    /// A meteor coming in low over the cove, breaking into fragments that burn out or fall
    /// into the water.
    Breakup,
}

impl Kind {
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "burnup" | "burn-up" => Self::BurnUp,
            "airburst" => Self::Airburst,
            "mountain" => Self::Mountain,
            "prairie" => Self::Prairie,
            "ocean" => Self::Ocean,
            "coast" => Self::Coast,
            "earthgrazer" => Self::Earthgrazer,
            "lowgrazer" => Self::LowGrazer,
            "skip" => Self::Skip,
            "breakup" => Self::Breakup,
            _ => return None,
        })
    }

    fn strikes_ground(self) -> bool {
        matches!(
            self,
            Self::Mountain | Self::Prairie | Self::Ocean | Self::Coast
        )
    }

    /// An ocean strike: in low over the sea, splashing, raising rings.
    pub fn is_ocean(self) -> bool {
        matches!(self, Self::Ocean | Self::Coast)
    }

    /// How long after its strike an event's glow and particles last, in seconds.
    fn aftermath(self) -> f64 {
        match self {
            Self::BurnUp | Self::Earthgrazer | Self::LowGrazer => 0.0,
            Self::Skip => f64::from(breakup::TRAIN_LIFE),
            Self::Breakup => f64::from(breakup::HANDOVER),
            Self::Airburst => 3.0,
            Self::Mountain | Self::Prairie => 16.0,
            Self::Ocean | Self::Coast => 12.0,
        }
    }

    /// How long before its strike an event of this kind shows, in seconds.
    fn lead(self) -> f64 {
        match self {
            Self::BurnUp => 0.8,
            Self::Airburst => 1.6,
            Self::Mountain | Self::Prairie => 1.3,
            Self::Ocean | Self::Coast => APPROACH,
            Self::Earthgrazer => GRAZER_TIME,
            Self::LowGrazer => LOW_GRAZER_TIME,
            Self::Skip => breakup::SKIP_TIME,
            Self::Breakup => breakup::BREAKUP_TIME,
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
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let t64 = f64::from(t);
        Self {
            x: self.x + (other.x - self.x) * t64,
            y: self.y + (other.y - self.y) * t,
            z: self.z + (other.z - self.z) * t64,
        }
    }

    pub fn offset(self, d: [f32; 3]) -> Self {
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

impl Event {
    /// How far along its path the meteor is at `time`, 0 to 1: steady for most, slowing over
    /// the sea for an ocean strike.
    pub fn progress(&self, time: f64) -> f32 {
        let span = (self.strike - self.start) as f32;
        let t = ((time - self.start) as f32 / span.max(1e-3)).clamp(0.0, 1.0);
        if self.kind.is_ocean() {
            (t - SLOWING * t * t / 2.0) / (1.0 - SLOWING / 2.0)
        } else {
            t
        }
    }

    /// Where the meteor's head is at `time`.
    pub fn head(&self, time: f64) -> Point {
        let s = self.progress(time);
        let point = self.from.lerp(self.to, s);
        if self.kind == Kind::Skip {
            Point {
                y: breakup::skip_height(s),
                ..point
            }
        } else {
            point
        }
    }

    /// Its travel over the ground, a unit vector east and north.
    pub fn down(&self) -> [f32; 2] {
        let (dx, dz) = (
            (self.to.x - self.from.x) as f32,
            (self.to.z - self.from.z) as f32,
        );
        let run = dx.hypot(dz).max(1e-3);
        [dx / run, dz / run]
    }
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

/// A ring's height at (x, z) at `time`, and its slope east and north: the crest train's
/// derivative across the radius, which dominates the slow envelope's.
pub fn ring_slope(ring: &Ring, x: f64, z: f64, time: f64) -> (f32, f32, f32) {
    let age = (time - ring.time) as f32;
    if !(0.0..RING_LIFE).contains(&age) {
        return (0.0, 0.0, 0.0);
    }
    let (dx, dz) = ((x - ring.x) as f32, (z - ring.z) as f32);
    let r = (dx * dx + dz * dz).sqrt();
    let behind = RING_SPEED * age - r;
    if !(0.0..RING_TRAIN).contains(&behind) {
        return (0.0, 0.0, 0.0);
    }
    let envelope = (behind / RING_WAVELENGTH).min(1.0) * (1.0 - behind / RING_TRAIN);
    let spread = 600.0 / (600.0 + r);
    let fade = 1.0 - age / RING_LIFE;
    let k = std::f32::consts::TAU / RING_WAVELENGTH;
    let (sin, cos) = (behind * k).sin_cos();
    let a = ring.amplitude * envelope * spread * fade;
    // Height falls behind the front's travel: d(behind)/dr = -1.
    let dr = -a * k * cos;
    let inv = 1.0 / r.max(1.0);
    (a * sin, dr * dx * inv, dr * dz * inv)
}

/// The eye's watch on an ocean strike's ring as it comes in to the ship.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Watch {
    pub origin: Point,
    pub strike: f64,
    /// When the leading crest reached the hull.
    pub arrived: Option<f64>,
    /// The ship's motion, smoothed, and its peak since the crest arrived, and when.
    motion: f32,
    peak: f32,
    peak_time: f64,
    /// Where the crest is watched to: the shore, for a coast strike; else the ship.
    pub toward: Option<Point>,
    /// Where to watch next, once the ship has answered: the shore, while the ring's waves
    /// are still breaking there.
    pub then: Option<Point>,
    /// The watch ends by this long after the strike, whatever.
    cap: f64,
}

/// The leading crest's distance from its ring's origin, `age` seconds after the strike.
pub fn leading_crest(age: f64) -> f32 {
    RING_SPEED * age as f32 - 0.25 * RING_WAVELENGTH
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

/// An event a development hook asked for: kind, place (azimuth, distance), and when it strikes.
type Pending = (Kind, Option<(f32, f32)>, f64);

/// The shower: its schedule, its events, their particles and the ocean's rings.
pub struct Shower {
    rng: Rng,
    events: [Option<Event>; MAX_EVENTS],
    particles: Vec<Particle>,
    pub rings: [Option<Ring>; MAX_RINGS],
    next_burn: f64,
    next_notable: f64,
    /// No ocean strike starts before this.
    ocean_ready: f64,
    /// The swell's phases, in turns.
    swell: (f64, f64),
    /// How many of each notable event have started.
    pub picked: [u32; PICKS],
    /// Cove strikes' shore points, by strike time, and whether the eye goes straight there
    /// (a coast strike) or by way of the ship.
    shores: [Option<(f64, Point, bool)>; 4],
    /// Whether to schedule meteors at all; a development hook turns it off to show one.
    pub scheduled: bool,
    last_look: f64,
    /// Strikes this tick, for the scene: kind, place.
    pub strikes: [Option<(Kind, Point)>; 4],
    /// The eye's next look, for the scene: azimuth, elevation, until.
    pub look: Option<(f32, f32, f64)>,
    /// Events asked for by a development hook: kind, place, and when they strike.
    pending: [Option<Pending>; 16],
    /// Ocean strikes' splashes.
    pub splash: Splashes,
    /// Whether the rings are drawn: `SKYFALL_RINGS=0` leaves them off the picture (the ship
    /// still rides them), to measure what they show.
    pub rings_drawn: bool,
    /// The eye's watch on the last ocean strike's ring, while it lasts.
    pub watch: Option<Watch>,
    /// Whitecaps and the shore's foam.
    pub surf: Surf,
    /// The run's sea: the round the eye rides, the wind, the whitecaps.
    pub sea: Sea,
    /// King waves rolling in now and then, and whether they come by themselves.
    pub kings: Kings,
    pub kings_scheduled: bool,
    /// Adaptive quality's share of the run's whitecaps, 0 to 1.
    pub cap_scale: f32,
    /// A breakup's fragments in flight, and the fallers' splashes on the water.
    pub fragments: Fragments,
    pub ripples: Ripples,
    /// Skips and breakups come on their own clock and from their own stream of chances, so
    /// the notable events and the eye's following of them are as they were: when the next
    /// comes, and how many of each (skip, breakup) have come.
    next_shallow: f64,
    shallow_rng: Rng,
    pub shallow: [u32; 2],
}

/// The unit vector a meteor comes from: one of the radiants, turned a little; the south's
/// with a chance of `SOUTH_SHARE`, unless `south` says which.
fn radiant(rng: &mut Rng, south: Option<bool>) -> [f32; 3] {
    let south = south.unwrap_or_else(|| rng.unit() < SOUTH_SHARE);
    let (azimuth, elevation) = if south {
        (SOUTH_AZIMUTH, SOUTH_ELEVATION)
    } else {
        (RADIANT_AZIMUTH, RADIANT_ELEVATION)
    };
    let azimuth = azimuth + rng.range(-RADIANT_JITTER, RADIANT_JITTER);
    let elevation = elevation + rng.range(-0.15, 0.15);
    let (sa, ca) = azimuth.sin_cos();
    let (se, ce) = elevation.sin_cos();
    [ce * sa, se, ce * ca]
}

/// The camera's world position at `time`, on a ship sailing `sea`'s round.
fn eye(sea: &Sea, time: f64, heave: f32) -> Point {
    let (x, z) = sea.ship_position(time);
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
        let next_burn = f64::from(rng.range(2.0, 8.0));
        let next_notable = f64::from(rng.range(FIRST_NOTABLE.0, FIRST_NOTABLE.1));
        let swell = (f64::from(rng.unit()), f64::from(rng.unit()));
        let mut shallow_rng = Rng::new(seed ^ 0x534b_4950);
        let next_shallow =
            f64::from(shallow_rng.range(breakup::SHALLOW_FIRST.0, breakup::SHALLOW_FIRST.1));
        Self {
            rng,
            events: [None; MAX_EVENTS],
            particles: vec![Particle::default(); MAX_PARTICLES],
            rings: [None; MAX_RINGS],
            next_burn,
            next_notable,
            ocean_ready: 0.0,
            swell,
            picked: [0; PICKS],
            shores: [None; 4],
            scheduled: true,
            last_look: f64::MIN,
            strikes: [None; 4],
            look: None,
            pending: [None; 16],
            splash: Splashes::new(seed),
            rings_drawn: std::env::var_os("SKYFALL_RINGS").is_none_or(|v| v != "0"),
            watch: None,
            surf: Surf::default(),
            sea: TODAY,
            kings: Kings::new(seed),
            kings_scheduled: true,
            cap_scale: 1.0,
            fragments: Fragments::default(),
            ripples: Ripples::default(),
            next_shallow,
            shallow_rng,
            shallow: [0; 2],
        }
    }

    /// Puts the shower on `sea`: the ship's round its eye rides, the wind its spray drifts on
    /// and the whitecaps its surf draws.
    pub fn set_sea(&mut self, sea: Sea) {
        self.sea = sea;
        self.splash.wind = sea.wind;
    }

    /// The events under way.
    pub fn events(&self) -> impl Iterator<Item = &Event> {
        self.events.iter().flatten()
    }

    /// Advances the shower from `time` by `dt`: schedules, moves, strikes.
    pub fn step(&mut self, time: f64, dt: f64, terrain: &Terrain, heave: f32, motion: f32) {
        self.strikes = [None; 4];
        self.look = None;
        let now = time + dt;
        if self.scheduled {
            self.schedule(now, terrain, heave);
        }
        for slot in 0..self.pending.len() {
            if let Some((kind, place, strike)) = self.pending[slot]
                && now >= strike - kind.lead()
            {
                self.pending[slot] = None;
                self.spawn_at(kind, now, place, Some(strike), terrain, heave);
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
        // The eye tracks an ocean meteor down to the water, then holds on the splash.
        let at = eye(&self.sea, now, heave);
        for event in self.events.iter().flatten() {
            // From the moment it shows, the eye aims between the meteor (a second or so ahead,
            // for its spring's lag) and the splash to come, leaning onto the splash as it nears,
            // so it is turned and settled when the meteor strikes.
            if event.kind.is_ocean() && now < event.strike {
                let splash = Point {
                    y: SPLASH_SIGHT,
                    ..event.to
                };
                let (head_az, head_el) = direction(at, event.head(now + TRACK_LEAD));
                let (splash_az, splash_el) = direction(at, splash);
                let lean = 0.5 + 0.5 * event.progress(now + TRACK_LEAD);
                let azimuth = head_az + wrap_angle(splash_az - head_az) * lean;
                let elevation = head_el + (splash_el - head_el) * lean;
                self.look = Some((azimuth, elevation.max(-0.1), event.strike + OCEAN_HOLD));
            }
        }
        self.watch_ring(now, dt as f32, at, motion);
        self.kings.step(now, &self.sea, self.kings_scheduled);
        // Rings reaching the shore break there: a splash-up at a cliff, a run-up on a beach;
        // king waves' crests the same, taller.
        let mut kings_broke = [None; surf::BREAKERS];
        for (point, seaward, height, cliff) in self
            .surf
            .step(now, terrain, &self.rings, &self.kings, &mut kings_broke)
            .into_iter()
            .flatten()
        {
            self.splash.breaker(point, seaward, height, cliff);
        }
        for (point, seaward, height, cliff) in kings_broke.into_iter().flatten() {
            self.splash.king_breaker(point, seaward, height, cliff);
        }
        self.move_particles(dt as f32);
        let mut landed: [Option<Landing>; 4] = [None; 4];
        self.fragments.step(dt as f32, terrain, &mut landed);
        for landing in landed.into_iter().flatten() {
            self.ripples.start(landing, now);
        }
        self.ripples.step(now);
        self.splash.step(now, dt as f32, at);
    }

    /// After the splash, the eye follows the ring's leading crest along the line from the
    /// strike to the ship, pitching down as it nears, then watches the near water until the
    /// ship's answer has peaked and settled. Nothing else takes the eye meanwhile.
    fn watch_ring(&mut self, now: f64, dt: f32, at: Point, motion: f32) {
        let Some(watch) = &mut self.watch else {
            return;
        };
        let age = now - watch.strike;
        let target = watch.toward.unwrap_or(at);
        let (dx, dz) = (
            (target.x - watch.origin.x) as f32,
            (target.z - watch.origin.z) as f32,
        );
        let distance = dx.hypot(dz).max(1.0);
        let crest = leading_crest(age);
        watch.motion += (motion - watch.motion) * (dt / MOTION_SMOOTHING).min(1.0);
        let reach = if watch.toward.is_some() {
            COAST_REACH
        } else {
            HULL
        };
        if watch.arrived.is_none() && crest >= distance - reach {
            watch.arrived = Some(now);
        }
        if watch.arrived.is_some() && watch.motion > watch.peak {
            watch.peak = watch.motion;
            watch.peak_time = now;
        }
        let settled = watch.arrived.is_some_and(|arrived| {
            if watch.toward.is_some() {
                // At the shore: linger on the breakers a while.
                now - arrived > COAST_LINGER
            } else {
                now - arrived > SETTLE.2
                    || (now - watch.peak_time > SETTLE.0 && watch.motion < SETTLE.1 * watch.peak)
            }
        });
        // The ship has answered: on to the shore, if the ring's waves are still breaking there.
        if settled && let Some(shore) = watch.then.take() {
            let reach = shore.x - watch.origin.x;
            let distance = reach.hypot(shore.z - watch.origin.z) as f32;
            if leading_crest(age) - RING_TRAIN < distance {
                watch.toward = Some(shore);
                watch.arrived = None;
                watch.cap = watch.cap.max(age + COAST_LINGER + 30.0);
                return;
            }
        }
        if settled || age > watch.cap {
            self.watch = None;
            return;
        }
        if age < SPLASH_HOLD {
            return;
        }
        let nearest = if watch.toward.is_some() {
            0.0
        } else {
            NEAR_WATER
        };
        let along = crest.clamp(0.0, (distance - nearest).max(0.0)) / distance;
        let aim = Point {
            x: watch.origin.x + f64::from(dx * along),
            y: 0.0,
            z: watch.origin.z + f64::from(dz * along),
        };
        let (azimuth, elevation) = direction(at, aim);
        self.look = Some((azimuth, elevation.max(-0.4), now + 1.0));
        self.last_look = now;
    }

    fn schedule(&mut self, now: f64, terrain: &Terrain, heave: f32) {
        if now >= self.next_shallow {
            // From its own stream: the shower's own draws, and so all else, are untouched.
            let breaks = self.shallow_rng.unit() < breakup::BREAKUP_SHARE;
            let kind = if breaks { Kind::Breakup } else { Kind::Skip };
            let u = self.shallow_rng.unit().max(1e-6);
            let gap = (-u.ln() * breakup::SHALLOW_MEAN)
                .clamp(breakup::SHALLOW_CLAMP.0, breakup::SHALLOW_CLAMP.1);
            if self.spawn(kind, now, None, terrain, heave) {
                self.shallow[usize::from(breaks)] += 1;
            }
            self.next_shallow = now + f64::from(gap);
        }
        let rate = self.swell_rate(now);
        if now >= self.next_burn {
            self.spawn(Kind::BurnUp, now, None, terrain, heave);
            self.next_burn = now + self.gap(BURN_MEAN, BURN_CLAMP, rate);
        }
        if now < self.next_notable {
            return;
        }
        let pick = self.pick(now);
        if self.start(pick, now, terrain, heave) {
            self.picked[pick as usize] += 1;
            if pick.is_ocean() {
                self.ocean_ready = now + APPROACH + OCEAN_COOL;
            }
            self.next_notable = now + self.gap(NOTABLE_GAP, NOTABLE_CLAMP, rate);
        } else {
            // Nowhere this time: try again in a moment, perhaps something else.
            self.next_notable = now + RETRY;
        }
    }

    /// The shower's rate now, as a multiple of its mean: two slow waves, seeded.
    pub fn swell_rate(&self, now: f64) -> f32 {
        let wave =
            |period: f64, phase: f64| ((now / period + phase) * std::f64::consts::TAU).sin() as f32;
        let n = 0.5
            + 0.5
                * (0.6 * wave(SWELL_PERIODS.0, self.swell.0)
                    + 0.4 * wave(SWELL_PERIODS.1, self.swell.1));
        SWELL_RATE.0 + (SWELL_RATE.1 - SWELL_RATE.0) * n
    }

    /// An exponential gap with `mean` seconds at a rate of 1, held to `clamp`.
    fn gap(&mut self, mean: f32, clamp: (f32, f32), rate: f32) -> f64 {
        let u = self.rng.unit().max(1e-6);
        f64::from((-u.ln() * mean / rate.max(1e-3)).clamp(clamp.0, clamp.1))
    }

    /// A notable event from the mix; no ocean strike while the last one's is still on.
    fn pick(&mut self, now: f64) -> Pick {
        let ocean_ok = now >= self.ocean_ready;
        let allowed = |p: &Pick| ocean_ok || !p.is_ocean();
        let total: u32 = MIX.iter().filter(|(p, _)| allowed(p)).map(|m| m.1).sum();
        let mut r = (self.rng.unit() * total as f32) as u32;
        for &(p, w) in MIX.iter().filter(|(p, _)| allowed(p)) {
            if r < w {
                return p;
            }
            r -= w;
        }
        Pick::Mountain
    }

    /// Starts a notable event: one meteor, or a bolide's fragments, or two ocean strikes.
    fn start(&mut self, pick: Pick, now: f64, terrain: &Terrain, heave: f32) -> bool {
        let one = |kind| (kind, None);
        let (kind, place) = match pick {
            Pick::Mountain => one(Kind::Mountain),
            Pick::Prairie => one(Kind::Prairie),
            Pick::Ocean | Pick::DoubleOcean => one(Kind::Ocean),
            Pick::Coast => one(Kind::Coast),
            Pick::Airburst => one(Kind::Airburst),
            Pick::Earthgrazer => one(Kind::Earthgrazer),
            Pick::LowGrazer => one(Kind::LowGrazer),
            Pick::Bolide => (Kind::Mountain, Some((self.rng.range(-0.55, 0.55), 0.0))),
        };
        if !self.spawn(kind, now, place, terrain, heave) {
            return false;
        }
        match pick {
            Pick::Bolide => {
                // Fragments strike the same mountainside, one after another.
                let azimuth = place.map_or(0.0, |p| p.0);
                let more = self.rng.range(BOLIDE_MORE.0, BOLIDE_MORE.1) as usize;
                let mut at = now + Kind::Mountain.lead();
                for _ in 0..more {
                    at += f64::from(self.rng.range(BOLIDE_GAP.0, BOLIDE_GAP.1));
                    let a = azimuth + self.rng.range(-BOLIDE_SPREAD, BOLIDE_SPREAD);
                    self.queue(Kind::Mountain, Some((a, 0.0)), at);
                }
            }
            Pick::DoubleOcean => {
                let at = now + APPROACH + f64::from(self.rng.range(DOUBLE_GAP.0, DOUBLE_GAP.1));
                self.queue(Kind::Ocean, None, at);
            }
            _ => {}
        }
        true
    }

    /// Queues an event of `kind` to strike at `strike`.
    fn queue(&mut self, kind: Kind, place: Option<(f32, f32)>, strike: f64) {
        if let Some(slot) = self.pending.iter().position(Option::is_none) {
            self.pending[slot] = Some((kind, place, strike));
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
        self.spawn_at(kind, now, place, None, terrain, heave)
    }

    /// As [`Shower::spawn`], striking at `strike` if asked: the event may then be under way
    /// already.
    fn spawn_at(
        &mut self,
        kind: Kind,
        now: f64,
        place: Option<(f32, f32)>,
        strike: Option<f64>,
        terrain: &Terrain,
        heave: f32,
    ) -> bool {
        // A skip or a breakup takes the last free slot: it never moves another event's place
        // in the order they are stepped and struck.
        let free = if matches!(kind, Kind::Skip | Kind::Breakup) {
            self.events.iter().rposition(Option::is_none)
        } else {
            self.events.iter().position(Option::is_none)
        };
        let Some(slot) = free else {
            return false;
        };
        if kind.is_ocean() {
            let strike = strike.unwrap_or(now + APPROACH);
            let Some(event) = self.ocean(kind, now, strike, place, terrain, heave) else {
                return false;
            };
            self.events[slot] = Some(event);
            // Nothing else takes the eye until the splash is over.
            self.last_look = strike + OCEAN_HOLD - LOOK_GAP;
            return true;
        }
        let at = eye(&self.sea, now, heave);
        let rest = ship::rest_azimuth(now);
        // A skip's or a breakup's chances are its own (the reel's and the hook's too), so the
        // shower's stream, and every other event, is as it would have been without it.
        let mut rng = Rng::new(if matches!(kind, Kind::Skip | Kind::Breakup) {
            self.shallow_rng.next_u64()
        } else {
            self.rng.next_u64()
        });
        let r = radiant(&mut rng, None);
        let azimuth = rest + place.map_or_else(|| rng.range(-0.55, 0.55), |p| p.0);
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
            Kind::Earthgrazer => {
                // In low on one side of the sky, out low on the other, skimming the upper air.
                let (s0, c0) = (azimuth - GRAZER_SWEEP).sin_cos();
                let (s1, c1) = (azimuth + GRAZER_SWEEP).sin_cos();
                Event {
                    kind,
                    start: now,
                    strike: now + GRAZER_TIME,
                    from: at.offset([s0 * GRAZER_REACH, GRAZER_HEIGHT, c0 * GRAZER_REACH]),
                    to: at.offset([s1 * GRAZER_REACH, GRAZER_HEIGHT, c1 * GRAZER_REACH]),
                    size,
                    struck: false,
                }
            }
            Kind::LowGrazer => {
                // Through the clouds, in from its radiant, across the rest bearing ahead.
                let near = place
                    .map(|p| p.1)
                    .filter(|&d| d > 0.0)
                    .unwrap_or_else(|| rng.range(LOW_NEAR.0, LOW_NEAR.1));
                let height = rng.range(LOW_HEIGHT.0, LOW_HEIGHT.1);
                let closest = out(near, at.y + height);
                let run = r[0].hypot(r[2]).max(1e-3);
                let back = [
                    r[0] / run * LOW_REACH,
                    0.5 * LOW_SINK,
                    r[2] / run * LOW_REACH,
                ];
                Event {
                    kind,
                    start: now,
                    strike: now + LOW_GRAZER_TIME,
                    from: closest.offset(back),
                    to: closest.offset(back.map(|c| -c)),
                    size: size.max(0.8),
                    struck: false,
                }
            }
            Kind::Skip => {
                // Across the sky far off, square to the line of sight, either way.
                let distance = place.map(|p| p.1).filter(|&d| d > 0.0).unwrap_or_else(|| {
                    rng.range(breakup::SKIP_DISTANCE.0, breakup::SKIP_DISTANCE.1)
                });
                // Centred near the eye's rest, so most of its sweep is in view.
                let bearing = match place {
                    Some(_) => azimuth,
                    None => rest + 0.35 * wrap_angle(azimuth - rest),
                };
                let (sa, ca) = bearing.sin_cos();
                let centre = Point {
                    x: at.x + f64::from(sa * distance),
                    y: 0.0,
                    z: at.z + f64::from(ca * distance),
                };
                let side = if rng.unit() < 0.5 { 1.0 } else { -1.0 };
                let half = distance * breakup::SKIP_SWEEP.tan() * side;
                Event {
                    kind,
                    start: now,
                    strike: now + breakup::SKIP_TIME,
                    from: centre.offset([-ca * half, breakup::skip_height(0.0), sa * half]),
                    to: centre.offset([ca * half, breakup::skip_height(1.0), -sa * half]),
                    size: size.max(0.75),
                    struck: false,
                }
            }
            Kind::Breakup => {
                // Its fragments aim at open water in the cove, on this bearing or near it,
                // near the eye's rest.
                let azimuth = rest
                    + wrap_angle(azimuth - rest)
                        .clamp(-breakup::BREAKUP_BEARING, breakup::BREAKUP_BEARING)
                        * if place.is_some() { 1.0 } else { 0.35 };
                // Which way it crosses the view (its water lies back along it), how steeply,
                // and how high it breaks.
                let side = if rng.unit() < 0.5 { 1.0 } else { -1.0 };
                let (cross, angle, height) = (
                    rng.range(breakup::BREAKUP_CROSS.0, breakup::BREAKUP_CROSS.1) * side,
                    rng.range(breakup::BREAKUP_ANGLE.0, breakup::BREAKUP_ANGLE.1),
                    rng.range(breakup::BREAKUP_HEIGHT.0, breakup::BREAKUP_HEIGHT.1),
                );
                let (sg, cg) = angle.sin_cos();
                // The first bearing near this one with water for its fallers and its break in
                // view, over low ground.
                let found = (0..=2 * TARGET_STEPS).find_map(|k| {
                    let step = if k % 2 == 1 { 1.0 } else { -1.0 };
                    let bearing = azimuth + step * TARGET_STEP * k.div_ceil(2) as f32;
                    if k > 0 && wrap_angle(bearing - rest).abs() > breakup::BREAKUP_BEARING {
                        return None;
                    }
                    let (s, c) = (bearing - side * breakup::BREAKUP_LEAD).sin_cos();
                    let water = match place {
                        Some((_, d)) if d > 0.0 => at.offset([s * d, -at.y, c * d]),
                        _ => breakup::aim(at, s, c, terrain, &mut rng)?,
                    };
                    // Over the ground: across the view, a little towards the eye, towards
                    // its water.
                    let (sx, cx) = (direction(water, at).0 + cross).sin_cos();
                    let burst = water.offset([
                        -sx * breakup::BREAKUP_REACH,
                        height,
                        -cx * breakup::BREAKUP_REACH,
                    ]);
                    let low = terrain.ground_at(burst.x, burst.z)[0] < breakup::BREAKUP_GROUND;
                    let seen =
                        wrap_angle(direction(at, burst).0 - azimuth).abs() < breakup::BREAKUP_SEEN;
                    // Its fallers' water in view too.
                    let wet = wrap_angle(direction(at, water).0 - azimuth).abs()
                        < breakup::BREAKUP_WATER_SEEN;
                    (low && seen && wet).then_some((burst, [sx * cg, -sg, cx * cg]))
                });
                let Some((burst, along)) = found else {
                    return false;
                };
                Event {
                    kind,
                    start: now,
                    strike: now + breakup::BREAKUP_TIME,
                    from: burst.offset(along.map(|c| -c * breakup::BREAKUP_RUN)),
                    to: burst,
                    size: size.max(0.8),
                    struck: false,
                }
            }
            Kind::Mountain | Kind::Prairie | Kind::Ocean | Kind::Coast => {
                let target = match place {
                    // A distance of zero or less: find somewhere along this bearing.
                    Some((_, distance)) if distance > 0.0 => {
                        let [height, _] = terrain.ground_at(
                            at.x + f64::from(sa * distance),
                            at.z + f64::from(ca * distance),
                        );
                        Some(out(distance, height))
                    }
                    // Nothing on the bearing (the eye's swing reaches the low beaches): the
                    // nearest bearing either side that has it, still in view.
                    _ => (0..=2 * TARGET_STEPS).find_map(|k| {
                        let side = if k % 2 == 1 { 1.0 } else { -1.0 };
                        let bearing = azimuth + side * TARGET_STEP * k.div_ceil(2) as f32;
                        if k > 0 && super::camera::wrap_angle(bearing - rest).abs() > TARGET_REACH {
                            return None;
                        }
                        let (s, c) = bearing.sin_cos();
                        find_target(kind, at, s, c, terrain, &mut rng)
                    }),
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
        let event = match strike {
            Some(strike) => Event {
                start: event.start + strike - event.strike,
                strike,
                ..event
            },
            None => event,
        };
        self.events[slot] = Some(event);
        // The eye follows what deserves it: impacts, airbursts, big streaks overhead, and an
        // earthgrazer at the middle of its run.
        let notable = match kind {
            Kind::BurnUp => size > 0.9 && direction(at, event.to).1 > 0.8,
            // Seen where they are, the eye left where it is.
            Kind::Skip | Kind::Breakup => false,
            _ => true,
        };
        if notable && now - self.last_look >= LOOK_GAP {
            self.last_look = now;
            let focus = if matches!(kind, Kind::Earthgrazer | Kind::LowGrazer) {
                event.from.lerp(event.to, 0.5)
            } else {
                event.to
            };
            let (azimuth, elevation) = direction(at, focus);
            let hold = event.strike + if kind == Kind::BurnUp { 1.0 } else { 4.0 };
            self.look = Some((azimuth, elevation.max(0.02), hold));
        }
        true
    }

    /// The meteors lighting the clouds at `time`, seen from `eye`: those whose heads are at
    /// the cloud layers' heights, brightest as they burn hardest, in kilometres from the eye.
    pub fn cloud_lights(
        &self,
        time: f64,
        eye: Point,
        colour: [f32; 3],
    ) -> [Option<CloudLight>; MAX_LIGHTS] {
        let mut lights = [None; MAX_LIGHTS];
        let mut n = 0;
        for event in self.events() {
            if n == MAX_LIGHTS || time < event.start || time >= event.strike {
                continue;
            }
            let head = event.head(time);
            if !(LIGHTS_CLOUDS.0..LIGHTS_CLOUDS.1).contains(&head.y) {
                continue;
            }
            let s = event.progress(time);
            let burn = match event.kind {
                Kind::BurnUp | Kind::Earthgrazer | Kind::LowGrazer => {
                    (s * std::f32::consts::PI).sin()
                }
                Kind::Skip => 0.0,
                Kind::Breakup => breakup::breakup_brightness(
                    (time - event.start) as f32,
                    (event.strike - event.start) as f32,
                ),
                _ => 0.35 + 0.65 * s,
            };
            lights[n] = Some(CloudLight {
                at: [
                    ((head.x - eye.x) * 1e-3) as f32,
                    (head.y - eye.y) * 1e-3,
                    ((head.z - eye.z) * 1e-3) as f32,
                ],
                power: (burn * event.size).clamp(0.0, 1.0),
                colour,
            });
            n += 1;
        }
        lights
    }

    /// The showcase reel (`SKYFALL_SHOWCASE=1`), `from` seconds on: a low grazer across
    /// the rest bearing from 5 s, a skip high over the land from 13 s and a breakup over the
    /// cove at 27 s, both where the eye already is (it rests a little west of its rest while
    /// it watches the ocean strike), an ocean strike 450 m out at 20 s (its approach from 9 s), a coast strike at the
    /// north cliffs at 50 s, a mountain hit at 70 s and a double ocean strike from 90 s. The
    /// shower's own notable events wait until `SHOWCASE_END`; burn-ups go on throughout.
    pub fn showcase(&mut self, from: f64) {
        let north = |strike: f64| -ship::rest_azimuth(strike + from - APPROACH);
        let reel = [
            (Kind::LowGrazer, Some((0.0, 6000.0)), 5.0 + LOW_GRAZER_TIME),
            (Kind::Ocean, Some((0.0, 450.0)), 20.0),
            (Kind::Skip, Some((-0.21, 0.0)), 13.0 + breakup::SKIP_TIME),
            (Kind::Breakup, Some((-0.17, 0.0)), 27.0),
            (Kind::Coast, Some((north(50.0), 1.0)), 50.0),
            (Kind::Mountain, Some((0.0, 0.0)), 70.0),
            (Kind::Ocean, Some((0.25, 450.0)), 90.0),
            (Kind::Ocean, Some((-0.3, 500.0)), 98.0),
        ];
        for (kind, place, strike) in reel {
            self.queue(kind, place, strike + from);
        }
        self.next_notable = self.next_notable.max(SHOWCASE_END + from);
        self.next_shallow = self.next_shallow.max(SHOWCASE_END + from);
    }

    /// Asks for an event of `kind` that strikes at `strike` (place: azimuth off the eye's
    /// rest in radians, distance in metres), and stops the shower's own schedule: a
    /// development hook, to show one event at a known moment.
    pub fn inject(&mut self, kind: Kind, place: Option<(f32, f32)>, strike: f64) {
        self.scheduled = false;
        if let Some(slot) = self.pending.iter().position(Option::is_none) {
            self.pending[slot] = Some((kind, place, strike));
        }
    }

    /// An ocean meteor striking at `strike`: most in the cove, on a bearing towards the land
    /// and short of its shore, in from the north-west, clearing the ground; one in ten from
    /// the south, out on the open sea, its path over the sea. A development hook's `place` is
    /// an azimuth off the eye's rest and a distance; a bearing with no shore within 4 km is
    /// open sea.
    fn ocean(
        &mut self,
        kind: Kind,
        now: f64,
        strike: f64,
        place: Option<(f32, f32)>,
        terrain: &Terrain,
        heave: f32,
    ) -> Option<Event> {
        // A few tries: many bearings, or paths, find land in the way, or no room.
        // Whether it is one of the few from the south is drawn once, not per try.
        let south = place.is_none() && kind != Kind::Coast && self.rng.unit() < SOUTH_SHARE;
        (0..OCEAN_TRIES)
            .find_map(|_| self.ocean_once(kind, now, strike, place, south, terrain, heave))
    }

    /// One try at [`Shower::ocean`]; `south` says whether it is one of the few from the south.
    #[allow(clippy::too_many_arguments)]
    fn ocean_once(
        &mut self,
        kind: Kind,
        now: f64,
        strike: f64,
        place: Option<(f32, f32)>,
        south: bool,
        terrain: &Terrain,
        heave: f32,
    ) -> Option<Event> {
        let start = strike - APPROACH;
        let at = eye(&self.sea, now, heave);
        let mut rng = Rng::new(self.rng.next_u64());
        let coast = kind == Kind::Coast;
        let rest = ship::rest_azimuth(now);
        let bearing = match place {
            Some((azimuth, _)) => rest + azimuth,
            None if south => rng.range(SOUTH_SECTOR.0, SOUTH_SECTOR.1),
            None => rest + rng.range(-COVE_SPREAD, COVE_SPREAD),
        };
        let (sa, ca) = bearing.sin_cos();
        let along = |d: f32| Point {
            x: at.x + f64::from(sa * d),
            y: 0.0,
            z: at.z + f64::from(ca * d),
        };
        let land = |p: Point| terrain.ground_at(p.x, p.z);
        // The shore along the bearing, if land lies that way within 4 km.
        let shore = (1..=160)
            .map(|k| k as f32 * 25.0)
            .find(|&d| land(along(d))[1] >= 0.5);
        let wanted = place.map(|p| p.1).filter(|&d| d > 0.0);
        let distance = match shore {
            Some(d) => {
                let short = if coast { COAST_SHORT } else { COVE_SHORT };
                let mut hi = d - short.0;
                // An ocean strike lands nearer the ship than the shore, by `SHIP_FIRST` at
                // least: its ring reaches the ship, then goes on to break on the shore.
                if !coast {
                    hi = hi.min((d - SHIP_FIRST) / 2.0);
                }
                let lo = (d - short.1).max(STRIKE_NEAR);
                if hi < lo {
                    return None;
                }
                wanted.map_or_else(|| rng.range(lo, hi), |w| w.clamp(lo, hi))
            }
            None if coast => return None,
            None => wanted.unwrap_or_else(|| rng.range(OCEAN_RANGE.0, OCEAN_RANGE.1)),
        };
        let target = along(distance);
        // Open water round it, so the rings have sea to spread on.
        let open = (0..8).all(|i| {
            let (s, c) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
            land(target.offset([150.0 * s, 0.0, 150.0 * c]))[1] == 0.0
        });
        if !open {
            return None;
        }
        // In from its radiant: the north-west, or the south for a strike out to sea.
        let south = shore.is_none();
        let r = radiant(&mut rng, Some(south));
        let run = r[0].hypot(r[2]).max(1e-3);
        let t = rng.unit();
        let path = if south { PATH_ANGLE } else { COVE_PATH_ANGLE };
        let angle = path.0 + (path.1 - path.0) * t * t;
        let from = target.offset([
            r[0] / run * ENTRY_DISTANCE,
            ENTRY_DISTANCE * angle.tan(),
            r[2] / run * ENTRY_DISTANCE,
        ]);
        // Its path clears the ground all the way in; from the south, over open sea.
        let clear = (0..48).all(|k| {
            let p = from.lerp(target, k as f32 / 48.0);
            let [height, share] = land(p);
            if south {
                share == 0.0
            } else {
                p.y > height + PATH_CLEAR
            }
        });
        if !clear {
            return None;
        }
        if let Some(d) = shore
            && let Some(slot) = self.shores.iter().position(Option::is_none)
        {
            self.shores[slot] = Some((strike, along(d), coast));
        }
        Some(Event {
            kind,
            start,
            strike,
            from,
            to: target,
            size: rng.range(0.8, 1.0),
            struck: false,
        })
    }

    /// An event lands or bursts: particles, and the scene's strikes.
    fn strike(&mut self, event: &Event, now: f64) {
        if (event.kind.strikes_ground() || event.kind == Kind::Airburst)
            && let Some(slot) = self.strikes.iter().position(Option::is_none)
        {
            self.strikes[slot] = Some((event.kind, event.to));
        }
        // A skip's or a breakup's chances are its own, so the shower's stream is untouched.
        let mut rng = Rng::new(if matches!(event.kind, Kind::Skip | Kind::Breakup) {
            self.shallow_rng.next_u64()
        } else {
            self.rng.next_u64()
        });
        let at = event.to;
        match event.kind {
            Kind::BurnUp | Kind::Earthgrazer | Kind::LowGrazer | Kind::Skip => {}
            Kind::Breakup => {
                let along = [
                    (event.to.x - event.from.x) as f32,
                    event.to.y - event.from.y,
                    (event.to.z - event.from.z) as f32,
                ];
                let norm = along.iter().map(|v| v * v).sum::<f32>().sqrt().max(1.0);
                self.fragments
                    .burst(&mut rng, at, along.map(|v| v / norm), event.size);
            }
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
            Kind::Ocean | Kind::Coast => {
                self.splash.start(at, now, event.size, event.down());
                // A coast strike's watch follows its ring to the shore; an ocean strike's to
                // the ship, then on to the shore.
                let shore = self
                    .shores
                    .iter_mut()
                    .find(|s| s.is_some_and(|(t, _, _)| (t - event.strike).abs() < 1e-6))
                    .and_then(Option::take);
                let (toward, then) = match shore {
                    Some((_, point, true)) => (Some(point), None),
                    Some((_, point, false)) => (None, Some(point)),
                    None => (None, None),
                };
                self.watch = Some(Watch {
                    toward,
                    then,
                    cap: if toward.is_some() {
                        COAST_CAP
                    } else {
                        WATCH_CAP
                    },
                    origin: at,
                    strike: now,
                    arrived: None,
                    motion: 0.0,
                    peak: 0.0,
                    peak_time: now,
                });
                // The impact's ring, then the upswell's as the cavity collapses.
                for (delay, share) in [(0.0, 1.0), UPSWELL] {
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
                        time: now + delay,
                        amplitude: RING_PEAK * event.size * share,
                    });
                }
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
                Part::Debris => (GRAVITY, 0.05),
                Part::Spark => (GRAVITY * 0.5, 0.6),
                Part::Dust => (-1.0, 0.45),
                Part::Dead => (0.0, 0.0),
            };
            p.vel[1] -= gravity * dt;
            let keep = 1.0 - drag * dt;
            p.vel = p.vel.map(|v| v * keep);
            p.pos = p.pos.offset(p.vel.map(|v| v * dt));
            // Rock and water stop at the ground or the sea.
            if p.part == Part::Debris && p.pos.y < 0.0 && p.vel[1] < 0.0 {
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
        gain: f32,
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
        let eye_now = self.splash.eye();
        for event in self.events() {
            let t = (time - event.start) as f32;
            let span = (event.strike - event.start) as f32;
            if matches!(event.kind, Kind::Skip | Kind::Breakup) {
                shallow(event, time, head, trail, scale, place, out, &push);
                continue;
            }
            if event.kind.is_ocean() && t >= 0.0 && t < span {
                approach(event, time, eye_now, mood, scale, place, out, &push);
            } else if t >= 0.0 && t < span {
                // The streak: its head, and a trail behind.
                let s = t / span;
                let bright = match event.kind {
                    Kind::BurnUp | Kind::Earthgrazer | Kind::LowGrazer => {
                        (s * std::f32::consts::PI).sin()
                    }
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
                        Draw::Streak(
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
            if after >= 0.0
                && !matches!(
                    event.kind,
                    Kind::BurnUp | Kind::Earthgrazer | Kind::LowGrazer
                )
            {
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
                        Kind::Ocean | Kind::Coast => 70.0,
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
        // Ring crests: a circle per crest behind each front, lit by its height, and warmed
        // for a few seconds by the flash and the hot steam over the strike.
        let rings: &[Option<Ring>] = if self.rings_drawn { &self.rings } else { &[] };
        for ring in rings.iter().flatten() {
            let age = (time - ring.time) as f32;
            if age < 0.0 {
                continue;
            }
            let warm = (1.0 - age / 4.0).max(0.0);
            let water: [f32; 3] =
                std::array::from_fn(|i| water[i] + (ember[i] - water[i]) * 0.5 * warm * warm);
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
                        // A young ring is small and low: it is lit up to twice as bright.
                        let young = 1.0 + (1.0 - age / 6.0).max(0.0);
                        let lit = |h: f32| (h / RING_GLOW_HEIGHT * young).clamp(0.0, young);
                        // Lighten only: a crest's low ends fade into the water, never darker.
                        push(
                            out,
                            Draw::Streak(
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
        // King waves' crests: a grey line of broken water along each, out on the sea.
        let foam = water.map(|c| (c * 1.25).min(255.0) * gain);
        for wave in self.kings.iter() {
            for j in 0..wave.crests {
                let strength = (wave.breaking(j, time) / KING_LINE_FULL).min(1.0);
                if strength <= 0.02 {
                    continue;
                }
                let colour = foam.map(|c| c * KING_LINE * strength);
                let mut last: Option<(f32, f32, f32)> = None;
                for k in 0..=KING_LINE_POINTS {
                    let across = KING_LINE_HALF * (2.0 * k as f32 / KING_LINE_POINTS as f32 - 1.0);
                    let (x, z) = wave.crest_point(j, time, across);
                    // Out on the water only: the shore and the land beyond end it.
                    let next = if super::world::inland(x, z).0 < -KING_LINE_SHORE {
                        place(Point {
                            x,
                            y: wave.height_at(x, z, time),
                            z,
                        })
                    } else {
                        None
                    };
                    if let (Some(a), Some(b)) = (last, next) {
                        push(
                            out,
                            Draw::Line(
                                End {
                                    x: a.0,
                                    y: a.1,
                                    depth: a.2,
                                    colour,
                                },
                                End {
                                    x: b.0,
                                    y: b.1,
                                    depth: b.2,
                                    colour,
                                },
                            ),
                        );
                    }
                    last = next;
                }
            }
        }
        // A king wave's break and surge: the foam's grey, held under the mood's cap, so
        // however many layers overlap no pixel blends past it.
        let king_grey = {
            let foam = water.map(|c| (c * 1.25).min(255.0));
            let y = 0.2126 * foam[0] + 0.7152 * foam[1] + 0.0722 * foam[2];
            let most = KING_BREAK_CAP * mood.luma_cap * 255.0;
            if y > most {
                foam.map(|c| c * most / y)
            } else {
                foam
            }
        };
        // Surf is always there, so it fades in with the scene.
        // Whitecaps by quality's share of the run's.
        let sea = Sea {
            cap_share: (self.sea.cap_share as f32 * self.cap_scale).round() as u32,
            ..self.sea
        };
        self.surf.draw_list(
            &sea,
            time,
            self.splash.eye(),
            water.map(|c| (c * 1.25).min(255.0) * gain),
            king_grey.map(|c| c * gain),
            scale,
            place,
            out,
            &push,
        );
        self.splash.draw_list(
            time,
            &splash::Palette {
                water,
                foam: water.map(|c| (c * 1.25).min(255.0)),
                block: {
                    // Most of the way to the water's own grey, and darker.
                    let y = 0.2126 * water[0] + 0.7152 * water[1] + 0.0722 * water[2];
                    water.map(|c| (c * 0.4 + y * 0.6) * 0.62)
                },
                steam_warm: ember.map(|c| c * 0.8),
                steam_cool: std::array::from_fn(|i| (water[i] + hex(mood.haze)[i]) * 0.5),
                king: king_grey,
            },
            scale,
            place,
            out,
            &push,
        );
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
                Part::Spark => (head, left),
                Part::Dead => continue,
            };
            if particle.part == Part::Spark {
                let back = particle.pos.offset(particle.vel.map(|v| v * -0.06));
                if let Some(q) = place(back) {
                    push(
                        out,
                        Draw::Streak(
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
        fragments_and_ripples(self, time, head, trail, water, scale, place, out, &push);
    }
}

/// A skip or a breakup, drawn: its head and trail as a streak's, a skip's head riding its arc
/// and leaving a train that fades over `TRAIN_LIFE`, a breakup's glow swelling to its break,
/// then ebbing as its fragments take over.
#[allow(clippy::too_many_arguments)]
fn shallow(
    event: &Event,
    time: f64,
    head: [f32; 3],
    trail: [f32; 3],
    scale: f32,
    place: &impl Fn(Point) -> Option<(f32, f32, f32)>,
    out: &mut Vec<Draw>,
    push: &impl Fn(&mut Vec<Draw>, Draw),
) {
    let t = (time - event.start) as f32;
    let span = (event.strike - event.start) as f32;
    if t < 0.0 {
        return;
    }
    let at = |s: f32| {
        let point = event.from.lerp(event.to, s);
        if event.kind == Kind::Skip {
            Point {
                y: breakup::skip_height(s),
                ..point
            }
        } else {
            point
        }
    };
    let line = |out: &mut Vec<Draw>, a: Point, b: Point, ca: [f32; 3], cb: [f32; 3]| {
        if let (Some(a), Some(b)) = (place(a), place(b)) {
            push(
                out,
                Draw::Streak(
                    End {
                        x: a.0,
                        y: a.1,
                        depth: a.2,
                        colour: ca,
                    },
                    End {
                        x: b.0,
                        y: b.1,
                        depth: b.2,
                        colour: cb,
                    },
                ),
            );
        }
    };
    let s = (t / span).min(1.0);
    if event.kind == Kind::Skip {
        // The train: where the head has been, each piece fading from when it passed.
        const PIECES: usize = 16;
        let lit = |u: f32| {
            let passed = u * span;
            let age = t - passed;
            let fade = (1.0 - age / breakup::TRAIN_LIFE).max(0.0);
            0.3 * breakup::skip_brightness(passed, span) * fade * fade * event.size
        };
        for k in 0..PIECES {
            let (u0, u1) = (k as f32 / PIECES as f32, (k + 1) as f32 / PIECES as f32);
            if u0 >= s {
                break;
            }
            let u1 = u1.min(s);
            let (l0, l1) = (lit(u0), lit(u1));
            if l0.max(l1) > 0.01 {
                line(
                    out,
                    at(u0),
                    at(u1),
                    trail.map(|c| c * l0),
                    trail.map(|c| c * l1),
                );
            }
        }
    }
    let bright = match event.kind {
        Kind::Skip if t < span => breakup::skip_brightness(t, span),
        Kind::Breakup => breakup::breakup_brightness(t, span),
        _ => 0.0,
    } * event.size;
    if bright <= 0.005 {
        return;
    }
    let b = at(s);
    // The streak behind the head, along its path (a skip's curves).
    const STREAK: usize = 4;
    for k in 0..STREAK {
        let (f0, f1) = (k as f32 / STREAK as f32, (k + 1) as f32 / STREAK as f32);
        let (u0, u1) = (
            (s - 0.3 * (1.0 - f0)).max(0.0),
            (s - 0.3 * (1.0 - f1)).max(0.0),
        );
        if u1 > u0 {
            let lit = |f: f32| trail.map(|c| c * (0.1 + 0.9 * f) * bright);
            line(out, at(u0), at(u1), lit(f0), lit(f1));
        }
    }
    if let Some(p) = place(b) {
        push(
            out,
            Draw::Square {
                x: p.0,
                y: p.1,
                size: 4.0 * scale,
                colour: head,
                alpha: bright.min(1.0),
                depth: p.2,
            },
        );
        push(
            out,
            Draw::Glow {
                x: p.0,
                y: p.1,
                core: 2.5 * scale,
                radius: 12.0 * scale,
                colour: head,
                strength: 0.35 * bright,
                depth: p.2,
            },
        );
    }
}

/// A breakup's fragments, each a short streak with a glowing head, and the fallers' little
/// splashes and rings on the water.
#[allow(clippy::too_many_arguments)]
fn fragments_and_ripples(
    shower: &Shower,
    time: f64,
    head: [f32; 3],
    trail: [f32; 3],
    water: [f32; 3],
    scale: f32,
    place: &impl Fn(Point) -> Option<(f32, f32, f32)>,
    out: &mut Vec<Draw>,
    push: &impl Fn(&mut Vec<Draw>, Draw),
) {
    for f in shower.fragments.iter() {
        let bright = f.brightness();
        if bright <= 0.005 {
            continue;
        }
        let (Some(p), Some(q)) = (place(f.pos), place(f.pos.offset(f.vel.map(|v| v * -0.12))))
        else {
            continue;
        };
        push(
            out,
            Draw::Streak(
                End {
                    x: q.0,
                    y: q.1,
                    depth: q.2,
                    colour: trail.map(|c| c * 0.15 * bright),
                },
                End {
                    x: p.0,
                    y: p.1,
                    depth: p.2,
                    colour: trail.map(|c| c * bright),
                },
            ),
        );
        push(
            out,
            Draw::Square {
                x: p.0,
                y: p.1,
                size: 3.0 * scale,
                colour: head,
                alpha: bright.min(1.0),
                depth: p.2,
            },
        );
        push(
            out,
            Draw::Glow {
                x: p.0,
                y: p.1,
                core: 1.5 * scale,
                radius: 7.0 * scale,
                colour: head,
                strength: 0.25 * bright,
                depth: p.2,
            },
        );
    }
    let foam = water.map(|c| (c * 1.25).min(255.0));
    for ripple in shower.ripples.iter() {
        let age = (time - ripple.time) as f32;
        if age < 0.0 {
            continue;
        }
        let (top, opaque) = breakup::ripple_spray(age, ripple.size);
        if opaque > 0.01 && top > 0.5 {
            for (k, f) in [0.3f32, 0.7].into_iter().enumerate() {
                if let Some(p) = place(ripple.at.offset([0.0, top * f, 0.0])) {
                    let r = (top * (0.6 - 0.2 * k as f32)) * 1371.0 * scale / p.2.max(1.0);
                    push(
                        out,
                        Draw::Puff {
                            x: p.0,
                            y: p.1,
                            radius: r.clamp(1.5, 18.0 * scale),
                            colour: foam,
                            alpha: 0.45 * opaque,
                            depth: p.2,
                        },
                    );
                }
            }
        }
        let (r, lit) = breakup::ripple_ring(age);
        if lit <= 0.01 {
            continue;
        }
        let colour = foam.map(|c| c * 0.8 * lit);
        let mut last = place(breakup::ripple_point(ripple, r, 0));
        for k in 1..=breakup::RING_POINTS {
            let next = place(breakup::ripple_point(ripple, r, k));
            if let (Some(a), Some(b)) = (last, next) {
                push(
                    out,
                    Draw::Streak(
                        End {
                            x: a.0,
                            y: a.1,
                            depth: a.2,
                            colour,
                        },
                        End {
                            x: b.0,
                            y: b.1,
                            depth: b.2,
                            colour,
                        },
                    ),
                );
            }
            last = next;
        }
    }
}

/// An ocean meteor on its way in: a faint point low over the sea that brightens and grows, its
/// 8-bit head chunkier as it closes, its glow lighting a glint path on the water beneath it,
/// and just before it strikes, the pressure wake its low pass drags across the sea.
#[allow(clippy::too_many_arguments)]
fn approach(
    event: &Event,
    time: f64,
    eye: Point,
    mood: &Mood,
    scale: f32,
    place: &impl Fn(Point) -> Option<(f32, f32, f32)>,
    out: &mut Vec<Draw>,
    push: &impl Fn(&mut Vec<Draw>, Draw),
) {
    let (head, trail, water) = (
        hex(mood.meteor_head),
        hex(mood.meteor_trail),
        hex(mood.water),
    );
    let s = event.progress(time);
    let at = event.head(time);
    let far = splash_distance(event.from, eye).max(1.0);
    let close = (1.0 - splash_distance(at, eye) / far).clamp(0.0, 1.0);
    let bright = (0.12 + 0.88 * close * close.sqrt()) * event.size;
    let length = splash_distance(event.from, event.to).max(1.0);
    let tail = event.from.lerp(event.to, (s - 2500.0 / length).max(0.0));
    let Some(b) = place(at) else {
        return;
    };
    if let Some(a) = place(tail) {
        push(
            out,
            Draw::Streak(
                End {
                    x: a.0,
                    y: a.1,
                    depth: a.2,
                    colour: trail.map(|c| c * 0.05 * bright),
                },
                End {
                    x: b.0,
                    y: b.1,
                    depth: b.2,
                    colour: trail.map(|c| c * bright),
                },
            ),
        );
    }
    // Whole pixels, two to eight across: chunkier as it closes.
    let chunk = (2.0 + 6.0 * close * close) as u32 as f32 * scale.max(1.0);
    push(
        out,
        Draw::Square {
            x: b.0,
            y: b.1,
            size: chunk,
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
            core: (2.0 + 4.0 * close) * scale,
            radius: (10.0 + 40.0 * close * close) * scale,
            colour: head,
            strength: (0.15 + 0.45 * close * close) * event.size,
            depth: b.2,
        },
    );
    // The glint path: its light caught by the waves between the horizon under it and its
    // mirror image, as short level dashes that twinkle, the column widening towards the eye.
    let low = (1.0 - at.y / 1500.0).clamp(0.0, 1.0);
    let horizon = Point {
        x: eye.x + (at.x - eye.x) * 3.0,
        y: 0.0,
        z: eye.z + (at.z - eye.z) * 3.0,
    };
    if low > 0.0
        && let (Some(h), Some(m)) = (place(horizon), place(Point { y: -at.y, ..at }))
    {
        const DASHES: usize = 16;
        for n in 0..DASHES {
            let f = (n as f32 + 0.5) / DASHES as f32;
            let down = f * f.sqrt();
            let (x, y) = (h.0 + (m.0 - h.0) * down, h.1 + (m.1 - h.1) * down);
            let phase = n as f32 * 2.399;
            let twinkle = 0.5 + 0.5 * (time as f32 * 7.0 + phase).sin();
            let wide = (2.0 + 22.0 * f) * scale * (0.4 + close);
            let x = x + wide * (phase * 3.7).sin();
            let half = (2.0 + 9.0 * f) * scale;
            let level = 0.4 * low * bright * twinkle * (1.0 - 0.6 * f);
            let colour = head.map(|c| c * level);
            // Lighten only: a dim dash fades into the water, never darker than it.
            push(
                out,
                Draw::Streak(
                    End {
                        x: x - half,
                        y,
                        depth: m.2,
                        colour,
                    },
                    End {
                        x: x + half,
                        y,
                        depth: m.2,
                        colour,
                    },
                ),
            );
        }
    }
    // The pressure wake: a short V of disturbed crests behind the point under it.
    let skim = (1.0 - at.y / 200.0).clamp(0.0, 1.0);
    if skim > 0.0 {
        let down = event.down();
        let nadir = Point { y: 0.0, ..at };
        for side in [-1.0f32, 1.0] {
            let (s, c) = (0.42 * side).sin_cos();
            let back = [-(down[0] * c - down[1] * s), -(down[0] * s + down[1] * c)];
            let reach = 90.0 * skim;
            let end = nadir.offset([back[0] * reach, 0.0, back[1] * reach]);
            if let (Some(a), Some(b)) = (place(nadir), place(end)) {
                // Lighten only: the wake's tail fades into the water, never darker.
                push(
                    out,
                    Draw::Streak(
                        End {
                            x: a.0,
                            y: a.1,
                            depth: a.2,
                            colour: water.map(|c| c * 0.8 * skim),
                        },
                        End {
                            x: b.0,
                            y: b.1,
                            depth: b.2,
                            colour: water.map(|c| c * 0.1 * skim),
                        },
                    ),
                );
            }
        }
    }
}

/// Horizontal and vertical distance between two points, metres.
fn splash_distance(a: Point, b: Point) -> f32 {
    let (dx, dy, dz) = ((a.x - b.x) as f32, a.y - b.y, (a.z - b.z) as f32);
    (dx * dx + dy * dy + dz * dz).sqrt()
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
            let distance = rng.range(OCEAN_RANGE.0, OCEAN_RANGE.1);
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
    /// A Wu line that only lightens what is behind it: a meteor's streak or train, which
    /// fades into the sky, never darker than it.
    Streak(End, End),
    /// A chunky square sprite laid over the scene.
    Square {
        x: f32,
        y: f32,
        size: f32,
        colour: [f32; 3],
        alpha: f32,
        depth: f32,
    },
    /// A flat triangle laid over the scene at `alpha`.
    Tri {
        points: [(f32, f32); 3],
        colour: [f32; 3],
        alpha: f32,
        depth: f32,
    },
    /// A soft disc laid over the scene: `alpha` at its centre, nothing at `radius`.
    Puff {
        x: f32,
        y: f32,
        radius: f32,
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
            Draw::Line(a, b) | Draw::Streak(a, b) => {
                if (a.y < top - 2.0 && b.y < top - 2.0)
                    || (a.y > bottom + 2.0 && b.y > bottom + 2.0)
                {
                    continue;
                }
                // A Wu line blends towards its colour by coverage, so a colour under the cap
                // keeps every pixel it touches under it.
                let held = |c: [f32; 3]| {
                    let c = c.map(|v| v.min(255.0));
                    let y = luma(c);
                    let cap = cap - 0.5 / 255.0;
                    if y > cap { c.map(|v| v * cap / y) } else { c }
                };
                let (a, b) = (
                    End {
                        colour: held(a.colour),
                        ..a
                    },
                    End {
                        colour: held(b.colour),
                        ..b
                    },
                );
                if matches!(item, Draw::Streak(..)) {
                    streak(band, a, b, visible);
                } else {
                    line(band, a, b, visible);
                }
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
            Draw::Tri {
                points,
                colour,
                alpha,
                depth,
            } => {
                let [a, b, c] = points;
                // Counter-clockwise on screen, so each edge function is positive inside.
                let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if area.abs() < 0.5 {
                    continue;
                }
                let (b, c) = if area < 0.0 { (c, b) } else { (b, c) };
                let edge = |p: (f32, f32), q: (f32, f32), x: f32, y: f32| {
                    (q.0 - p.0) * (y - p.1) - (q.1 - p.1) * (x - p.0)
                };
                let capped = luma(colour) > cap;
                each_pixel(
                    band,
                    a.0.min(b.0).min(c.0),
                    a.1.min(b.1).min(c.1),
                    a.0.max(b.0).max(c.0),
                    a.1.max(b.1).max(c.1),
                    |px, py, pixel| {
                        let (x, y) = (px as f32 + 0.5, py as f32 + 0.5);
                        if edge(a, b, x, y) >= 0.0
                            && edge(b, c, x, y) >= 0.0
                            && edge(c, a, x, y) >= 0.0
                            && visible(px, py, depth)
                        {
                            lay(pixel, colour, alpha, capped, cap);
                        }
                    },
                );
            }
            Draw::Puff {
                x,
                y,
                radius,
                colour,
                alpha,
                depth,
            } => {
                puff(band, (x, y), radius, colour, alpha, depth, visible, cap);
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

/// Blocks a puff spans across, at most; a wider puff is drawn smaller.
const PUFF_BLOCKS: usize = 160;
/// A puff's weight under which it is left out: less than a level of 255 at most contrast.
const PUFF_FAINT: f32 = 0.004;

/// A soft disc at half resolution: each 2x2 block of canvas pixels takes one falloff and one
/// look at the scenery (whose depth is half resolution too), laid over its four pixels.
#[allow(clippy::too_many_arguments)]
fn puff(
    band: &mut Band,
    (x, y): (f32, f32),
    radius: f32,
    colour: [f32; 3],
    alpha: f32,
    depth: f32,
    visible: &impl Fn(usize, usize, f32) -> bool,
    cap: f32,
) {
    let radius = radius.min(PUFF_BLOCKS as f32 - 1.0);
    let inv_r = 1.0 / (radius * radius).max(1e-3);
    let capped = luma(colour) > cap;
    let (first, rows, width) = (band.first_row, band.rows, band.width);
    let y0 = (y - radius).max(first as f32);
    let y1 = (y + radius).min((first + rows) as f32 - 1.0);
    let x0 = (x - radius).max(0.0);
    let x1 = (x + radius).min(width as f32 - 1.0);
    if y1 < y0 || x1 < x0 {
        return;
    }
    let (y0, y1, x0, x1) = (y0 as usize, y1 as usize, x0 as usize, x1 as usize);
    let (b0, b1) = (x0 / 2, x1 / 2);
    let mut weight = [0.0f32; PUFF_BLOCKS + 1];
    let mut block_row = usize::MAX;
    for py in y0..=y1 {
        if py / 2 != block_row {
            block_row = py / 2;
            let cy = (block_row * 2 + 1) as f32 - y;
            for (b, w) in (b0..=b1).zip(weight.iter_mut()) {
                let cx = (b * 2 + 1) as f32 - x;
                let edge = 1.0 - (cx * cx + cy * cy) * inv_r;
                // Under PUFF_FAINT a block moves no pixel a whole level: leave it.
                let weight = alpha * edge.max(0.0) * edge.max(0.0);
                *w = if weight > PUFF_FAINT && visible(b * 2, block_row * 2, depth) {
                    weight
                } else {
                    0.0
                };
            }
        }
        let row = (py - first) * width;
        for px in x0..=x1 {
            let w = weight[px / 2 - b0];
            if w > 0.0 {
                let i = (row + px) * 4;
                lay(&mut band.pixels[i..i + 3], colour, w, capped, cap);
            }
        }
    }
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

/// Lays `colour` over a BGR pixel at `alpha`. A colour under the cap laid over pixels under it
/// stays under it, so only a `capped` colour pays for the luma check.
fn lay(pixel: &mut [u8], colour: [f32; 3], alpha: f32, capped: bool, cap: f32) {
    if capped {
        blend(pixel, colour, alpha, 0.0, cap);
        return;
    }
    let mix = |old: u8, new: f32| {
        let old = f32::from(old);
        (old + (new - old) * alpha + 0.5).clamp(0.0, 255.0) as u8
    };
    pixel[2] = mix(pixel[2], colour[0]);
    pixel[1] = mix(pixel[1], colour[1]);
    pixel[0] = mix(pixel[0], colour[2]);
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
    use crate::skyfall::breakup::Ripple;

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

    /// A shower of `seed` over the real terrain at 20 Hz for `seconds`: when each notable event
    /// started, when each ocean meteor struck, how many burn-ups, and how many of each pick.
    fn shower_run(
        seed: u64,
        terrain: &Terrain,
        seconds: f64,
    ) -> (Vec<f64>, Vec<f64>, usize, [u32; PICKS]) {
        let mut shower = Shower::new(seed);
        let dt = 1.0 / 20.0;
        let (mut notable, mut oceans, mut burns) = (Vec::new(), Vec::new(), 0);
        for i in 0..(seconds * 20.0) as usize {
            let time = i as f64 * dt;
            let (picked, before): (u32, Vec<Event>) = (
                shower.picked.iter().sum(),
                shower.events().copied().collect(),
            );
            shower.step(time, dt, terrain, 0.0, 0.0);
            if shower.picked.iter().sum::<u32>() != picked {
                notable.push(time + dt);
            }
            burns += shower
                .events()
                .filter(|e| e.kind == Kind::BurnUp && !before.contains(e))
                .count();
            for (kind, _) in shower.strikes.into_iter().flatten() {
                if kind.is_ocean() {
                    oceans.push(time + dt);
                }
            }
        }
        (notable, oceans, burns, shower.picked)
    }

    #[test]
    fn the_shower_waxes_and_wanes_but_keeps_its_promises() {
        let terrain = Terrain::new(1);
        let (minutes, seeds) = (8.0, 12u64);
        let (mut gaps, mut kinds_seen, mut totals, mut burns) =
            (Vec::new(), Vec::new(), [0u32; PICKS], 0);
        for seed in 1..=seeds {
            let (notable, oceans, burned, picked) = shower_run(seed, &terrain, minutes * 60.0);
            // Something notable within the first minute, every run.
            assert!(
                notable.first().is_some_and(|&t| t < 60.0),
                "seed {seed}: {notable:?}"
            );
            gaps.extend(notable.windows(2).map(|w| w[1] - w[0]));
            // Ocean strikes keep their distance, but for a double strike's second: no more
            // close pairs than doubles started.
            let mut close = 0;
            for w in oceans.windows(2) {
                let gap = w[1] - w[0];
                close += u32::from(gap < 15.0);
                assert!(
                    !(15.0..OCEAN_COOL - 1.0).contains(&gap),
                    "seed {seed}: {oceans:?}"
                );
            }
            assert!(
                close <= picked[Pick::DoubleOcean as usize],
                "seed {seed}: {close} close pairs, {} doubles: {oceans:?}",
                picked[Pick::DoubleOcean as usize]
            );
            kinds_seen.push(picked.iter().filter(|&&n| n > 0).count());
            for (total, n) in totals.iter_mut().zip(picked) {
                *total += n;
            }
            burns += burned;
        }
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let (shortest, longest) = gaps
            .iter()
            .fold((f64::MAX, 0.0f64), |(lo, hi), &g| (lo.min(g), hi.max(g)));
        eprintln!(
            "PACE mean gap {mean:.1} s, {shortest:.1}..{longest:.1}; kinds per run {kinds_seen:?}; totals {totals:?}; burn-ups {:.1} a minute",
            burns as f64 / (minutes * seeds as f64)
        );
        assert!((18.0..40.0).contains(&mean), "mean gap {mean}");
        // Flurries and lulls.
        assert!(shortest < 12.0 && longest > 50.0, "{shortest} {longest}");
        // Every kind comes up, and a run sees most of them.
        assert!(totals.iter().all(|&n| n > 0), "{totals:?}");
        assert!(kinds_seen.iter().all(|&k| k >= 5), "{kinds_seen:?}");
        assert!(burns as f64 / (minutes * seeds as f64) >= 3.0, "{burns}");
    }

    #[test]
    fn each_run_is_its_own_but_a_seed_repeats() {
        let terrain = Terrain::new(1);
        let a = shower_run(1, &terrain, 150.0).0;
        let b = shower_run(2, &terrain, 150.0).0;
        assert_ne!(a, b, "two seeds, the same show");
        assert_eq!(a, shower_run(1, &terrain, 150.0).0, "one seed, two shows");
    }

    #[test]
    fn a_rings_crests_are_drawn_as_lit_streaks_on_the_sea() {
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
                .filter(|d| matches!(d, Draw::Streak(a, _) if a.colour.iter().sum::<f32>() > 1.0))
                .count()
        };
        for (time, at_least) in [(2.0, 1), (8.0, 1), (20.0, 2)] {
            shower.draw_list(
                time,
                &crate::skyfall::mood::NIGHT,
                1.0,
                1.0,
                &place,
                &mut out,
            );
            let lit = count(&out);
            eprintln!("RINGDRAW t={time}: {} items, {lit} lit streaks", out.len());
            assert!(
                lit >= at_least * RING_SEGMENTS / 2,
                "t={time}: {lit} lit streaks"
            );
        }
    }

    /// The horizontal direction an event comes from, as a world azimuth.
    fn comes_from(event: &Event) -> f32 {
        ((event.from.x - event.to.x) as f32).atan2((event.from.z - event.to.z) as f32)
    }

    #[test]
    fn mountain_and_prairie_strikes_find_their_ground_in_view_all_round_the_swing() {
        for plain in [false, true] {
            let terrain = Terrain::with_plain(1, plain);
            let mut shower = Shower::new(7);
            shower.scheduled = false;
            for kind in [Kind::Mountain, Kind::Prairie] {
                let mut found = 0;
                // Two of the eye's swings, every 6 s: its whole reach, the beaches included.
                for k in 0..100 {
                    let now = f64::from(k) * 5.8;
                    shower.events = [None; MAX_EVENTS];
                    if !shower.spawn(kind, now, None, &terrain, 0.0) {
                        continue;
                    }
                    found += 1;
                    let event = *shower.events().next().expect("the strike");
                    let at = eye(&TODAY, now, 0.0);
                    let bearing = (event.to.x - at.x).atan2(event.to.z - at.z) as f32;
                    let off = wrap_angle(bearing - ship::rest_azimuth(now));
                    // In view: the frame reaches about 0.6 rad either side of the eye's rest.
                    assert!(off.abs() <= 0.56, "{kind:?} at {now}: {off} off rest");
                }
                // A rare miss (no ground of its kind in view) is skipped: the shower picks again.
                eprintln!("STRIKES {kind:?} plain {plain}: {found} of 100");
                assert!(found >= 95, "{kind:?} plain {plain}: {found} of 100");
            }
        }
    }

    /// `cargo test --release --lib ocean_round_probe -- --ignored --nocapture`: ocean spawn
    /// share per run, for its round as drawn and sailed the other way, on today's waves.
    #[test]
    #[ignore]
    fn ocean_round_probe() {
        let share = |sea: Sea, shower_seed: u64| {
            let terrain = Terrain::new(1).with_sea(sea);
            let mut shower = Shower::new(shower_seed);
            shower.set_sea(sea);
            shower.scheduled = false;
            let mut spawned = 0;
            for k in 0..80 {
                let now = 50.0 + f64::from(k) * 31.0;
                shower.events = [None; MAX_EVENTS];
                shower.shores = [None; 4];
                spawned += usize::from(shower.spawn(Kind::Ocean, now, None, &terrain, 0.0));
            }
            spawned as f32 / 80.0
        };
        for s in [5u64, 6, 7] {
            eprintln!("PROBE today shower {s}: {:.2}", share(TODAY, s));
        }
        for seed in 0..24u64 {
            let round = Sea::for_run(seed).round;
            let flipped = super::super::world::Round {
                sense: -round.sense,
                ..round
            };
            let on = |r: super::super::world::Round| Sea { round: r, ..TODAY };
            eprintln!(
                "PROBE seed {seed}: as drawn {:.2}, flipped {:.2}; centre ({:.0},{:.0}) axes ({:.0},{:.0}) sense {}",
                share(on(round), 5),
                share(on(flipped), 5),
                round.centre.0,
                round.centre.1,
                round.axes.0,
                round.axes.1,
                round.sense
            );
        }
    }

    #[test]
    fn ocean_strikes_find_water_short_of_the_shore_on_every_runs_course() {
        // Each run sails its own round: its ocean strikes must still find room between the
        // ship and the shore, about as often as on today's round, and land on open water.
        let share = |sea: Sea| {
            let terrain = Terrain::new(1).with_sea(sea);
            let mut shower = Shower::new(5);
            shower.set_sea(sea);
            shower.scheduled = false;
            let mut spawned = 0;
            for k in 0..80 {
                let now = 50.0 + f64::from(k) * 31.0;
                shower.events = [None; MAX_EVENTS];
                shower.shores = [None; 4];
                if shower.spawn(Kind::Ocean, now, None, &terrain, 0.0) {
                    let event = *shower.events().next().expect("an ocean event");
                    assert_eq!(terrain.ground_at(event.to.x, event.to.z)[1], 0.0);
                    let at = eye(&sea, now, 0.0);
                    let range = splash_distance(
                        Point {
                            y: at.y,
                            ..event.to
                        },
                        at,
                    );
                    assert!(range >= STRIKE_NEAR - 1.0, "{range} m from the ship");
                    spawned += 1;
                }
            }
            spawned as f32 / 80.0
        };
        let today = share(TODAY);
        // Today's own round gives 0.80 to 0.88 over shower seeds (sampling alone); runs vary
        // with where on their round the strikes fall, and a miss only means the shower picks
        // again a little later.
        let (mut worst, mut sum) = ((1.0f32, 0u64), 0.0f32);
        for seed in 0..24u64 {
            let s = share(Sea::for_run(seed));
            sum += s;
            if s < worst.0 {
                worst = (s, seed);
            }
        }
        let mean = sum / 24.0;
        eprintln!(
            "OCEAN spawn share today {today:.2}, runs' mean {mean:.2}, worst {:.2} (seed {})",
            worst.0, worst.1
        );
        assert!(mean >= today - 0.08, "today {today}, runs' mean {mean}");
        assert!(worst.0 >= 0.55, "seed {}: {}", worst.1, worst.0);
    }

    #[test]
    fn ocean_meteors_strike_the_cove_from_the_north_west_and_the_open_sea_from_the_south() {
        let terrain = Terrain::new(1);
        let mut shower = Shower::new(5);
        shower.scheduled = false;
        let (mut spawned, mut cove, mut south) = (0, 0, 0);
        for k in 0..120 {
            let now = 100.0 + f64::from(k) * 37.0;
            shower.events = [None; MAX_EVENTS];
            shower.shores = [None; 4];
            if !shower.spawn(Kind::Ocean, now, None, &terrain, 0.0) {
                continue;
            }
            spawned += 1;
            let event = *shower.events().next().expect("an ocean event");
            let at = eye(&TODAY, now, 0.0);
            let range = splash_distance(
                Point {
                    y: at.y,
                    ..event.to
                },
                at,
            );
            assert!(range >= STRIKE_NEAR - 1.0, "{k}: {range} m from the ship");
            assert_eq!(terrain.ground_at(event.to.x, event.to.z)[1], 0.0, "{k}");
            assert!((event.strike - event.start - APPROACH).abs() < 1e-6);
            // Low at first sight, under about 29 degrees.
            let first = direction(at, event.head(event.start)).1;
            assert!(first < 0.5 && first > 0.0, "{k}: first seen {first} rad up");
            let from = comes_from(&event);
            if let Some((_, shore, _)) = shower.shores.iter().flatten().next() {
                // In the cove, towards the land: its rings reach the shore 20-60 s later.
                cove += 1;
                let to_shore = splash_distance(Point { y: 0.0, ..*shore }, event.to);
                let arrives = f64::from(to_shore + 0.25 * RING_WAVELENGTH) / f64::from(RING_SPEED);
                assert!(
                    (19.0..=62.0).contains(&arrives),
                    "{k}: {arrives} s to the shore"
                );
                assert!(
                    wrap_angle(from - RADIANT_AZIMUTH).abs() < RADIANT_JITTER + 0.05,
                    "{k}: from {from}"
                );
                // Its path clears the ground all the way in.
                for step in 0..=40 {
                    let head = event.head(event.start + APPROACH * f64::from(step) / 41.0);
                    let [height, _] = terrain.ground_at(head.x, head.z);
                    assert!(head.y > height + 50.0, "{k}: {} m over {height} m", head.y);
                }
            } else {
                // From the south, onto the open sea, over the sea all the way in.
                south += 1;
                assert!(
                    wrap_angle(from - SOUTH_AZIMUTH).abs() < RADIANT_JITTER + 0.05,
                    "{k}: from {from}"
                );
                for step in 0..=40 {
                    let head = event.head(event.start + APPROACH * f64::from(step) / 40.0);
                    assert_eq!(terrain.ground_at(head.x, head.z)[1], 0.0, "{k} at {step}");
                }
            }
        }
        eprintln!("OCEAN {spawned} of 120 spawned: {cove} in the cove, {south} out to sea");
        assert!(spawned >= 60, "only {spawned} of 120 found somewhere");
        assert!(
            south >= 1 && south * 4 <= spawned,
            "{south} of {spawned} out to sea"
        );
    }

    #[test]
    fn nine_in_ten_meteors_come_from_the_north_west() {
        let terrain = Terrain::new(1);
        let (mut north_west, mut from_south, mut total) = (0usize, 0usize, 0usize);
        for seed in 1..=8u64 {
            let mut shower = Shower::new(seed);
            let dt = 1.0 / 20.0;
            let mut seen: Vec<Event> = Vec::new();
            for i in 0..(6.0 * 60.0 * 20.0) as usize {
                shower.step(i as f64 * dt, dt, &terrain, 0.0, 0.0);
                for event in shower.events() {
                    if matches!(event.kind, Kind::Earthgrazer | Kind::Skip | Kind::Breakup)
                        || seen.contains(event)
                    {
                        continue;
                    }
                    seen.push(*event);
                    total += 1;
                    let from = comes_from(event);
                    north_west += usize::from(wrap_angle(from - RADIANT_AZIMUTH).abs() < 1.0);
                    from_south += usize::from(wrap_angle(from - SOUTH_AZIMUTH).abs() < 1.0);
                }
            }
        }
        let share = north_west as f32 / total as f32;
        eprintln!(
            "RADIANT {total} meteors: {north_west} from the north-west ({share:.3}), {from_south} from the south"
        );
        assert!(total > 400, "{total}");
        assert!(share >= 0.85, "{share}");
        assert!(
            from_south * 30 >= total && from_south * 6 <= total,
            "{from_south} of {total}"
        );
    }

    #[test]
    fn a_low_grazer_runs_through_the_clouds_and_lights_them() {
        let terrain = Terrain::new(1);
        let colour = [255.0, 220.0, 170.0];
        for (k, seed) in (1..=8u64).enumerate() {
            let mut shower = Shower::new(seed);
            shower.scheduled = false;
            let now = 40.0 + k as f64 * 13.0;
            assert!(shower.spawn(Kind::LowGrazer, now, None, &terrain, 0.0));
            let event = *shower.events().next().expect("a grazer");
            let at = eye(&TODAY, now, 0.0);
            // Through the cloud layers' heights all the way, and in from a radiant.
            for step in 0..=20 {
                let head = event.head(now + LOW_GRAZER_TIME * f64::from(step) / 20.0);
                assert!((900.0..5300.0).contains(&head.y), "{k}: {} m up", head.y);
            }
            let from = comes_from(&event);
            let off_radiant = wrap_angle(from - RADIANT_AZIMUTH)
                .abs()
                .min(wrap_angle(from - SOUTH_AZIMUTH).abs());
            assert!(off_radiant < RADIANT_JITTER + 0.05, "{k}: from {from}");
            // Mid-run it lights the clouds, brightly, near where it is.
            let mid = now + LOW_GRAZER_TIME / 2.0;
            let lights = shower.cloud_lights(mid, at, colour);
            let light = lights[0].expect("a light mid-run");
            let head = event.head(mid);
            assert!(light.power > 0.7, "{k}: {}", light.power);
            assert!(((head.y - at.y) * 1e-3 - light.at[1]).abs() < 1e-3);
        }
        // A burn-up high in the sky, and an earthgrazer, never light the clouds.
        let mut shower = Shower::new(3);
        shower.scheduled = false;
        assert!(shower.spawn(Kind::BurnUp, 50.0, None, &terrain, 0.0));
        assert!(shower.spawn(Kind::Earthgrazer, 50.0, None, &terrain, 0.0));
        for step in 0..10 {
            let time = 50.0 + f64::from(step) * 0.08;
            let lights = shower.cloud_lights(time, eye(&TODAY, time, 0.0), colour);
            assert!(lights.iter().all(Option::is_none), "{lights:?}");
        }
    }

    /// What [`shallow_run`] saw: the event, each frame's head (azimuth off rest, elevation),
    /// the ripples started (where, when), the most fragments at once, and the eye's look.
    type ShallowRun = (
        Event,
        Vec<(f32, f32)>,
        Vec<(Point, f64)>,
        usize,
        Option<(f32, f32, f64)>,
    );

    /// A skip or breakup spawned at `now` over seed `seed`'s shower, stepped at 30 Hz for
    /// `seconds`: the event, each frame's head (azimuth off rest, elevation, both degrees), and
    /// the ripples started (where, when).
    fn shallow_run(
        kind: Kind,
        seed: u64,
        now: f64,
        seconds: f64,
        terrain: &Terrain,
    ) -> Option<ShallowRun> {
        let mut shower = Shower::new(seed);
        shower.scheduled = false;
        if !shower.spawn(kind, now, None, terrain, 0.0) {
            return None;
        }
        let look = shower.look;
        let event = *shower.events().find(|e| e.kind == kind)?;
        let dt = 1.0 / 30.0;
        let (mut heads, mut ripples, mut most) = (Vec::new(), Vec::new(), 0);
        for i in 0..(seconds * 30.0) as usize {
            let time = now + i as f64 * dt;
            shower.step(time, dt, terrain, 0.0, 0.0);
            let at = eye(&TODAY, time + dt, 0.0);
            if time + dt < event.strike {
                let (az, el) = direction(at, event.head(time + dt));
                heads.push((
                    wrap_angle(az - ship::rest_azimuth(time + dt)).to_degrees(),
                    el.to_degrees(),
                ));
            }
            most = most.max(shower.fragments.iter().count());
            for r in shower.ripples.iter() {
                if !ripples.iter().any(|(p, _): &(Point, f64)| *p == r.at) {
                    ripples.push((r.at, r.time));
                }
            }
        }
        Some((event, heads, ripples, most, look))
    }

    #[test]
    fn a_skip_and_a_breakup_show_in_view_of_the_eye_at_rest_without_turning_it() {
        let terrain = Terrain::new(1);
        for seed in 0..40 {
            let now = 30.0 + seed as f64 * 13.0;
            for kind in [Kind::Skip, Kind::Breakup] {
                let (event, heads, _, _, look) =
                    shallow_run(kind, seed, now, 7.0, &terrain).expect("somewhere to happen");
                assert_eq!(look, None, "{kind:?} seed {seed} turned the eye");
                // Low over the land and the cove in a 70-degree view: in it most of the way,
                // never above its top (29 degrees up at rest).
                let shown = heads
                    .iter()
                    .filter(|(az, el)| az.abs() < 35.0 && (5.0..29.0).contains(el))
                    .count();
                assert!(
                    heads.iter().all(|h| h.1 < 29.0),
                    "{kind:?} seed {seed}: {heads:?}"
                );
                let share = shown as f32 / heads.len() as f32;
                match kind {
                    Kind::Skip => {
                        assert!(share > 0.6, "skip seed {seed}: {share}");
                        // Far off and high: the upper air, 60-110 km.
                        assert!(
                            heads.iter().all(|h| h.1 > 10.0),
                            "skip seed {seed}: {heads:?}"
                        );
                    }
                    _ => {
                        // It breaks in view, 260-360 m up.
                        let at = eye(&TODAY, event.strike, 0.0);
                        let (az, el) = direction(at, event.to);
                        let off = wrap_angle(az - ship::rest_azimuth(event.strike)).to_degrees();
                        assert!(
                            off.abs() < 32.0 && (8.0..25.0).contains(&el.to_degrees()),
                            "breakup seed {seed}: {off} {}",
                            el.to_degrees()
                        );
                        assert!((260.0..=360.0).contains(&event.to.y), "{}", event.to.y);
                        // Its swell, the last second before it breaks, all in view.
                        let last = &heads[heads.len() - 30..];
                        assert!(
                            last.iter()
                                .all(|(az, el)| az.abs() < 35.0 && (5.0..29.0).contains(el)),
                            "breakup seed {seed}: {last:?}"
                        );
                        let _ = share;
                    }
                }
            }
        }
    }

    #[test]
    fn a_breakups_fallers_splash_in_view_on_open_water_clear_of_the_shore_and_the_strikes() {
        let terrain = Terrain::new(1);
        let mut splashes = 0;
        for seed in 0..40 {
            let now = 30.0 + seed as f64 * 13.0;
            let mut shower = Shower::new(seed);
            shower.scheduled = false;
            assert!(shower.spawn(Kind::Breakup, now, None, &terrain, 0.0));
            let strike = shower.events().next().unwrap().strike;
            let dt = 1.0 / 30.0;
            let mut seen: Vec<Ripple> = Vec::new();
            for i in 0..(14.0 * 30.0) as usize {
                let time = now + i as f64 * dt;
                shower.step(time, dt, &terrain, 0.0, 0.0);
                for r in shower.ripples.iter() {
                    if !seen.contains(r) {
                        seen.push(*r);
                    }
                }
                // Its splashes are its own: no ring for the ship and the surf, no strike's
                // splash.
                assert!(shower.rings.iter().all(Option::is_none), "seed {seed}");
                assert!(shower.strikes.iter().all(Option::is_none), "seed {seed}");
            }
            for r in &seen {
                let off_shore = -super::super::world::inland(r.at.x, r.at.z).0;
                assert!(
                    breakup::is_open_water(r.at.x, r.at.z, &terrain) && off_shore >= 150.0,
                    "seed {seed}: {off_shore} m off the shore"
                );
                // Coming down a few seconds after the break, in view.
                let after = r.time - strike;
                assert!((1.5..8.0).contains(&after), "seed {seed}: {after}");
                let (az, _) = direction(eye(&TODAY, r.time, 0.0), r.at);
                let off = wrap_angle(az - ship::rest_azimuth(r.time)).to_degrees();
                assert!(off.abs() < 35.0, "seed {seed}: {off}");
            }
            assert!(seen.len() <= breakup::FALLERS_MOST as usize);
            splashes += seen.len();
        }
        // Most breakups put something in the water.
        assert!(splashes >= 40, "{splashes}");
    }

    #[test]
    fn a_skip_and_a_breakup_repeat_with_their_seed_and_differ_without_it() {
        let terrain = Terrain::new(1);
        let run = |kind, seed| {
            let (event, heads, ripples, most, _) =
                shallow_run(kind, seed, 40.0, 12.0, &terrain).unwrap();
            (event, heads, ripples, most)
        };
        for kind in [Kind::Skip, Kind::Breakup] {
            assert_eq!(run(kind, 5), run(kind, 5), "{kind:?}");
            assert_ne!(run(kind, 5).0, run(kind, 6).0, "{kind:?}");
        }
        assert_ne!(run(Kind::Breakup, 5).2, run(Kind::Breakup, 6).2);
    }

    #[test]
    fn the_shower_brings_a_skip_or_a_breakup_now_and_then_and_leaves_the_rest_as_it_was() {
        let terrain = Terrain::new(1);
        let (mut skips, mut breakups) = (0, 0);
        let minutes = 12.0;
        for seed in 0..12 {
            let mut shower = Shower::new(seed);
            let mut without = Shower::new(seed);
            without.next_shallow = f64::MAX;
            let dt = 1.0 / 20.0;
            for i in 0..(minutes * 60.0 * 20.0) as usize {
                let time = i as f64 * dt;
                shower.step(time, dt, &terrain, 0.0, 0.0);
                without.step(time, dt, &terrain, 0.0, 0.0);
                // Everything else as it would have been: the same notable events, the same
                // looks.
                assert_eq!(shower.picked, without.picked, "seed {seed} at {time}");
                assert_eq!(shower.look, without.look, "seed {seed} at {time}");
            }
            skips += shower.shallow[0];
            breakups += shower.shallow[1];
        }
        // Now and then: one every few minutes, about as many of each.
        let per_minute = f64::from(skips + breakups) / (12.0 * minutes);
        assert!(skips > 5 && breakups > 5, "{skips} {breakups}");
        assert!((0.12..0.5).contains(&per_minute), "{per_minute}");
    }

    #[test]
    fn the_reels_skip_and_breakup_leave_its_other_events_as_they_were() {
        let terrain = Terrain::new(1);
        let mut with = Shower::new(1);
        with.showcase(0.0);
        let mut without = Shower::new(1);
        without.showcase(0.0);
        for slot in &mut without.pending {
            if slot.is_some_and(|(k, _, _)| matches!(k, Kind::Skip | Kind::Breakup)) {
                *slot = None;
            }
        }
        let others = |s: &Shower| -> Vec<Event> {
            s.events()
                .filter(|e| !matches!(e.kind, Kind::Skip | Kind::Breakup))
                .copied()
                .collect()
        };
        let (mut skip, mut breakup) = (false, false);
        let dt = 1.0 / 20.0;
        for i in 0..(130 * 20) {
            let time = i as f64 * dt;
            with.step(time, dt, &terrain, 0.0, 0.0);
            without.step(time, dt, &terrain, 0.0, 0.0);
            let mut a = others(&with);
            let mut b = others(&without);
            a.sort_by(|x, y| x.start.total_cmp(&y.start));
            b.sort_by(|x, y| x.start.total_cmp(&y.start));
            assert_eq!(a, b, "at {time}");
            assert_eq!(with.look, without.look, "at {time}");
            skip |= with.events().any(|e| e.kind == Kind::Skip);
            breakup |= with.events().any(|e| e.kind == Kind::Breakup);
        }
        assert!(skip && breakup);
    }

    /// The darkest a meteor of `kind`, spawned at `now` over seed `seed`'s shower and drawn
    /// every 1/10 s for `seconds` over a plain sky of `sky` (red, green, blue) under `mood`,
    /// leaves any pixel against the same frame drawn by the same shower without it: the most
    /// luma it takes away (0 if it never does), when, and how many pixels it lit at all.
    fn darkest(
        kind: Kind,
        seed: u64,
        now: f64,
        seconds: f64,
        mood: &Mood,
        sky: [u8; 3],
    ) -> (f32, f64, usize) {
        let terrain = Terrain::new(1);
        let mut shower = Shower::new(seed);
        shower.scheduled = false;
        // The same shower without it: its surf and the rest drawn the same.
        let mut without = Shower::new(seed);
        without.scheduled = false;
        // Straight ahead at rest, so it is in view.
        // An airburst takes its distance as given; the rest choose their own for none.
        let place = (kind != Kind::Airburst).then_some((0.0, -1.0));
        shower.inject(kind, place, now + kind.lead());
        // Tall, to the zenith's half-way: a burn-up can be high.
        let (w, h) = (480usize, 480usize);
        let focal = 342.0f32;
        let horizon = 0.9 * h as f32;
        let (mut out, mut out_without) = (Vec::new(), Vec::new());
        let mut pixels = vec![0u8; w * h * 4];
        let mut behind = vec![0u8; w * h * 4];
        let (mut worst, mut when, mut lit) = (0.0f32, 0.0, 0);
        let dt = 1.0 / 10.0;
        let mut time = now - 0.5;
        while time < now + seconds {
            shower.step(time, dt, &terrain, 0.0, 0.0);
            without.step(time, dt, &terrain, 0.0, 0.0);
            time += dt;
            let at = eye(&TODAY, time, 0.0);
            let rest = ship::rest_azimuth(time);
            let (sr, cr) = rest.sin_cos();
            let place = |p: Point| {
                let (dx, dy, dz) = ((p.x - at.x) as f32, p.y - at.y, (p.z - at.z) as f32);
                // Into the view's frame: forward along the rest bearing, right, up.
                let fwd = dx * sr + dz * cr;
                let right = dx * cr - dz * sr;
                (fwd > 1.0).then(|| {
                    (
                        w as f32 / 2.0 + focal * right / fwd,
                        horizon - focal * dy / fwd,
                        fwd,
                    )
                })
            };
            shower.draw_list(time, mood, 0.25, 1.0, &place, &mut out);
            without.draw_list(time, mood, 0.25, 1.0, &place, &mut out_without);
            for (canvas, items) in [(&mut pixels, &out), (&mut behind, &out_without)] {
                for px in canvas.chunks_exact_mut(4) {
                    px.copy_from_slice(&[sky[2], sky[1], sky[0], 255]);
                }
                let mut band = Band {
                    pixels: canvas,
                    width: w,
                    first_row: 0,
                    rows: h,
                };
                draw(items, &mut band, &|_, _, _| true, mood.luma_cap);
            }
            let y = |px: &[u8]| luma([px[2], px[1], px[0]].map(f32::from));
            for (px, under) in pixels.chunks_exact(4).zip(behind.chunks_exact(4)) {
                let (now_y, under_y) = (y(px), y(under));
                if now_y < under_y - worst {
                    (worst, when) = (under_y - now_y, time - now);
                }
                lit += usize::from(now_y > under_y + 0.002);
            }
        }
        (worst, when, lit)
    }

    #[test]
    fn a_meteors_train_never_draws_darker_than_the_sky_behind_it() {
        use super::super::mood::{GLOAMING, NIGHT};
        for (mood, sky) in [(&NIGHT, [30u8, 25, 55]), (&GLOAMING, [120, 105, 170])] {
            for (kind, seconds) in [
                (Kind::Skip, 6.0 + 3.5),
                (Kind::Breakup, 2.6 + 9.0),
                (Kind::BurnUp, 1.5),
                (Kind::Airburst, 1.6 + 2.0),
                // (A low grazer's and a ground strike's approach draw through the same
                // streak as these.)
                (Kind::Earthgrazer, 9.5),
            ] {
                for seed in [1, 4, 9] {
                    let (worst, when, lit) = darkest(kind, seed, 40.0, seconds, mood, sky);
                    // Shown (it lit pixels), and never darker than the sky, at any age.
                    assert!(lit > 40, "{kind:?} seed {seed}: lit {lit}");
                    assert!(
                        worst <= 1.0 / 255.0,
                        "{kind:?} seed {seed} at {when:.2}: {worst}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "probe"]
    fn shallow_probe() {
        let terrain = Terrain::new(1);
        for kind in [Kind::Skip, Kind::Breakup] {
            for seed in 0..12 {
                let now = 30.0 + seed as f64 * 17.0;
                let Some((event, heads, ripples, most, look)) =
                    shallow_run(kind, seed, now, 16.0, &terrain)
                else {
                    eprintln!("SHALLOW {kind:?} seed {seed}: none");
                    continue;
                };
                let (az0, az1) = heads
                    .iter()
                    .fold((f32::MAX, f32::MIN), |a, h| (a.0.min(h.0), a.1.max(h.0)));
                let (el0, el1) = heads
                    .iter()
                    .fold((f32::MAX, f32::MIN), |a, h| (a.0.min(h.1), a.1.max(h.1)));
                let lands: Vec<String> = ripples
                    .iter()
                    .map(|(p, t)| {
                        format!(
                            "{:.1}s@{:.0}m",
                            t - event.strike,
                            super::super::world::inland(p.x, p.z).0
                        )
                    })
                    .collect();
                eprintln!(
                    "SHALLOW {kind:?} seed {seed}: az {az0:.0}..{az1:.0} el {el0:.1}..{el1:.1} burst y {:.0} frags {most} ripples {lands:?} look {look:?}",
                    event.to.y
                );
            }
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
