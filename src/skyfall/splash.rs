//! An ocean strike's splash, as a particle system on physical lines. The impact throws up an
//! inclined crown sheet, leaning downrange for the shallow entry; the sheet thins as it
//! stretches and tears into ligaments and drops. The cavity's collapse sends up a Worthington
//! jet that breaks into drops too. Every drop flies ballistically under quadratic drag, so fine
//! spray stalls and drifts on the wind while blobs carry far: whether any reach the ship
//! depends only on how close and how big the strike was. Steam rises, spreads and cools; a
//! whitewater patch marks ground zero. All in fixed pools, made once.

use super::{
    meteors::{Draw, Point},
    noise::Rng,
    world::TODAY,
};

pub const MAX_DROPS: usize = 2560;
pub const MAX_PUFFS: usize = 48;
pub const MAX_SHEETS: usize = 2;
/// Sheet nodes round the crown's rim, and rows of them launched one after another.
pub const RIM: usize = 40;
pub const ROWS: usize = 7;
const MAX_SPLATS: usize = 8;

const GRAVITY: f32 = 9.8;
/// Quadratic drag on a drop of radius r metres: k |v| v / r, with k = 3 ρ_air C_d / (8 ρ_water)
/// for a sphere. A 1 cm drop falls at about 20 m/s at most, a 30 cm blob at about 110 m/s.
const DRAG: f32 = 2.25e-4;
/// Drop radii in metres: a power law from fine spray to blobs, most of them small.
const DROP_RADIUS: (f32, f32) = (0.003, 0.6);
const DROP_SKEW: f32 = 2.5;
/// The crown: rim radius at size 1 (m), rows launched `ROW_GAP` seconds apart, launch speed at
/// size 1 (m/s), angle over the sea, and how much faster it throws downrange than up.
const RIM_RADIUS: f32 = 12.0;
const ROW_GAP: f32 = 0.15;
const CROWN_SPEED: f32 = 44.0;
const CROWN_ANGLE: f32 = 62.0 * std::f32::consts::PI / 180.0;
const CROWN_BIAS: f32 = 0.6;
/// A sheet link tears into a ligament and drops past this stretch of its first length.
const BREAK_STRETCH: f32 = 2.5;
/// A ligament holds together this long, then pinches into drops (s).
const LIGAMENT_LIFE: f32 = 0.5;
/// The Worthington jet: when it rises (s after the strike), its tip's speed at size 1 (m/s),
/// and drops a second at size 1.
const JET: (f32, f32) = (1.6, 3.2);
const JET_SPEED: f32 = 55.0;
const JET_RATE: f32 = 320.0;
/// Drops a torn sheet link sprays, besides its ligament.
const DROPS_PER_TEAR: usize = 10;
/// Steam: puffs at the strike, the rest over the next seconds; growth (m/s) and life (s).
const STEAM_BURST: usize = 24;
const STEAM_RATE: f32 = 8.0;
const STEAM_GROWTH: f32 = 4.0;
const STEAM_LIFE: (f32, f32) = (8.0, 14.0);
/// The ship's volume round the eye: horizontal reach and top, metres over the sea.
pub const SHIP_REACH: f32 = 30.0;
const SHIP_TOP: f32 = 50.0;
/// A drop on the eye's glass: rises over `SPLAT_RISE` and is gone after `SPLAT_LIFE` (s).
const SPLAT_RISE: f32 = 0.05;
const SPLAT_LIFE: f32 = 0.3;
const WHITEWATER_LIFE: f32 = 20.0;
const FOAM_LIFE: f32 = 0.5;
/// The canvas focal length at 1080p, for sizing things by their distance.
const FOCAL_1080: f32 = 1371.0;
/// A sheet is retired this long after its strike (s).
const SHEET_LIFE: f32 = 24.0;
/// Drops a slam of strength 1 throws from the bow.
const BOW_SPRAY: f32 = 160.0;
/// Drop squares by size class (small to big), foam flecks and glass splats are this
/// opaque: the big blocks the least, so spray reads as grey water, not white blobs.
const BLOCK_ALPHA: [f32; 3] = [0.55, 0.42, 0.32];
const FOAM_ALPHA: f32 = 0.45;
const SPLAT_ALPHA: f32 = 0.2;
/// A breaker on the shore: spray up a cliff this many times the wave's height (m), drops per
/// metre of wave and at most, spread this far along the shore either side (m). Seen from the
/// cove, a kilometre or more off, a cliff's splash-up must stand tens of metres, and mist
/// (`BREAKER_MIST` puffs of `MIST_SIZE`) drifts up off it.
const SPLASH_UP: f32 = 30.0;
const BREAKER_DROPS: f32 = 120.0;
const BREAKER_MOST: usize = 360;
const BREAKER_SPREAD: f32 = 45.0;
const BREAKER_MIST: usize = 1;
/// A king wave's break, drawn to read from across the cove, a kilometre or more off: at most
/// `MAX_KING_BREAKS` at once, each `KING_LIFE` seconds. Its drops (`KING_DROPS`, at least
/// `KING_DROP_LEAST` m across: clumps of spray) rise up to `KING_RISE` m, as storm spray does
/// at cliffs; its mass is a column of `KING_PLUME` large soft grey puffs, one above another,
/// that surges up in a moment, hangs, then sinks and drifts off as mist; on a cliff a sheet of white water runs up the face for `KING_SHEET.0` s and falls
/// back by `.1`, `KING_SHEET_HALF` m either side along the shore; and `KING_MIST` puffs of
/// darker grey mist drift off downwind.
pub const MAX_KING_BREAKS: usize = 6;
const KING_LIFE: f32 = 11.0;
const KING_DROPS: usize = 12;
const KING_DROP_LEAST: f32 = 0.9;
const KING_RISE: f32 = 190.0;
const KING_PLUME: usize = 5;
const KING_PLUME_ALPHA: f32 = 0.42;
/// The column's moment of impact: it surges up with this time constant (s: about 85% of its
/// height in two of them), hangs until `KING_HANG`, then sinks, widens and drifts off over
/// `KING_COLLAPSE` seconds; each of its puffs is `KING_COLUMN` of its height across.
const KING_SURGE: f32 = 0.3;
const KING_HANG: f32 = 1.5;
const KING_COLLAPSE: f32 = 6.0;
const KING_COLUMN: f32 = 0.3;
const KING_SHEET: (f32, f32) = (1.4, 4.0);
const KING_SHEET_HALF: f32 = 55.0;
const KING_SHEET_ALPHA: f32 = 0.18;
/// The white water runs up the face in this many broad tongues, overlapping.
const KING_TONGUES: usize = 3;
const KING_MIST: usize = 1;
const KING_MIST_ALPHA: f32 = 0.14;
/// The most a puff of the break spans on screen (half-resolution px at scale 1).
const KING_PUFF_MOST: f32 = 90.0;
const MIST_SIZE: f32 = 2.2;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Bit {
    #[default]
    Dead,
    Drop,
    /// A thread of torn sheet, drawn as a short line, about to pinch into drops.
    Ligament,
    /// A spark of foam where a drop fell back.
    Foam,
}

#[derive(Clone, Copy, Debug, Default)]
struct Drop {
    bit: Bit,
    pos: Point,
    vel: [f32; 3],
    /// Radius, metres.
    r: f32,
    age: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Puff {
    alive: bool,
    pos: Point,
    vel: [f32; 3],
    radius: f32,
    age: f32,
    life: f32,
}

/// A king wave's break on the shore: where, the way out to sea, the wave's height there, how
/// much a cliff, how high its spray rises, how long since it broke, and the wind its mist
/// drifts on.
#[derive(Clone, Copy, Debug, Default)]
struct KingBreak {
    alive: bool,
    at: Point,
    seaward: [f32; 2],
    cliff: f32,
    rise: f32,
    age: f32,
    wind: [f32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
struct Splat {
    alive: bool,
    /// From the eye, towards where the drop came from.
    dir: [f32; 3],
    age: f32,
    size: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Node {
    alive: bool,
    pos: Point,
    vel: [f32; 3],
    /// Whether the sheet still joins this node to the next round the rim.
    linked: bool,
    /// The link's first length, and the length it tears at.
    rest: f32,
    limit: f32,
}

#[derive(Clone, Copy, Debug)]
struct Sheet {
    active: bool,
    origin: Point,
    time: f64,
    size: f32,
    /// The meteor's travel over the sea, a unit vector east and north.
    down: [f32; 2],
    nodes: [[Node; RIM]; ROWS],
    launched: usize,
    /// Fractional jet drops and steam puffs owed.
    jet_owed: f32,
    steam_owed: f32,
    steam_made: usize,
}

impl Default for Sheet {
    fn default() -> Self {
        Self {
            active: false,
            origin: Point::default(),
            time: 0.0,
            size: 0.0,
            down: [0.0, 1.0],
            nodes: [[Node::default(); RIM]; ROWS],
            launched: 0,
            jet_owed: 0.0,
            steam_owed: 0.0,
            steam_made: 0,
        }
    }
}

/// Every splash under way, in fixed pools.
pub struct Splashes {
    rng: Rng,
    drops: Vec<Drop>,
    cursor: usize,
    puffs: [Puff; MAX_PUFFS],
    sheets: Vec<Sheet>,
    splats: [Splat; MAX_SPLATS],
    /// The eye, as of the last step.
    eye: Point,
    /// Drops that have reached the ship's volume, ever.
    pub reached: u32,
    /// Whether drop squares and glass splats are drawn: off, to measure what they show.
    pub blocks_drawn: bool,
    /// The wind over the sea, m/s east, up and north: spray and steam drift on it.
    pub wind: [f32; 3],
    /// Adaptive quality's asks of a king wave's breaks yet to come: at most this many at
    /// once (those standing live out their lives), and half the spray.
    pub king_most: usize,
    pub king_drops_half: bool,
    /// King waves' breaks on the shore, under way.
    kings: [KingBreak; MAX_KING_BREAKS],
}

/// The colours a splash draws in, as sRGB values.
pub struct Palette {
    pub water: [f32; 3],
    pub foam: [f32; 3],
    /// Drop squares and glass splats: a grey tinted by the mood, darker than the water's lines.
    pub block: [f32; 3],
    pub steam_warm: [f32; 3],
    pub steam_cool: [f32; 3],
    /// A king wave's plume and white water: the foam's grey, held under the mood's cap.
    pub king: [f32; 3],
}

fn sub(a: Point, b: Point) -> [f32; 3] {
    [(a.x - b.x) as f32, a.y - b.y, (a.z - b.z) as f32]
}

fn norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// A drop radius from the power law, `skew` above one favouring small drops, scaled by `size`.
fn radius(rng: &mut Rng, skew: f32, size: f32) -> f32 {
    let u = rng.unit();
    let ln = (DROP_RADIUS.1 / DROP_RADIUS.0).ln();
    DROP_RADIUS.0 * (u.powf(skew) * ln).exp() * size.max(0.3)
}

/// Puts a drop in the next free slot, if any.
fn emit(drops: &mut [Drop], cursor: &mut usize, drop: Drop) {
    for _ in 0..drops.len() {
        let i = *cursor;
        *cursor = (*cursor + 1) % drops.len();
        if drops[i].bit == Bit::Dead {
            drops[i] = drop;
            return;
        }
    }
}

impl Splashes {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed ^ 0x5350_4c41),
            drops: vec![Drop::default(); MAX_DROPS],
            cursor: 0,
            puffs: [Puff::default(); MAX_PUFFS],
            sheets: vec![Sheet::default(); MAX_SHEETS],
            splats: [Splat::default(); MAX_SPLATS],
            eye: Point::default(),
            reached: 0,
            blocks_drawn: true,
            wind: TODAY.wind,
            kings: [KingBreak::default(); MAX_KING_BREAKS],
            king_most: MAX_KING_BREAKS,
            king_drops_half: false,
        }
    }

    /// The eye, as of the last step.
    pub fn eye(&self) -> Point {
        self.eye
    }

    /// Live drops, ligaments and foam: for tests and the budget.
    pub fn live(&self) -> usize {
        self.drops.iter().filter(|d| d.bit != Bit::Dead).count()
    }

    /// The highest live drop over the sea (m): for tests.
    #[cfg(test)]
    pub fn highest(&self) -> f32 {
        self.drops
            .iter()
            .filter(|d| d.bit != Bit::Dead)
            .map(|d| d.pos.y)
            .fold(0.0, f32::max)
    }

    /// A strike at `origin`, `now`: `size` about 0.5 to 1, `down` the meteor's travel over the
    /// sea as a unit vector east and north.
    pub fn start(&mut self, origin: Point, now: f64, size: f32, down: [f32; 2]) {
        let slot = self
            .sheets
            .iter()
            .position(|s| !s.active)
            .unwrap_or_else(|| {
                (0..MAX_SHEETS)
                    .min_by(|&a, &b| self.sheets[a].time.total_cmp(&self.sheets[b].time))
                    .unwrap_or(0)
            });
        self.sheets[slot] = Sheet {
            active: true,
            origin,
            time: now,
            size,
            down,
            ..Sheet::default()
        };
        // Flash steam: a burst of puffs off the hot water.
        for _ in 0..STEAM_BURST {
            self.puff(origin, size);
        }
    }

    /// The bow slamming into the sea at `origin`: a wide sheet of spray thrown up and out to
    /// either side, carried forward at the ship's speed along `forward` (a unit vector east and
    /// north), more for a harder slam; a hard one throws drops on the eye's glass too.
    pub fn bow_spray(&mut self, origin: Point, forward: [f32; 2], strength: f32, speed: f32) {
        let Self {
            rng,
            drops,
            cursor,
            splats,
            eye,
            ..
        } = self;
        let side = [forward[1], -forward[0]];
        let count = (BOW_SPRAY * strength) as usize;
        for _ in 0..count {
            let out = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
            let along = rng.range(-6.0, 6.0);
            let sideways = out * rng.range(3.0, 11.0) * strength.sqrt();
            let up = rng.range(5.0, 15.0) * strength.sqrt();
            emit(
                drops,
                cursor,
                Drop {
                    bit: if rng.unit() < 0.2 {
                        Bit::Ligament
                    } else {
                        Bit::Drop
                    },
                    pos: origin.offset([
                        forward[0] * along + side[0] * out * 6.0,
                        0.5,
                        forward[1] * along + side[1] * out * 6.0,
                    ]),
                    vel: [
                        forward[0] * speed + side[0] * sideways,
                        up,
                        forward[1] * speed + side[1] * sideways,
                    ],
                    r: radius(rng, DROP_SKEW, 0.5 * strength),
                    age: 0.0,
                },
            );
        }
        if strength > 1.0 {
            let to = sub(origin, *eye);
            let n = norm(to).max(1.0);
            for s in splats.iter_mut().filter(|s| !s.alive).take(2) {
                *s = Splat {
                    alive: true,
                    dir: [
                        to[0] / n + rng.range(-0.15, 0.15),
                        to[1] / n + rng.range(0.0, 0.2),
                        to[2] / n + rng.range(-0.15, 0.15),
                    ],
                    age: 0.0,
                    size: rng.range(0.6, 1.2),
                };
            }
        }
    }

    /// A ring breaking on the shore at `point`, `height` metres high there: a cliff throws a
    /// sheet of spray up its face and back out to sea along `seaward` (a unit vector east and
    /// north), a beach a low run-up of foam and spray.
    pub fn breaker(&mut self, point: Point, seaward: [f32; 2], height: f32, cliff: f32) {
        let count = ((BREAKER_DROPS * height) as usize).min(BREAKER_MOST);
        self.breaker_with(
            point,
            seaward,
            height,
            cliff,
            count,
            f32::INFINITY,
            0.0,
            true,
        );
    }

    /// Whether any of a king wave's breaks stand now.
    pub fn kings_standing(&self) -> bool {
        self.kings.iter().any(|k| k.alive)
    }

    /// A king wave breaking on the shore: as [`Splashes::breaker`], with fewer drops a
    /// break (a whole coast breaks within seconds) and the spray's rise held to a cliff's
    /// worth.
    pub fn king_breaker(&mut self, point: Point, seaward: [f32; 2], height: f32, cliff: f32) {
        self.breaker_with(
            point,
            seaward,
            height,
            cliff,
            if self.king_drops_half {
                KING_DROPS / 2
            } else {
                KING_DROPS
            },
            KING_RISE,
            KING_DROP_LEAST,
            false,
        );
        let most = self.king_most.min(MAX_KING_BREAKS);
        let slot = (0..most)
            .find(|&i| !self.kings[i].alive)
            .unwrap_or_else(|| {
                // The oldest makes way.
                (0..most)
                    .max_by(|&a, &b| self.kings[a].age.total_cmp(&self.kings[b].age))
                    .unwrap_or(0)
            });
        self.kings[slot] = KingBreak {
            alive: true,
            at: point,
            seaward,
            cliff,
            rise: (SPLASH_UP * height * (0.25 + 0.75 * cliff)).min(KING_RISE),
            age: 0.0,
            wind: self.wind,
        };
    }

    #[allow(clippy::too_many_arguments)]
    fn breaker_with(
        &mut self,
        point: Point,
        seaward: [f32; 2],
        height: f32,
        cliff: f32,
        count: usize,
        rise_most: f32,
        r_least: f32,
        steam: bool,
    ) {
        let Self {
            rng, drops, cursor, ..
        } = self;
        let along = [seaward[1], -seaward[0]];
        // Up to the height a splash-up of this wave would reach against a cliff.
        let rise = (SPLASH_UP * height * (0.25 + 0.75 * cliff)).min(rise_most);
        let up = (2.0 * GRAVITY * rise).sqrt();
        for _ in 0..count {
            let spread = rng.range(-BREAKER_SPREAD, BREAKER_SPREAD);
            let out = rng.range(1.0, 7.0) * (1.0 - 0.5 * cliff);
            emit(
                drops,
                cursor,
                Drop {
                    bit: if rng.unit() < 0.25 {
                        Bit::Ligament
                    } else {
                        Bit::Drop
                    },
                    pos: point.offset([along[0] * spread, 0.5, along[1] * spread]),
                    vel: [
                        seaward[0] * out + along[0] * rng.range(-2.0, 2.0),
                        up * rng.range(0.5, 1.0),
                        seaward[1] * out + along[1] * rng.range(-2.0, 2.0),
                    ],
                    r: radius(rng, DROP_SKEW, height.min(2.0)).max(r_least),
                    age: 0.0,
                },
            );
        }
        // Mist off a cliff, from half way up the spray (a king wave's break makes its own).
        if steam && cliff >= 0.5 {
            for _ in 0..BREAKER_MIST {
                let size = MIST_SIZE * height.min(2.0) / 2.0;
                self.puff(point.offset([0.0, 0.5 * rise, 0.0]), size);
            }
        }
    }

    /// Draws one king wave's break: see [`KingBreak`].
    fn draw_king(
        &self,
        k: &KingBreak,
        colours: &Palette,
        scale: f32,
        place: &impl Fn(Point) -> Option<(f32, f32, f32)>,
        out: &mut Vec<Draw>,
        push: &impl Fn(&mut Vec<Draw>, Draw),
    ) {
        let t = k.age;
        let along = [k.seaward[1], -k.seaward[0]];
        // In over a fraction of a second, out over its last four.
        let fade = (t / 0.4).min(1.0) * ((KING_LIFE - t) / 4.0).clamp(0.0, 1.0);
        // A soft grey disc of world radius `r` at `centre`, its size on screen held.
        let disc = |out: &mut Vec<Draw>, centre: Point, r: f32, colour: [f32; 3], alpha: f32| {
            let (Some(c), Some(top)) = (place(centre), place(centre.offset([0.0, r, 0.0]))) else {
                return;
            };
            let radius = (c.1 - top.1).abs().min(KING_PUFF_MOST * scale);
            if radius >= 1.0 && alpha > 0.002 {
                push(
                    out,
                    Draw::Puff {
                        x: c.0,
                        y: c.1,
                        radius,
                        colour,
                        alpha,
                        depth: c.2,
                    },
                );
            }
        };
        // The column: a few large soft puffs, one above another up the face, surging up in a
        // moment, hanging, then sinking, widening and drifting downwind as they thin to mist.
        let Column {
            surge,
            sink,
            top,
            drift,
        } = column(k.rise, t);
        let plume = colours.king.map(|c| c * 0.85);
        for j in 0..KING_PLUME {
            let f = (j as f32 + 0.5) / KING_PLUME as f32;
            let sway = 12.0 * (j as f32 * 2.3 + (k.at.x * 0.01) as f32).sin();
            let out_to_sea = 8.0 + 14.0 * f;
            let centre = k.at.offset([
                k.seaward[0] * out_to_sea + along[0] * sway + k.wind[0] * drift,
                top * f,
                k.seaward[1] * out_to_sea + along[1] * sway + k.wind[2] * drift,
            ]);
            let r = KING_COLUMN * k.rise * (0.55 + 0.45 * surge) * (1.0 + 0.6 * sink);
            disc(
                out,
                centre,
                r,
                plume,
                KING_PLUME_ALPHA * fade * (1.0 - 0.6 * sink) * (1.0 - 0.25 * f),
            );
        }
        // White water up a cliff's face, and back down.
        if k.cliff >= 0.5 {
            let up = if t < KING_SHEET.0 {
                t / KING_SHEET.0
            } else {
                1.0 - (t - KING_SHEET.0) / (KING_SHEET.1 - KING_SHEET.0)
            };
            let height = 0.45 * k.rise * ease(up);
            if height > 1.0 {
                let alpha = KING_SHEET_ALPHA * (up * 3.0).clamp(0.0, 1.0);
                let at = |side: f32, y: f32| {
                    place(k.at.offset([
                        along[0] * side * KING_SHEET_HALF,
                        y,
                        along[1] * side * KING_SHEET_HALF,
                    ]))
                };
                // Tongues of white water up the face, each its own height, tips pointed.
                for i in 0..KING_TONGUES {
                    // Each spans most of the stretch, centred along it, so they overlap.
                    let centre = -0.6 + 1.2 * i as f32 / (KING_TONGUES - 1) as f32;
                    let (x0, x1) = ((centre - 0.6).max(-1.0), (centre + 0.6).min(1.0));
                    let jitter = |salt: f32| {
                        let v = ((k.at.x * 0.37 + k.at.z * 0.11) as f32 + i as f32 * 1.7 + salt)
                            .sin()
                            * 43_758.5;
                        v - v.floor()
                    };
                    let tip = (x0 + x1) * 0.5 + (jitter(0.5) - 0.5) * (x1 - x0);
                    let reach = height * (0.4 + 0.6 * jitter(2.1));
                    if let (Some(a), Some(b), Some(c)) = (at(x0, 0.5), at(x1, 0.5), at(tip, reach))
                    {
                        push(
                            out,
                            Draw::Tri {
                                points: [(a.0, a.1), (b.0, b.1), (c.0, c.1)],
                                colour: colours.king,
                                alpha,
                                depth: (a.2 + b.2 + c.2) / 3.0,
                            },
                        );
                    }
                }
            }
        }
        // Mist: darker grey, off the plume's lower part, drifting downwind and spreading.
        if t > 1.0 {
            let m = t - 1.0;
            let mist = colours.steam_cool.map(|c| c * 0.85);
            for i in 0..KING_MIST {
                let side = (i as f32 - 0.5) * 40.0;
                let centre = k.at.offset([
                    k.wind[0] * m + along[0] * side,
                    0.3 * k.rise + 3.0 * m,
                    k.wind[2] * m + along[1] * side,
                ]);
                let alpha = KING_MIST_ALPHA * (m / 1.5).min(1.0) * fade;
                disc(out, centre, 20.0 + 5.0 * m, mist, alpha);
            }
        }
    }

    fn puff(&mut self, origin: Point, size: f32) {
        let rng = &mut self.rng;
        let Some(p) = self.puffs.iter_mut().find(|p| !p.alive) else {
            return;
        };
        *p = Puff {
            alive: true,
            pos: origin.offset([
                rng.range(-10.0, 10.0) * size,
                rng.range(4.0, 20.0) * size,
                rng.range(-10.0, 10.0) * size,
            ]),
            vel: [
                rng.range(-6.0, 6.0),
                rng.range(8.0, 22.0) * size,
                rng.range(-6.0, 6.0),
            ],
            radius: rng.range(8.0, 14.0) * size,
            age: 0.0,
            life: rng.range(STEAM_LIFE.0, STEAM_LIFE.1),
        };
    }

    /// Advances every splash from `now` by `dt`, with the eye at `eye`.
    pub fn step(&mut self, now: f64, dt: f32, eye: Point) {
        self.eye = eye;
        for s in 0..MAX_SHEETS {
            if self.sheets[s].active {
                self.step_sheet(s, now, dt);
            }
        }
        self.move_drops(dt, eye);
        for k in self.kings.iter_mut().filter(|k| k.alive) {
            k.age += dt;
            k.alive = k.age < KING_LIFE;
        }
        let wind = self.wind;
        for p in &mut self.puffs {
            if !p.alive {
                continue;
            }
            p.age += dt;
            if p.age >= p.life {
                p.alive = false;
                continue;
            }
            // Buoyant while hot, then carried by the wind as it spreads.
            p.vel[1] += 3.0 * (1.0 - p.age / p.life) * dt;
            for (v, w) in p.vel.iter_mut().zip(wind) {
                *v += (w - *v) * 0.4 * dt;
            }
            p.radius += STEAM_GROWTH * dt;
            p.pos = p.pos.offset(p.vel.map(|v| v * dt));
        }
        for s in &mut self.splats {
            if s.alive {
                s.age += dt;
                s.alive = s.age < SPLAT_LIFE;
            }
        }
    }

    fn step_sheet(&mut self, s: usize, now: f64, dt: f32) {
        let Self {
            rng,
            drops,
            cursor,
            sheets,
            ..
        } = self;
        let sheet = &mut sheets[s];
        let age = (now - sheet.time) as f32;
        if age > SHEET_LIFE {
            sheet.active = false;
            return;
        }
        let size = sheet.size;
        // Launch the crown's rows as their time comes.
        while sheet.launched < ROWS && age >= sheet.launched as f32 * ROW_GAP {
            let j = sheet.launched;
            let radius = RIM_RADIUS * size;
            let chord = 2.0 * radius * (std::f32::consts::PI / RIM as f32).sin();
            let angle = CROWN_ANGLE - 0.04 * j as f32;
            let (sin_up, cos_up) = angle.sin_cos();
            for i in 0..RIM {
                let (st, ct) = (i as f32 * std::f32::consts::TAU / RIM as f32).sin_cos();
                let downrange = st * sheet.down[0] + ct * sheet.down[1];
                let speed = CROWN_SPEED
                    * size
                    * (1.0 - 0.1 * j as f32)
                    * (1.0 + CROWN_BIAS * downrange)
                    * rng.range(0.92, 1.08);
                sheet.nodes[j][i] = Node {
                    alive: true,
                    pos: sheet.origin.offset([st * radius, 0.5, ct * radius]),
                    vel: [st * cos_up * speed, sin_up * speed, ct * cos_up * speed],
                    linked: true,
                    rest: chord,
                    limit: chord * BREAK_STRETCH * rng.range(0.7, 1.3),
                };
            }
            sheet.launched += 1;
        }
        // The jet, as the cavity collapses: fastest first, so its tip leads.
        if (JET.0..JET.1).contains(&age) {
            sheet.jet_owed += JET_RATE * size * dt;
            let through = (age - JET.0) / (JET.1 - JET.0);
            while sheet.jet_owed >= 1.0 {
                sheet.jet_owed -= 1.0;
                let speed = JET_SPEED * size * (1.0 - 0.5 * through) * rng.range(0.7, 1.0);
                let r = radius(rng, 1.6, size);
                emit(
                    drops,
                    cursor,
                    Drop {
                        bit: if rng.unit() < 0.4 {
                            Bit::Ligament
                        } else {
                            Bit::Drop
                        },
                        pos: sheet.origin.offset([
                            rng.range(-3.0, 3.0) * size,
                            0.0,
                            rng.range(-3.0, 3.0) * size,
                        ]),
                        vel: [rng.range(-4.0, 4.0), speed, rng.range(-4.0, 4.0)],
                        r,
                        age: 0.0,
                    },
                );
            }
        }
        // Nodes fly as big slabs of water, with little drag.
        for row in sheet.nodes.iter_mut().take(sheet.launched) {
            for node in row.iter_mut().filter(|n| n.alive) {
                let speed = norm(node.vel);
                let k = DRAG * speed;
                node.vel = node.vel.map(|v| v / (1.0 + k * dt));
                node.vel[1] -= GRAVITY * dt;
                node.pos = node.pos.offset(node.vel.map(|v| v * dt));
                if node.pos.y < 0.0 && node.vel[1] < 0.0 {
                    node.alive = false;
                    emit(
                        drops,
                        cursor,
                        Drop {
                            bit: Bit::Foam,
                            pos: Point { y: 0.0, ..node.pos },
                            ..Drop::default()
                        },
                    );
                    // A slab falling back throws up a little spray of its own.
                    for _ in 0..3 {
                        emit(
                            drops,
                            cursor,
                            Drop {
                                bit: Bit::Drop,
                                pos: Point { y: 0.1, ..node.pos },
                                vel: [
                                    rng.range(-4.0, 4.0),
                                    rng.range(3.0, 9.0),
                                    rng.range(-4.0, 4.0),
                                ],
                                r: radius(rng, DROP_SKEW, 0.3),
                                age: 0.0,
                            },
                        );
                    }
                }
            }
            // Stretched links tear: a ligament and a spray of drops along them.
            for i in 0..RIM {
                let next = (i + 1) % RIM;
                let (a, b) = (row[i], row[next]);
                if !a.alive || !a.linked {
                    continue;
                }
                let length = norm(sub(b.pos, a.pos));
                if !b.alive || length <= a.limit {
                    if !b.alive {
                        row[i].linked = false;
                    }
                    continue;
                }
                row[i].linked = false;
                let mid = a.pos.lerp(b.pos, 0.5);
                let vel: [f32; 3] = std::array::from_fn(|c| (a.vel[c] + b.vel[c]) * 0.5);
                emit(
                    drops,
                    cursor,
                    Drop {
                        bit: Bit::Ligament,
                        pos: mid,
                        vel,
                        r: 0.12 * size,
                        age: 0.0,
                    },
                );
                for _ in 0..DROPS_PER_TEAR {
                    let t = rng.unit();
                    emit(
                        drops,
                        cursor,
                        Drop {
                            bit: Bit::Drop,
                            pos: a.pos.lerp(b.pos, t),
                            vel: std::array::from_fn(|c| {
                                a.vel[c] + (b.vel[c] - a.vel[c]) * t + rng.range(-3.0, 3.0)
                            }),
                            r: radius(rng, DROP_SKEW, size),
                            age: 0.0,
                        },
                    );
                }
            }
            // A node with no sheet either side is a blob now.
            for i in 0..RIM {
                let prev = (i + RIM - 1) % RIM;
                let node = row[i];
                if node.alive && !node.linked && !row[prev].linked {
                    row[i].alive = false;
                    emit(
                        drops,
                        cursor,
                        Drop {
                            bit: Bit::Drop,
                            pos: node.pos,
                            vel: node.vel,
                            r: rng.range(0.15, 0.5) * size,
                            age: 0.0,
                        },
                    );
                }
            }
        }
        // Steam keeps coming off the hot water for a few seconds.
        if age < 3.0 && sheet.steam_made < MAX_PUFFS - STEAM_BURST {
            sheet.steam_owed += STEAM_RATE * dt;
        }
        let origin = sheet.origin;
        let mut owed = 0;
        while sheet.steam_owed >= 1.0 {
            sheet.steam_owed -= 1.0;
            sheet.steam_made += 1;
            owed += 1;
        }
        for _ in 0..owed {
            self.puff(origin, size);
        }
    }

    fn move_drops(&mut self, dt: f32, eye: Point) {
        let wind = self.wind;
        let Self {
            drops,
            splats,
            reached,
            rng,
            ..
        } = self;
        for drop in drops.iter_mut() {
            match drop.bit {
                Bit::Dead => continue,
                Bit::Foam => {
                    drop.age += dt;
                    if drop.age >= FOAM_LIFE {
                        drop.bit = Bit::Dead;
                    }
                    continue;
                }
                Bit::Ligament | Bit::Drop => {}
            }
            drop.age += dt;
            if drop.bit == Bit::Ligament && drop.age >= LIGAMENT_LIFE {
                drop.bit = Bit::Drop;
                drop.r = radius(rng, 1.5, drop.r / 0.12);
            }
            // Drag on the air's motion past the drop, implicit so fine spray stays stable.
            let rel = [drop.vel[0] - wind[0], drop.vel[1], drop.vel[2] - wind[2]];
            let k = DRAG * norm(rel) / drop.r.max(1e-3);
            drop.vel = std::array::from_fn(|c| wind[c] + rel[c] / (1.0 + k * dt));
            drop.vel[1] -= GRAVITY * dt;
            drop.pos = drop.pos.offset(drop.vel.map(|v| v * dt));
            let off = sub(drop.pos, eye);
            if (off[0] * off[0] + off[2] * off[2]).sqrt() < SHIP_REACH
                && drop.pos.y < SHIP_TOP
                && drop.pos.y > -1.0
            {
                // It reaches the ship: on the eye's glass, seen from where it came.
                *reached += 1;
                drop.bit = Bit::Dead;
                if drop.r > 0.01
                    && let Some(s) = splats.iter_mut().find(|s| !s.alive)
                {
                    let speed = norm(drop.vel).max(1e-3);
                    *s = Splat {
                        alive: true,
                        dir: drop.vel.map(|v| -v / speed),
                        age: 0.0,
                        size: (drop.r / 0.2).clamp(0.4, 1.5),
                    };
                }
                continue;
            }
            if drop.pos.y < 0.0 && drop.vel[1] < 0.0 {
                // Back in the sea: a bigger drop leaves a fleck of foam.
                if drop.r > 0.02 {
                    *drop = Drop {
                        bit: Bit::Foam,
                        pos: Point { y: 0.0, ..drop.pos },
                        ..Drop::default()
                    };
                } else {
                    drop.bit = Bit::Dead;
                }
            }
        }
    }

    /// Adds this frame's splash items to `out` through `push`, placed by `place`.
    pub fn draw_list(
        &self,
        time: f64,
        colours: &Palette,
        scale: f32,
        place: &impl Fn(Point) -> Option<(f32, f32, f32)>,
        out: &mut Vec<Draw>,
        push: &impl Fn(&mut Vec<Draw>, Draw),
    ) {
        let focal = FOCAL_1080 * scale;
        for sheet in self.sheets.iter().filter(|s| s.active) {
            let age = (time - sheet.time) as f32;
            // Whitewater at ground zero, spreading then fading.
            if age < WHITEWATER_LIFE
                && let Some(c) = place(sheet.origin)
            {
                let fade = 1.0 - age / WHITEWATER_LIFE;
                let alpha = 0.16 * fade * fade * (age / 0.5).min(1.0);
                let reach = 34.0 * sheet.size * (age / 3.0).min(1.0) + 4.0;
                let rim = |k: usize| {
                    let theta = k as f32 * std::f32::consts::TAU / 16.0;
                    let (s, co) = theta.sin_cos();
                    let r = reach * (1.0 + 0.22 * (3.0 * theta + sheet.time as f32).sin());
                    place(sheet.origin.offset([s * r, 0.0, co * r]))
                };
                let mut last = rim(0);
                for k in 1..=16 {
                    let next = rim(k);
                    if let (Some(a), Some(b)) = (last, next) {
                        push(
                            out,
                            Draw::Tri {
                                points: [(c.0, c.1), (a.0, a.1), (b.0, b.1)],
                                colour: colours.foam,
                                alpha,
                                depth: c.2,
                            },
                        );
                    }
                    last = next;
                }
            }
            // The crown sheet: translucent quads between rows, lines along the rim.
            let mut placed = [[None; RIM]; ROWS];
            for (j, row) in sheet.nodes.iter().enumerate().take(sheet.launched) {
                for (i, node) in row.iter().enumerate() {
                    if node.alive {
                        placed[j][i] = place(node.pos);
                    }
                }
            }
            for j in 0..sheet.launched {
                for i in 0..RIM {
                    let next = (i + 1) % RIM;
                    let node = sheet.nodes[j][i];
                    if !node.alive || !node.linked {
                        continue;
                    }
                    let (Some(a), Some(b)) = (placed[j][i], placed[j][next]) else {
                        continue;
                    };
                    // Thinner as it stretches.
                    let length = norm(sub(sheet.nodes[j][next].pos, node.pos));
                    let thin = (node.rest * 1.5 / length.max(1e-3)).clamp(0.15, 1.0);
                    let edge = if j == 0 { 0.9 } else { 0.45 };
                    push(
                        out,
                        Draw::Line(
                            super::vector::End {
                                x: a.0,
                                y: a.1,
                                depth: a.2,
                                colour: colours.water.map(|c| c * edge * thin),
                            },
                            super::vector::End {
                                x: b.0,
                                y: b.1,
                                depth: b.2,
                                colour: colours.water.map(|c| c * edge * thin),
                            },
                        ),
                    );
                    if j + 1 < sheet.launched
                        && sheet.nodes[j + 1][i].linked
                        && let (Some(c), Some(d)) = (placed[j + 1][next], placed[j + 1][i])
                    {
                        let alpha = 0.22 * thin;
                        let depth = (a.2 + b.2 + c.2 + d.2) * 0.25;
                        for points in [
                            [(a.0, a.1), (b.0, b.1), (c.0, c.1)],
                            [(a.0, a.1), (c.0, c.1), (d.0, d.1)],
                        ] {
                            push(
                                out,
                                Draw::Tri {
                                    points,
                                    colour: colours.water,
                                    alpha,
                                    depth,
                                },
                            );
                        }
                    }
                }
            }
        }
        // King waves' breaks: a grey plume, white water up a cliff, mist drifting off.
        for k in self.kings.iter().filter(|k| k.alive) {
            self.draw_king(k, colours, scale, place, out, push);
        }
        // Steam: soft puffs, warm at first, cooling to the mood's grey.
        for p in self.puffs.iter().filter(|p| p.alive) {
            let (Some(c), Some(top)) = (place(p.pos), place(p.pos.offset([0.0, p.radius, 0.0])))
            else {
                continue;
            };
            let radius = (c.1 - top.1).abs().min(48.0 * scale);
            if radius < 1.0 {
                continue;
            }
            let warm = (1.0 - p.age / 2.5).clamp(0.0, 1.0);
            let colour: [f32; 3] = std::array::from_fn(|i| {
                colours.steam_cool[i] + (colours.steam_warm[i] - colours.steam_cool[i]) * warm
            });
            let left = 1.0 - p.age / p.life;
            push(
                out,
                Draw::Puff {
                    x: c.0,
                    y: c.1,
                    radius,
                    colour,
                    alpha: 0.22 * left * (p.age / 0.3).min(1.0),
                    depth: c.2,
                },
            );
        }
        // Drops: chunky squares by size class, streaks where they move fast on screen.
        for drop in self
            .drops
            .iter()
            .filter(|d| d.bit != Bit::Dead && self.blocks_drawn)
        {
            let Some(p) = place(drop.pos) else {
                continue;
            };
            match drop.bit {
                Bit::Foam => {
                    push(
                        out,
                        Draw::Square {
                            x: p.0,
                            y: p.1,
                            size: 1.5 * scale.max(1.0),
                            colour: colours.block,
                            alpha: FOAM_ALPHA * (1.0 - drop.age / FOAM_LIFE),
                            depth: p.2,
                        },
                    );
                }
                Bit::Ligament => {
                    if let Some(q) = place(drop.pos.offset(drop.vel.map(|v| v * -0.06))) {
                        push(
                            out,
                            Draw::Line(
                                super::vector::End {
                                    x: q.0,
                                    y: q.1,
                                    depth: q.2,
                                    colour: colours.water.map(|c| c * 0.4),
                                },
                                super::vector::End {
                                    x: p.0,
                                    y: p.1,
                                    depth: p.2,
                                    colour: colours.water,
                                },
                            ),
                        );
                    }
                }
                Bit::Drop => {
                    let class = if drop.r > 0.15 {
                        3.0
                    } else if drop.r > 0.05 {
                        2.0
                    } else {
                        1.0
                    };
                    let seen = 2.0 * drop.r * focal / p.2.max(1.0) * 1.2;
                    let size = (class * scale.max(1.0)).max(seen).min(24.0 * scale);
                    // Close by, a drop smears into a streak along its flight.
                    if p.2 < 150.0
                        && let Some(q) = place(drop.pos.offset(drop.vel.map(|v| v * -0.04)))
                    {
                        let (dx, dy) = (p.0 - q.0, p.1 - q.1);
                        if dx * dx + dy * dy > size * size {
                            push(
                                out,
                                Draw::Line(
                                    super::vector::End {
                                        x: q.0,
                                        y: q.1,
                                        depth: q.2,
                                        colour: colours.water.map(|c| c * 0.3),
                                    },
                                    super::vector::End {
                                        x: p.0,
                                        y: p.1,
                                        depth: p.2,
                                        colour: colours.foam,
                                    },
                                ),
                            );
                        }
                    }
                    push(
                        out,
                        Draw::Square {
                            x: p.0,
                            y: p.1,
                            size,
                            colour: colours.block,
                            alpha: BLOCK_ALPHA[class as usize - 1],
                            depth: p.2,
                        },
                    );
                }
                Bit::Dead => {}
            }
        }
        // Drops on the eye's glass: a soft blob that comes and fades, never a strobe.
        for s in self.splats.iter().filter(|s| s.alive && self.blocks_drawn) {
            let at = self.eye.offset(s.dir.map(|d| d * 8.0));
            let Some(p) = place(at) else {
                continue;
            };
            let rise = (s.age / SPLAT_RISE).min(1.0);
            let fall = ((s.age - SPLAT_RISE) / (SPLAT_LIFE - SPLAT_RISE)).clamp(0.0, 1.0);
            push(
                out,
                Draw::Puff {
                    x: p.0,
                    y: p.1,
                    radius: 46.0 * scale * s.size,
                    colour: colours.block,
                    alpha: SPLAT_ALPHA
                        * rise
                        * rise
                        * (3.0 - 2.0 * rise)
                        * (1.0 - fall)
                        * (1.0 - fall),
                    depth: 1.0,
                },
            );
        }
    }

    /// The tallest live jet drop's height, metres: for tests.
    pub fn jet_top(&self) -> f32 {
        self.drops
            .iter()
            .filter(|d| d.bit != Bit::Dead && d.bit != Bit::Foam)
            .map(|d| d.pos.y)
            .fold(0.0, f32::max)
    }

    /// Live sheet nodes, and intact links: for tests.
    pub fn sheet(&self) -> (usize, usize) {
        self.sheets
            .iter()
            .filter(|s| s.active)
            .flat_map(|s| s.nodes.iter().take(s.launched).flatten())
            .fold((0, 0), |(n, l), node| {
                (
                    n + usize::from(node.alive),
                    l + usize::from(node.alive && node.linked),
                )
            })
    }
}

/// Where a king break's column stands `t` s after it breaks, for a spray of `rise` m: how far
/// it has surged (0 to 1), how far it has sunk (0 to 1), its top (m) and how far its puffs
/// have drifted downwind (m per m/s of wind).
struct Column {
    surge: f32,
    sink: f32,
    top: f32,
    drift: f32,
}

/// Smoothstep: 0 to 1 over `u` in 0 to 1, flat at both ends.
fn ease(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn column(rise: f32, t: f32) -> Column {
    let surge = 1.0 - (-t / KING_SURGE).exp();
    let sink = ease((t - KING_HANG) / KING_COLLAPSE);
    Column {
        surge,
        sink,
        top: rise * surge * (1.0 - 0.35 * sink),
        drift: (t - KING_HANG).max(0.0) * sink,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const KING_MOST_LOW_TEST: usize = crate::skyfall::quality::KING_MOST_LOW;

    #[test]
    fn a_king_breaks_column_surges_up_in_a_moment_then_falls_slowly_and_drifts() {
        let at = |t: f32| column(KING_RISE, t);
        // The impact: past half its height in a quarter second, nine tenths by one.
        assert!(at(0.25).top > 0.5 * KING_RISE, "{}", at(0.25).top);
        assert!(at(1.0).top > 0.9 * KING_RISE, "{}", at(1.0).top);
        // It hangs a moment, still and undrifted...
        assert!(at(1.5).top > 0.95 * KING_RISE && at(1.5).drift == 0.0);
        // ...then falls slowly, over seconds, never as fast as it rose, and drifts off.
        let mut last = at(1.5).top;
        for i in 1..=60 {
            let now = at(1.5 + i as f32 * 0.1).top;
            assert!(
                last - now < 0.1 * KING_RISE * 0.1 / 0.5,
                "t {}: {last} to {now}",
                1.5 + i as f32 * 0.1
            );
            last = now;
        }
        assert!(at(4.0).top > 0.75 * KING_RISE, "{}", at(4.0).top);
        assert!(
            at(7.5).top < 0.7 * KING_RISE && at(7.5).drift > 4.0,
            "{} {}",
            at(7.5).top,
            at(7.5).drift
        );
    }

    #[test]
    fn under_a_lower_cap_standing_king_breaks_live_out_their_lives() {
        let mut s = Splashes::new(1);
        let at = |i: usize| Point {
            x: i as f64 * 50.0,
            y: 0.0,
            z: 1000.0,
        };
        for i in 0..MAX_KING_BREAKS {
            s.king_breaker(at(i), [0.0, -1.0], 3.0, 1.0);
        }
        assert_eq!(s.kings.iter().filter(|k| k.alive).count(), MAX_KING_BREAKS);
        // Older the further in: the oldest under the cap make way first.
        for (i, k) in s.kings.iter_mut().enumerate() {
            k.age = 1.0 + i as f32;
        }
        // The last place beyond the cap has finished: a new break must not take it either.
        let last = MAX_KING_BREAKS - 1;
        s.kings[last].alive = false;
        let standing: Vec<Point> = s.kings[KING_MOST_LOW_TEST..last]
            .iter()
            .map(|k| k.at)
            .collect();
        s.king_most = KING_MOST_LOW_TEST;
        for i in 0..KING_MOST_LOW_TEST {
            s.king_breaker(at(100 + i), [0.0, -1.0], 3.0, 1.0);
        }
        // The breaks beyond the cap are untouched; new ones only take the first places.
        let after: Vec<Point> = s.kings[KING_MOST_LOW_TEST..last]
            .iter()
            .map(|k| k.at)
            .collect();
        assert_eq!(standing, after);
        assert!(s.kings[KING_MOST_LOW_TEST..last].iter().all(|k| k.alive));
        assert!(
            !s.kings[last].alive,
            "a new break took a place beyond the cap"
        );
        assert!(
            s.kings[..KING_MOST_LOW_TEST]
                .iter()
                .all(|k| k.at.x >= 100.0 * 50.0)
        );
    }

    #[test]
    fn a_king_waves_break_reads_from_across_the_cove_in_grey_and_then_is_gone() {
        // An eye 30 m up looking north at a cliff 1200 m off: a 1080p pinhole.
        let place = |p: Point| {
            let (dx, dy, dz) = (p.x as f32, p.y - 30.0, p.z as f32);
            (dz > 1.0).then(|| {
                (
                    960.0 + FOCAL_1080 * dx / dz,
                    540.0 - FOCAL_1080 * dy / dz,
                    dz,
                )
            })
        };
        let colours = Palette {
            water: [40.0, 50.0, 60.0],
            foam: [50.0, 62.0, 75.0],
            block: [30.0, 34.0, 38.0],
            steam_warm: [90.0, 40.0, 20.0],
            steam_cool: [45.0, 48.0, 55.0],
            king: [46.0, 57.0, 69.0],
        };
        let mut splashes = Splashes::new(3);
        let shore = Point {
            x: 0.0,
            y: 0.0,
            z: 1200.0,
        };
        splashes.king_breaker(shore, [0.0, -1.0], 5.0, 1.0);
        let draw = |s: &Splashes| {
            let mut out = Vec::new();
            s.draw_list(
                3.0,
                &colours,
                1.0,
                &place,
                &mut out,
                &|o: &mut Vec<Draw>, d| o.push(d),
            );
            out
        };
        let eye = Point {
            x: 0.0,
            y: 30.0,
            z: 0.0,
        };
        let dt = 1.0 / 30.0;
        for i in 0..90 {
            splashes.step(f64::from(i) * f64::from(dt), dt, eye);
        }
        // Three seconds in: the plume stands tall on screen, white water is up the face, and
        // every piece is one of the break's greys, within its alpha.
        let out = draw(&splashes);
        let (mut top, mut bottom, mut tris) = (f32::MAX, 0.0f32, 0);
        for d in &out {
            match *d {
                Draw::Puff {
                    y,
                    radius,
                    colour,
                    alpha,
                    ..
                } => {
                    let mist = colours.steam_cool.map(|c| c * 0.85);
                    let plume = colours.king.map(|c| c * 0.85);
                    assert!(colour == plume || colour == mist, "{colour:?}");
                    assert!(alpha <= KING_PLUME_ALPHA + 1e-6, "{alpha}");
                    top = top.min(y - radius);
                    bottom = bottom.max(y + radius);
                }
                Draw::Tri { colour, alpha, .. } => {
                    assert_eq!(colour, colours.king);
                    assert!(alpha <= KING_SHEET_ALPHA + 1e-6);
                    tris += 1;
                }
                _ => {}
            }
        }
        eprintln!(
            "KINGBREAK plume spans {:.0} px, {tris} tongues",
            bottom - top
        );
        assert!(bottom - top > 90.0, "{top} {bottom}");
        assert!(tris > 0);
        // Its 11 s over (a literal: the check must not move with the constant), nothing of it
        // is left to draw.
        for i in 90..(11 * 30 + 3) {
            splashes.step(f64::from(i) * f64::from(dt), dt, eye);
        }
        assert!(
            draw(&splashes)
                .iter()
                .all(|d| !matches!(d, Draw::Puff { .. } | Draw::Tri { .. }))
        );
    }

    /// One strike `distance` metres from an eye 30 m up, its meteor having come in along
    /// `down` towards the eye's side: how many drops reach the ship over 20 s.
    fn reached(distance: f64, size: f32, seed: u64) -> u32 {
        let mut splashes = Splashes::new(seed);
        let eye = Point {
            x: 0.0,
            y: 30.0,
            z: 0.0,
        };
        // Coming in 20 degrees off the line to the eye.
        let (s, c) = (200.0f32.to_radians().sin(), 200.0f32.to_radians().cos());
        splashes.start(
            Point {
                x: 0.0,
                y: 0.0,
                z: distance,
            },
            0.0,
            size,
            [s, c],
        );
        let dt = 1.0 / 120.0;
        for i in 0..2400 {
            splashes.step(i as f64 * f64::from(dt), dt, eye);
        }
        splashes.reached
    }

    #[test]
    fn drops_reach_the_ship_from_a_close_strike_and_never_from_a_far_one() {
        let near: Vec<u32> = (1..=6).map(|seed| reached(300.0, 1.0, seed)).collect();
        let far: Vec<u32> = (1..=6).map(|seed| reached(900.0, 1.0, seed)).collect();
        eprintln!("REACH near {near:?} far {far:?}");
        assert!(near.iter().all(|&n| n > 0), "300 m: {near:?}");
        assert!(far.iter().all(|&n| n == 0), "900 m: {far:?}");
    }

    /// Live drops, sheet nodes and links, and the tallest drop over a strike's first seconds.
    #[test]
    #[ignore]
    fn splash_census() {
        let mut splashes = Splashes::new(3);
        splashes.start(Point::default(), 0.0, 1.0, [0.0, -1.0]);
        let dt = 1.0 / 120.0;
        for i in 0..1200 {
            splashes.step(f64::from(i as f32 * dt), dt, Point::default());
            if i % 30 == 29 {
                let (nodes, links) = splashes.sheet();
                eprintln!(
                    "SPLASH t={:.2} live={} nodes={nodes} links={links} top={:.0}",
                    (i + 1) as f32 * dt,
                    splashes.live(),
                    splashes.jet_top()
                );
            }
        }
    }

    #[test]
    fn the_sheet_tears_into_drops_and_the_jet_rises_after_it() {
        let mut splashes = Splashes::new(3);
        let eye = Point::default();
        splashes.start(Point::default(), 0.0, 1.0, [0.0, -1.0]);
        let dt = 1.0 / 120.0;
        let at = |until: f64, splashes: &mut Splashes, t: &mut f64| {
            while *t < until {
                splashes.step(*t, dt, eye);
                *t += f64::from(dt);
            }
        };
        let mut t = 0.0;
        at(0.3, &mut splashes, &mut t);
        let (nodes, links) = splashes.sheet();
        assert!(nodes >= RIM && links >= RIM, "{nodes} nodes {links} links");
        at(1.4, &mut splashes, &mut t);
        let (nodes, links) = splashes.sheet();
        let early = splashes.live();
        // Every row has launched by now; a quarter of the sheet's links at least have torn.
        assert!(
            links * 4 < ROWS * RIM * 3,
            "little tore: {links} links, {nodes} nodes"
        );
        assert!(early > 200, "{early} drops");
        at(3.0, &mut splashes, &mut t);
        let top = splashes.jet_top();
        assert!(top > 60.0, "jet top {top}");
        assert!(splashes.live() <= MAX_DROPS);
    }
}
