//! Two shallow meteors. A skip grazes the upper air far off, swells brighter for a moment at
//! its lowest, then dims and climbs back out of the atmosphere, leaving a fading train. A
//! breakup comes in low over the cove and breaks into a spray of glowing fragments that fan
//! out along its path: most burn out; a few fall into the water, each with a small splash and
//! ring far off. Brightness only ever swells and ebbs, over a second or so: never a flash.

use super::{meteors::Point, noise::Rng, terrain::Terrain, world};

/// A skip crosses the sky in `SKIP_TIME` seconds, `SKIP_DISTANCE` metres off, sweeping
/// `SKIP_SWEEP` radians either side of its bearing. It enters at `SKIP_IN` m up and is lowest,
/// `SKIP_LOW` m, `SKIP_PERIGEE` of the way along; it climbs out on the same parabola.
pub const SKIP_TIME: f64 = 6.0;
pub const SKIP_DISTANCE: (f32, f32) = (200_000.0, 280_000.0);
pub const SKIP_SWEEP: f32 = 0.42;
const SKIP_IN: f32 = 95_000.0;
const SKIP_LOW: f32 = 66_000.0;
const SKIP_PERIGEE: f32 = 0.45;
/// Skips and breakups come every `SHALLOW_MEAN` seconds on average (each gap held to
/// `SHALLOW_CLAMP`), the first within `SHALLOW_FIRST`; `BREAKUP_SHARE` of them break up.
pub const SHALLOW_MEAN: f32 = 240.0;
pub const SHALLOW_CLAMP: (f32, f32) = (60.0, 720.0);
pub const SHALLOW_FIRST: (f32, f32) = (60.0, 300.0);
pub const BREAKUP_SHARE: f32 = 0.55;
/// Its swell at perigee: a bell this many seconds wide (about a second from a tenth to full).
const SWELL: f32 = 0.7;
/// Its train lingers this long behind the head, and after it has gone.
pub const TRAIN_LIFE: f32 = 3.0;

/// A breakup runs `BREAKUP_TIME` seconds to the moment it breaks, its brightness swelling
/// over the last `BREAKUP_SWELL` of them, along a path `BREAKUP_ANGLE` radians down, across the
/// line of sight (`BREAKUP_CROSS` radians off the line towards the eye: mostly across, a little
/// towards), so it is seen falling as it goes. It breaks `BREAKUP_HEIGHT` m up, `BREAKUP_REACH`
/// m short (along its path over the ground) of open water `BREAKUP_WATER` m out in the cove,
/// where its fallers come down; the water lies `BREAKUP_LEAD` radians back along the view from
/// its bearing, so the break and the water sit either side of it. It comes in within
/// `BREAKUP_BEARING` of the eye's rest.
pub const BREAKUP_BEARING: f32 = 0.3;
/// It breaks within `BREAKUP_SEEN` radians of its bearing, over ground lower than
/// `BREAKUP_GROUND` m.
pub const BREAKUP_SEEN: f32 = 0.32;
pub const BREAKUP_GROUND: f32 = 120.0;
/// The water its fallers aim at lies within this of its bearing (radians).
pub const BREAKUP_WATER_SEEN: f32 = 0.32;
pub const BREAKUP_TIME: f64 = 2.6;
const BREAKUP_SWELL: f32 = 1.2;
pub const BREAKUP_ANGLE: (f32, f32) = (0.2, 0.3);
pub const BREAKUP_HEIGHT: (f32, f32) = (260.0, 360.0);
pub const BREAKUP_REACH: f32 = 480.0;
pub const BREAKUP_WATER: (f32, f32) = (650.0, 1250.0);
pub const BREAKUP_LEAD: f32 = 0.24;
pub const BREAKUP_CROSS: (f32, f32) = (1.1, 1.35);
/// How far back along its path it shows from, in metres.
pub const BREAKUP_RUN: f32 = 800.0;
/// Its parent's glow hands over to the fragments' over `HANDOVER` seconds.
pub const HANDOVER: f32 = 0.8;

/// Fragments: how many a breakup throws, how many of them fall to the water at most, their
/// speeds (m/s) and spread along the path, how long the burners burn (s), how long a faller
/// glows before it dims to an ember, and the most any lives (s).
pub const FRAGMENTS: (u32, u32) = (5, 15);
pub const FALLERS_MOST: u32 = 4;
pub const MAX_FRAGMENTS: usize = 32;
const FRAGMENT_SPEED: (f32, f32) = (250.0, 450.0);
/// A faller's speed on over the ground and down (m/s), held so it comes down about
/// `BREAKUP_REACH` on.
const FALLER_ON: (f32, f32) = (220.0, 280.0);
const FALLER_DOWN: (f32, f32) = (120.0, 170.0);
const FRAGMENT_SPREAD: f32 = 0.14;
const BURN: (f32, f32) = (1.8, 3.6);
const FALLER_GLOW: f32 = 2.2;
const FALLER_EMBER: f32 = 0.35;
const FRAGMENT_LIFE: f32 = 14.0;
/// Air slows them (per s); gravity pulls them down.
const DRAG: f32 = 0.22;
const GRAVITY: f32 = 9.8;
/// A faller splashes only on open water at least this far (m) out from the shore: clear of
/// the shore's foam and a king wave's breaks, its ripple never reaching them.
pub const SPLASH_SHORE: f64 = 150.0;
/// A faller's splash: a little column of spray `RIPPLE_SPRAY` m high, gone in `RIPPLE_SPRAY_LIFE`
/// s, and one small ring spreading at `RIPPLE_SPEED` m/s for `RIPPLE_LIFE` s. Its own: it
/// takes nothing from the strikes' splashes or rings, and lifts neither the ship nor the surf.
pub const MAX_RIPPLES: usize = 8;
const RIPPLE_SPRAY: f32 = 14.0;
pub const RIPPLE_SPRAY_LIFE: f32 = 1.6;
pub const RIPPLE_SPEED: f32 = 4.0;
pub const RIPPLE_LIFE: f32 = 12.0;
const RIPPLE_SEGMENTS: usize = 32;

fn ease(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// A skip's height (m) at `s`, 0 to 1 along its path: a parabola through its entry, its
/// lowest point at perigee, and out, higher than it came in.
pub fn skip_height(s: f32) -> f32 {
    let u = (s - SKIP_PERIGEE) / SKIP_PERIGEE;
    SKIP_LOW + (SKIP_IN - SKIP_LOW) * u * u
}

/// A skip's brightness `t` seconds into its `span`, 0 to 1: dim as it comes in, swelling
/// over about a second to its lowest, ebbing as it climbs away, and fading out at the end.
pub fn skip_brightness(t: f32, span: f32) -> f32 {
    let x = (t - SKIP_PERIGEE * span) / SWELL;
    let bell = (-x * x).exp();
    (0.3 + 0.7 * bell) * ease(t / 0.8) * ease((span - t) / 1.8)
}

/// A breakup's parent brightness `t` seconds into its `span`: steady, then swelling over its
/// last moments to the break; after it (`t` past `span`) it ebbs over the handover.
pub fn breakup_brightness(t: f32, span: f32) -> f32 {
    if t >= span {
        return 1.0 - ease((t - span) / HANDOVER);
    }
    (0.35 + 0.65 * ease((t - (span - BREAKUP_SWELL)) / BREAKUP_SWELL)) * ease(t / 0.5)
}

/// One fragment of a breakup.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fragment {
    pub pos: Point,
    pub vel: [f32; 3],
    pub age: f32,
    /// How long a burner burns; a faller glows for `FALLER_GLOW`, then is an ember.
    pub burn: f32,
    pub falls: bool,
    pub size: f32,
}

impl Fragment {
    /// How bright it is, 0 to 1: in over the handover as it parts from the rest, then a
    /// burner burning out, a faller dimming to an ember.
    pub fn brightness(&self) -> f32 {
        let part = ease(self.age / HANDOVER);
        let level = if self.falls {
            FALLER_EMBER + (1.0 - FALLER_EMBER) * (1.0 - ease(self.age / FALLER_GLOW))
        } else {
            (1.0 - self.age / self.burn).max(0.0)
        };
        part * level * self.size
    }
}

/// A faller reaching the water: where, how big, which way it was going over the sea.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    pub at: Point,
    pub size: f32,
    pub down: [f32; 2],
}

/// The fragments in flight.
pub struct Fragments {
    pub live: [Option<Fragment>; MAX_FRAGMENTS],
}

impl Default for Fragments {
    fn default() -> Self {
        Self {
            live: [None; MAX_FRAGMENTS],
        }
    }
}

impl Fragments {
    /// Breaks a meteor of `size` at `at`, travelling along `along` (a unit vector): 5 to 15
    /// fragments fanning out along it, up to `FALLERS_MOST` of them falling to the water.
    pub fn burst(&mut self, rng: &mut Rng, at: Point, along: [f32; 3], size: f32) {
        let n = rng.range(FRAGMENTS.0 as f32, FRAGMENTS.1 as f32 + 0.99) as u32;
        let fallers =
            (rng.range(1.0, (n / 3).clamp(1, FALLERS_MOST) as f32 + 0.99) as u32).min(FALLERS_MOST);
        for i in 0..n {
            let Some(slot) = self.live.iter().position(Option::is_none) else {
                return;
            };
            let falls = i < fallers;
            let spread = [
                rng.range(-FRAGMENT_SPREAD, FRAGMENT_SPREAD),
                rng.range(-0.6 * FRAGMENT_SPREAD, 0.3 * FRAGMENT_SPREAD),
                rng.range(-FRAGMENT_SPREAD, FRAGMENT_SPREAD),
            ];
            let vel = if falls {
                // On along the path over the ground, and down, steeper than it came.
                let run = along[0].hypot(along[2]).max(1e-3);
                let (on, down) = (
                    rng.range(FALLER_ON.0, FALLER_ON.1),
                    rng.range(FALLER_DOWN.0, FALLER_DOWN.1),
                );
                [
                    (along[0] / run + spread[0]) * on,
                    -down,
                    (along[2] / run + spread[2]) * on,
                ]
            } else {
                let speed = rng.range(FRAGMENT_SPEED.0, FRAGMENT_SPEED.1);
                std::array::from_fn(|k| (along[k] + spread[k]) * speed)
            };
            self.live[slot] = Some(Fragment {
                pos: at,
                vel,
                age: 0.0,
                burn: rng.range(BURN.0, BURN.1),
                falls,
                size: size * rng.range(0.6, 1.0),
            });
        }
    }

    /// Moves the fragments on by `dt`. A burner burns out; a faller that reaches the sea on
    /// open water lands there (into `landed`), one that meets the land goes dark.
    pub fn step(&mut self, dt: f32, terrain: &Terrain, landed: &mut [Option<Landing>]) {
        let mut n = 0;
        for slot in &mut self.live {
            let Some(f) = slot else {
                continue;
            };
            f.age += dt;
            f.vel[1] -= GRAVITY * dt;
            let keep = 1.0 - DRAG * dt;
            f.vel = f.vel.map(|v| v * keep);
            f.pos = f.pos.offset(f.vel.map(|v| v * dt));
            let gone = f.age >= FRAGMENT_LIFE || (!f.falls && f.age >= f.burn);
            if gone {
                *slot = None;
                continue;
            }
            if !f.falls {
                continue;
            }
            let [ground, land] = terrain.ground_at(f.pos.x, f.pos.z);
            if land > 0.0 && f.pos.y <= ground.max(0.0) {
                *slot = None;
                continue;
            }
            if f.pos.y <= 0.0 {
                if is_open_water(f.pos.x, f.pos.z, terrain) && n < landed.len() {
                    let run = f.vel[0].hypot(f.vel[2]).max(1e-3);
                    landed[n] = Some(Landing {
                        at: Point { y: 0.0, ..f.pos },
                        size: f.size,
                        down: [f.vel[0] / run, f.vel[2] / run],
                    });
                    n += 1;
                }
                *slot = None;
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &Fragment> {
        self.live.iter().flatten()
    }
}

/// Open water for a breakup's fallers, along the bearing with sine `sa` and cosine `ca`
/// from `at`: `BREAKUP_WATER` m out, clear of the shore.
pub fn aim(at: Point, sa: f32, ca: f32, terrain: &Terrain, rng: &mut Rng) -> Option<Point> {
    (0..10).find_map(|_| {
        let d = rng.range(BREAKUP_WATER.0, BREAKUP_WATER.1);
        let (x, z) = (at.x + f64::from(sa * d), at.z + f64::from(ca * d));
        let clear = (0..8).all(|i| {
            let (s, c) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
            is_open_water(x + f64::from(60.0 * s), z + f64::from(60.0 * c), terrain)
        });
        clear.then_some(Point { x, y: 0.0, z })
    })
}

/// Whether a point is open water, at least `SPLASH_SHORE` out from the cove's shore.
pub fn is_open_water(x: f64, z: f64, terrain: &Terrain) -> bool {
    terrain.ground_at(x, z)[1] == 0.0 && world::inland(x, z).0 < -SPLASH_SHORE
}

/// A faller's splash and ring on the water.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ripple {
    pub at: Point,
    pub time: f64,
    pub size: f32,
}

/// The fallers' splashes: a fixed pool; a full one lets the oldest go.
#[derive(Default)]
pub struct Ripples {
    pub live: [Option<Ripple>; MAX_RIPPLES],
}

impl Ripples {
    pub fn start(&mut self, landing: Landing, now: f64) {
        let slot = self
            .live
            .iter()
            .position(Option::is_none)
            .unwrap_or_else(|| {
                (0..MAX_RIPPLES)
                    .min_by(|&a, &b| {
                        let t = |i: usize| self.live[i].map_or(f64::MIN, |r| r.time);
                        t(a).total_cmp(&t(b))
                    })
                    .unwrap_or(0)
            });
        self.live[slot] = Some(Ripple {
            at: landing.at,
            time: now,
            size: landing.size,
        });
    }

    pub fn step(&mut self, now: f64) {
        for slot in &mut self.live {
            if slot.is_some_and(|r| (now - r.time) as f32 > RIPPLE_LIFE) {
                *slot = None;
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &Ripple> {
        self.live.iter().flatten()
    }
}

/// A ripple's spray at `age` s: its top (m) and how opaque, 0 to 1.
pub fn ripple_spray(age: f32, size: f32) -> (f32, f32) {
    let up = ease(age / 0.35);
    let fade = 1.0 - ease(age / RIPPLE_SPRAY_LIFE);
    (RIPPLE_SPRAY * size * up, fade)
}

/// A ripple's ring at `age` s: its radius (m) and how lit, 0 to 1.
pub fn ripple_ring(age: f32) -> (f32, f32) {
    let r = 2.0 + RIPPLE_SPEED * age;
    (r, ease(age / 0.5) * (1.0 - age / RIPPLE_LIFE).max(0.0))
}

/// The `k`th of the ring's segment points round a ripple at radius `r`.
pub fn ripple_point(ripple: &Ripple, r: f32, k: usize) -> Point {
    let (s, c) = (k as f32 * std::f32::consts::TAU / RIPPLE_SEGMENTS as f32).sin_cos();
    ripple.at.offset([r * s, 0.0, r * c])
}

pub const RING_POINTS: usize = RIPPLE_SEGMENTS;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_skip_dips_to_its_lowest_then_climbs_out_higher_than_it_came_in() {
        assert!((skip_height(0.0) - SKIP_IN).abs() < 1.0);
        assert!((skip_height(SKIP_PERIGEE) - SKIP_LOW).abs() < 1.0);
        // Out of the atmosphere: higher at the end than at the start.
        assert!(
            skip_height(1.0) > SKIP_IN + 10_000.0,
            "{}",
            skip_height(1.0)
        );
        let lowest = (0..=100)
            .map(|i| (i, skip_height(i as f32 / 100.0)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert!((40..=50).contains(&lowest.0), "{lowest:?}");
    }

    #[test]
    fn a_skip_swells_and_ebbs_over_a_second_or_so_never_in_a_flash() {
        let span = SKIP_TIME as f32;
        let (mut peak, mut peak_at) = (0.0f32, 0.0f32);
        let dt = 1.0 / 60.0;
        let mut last = skip_brightness(0.0, span);
        for i in 1..=(span / dt) as usize {
            let t = i as f32 * dt;
            let b = skip_brightness(t, span);
            // Never faster than its whole swing in about a second.
            assert!((b - last).abs() / dt < 1.2, "t {t}: {last} -> {b}");
            last = b;
            if b > peak {
                (peak, peak_at) = (b, t);
            }
        }
        assert!(peak > 0.9, "{peak}");
        assert!((peak_at - SKIP_PERIGEE * span).abs() < 0.3, "{peak_at}");
        // From half its peak to its peak takes at least half a second.
        let half = (0..=(peak_at / dt) as usize)
            .map(|i| i as f32 * dt)
            .rfind(|&t| skip_brightness(t, span) < 0.5 * peak)
            .unwrap();
        assert!(peak_at - half > 0.5, "{half} {peak_at}");
        // Dim at its ends: in from nothing, out to nothing.
        assert!(skip_brightness(0.0, span) < 0.01 && skip_brightness(span, span) < 0.01);
    }

    #[test]
    fn a_breakup_swells_to_its_break_then_hands_over_to_its_fragments_without_a_step() {
        let span = BREAKUP_TIME as f32;
        let dt = 1.0 / 60.0;
        let mut rng = Rng::new(7);
        let mut fragments = Fragments::default();
        fragments.burst(&mut rng, Point::default(), [0.0, 0.0, 1.0], 1.0);
        let fragments: Vec<Fragment> = fragments.iter().copied().collect();
        // The whole: the parent, and after the break each fragment's share of it, as the
        // brightest the picture holds.
        let whole = |t: f32| {
            let after = t - span;
            let parts = fragments
                .iter()
                .map(|f| Fragment { age: after, ..*f }.brightness())
                .fold(0.0, f32::max);
            breakup_brightness(t, span).max(if after > 0.0 { parts } else { 0.0 })
        };
        let mut last = whole(0.0);
        for i in 1..=((span + 2.0) / dt) as usize {
            let t = i as f32 * dt;
            let b = whole(t);
            assert!((b - last).abs() / dt < 2.0, "t {t}: {last} -> {b}");
            last = b;
        }
        assert!(breakup_brightness(span - 0.01, span) > 0.95);
        assert!(breakup_brightness(span + HANDOVER, span) < 0.01);
    }

    #[test]
    fn a_faller_splashes_only_on_open_water_clear_of_the_shore() {
        let terrain = Terrain::new(1);
        // Along a bearing from the cove's centre, points this far out from its shore (m).
        let out = |from_shore: f64| {
            let (s, c) = 0.6f64.sin_cos();
            let r = (0..40_000)
                .map(|i| f64::from(i) * 0.25)
                .find(|&r| world::inland(r * s, r * c).0 >= -from_shore)
                .expect("the shore");
            Point {
                x: r * s,
                y: 1.0,
                z: r * c,
            }
        };
        let landing = |at: Point| {
            let mut f = Fragments::default();
            f.live[0] = Some(Fragment {
                pos: at,
                vel: [0.0, -40.0, 0.0],
                age: 3.0,
                burn: 2.0,
                falls: true,
                size: 1.0,
            });
            let mut landed = [None; 4];
            f.step(0.1, &terrain, &mut landed);
            assert!(f.iter().next().is_none(), "it ends there either way");
            landed[0]
        };
        // Open water, well out: a splash, where it came down.
        let far = out(400.0);
        assert!(terrain.ground_at(far.x, far.z)[1] == 0.0);
        let splash = landing(far).expect("a splash out on the water");
        assert!((splash.at.x - far.x).abs() < 1.0 && splash.at.y == 0.0);
        // Water inside the shore's foam and a king wave's breaks: none.
        let near = out(60.0);
        assert!(
            terrain.ground_at(near.x, near.z)[1] == 0.0,
            "still water there"
        );
        assert_eq!(landing(near), None);
    }

    #[test]
    fn a_breakup_throws_five_to_fifteen_fragments_a_few_of_them_falling() {
        let (mut least, mut most, mut fell) = (u32::MAX, 0, 0);
        for seed in 0..200 {
            let mut rng = Rng::new(seed);
            let mut f = Fragments::default();
            let along = [0.6, -0.25, 0.76];
            f.burst(&mut rng, Point::default(), along, 1.0);
            let n = f.iter().count() as u32;
            let fallers = f.iter().filter(|f| f.falls).count() as u32;
            (least, most) = (least.min(n), most.max(n));
            assert!(
                (1..=FALLERS_MOST).contains(&fallers) && fallers <= n.div_ceil(2),
                "{n} {fallers}"
            );
            fell += fallers;
            // They fan out along the path: a burner heads within its spread of it; a faller
            // on along it over the ground, and down, steeper.
            for frag in f.iter() {
                if frag.falls {
                    let (run, on) = (frag.vel[0].hypot(frag.vel[2]), along[0].hypot(along[2]));
                    let cos = (frag.vel[0] * along[0] + frag.vel[2] * along[2]) / (run * on);
                    assert!(
                        cos > 0.97 && frag.vel[1] < -0.3 * run,
                        "{cos} {:?}",
                        frag.vel
                    );
                } else {
                    let speed = frag.vel.iter().map(|v| v * v).sum::<f32>().sqrt();
                    let cos = (0..3).map(|k| frag.vel[k] * along[k]).sum::<f32>() / speed;
                    assert!(cos > 0.95, "{cos}");
                }
            }
        }
        assert_eq!((least, most), FRAGMENTS);
        assert!(fell > 200, "{fell}");
    }
}
