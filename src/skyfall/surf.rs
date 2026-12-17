//! A bit of wind about: scattered whitecaps where the wind sea's crests steepen, and a faint
//! foam line along the shore that pulses with the swell. Whitecaps are stateless, hashed from
//! world cells and time; the shoreline is found once per stretch of coast and kept.

use super::{
    meteors::{Draw, Point, RING_LIFE, Ring, leading_crest},
    splash::WIND,
    terrain::{self, Terrain},
    vector::End,
};

/// Whitecap cells: their size and how far round the eye they are looked for (m), how often
/// each may break (s, a range), how long a fleck lasts (s, a range), and what share of the
/// chances do break where the sea is steep enough.
const CAP_CELL: f64 = 18.0;
const CAP_REACH: f64 = 600.0;
const CAP_PERIOD: (f32, f32) = (4.0, 8.0);
const CAP_LIFE: (f32, f32) = (1.0, 3.0);
const CAP_SHARE: u32 = 160;
/// A crest this high (m) and this steep breaks.
const CAP_CREST: f32 = 0.5;
const CAP_STEEP: f32 = 0.10;
/// Shoreline samples: one every `SHORE_STEP` seconds of the ship's track, kept from
/// `SHORE_BEHIND` behind to `SHORE_AHEAD` ahead; looked for between `SHORE_SEARCH` metres to
/// port, a few new ones a step.
const SHORE_STEP: f64 = 12.0;
const SHORE_BEHIND: i64 = 24;
const SHORE_AHEAD: i64 = 40;
const SHORES: usize = 64;
const SHORE_SEARCH: (f32, f32) = (600.0, 6000.0);
const SHORE_NEW: usize = 3;
/// Ground this high (m) this far inland of the shore makes it a cliff, not a beach.
const CLIFF: (f32, f32) = (80.0, 40.0);
/// A ring's crest grows this much as the sea shoals to the shore (Green's law, about a tenth
/// of the depth), breaks if it is at least `BREAKS` metres there, and its foam lingers about
/// `SURGE_LIFE` seconds.
const SHOAL: f32 = 1.8;
const BREAKS: f32 = 0.25;
const SURGE_LIFE: f32 = 12.0;
/// At most this many breakers a step.
pub const BREAKERS: usize = 4;

/// A ring breaking on the shore: where, the way out to sea (unit, east and north), how high
/// (m), and how much a cliff (0 a beach, 1 a cliff).
pub type Breaker = (Point, [f32; 2], f32, f32);

#[derive(Clone, Copy, Debug, Default)]
struct Shore {
    index: i64,
    found: bool,
    point: Point,
    /// 0 for a beach, 1 for a cliff.
    cliff: f32,
    /// The last few rings to break here (their strike times), the latest's height, and when.
    rings: [f64; 4],
    surge: f32,
    surge_at: f64,
}

/// The shore the ship sails along, sampled and kept.
pub struct Surf {
    shores: [Shore; SHORES],
    /// Index of the sample whose slot each slot holds; `i64::MIN` for none yet.
    held: [i64; SHORES],
    /// Rings broken on the shore so far, counting each place.
    pub breaks: u32,
}

impl Default for Surf {
    fn default() -> Self {
        Self {
            shores: [Shore::default(); SHORES],
            held: [i64::MIN; SHORES],
            breaks: 0,
        }
    }
}

/// A well-mixed hash of three integers.
fn hash(a: i64, b: i64, c: i64) -> u32 {
    let mut h = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
        ^ (c as u64).wrapping_mul(0x1656_67b1_9e37_79f9);
    h ^= h >> 29;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 32;
    h as u32
}

fn unit(h: u32, shift: u32) -> f32 {
    ((h >> shift) & 0xff) as f32 / 255.0
}

impl Surf {
    /// Finds shoreline samples for the stretch of coast round the ship at `now`, a few a step,
    /// and breaks the `rings` whose leading crests have reached them.
    pub fn step(
        &mut self,
        now: f64,
        terrain: &Terrain,
        rings: &[Option<Ring>],
    ) -> [Option<Breaker>; BREAKERS] {
        let mut breakers = [None; BREAKERS];
        let mut count = 0;
        for (slot, shore) in self.shores.iter_mut().enumerate() {
            if !shore.found || self.held[slot] != shore.index {
                continue;
            }
            for ring in rings.iter().flatten() {
                let age = now - ring.time;
                if age <= 0.0 || shore.rings.iter().any(|&t| (t - ring.time).abs() < 1e-6) {
                    continue;
                }
                let (dx, dz) = (
                    (ring.x - shore.point.x) as f32,
                    (ring.z - shore.point.z) as f32,
                );
                let distance = dx.hypot(dz).max(1.0);
                let crest = leading_crest(age);
                // Just arrived: the crest has come this far, and no further than a stride.
                if crest < distance || crest > distance + 60.0 {
                    continue;
                }
                shore.rings.rotate_right(1);
                shore.rings[0] = ring.time;
                let deep = ring.amplitude * 600.0 / (600.0 + distance)
                    * (1.0 - age as f32 / RING_LIFE).max(0.0);
                let height = deep * SHOAL;
                if height < BREAKS {
                    continue;
                }
                shore.surge = height;
                shore.surge_at = now;
                self.breaks += 1;
                if count < BREAKERS {
                    breakers[count] = Some((
                        shore.point,
                        [dx / distance, dz / distance],
                        height,
                        shore.cliff,
                    ));
                    count += 1;
                }
            }
        }
        self.find(now, terrain);
        breakers
    }

    /// Finds shoreline samples for the stretch of coast round the ship at `now`, a few a step.
    fn find(&mut self, now: f64, terrain: &Terrain) {
        let here = (now / SHORE_STEP) as i64;
        let mut made = 0;
        for index in here - SHORE_BEHIND..here + SHORE_AHEAD {
            let slot = index.rem_euclid(SHORES as i64) as usize;
            if self.held[slot] == index {
                continue;
            }
            if made == SHORE_NEW {
                break;
            }
            made += 1;
            self.held[slot] = index;
            self.shores[slot] = find_shore(index, terrain);
        }
    }

    /// Adds whitecaps round `eye` and the shore's foam line at `time` to `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_list(
        &self,
        time: f64,
        eye: Point,
        foam: [f32; 3],
        scale: f32,
        place: &impl Fn(Point) -> Option<(f32, f32, f32)>,
        out: &mut Vec<Draw>,
        push: &impl Fn(&mut Vec<Draw>, Draw),
    ) {
        // Whitecaps: each cell may break now and then, where the crest is steep enough.
        let reach = (CAP_REACH / CAP_CELL) as i64;
        let (cx, cz) = ((eye.x / CAP_CELL) as i64, (eye.z / CAP_CELL) as i64);
        for iz in cz - reach..=cz + reach {
            for ix in cx - reach..=cx + reach {
                let h = hash(ix, iz, 0x5743);
                let period = CAP_PERIOD.0 + (CAP_PERIOD.1 - CAP_PERIOD.0) * unit(h, 0);
                let clock = time as f32 + period * unit(h, 8);
                let slot = (clock / period) as i64;
                let age = clock - slot as f32 * period;
                let life = CAP_LIFE.0 + (CAP_LIFE.1 - CAP_LIFE.0) * unit(h, 16);
                if age >= life || hash(ix, iz, slot) & 0xff >= CAP_SHARE {
                    continue;
                }
                let x = (ix as f64 + f64::from(unit(h, 24))) * CAP_CELL + f64::from(WIND[0] * age);
                let z = (iz as f64 + f64::from(unit(hash(ix, iz, 7), 0))) * CAP_CELL
                    + f64::from(WIND[2] * age);
                let (dx, dz) = (x - eye.x, z - eye.z);
                if dx * dx + dz * dz > CAP_REACH * CAP_REACH {
                    continue;
                }
                let (height, gx, gz) = sea_slope(x, z, time);
                if height < CAP_CREST || gx.hypot(gz) < CAP_STEEP {
                    continue;
                }
                let Some(p) = place(Point { x, y: height, z }) else {
                    continue;
                };
                let fade = (age / 0.3).min(1.0) * (1.0 - age / life);
                let half = (2.0 + 900.0 / p.2.max(1.0)).min(7.0) * scale;
                let colour = foam.map(|c| c * 0.7 * fade);
                push(
                    out,
                    Draw::Line(
                        End {
                            x: p.0 - half,
                            y: p.1,
                            depth: p.2,
                            colour,
                        },
                        End {
                            x: p.0 + half,
                            y: p.1,
                            depth: p.2,
                            colour,
                        },
                    ),
                );
            }
        }
        // The shore's foam line, pulsing with the swell, brighter where cliffs meet the sea.
        let here = (time / SHORE_STEP) as i64;
        let mut last: Option<((f32, f32, f32), [f32; 3])> = None;
        for index in here - SHORE_BEHIND..here + SHORE_AHEAD {
            let slot = index.rem_euclid(SHORES as i64) as usize;
            let shore = self.shores[slot];
            if self.held[slot] != index || shore.index != index || !shore.found {
                last = None;
                continue;
            }
            let swell = terrain::sea_height(shore.point.x, shore.point.z, time);
            let pulse = (0.5 + swell / 2.5).clamp(0.0, 1.0);
            // A ring broken here leaves the foam brighter for a while.
            let since = (time - shore.surge_at) as f32;
            let surge = if (0.0..SURGE_LIFE).contains(&since) {
                (shore.surge / 1.5).min(1.0) * (1.0 - since / SURGE_LIFE)
            } else {
                0.0
            };
            let colour = foam.map(|c| {
                c * ((0.18 + 0.22 * pulse) * (0.7 + 0.3 * shore.cliff) + 0.6 * surge).min(1.0)
            });
            let next = place(Point {
                y: 0.5,
                ..shore.point
            })
            .map(|p| (p, colour));
            if let (Some((a, ca)), Some((b, cb))) = (last, next) {
                push(
                    out,
                    Draw::Line(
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
            last = next;
        }
    }
}

/// The wind sea's height at (x, z) and its slope east and north: [`terrain::sea_height`] and
/// its analytic derivative.
pub fn sea_slope(x: f64, z: f64, time: f64) -> (f32, f32, f32) {
    let h = terrain::sea_height(x, z, time);
    // Central differences over a metre: the waves are tens of metres long.
    let gx = terrain::sea_height(x + 0.5, z, time) - terrain::sea_height(x - 0.5, z, time);
    let gz = terrain::sea_height(x, z + 0.5, time) - terrain::sea_height(x, z - 0.5, time);
    (h, gx, gz)
}

/// The shore abeam to port of where the ship is `index` steps along its track: the first
/// point there where land reaches half, by marching then halving.
fn find_shore(index: i64, terrain: &Terrain) -> Shore {
    let tau = index as f64 * SHORE_STEP;
    let (x, z) = terrain::ship_position(tau);
    let heading = terrain::ship_heading(tau);
    let (s, c) = heading.sin_cos();
    let port = [-c, s];
    let at = |d: f32| {
        let (px, pz) = (x + port[0] * f64::from(d), z + port[1] * f64::from(d));
        (px, pz, terrain.ground_at(px, pz))
    };
    let mut d = SHORE_SEARCH.0;
    let step = 150.0;
    while d < SHORE_SEARCH.1 && at(d).2[1] < 0.5 {
        d += step;
    }
    if d >= SHORE_SEARCH.1 {
        return Shore {
            index,
            ..Shore::default()
        };
    }
    let (mut lo, mut hi) = (d - step, d);
    for _ in 0..6 {
        let mid = (lo + hi) * 0.5;
        if at(mid).2[1] < 0.5 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (px, pz, _) = at(lo);
    let inland = at(lo + CLIFF.0).2[0];
    Shore {
        index,
        found: true,
        point: Point {
            x: px,
            y: 0.0,
            z: pz,
        },
        cliff: (inland / CLIFF.1).clamp(0.0, 1.0),
        ..Shore::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitecaps_show_round_the_eye() {
        // A pinhole at the eye, 30 m up, looking north: some whitecaps are listed, none on
        // every cell.
        let surf = Surf::default();
        let eye = Point {
            x: 0.0,
            y: 30.0,
            z: 0.0,
        };
        let place = |p: Point| {
            let (x, y, z) = (p.x as f32, p.y - 30.0, p.z as f32);
            (z > 1.0).then(|| (960.0 + 1371.0 * x / z, 756.0 - 1371.0 * y / z, z))
        };
        let mut out = Vec::new();
        let push = |out: &mut Vec<Draw>, d: Draw| out.push(d);
        let mut counts = Vec::new();
        for k in 0..10 {
            out.clear();
            surf.draw_list(
                20.0 + f64::from(k),
                eye,
                [200.0; 3],
                1.0,
                &place,
                &mut out,
                &push,
            );
            counts.push(out.len());
        }
        eprintln!("WHITECAPS listed per frame: {counts:?}");
        assert!(counts.iter().all(|n| (3..400).contains(n)), "{counts:?}");
    }

    #[test]
    fn whitecaps_are_scattered_and_the_shore_is_found_to_port() {
        // The share of whitecap chances that find a steep enough crest: scattered, not none
        // and not everywhere.
        let (mut chances, mut caps) = (0, 0);
        for i in 0..4000 {
            let (x, z, t) = (
                f64::from(i) * 37.1,
                f64::from(i) * 13.7,
                f64::from(i) * 0.31,
            );
            chances += 1;
            let (h, gx, gz) = sea_slope(x, z, t);
            caps += usize::from(h >= CAP_CREST && gx.hypot(gz) >= CAP_STEEP);
        }
        let share = caps as f32 / chances as f32;
        eprintln!("WHITECAP steep-crest share {share:.3}");
        assert!((0.02..0.3).contains(&share), "{share}");
        // The shore, a few stretches along: to port, a couple of kilometres off.
        let terrain = Terrain::new(1);
        let mut surf = Surf::default();
        for k in 0..40 {
            surf.step(f64::from(k) * 0.01, &terrain, &[]);
        }
        let found: Vec<f32> = surf
            .shores
            .iter()
            .filter(|s| s.found)
            .map(|s| {
                let (x, z) = terrain::ship_position(s.index as f64 * SHORE_STEP);
                ((s.point.x - x).hypot(s.point.z - z)) as f32
            })
            .collect();
        eprintln!(
            "SHORE {} found, {:?}",
            found.len(),
            &found[..found.len().min(6)]
        );
        assert!(found.len() >= SHORES / 2, "{}", found.len());
        assert!(
            found.iter().all(|&d| (800.0..5000.0).contains(&d)),
            "{found:?}"
        );
    }
}
