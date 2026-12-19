//! A bit of wind about: scattered whitecaps where the wind sea's crests steepen, and a faint
//! foam line along the shore that pulses with the swell. Whitecaps are stateless, hashed from
//! world cells and time; the cove's shoreline is found once, a few samples a step, and kept.

use super::{
    king::Kings,
    meteors::{Draw, Point, RING_LIFE, Ring, leading_crest},
    terrain::Terrain,
    vector::End,
    world::{self, Sea},
};

/// Whitecap cells: their size and how far round the eye they are looked for (m), how often
/// each may break (s, a range) and how long a fleck lasts (s, a range). What share of the
/// chances break where the sea is steep enough goes with the run's wind (`Sea::cap_share`).
const CAP_CELL: f64 = 18.0;
const CAP_REACH: f64 = 600.0;
const CAP_PERIOD: (f32, f32) = (4.0, 8.0);
const CAP_LIFE: (f32, f32) = (1.0, 3.0);
/// A crest this high (m) and this steep breaks.
const CAP_CREST: f32 = 0.5;
const CAP_STEEP: f32 = 0.10;
/// No crest stands this high (m): with `CAP_CREST`, the heights a whitecap can have.
const CAP_HIGHEST: f32 = 50.0;
/// Shoreline samples: `SHORES` bearings evenly round the cove's land arc from its centre,
/// each looked for out to `SHORE_SEARCH` metres from the centre, a few new ones a step.
const SHORES: usize = 64;
const SHORE_SEARCH: f64 = 6000.0;
const SHORE_NEW: usize = 3;
/// A ring's crest grows this much as the sea shoals to the shore (Green's law, about a tenth
/// of the depth), breaks if it is at least `BREAKS` metres there, and its foam lingers about
/// `SURGE_LIFE` seconds.
const SHOAL: f32 = 1.8;
const BREAKS: f32 = 0.25;
const SURGE_LIFE: f32 = 12.0;
/// A king wave's crest grows this much as it comes ashore.
const KING_SHOAL: f32 = 1.4;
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
    /// The same for king waves, whose surge is drawn in their capped grey.
    king_surge: f32,
    king_surge_at: f64,
}

/// The cove's shore, sampled and kept.
pub struct Surf {
    shores: [Shore; SHORES],
    /// Which bearing's sample each slot holds; `i64::MIN` for none yet.
    held: [i64; SHORES],
    /// Rings broken on the shore so far, counting each place.
    pub breaks: u32,
    /// Of those, how many broke on a cliff (at least half cliff) and on a beach.
    pub cliff_breaks: u32,
    pub beach_breaks: u32,
    /// King-wave crests broken on shore samples, ever, and of those on cliffs.
    pub king_breaks: u32,
    pub king_cliff_breaks: u32,
    /// The time of the last step, for crests passing between steps.
    last: f64,
    /// The last whitecap pass's time (ms), for adaptive quality.
    caps_ms: std::cell::Cell<f32>,
    /// Whether whitecaps behind the eye skip their slope: always, but for a test that
    /// checks the skip changes nothing.
    cull_behind: bool,
}

impl Surf {
    /// The last whitecap pass's time (ms): their share of the objects' listing.
    pub fn caps_ms(&self) -> f32 {
        self.caps_ms.get()
    }
}

impl Default for Surf {
    fn default() -> Self {
        Self {
            shores: [Shore::default(); SHORES],
            held: [i64::MIN; SHORES],
            breaks: 0,
            cliff_breaks: 0,
            beach_breaks: 0,
            king_breaks: 0,
            king_cliff_breaks: 0,
            last: f64::NAN,
            cull_behind: true,
            caps_ms: std::cell::Cell::new(0.0),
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
    /// and breaks the `rings` whose leading crests have reached them. King waves' crests
    /// that reached a shore sample since the last step go in `kings_broke` (at most
    /// [`BREAKERS`], every other sample).
    pub fn step(
        &mut self,
        now: f64,
        terrain: &Terrain,
        rings: &[Option<Ring>],
        kings: &Kings,
        kings_broke: &mut [Option<Breaker>; BREAKERS],
    ) -> [Option<Breaker>; BREAKERS] {
        let mut breakers = [None; BREAKERS];
        let mut count = 0;
        *kings_broke = [None; BREAKERS];
        let mut king_count = 0;
        let then = self.last;
        self.last = now;
        for (slot, shore) in self.shores.iter_mut().enumerate() {
            if !shore.found || self.held[slot] != shore.index {
                continue;
            }
            // King waves: each crest breaks on every sample it reaches, so a crest coming in
            // at an angle breaks along the shore.
            if then.is_finite() {
                for wave in kings.iter() {
                    for j in 0..wave.crests {
                        if !wave.reached(j, shore.point.x, shore.point.z, then, now) {
                            continue;
                        }
                        let height = wave.breaking(j, now) * KING_SHOAL;
                        if height < BREAKS {
                            continue;
                        }
                        shore.king_surge = height;
                        shore.king_surge_at = now;
                        self.king_breaks += 1;
                        if shore.cliff >= 0.5 {
                            self.king_cliff_breaks += 1;
                        }
                        if king_count < BREAKERS {
                            kings_broke[king_count] = Some((
                                shore.point,
                                [-wave.dir.0, -wave.dir.1],
                                height,
                                shore.cliff,
                            ));
                            king_count += 1;
                        }
                    }
                }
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
                if shore.cliff >= 0.5 {
                    self.cliff_breaks += 1;
                } else {
                    self.beach_breaks += 1;
                }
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
        self.find(terrain);
        breakers
    }

    /// The shore points where a wave broke at `now` (this step).
    pub fn surges(&self, now: f64) -> impl Iterator<Item = Point> + '_ {
        self.shores
            .iter()
            .filter(move |s| s.found && (s.surge_at == now || s.king_surge_at == now))
            .map(|s| s.point)
    }

    /// Finds the cove's shoreline samples not yet found, a few a step.
    fn find(&mut self, terrain: &Terrain) {
        let mut made = 0;
        for index in 0..SHORES as i64 {
            let slot = index as usize;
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

    /// Adds whitecaps round `eye` on `sea` and the shore's foam line at `time` to `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_list(
        &self,
        sea: &Sea,
        time: f64,
        eye: Point,
        foam: [f32; 3],
        king_foam: [f32; 3],
        scale: f32,
        place: &impl Fn(Point) -> Option<(f32, f32, f32)>,
        out: &mut Vec<Draw>,
        push: &impl Fn(&mut Vec<Draw>, Draw),
    ) {
        // Whitecaps: each cell may break now and then, where the crest is steep enough.
        let caps_started = std::time::Instant::now();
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
                if age >= life || hash(ix, iz, slot) & 0xff >= sea.cap_share {
                    continue;
                }
                let x =
                    (ix as f64 + f64::from(unit(h, 24))) * CAP_CELL + f64::from(sea.wind[0] * age);
                let z = (iz as f64 + f64::from(unit(hash(ix, iz, 7), 0))) * CAP_CELL
                    + f64::from(sea.wind[2] * age);
                let (dx, dz) = (x - eye.x, z - eye.z);
                if dx * dx + dz * dz > CAP_REACH * CAP_REACH {
                    continue;
                }
                // Behind the eye at both ends of the heights it could have, it is behind at
                // all of them (its depth is linear in height, and only behind the eye is a
                // point not placed): nothing to draw, so skip its slope, the costly part.
                if self.cull_behind
                    && place(Point { x, y: CAP_CREST, z }).is_none()
                    && place(Point {
                        x,
                        y: CAP_HIGHEST,
                        z,
                    })
                    .is_none()
                {
                    continue;
                }
                let (height, gx, gz) = sea.slope_at(x, z, time);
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
        self.caps_ms
            .set(caps_started.elapsed().as_secs_f32() * 1000.0);
        // The shore's foam line, pulsing with the swell, brighter where cliffs meet the sea.
        let mut last: Option<((f32, f32, f32), [f32; 3])> = None;
        for index in 0..SHORES as i64 {
            let slot = index as usize;
            let shore = self.shores[slot];
            if self.held[slot] != index || shore.index != index || !shore.found {
                last = None;
                continue;
            }
            let swell = sea.height_at(shore.point.x, shore.point.z, time);
            let pulse = (0.5 + swell / 2.5).clamp(0.0, 1.0);
            // A ring broken here leaves the foam brighter for a while.
            let since = (time - shore.surge_at) as f32;
            let surge = if (0.0..SURGE_LIFE).contains(&since) {
                (shore.surge / 1.5).min(1.0) * (1.0 - since / SURGE_LIFE)
            } else {
                0.0
            };
            let base = (0.18 + 0.22 * pulse) * (0.7 + 0.3 * shore.cliff);
            let colour = foam.map(|c| c * (base + 0.6 * surge).min(1.0));
            // A king wave broken here: its surge in the break's grey, held under the cap.
            let since = (time - shore.king_surge_at) as f32;
            let colour = if shore.king_surge > 0.0 && (0.0..SURGE_LIFE).contains(&since) {
                let surge = (shore.king_surge / 1.5).min(1.0) * (1.0 - since / SURGE_LIFE);
                let king = king_foam.map(|c| c * (base + 0.6 * surge).min(1.0));
                std::array::from_fn(|i| colour[i].max(king[i]))
            } else {
                colour
            };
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

/// The bearing from the cove's centre of shoreline sample `index`.
fn shore_bearing(index: i64) -> f64 {
    world::LAND_FROM + world::LAND_SPAN * (index as f64 + 0.5) / SHORES as f64
}

/// The shore on sample `index`'s bearing from the cove's centre: the first point out along
/// it where land reaches half, by marching then halving.
fn find_shore(index: i64, terrain: &Terrain) -> Shore {
    let bearing = shore_bearing(index);
    let (s, c) = bearing.sin_cos();
    let at = |d: f64| (s * d, c * d, terrain.ground_at(s * d, c * d));
    let step = 50.0;
    let mut d = 300.0;
    while d < SHORE_SEARCH && at(d).2[1] < 0.5 {
        d += step;
    }
    if d >= SHORE_SEARCH {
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
    Shore {
        index,
        found: true,
        point: Point {
            x: px,
            y: 0.0,
            z: pz,
        },
        cliff: world::coast(bearing).cliff,
        ..Shore::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skipping_whitecaps_behind_the_eye_draws_exactly_the_same() {
        // Views turned all round, pitched up, level and down, on a fresh run's sea (many
        // caps): the list with the skip is the list without it, item for item.
        let sea = world::TODAY.with_wind(0.7, 9.0);
        let eye = Point {
            x: 0.0,
            y: 30.0,
            z: 0.0,
        };
        let mut with = Surf::default();
        let mut without = Surf {
            cull_behind: false,
            ..Surf::default()
        };
        let push = |out: &mut Vec<Draw>, d: Draw| out.push(d);
        let mut drawn = 0;
        for k in 0..24 {
            let (sy, cy) = (k as f32 * 0.7).sin_cos();
            let (sp, cp) = ([-0.5f32, 0.0, 0.3][k % 3]).sin_cos();
            let place = |p: Point| {
                let (rx, ry, rz) = (p.x as f32, p.y - 30.0, p.z as f32);
                let (right, forward) = (rx * cy - rz * sy, rx * sy + rz * cy);
                let depth = ry * sp + forward * cp;
                let rise = ry * cp - forward * sp;
                (depth >= 1.0).then(|| {
                    (
                        960.0 + 1371.0 * right / depth,
                        756.0 - 1371.0 * rise / depth,
                        depth,
                    )
                })
            };
            let (mut a, mut b) = (Vec::new(), Vec::new());
            let time = 30.0 + k as f64;
            for (surf, out) in [(&mut with, &mut a), (&mut without, &mut b)] {
                surf.draw_list(
                    &sea, time, eye, [200.0; 3], [200.0; 3], 1.0, &place, out, &push,
                );
            }
            assert_eq!(a, b, "view {k}");
            drawn += a.len();
        }
        assert!(drawn > 200, "{drawn}");
    }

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
                &world::TODAY,
                20.0 + f64::from(k),
                eye,
                [200.0; 3],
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
    fn whitecaps_are_scattered_and_the_coves_shore_is_found_all_round() {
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
            let (h, gx, gz) = world::TODAY.slope_at(x, z, t);
            caps += usize::from(h >= CAP_CREST && gx.hypot(gz) >= CAP_STEEP);
        }
        let share = caps as f32 / chances as f32;
        eprintln!("WHITECAP steep-crest share {share:.3}");
        assert!((0.02..0.3).contains(&share), "{share}");
        // The cove's shore, all round the land arc: a kilometre or two from its centre,
        // cliffs to the north, beaches to the east.
        let terrain = Terrain::new(1);
        let mut surf = Surf::default();
        for k in 0..40 {
            surf.step(
                f64::from(k) * 0.01,
                &terrain,
                &[],
                &crate::skyfall::king::Kings::new(1),
                &mut [None; BREAKERS],
            );
        }
        let found: Vec<&Shore> = surf.shores.iter().filter(|s| s.found).collect();
        let distances: Vec<f32> = found
            .iter()
            .map(|s| s.point.x.hypot(s.point.z) as f32)
            .collect();
        eprintln!(
            "SHORE {} found, {:?}",
            found.len(),
            &distances[..distances.len().min(6)]
        );
        assert_eq!(found.len(), SHORES);
        assert!(
            distances.iter().all(|&d| (900.0..2600.0).contains(&d)),
            "{distances:?}"
        );
        let near = |degrees: f64| {
            found
                .iter()
                .min_by(|a, b| {
                    let off = |s: &Shore| {
                        crate::skyfall::camera::wrap_angle(
                            (shore_bearing(s.index) - degrees.to_radians()) as f32,
                        )
                        .abs()
                    };
                    off(a).total_cmp(&off(b))
                })
                .unwrap()
                .cliff
        };
        assert!(near(0.0) > 0.99 && near(95.0) < 0.01);
    }
}
