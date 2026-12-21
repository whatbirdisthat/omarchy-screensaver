//! The finish: the last of a frame's work, in the one pass that doubles the half-resolution
//! frame onto the canvas. Each half-resolution pixel arrives deep, in 8.8 fixed point (0 to
//! 255·256), blue, green, red and alpha as the canvas lays its bytes, with the fog, bloom and
//! shafts laid on and nothing rounded yet; it is graded
//! there, by a tone curve a channel and a 16³ colour lookup, then each of the four canvas
//! pixels it covers is dithered down to eight bits by a 64 × 64 tile of blue noise, once.
//!
//! Blue noise, not an ordered pattern, because at a night's 4–6 % mean every eighth of a step
//! shows: blue noise leaves no grid, only a fine, even grain. The tile is made at start-up by
//! void and cluster (Ulichney): no table in the source, no crate.
//!
//! The grade starts as the identity, which with the dither gives back every 8-bit pixel
//! exactly: the integer parts are exact, the dither only spreads what lies between steps.
//! Nothing allocates per frame.

use std::sync::OnceLock;

use crate::skyfall::noise::Rng;

/// The blue-noise tile's side, a power of two.
pub const TILE: usize = 64;
const _: () = assert!(TILE.is_power_of_two());
const CELLS: usize = TILE * TILE;
/// The deep scale's top: 255 in 8.8.
pub const TOP: i32 = 255 * 256;
/// Where red, green and blue sit in a deep pixel: the canvas's byte order.
pub const RED: usize = 2;
pub const GREEN: usize = 1;
pub const BLUE: usize = 0;
/// The colour lookup's nodes along each axis, and the deep values between neighbours: 15
/// steps of 4352 span 0..=TOP exactly, so the identity interpolates exactly.
pub const NODES: usize = 16;
const STEP: i32 = TOP / (NODES as i32 - 1);
const _: () = assert!(STEP * (NODES as i32 - 1) == TOP);

/// A 64 × 64 tile of blue noise: each cell's threshold, 0..=255, every one 16 times.
pub struct BlueNoise {
    thresholds: Vec<u8>,
}

/// The tile every frame uses: made once, the first time it is asked for.
pub fn blue_noise() -> &'static BlueNoise {
    static TILE_ONCE: OnceLock<BlueNoise> = OnceLock::new();
    TILE_ONCE.get_or_init(|| BlueNoise::new(0x6a09_e667))
}

impl BlueNoise {
    /// Void and cluster over a torus, a Gaussian of sigma 1.5 for the energy: an initial tenth
    /// of the cells settled until its tightest cluster is its largest void, then ranked down by
    /// removing the tightest clusters and up by filling the largest voids.
    pub fn new(seed: u64) -> Self {
        // The Gaussian at every offset round the torus.
        let sigma2 = 2.0 * 1.5f32 * 1.5;
        let kernel: Vec<f32> = (0..CELLS)
            .map(|i| {
                let wrap = |d: usize| d.min(TILE - d) as f32;
                let (dx, dy) = (wrap(i % TILE), wrap(i / TILE));
                (-(dx * dx + dy * dy) / sigma2).exp()
            })
            .collect();
        const MASK: usize = TILE - 1;
        let change = |energy: &mut [f32], p: usize, sign: f32| {
            let (px, py) = (p & MASK, p / TILE);
            for (y, row) in energy.chunks_exact_mut(TILE).enumerate() {
                let k = &kernel[((y + TILE - py) & MASK) * TILE..][..TILE];
                for (x, e) in row.iter_mut().enumerate() {
                    *e += sign * k[(x + TILE - px) & MASK];
                }
            }
        };
        let tightest = |on: &[bool], energy: &[f32]| {
            (0..CELLS)
                .filter(|&i| on[i])
                .fold((0, f32::MIN), |best, i| {
                    if energy[i] > best.1 {
                        (i, energy[i])
                    } else {
                        best
                    }
                })
                .0
        };
        let emptiest = |on: &[bool], energy: &[f32]| {
            (0..CELLS)
                .filter(|&i| !on[i])
                .fold((0, f32::MAX), |best, i| {
                    if energy[i] < best.1 {
                        (i, energy[i])
                    } else {
                        best
                    }
                })
                .0
        };
        // A tenth of the cells, at random.
        let mut rng = Rng::new(seed);
        let mut on = vec![false; CELLS];
        let mut energy = vec![0.0f32; CELLS];
        let mut placed = 0;
        while placed < CELLS / 10 {
            let p = rng.below(CELLS);
            if !on[p] {
                on[p] = true;
                change(&mut energy, p, 1.0);
                placed += 1;
            }
        }
        // Settled: the tightest cluster moved into the largest void until it stays put.
        for _ in 0..CELLS {
            let from = tightest(&on, &energy);
            on[from] = false;
            change(&mut energy, from, -1.0);
            let to = emptiest(&on, &energy);
            on[to] = true;
            change(&mut energy, to, 1.0);
            if to == from {
                break;
            }
        }
        let mut rank = vec![0usize; CELLS];
        // Down from the settled pattern: the tightest cluster goes first, ranked highest.
        let (mut down_on, mut down_energy) = (on.clone(), energy.clone());
        for r in (0..placed).rev() {
            let p = tightest(&down_on, &down_energy);
            down_on[p] = false;
            change(&mut down_energy, p, -1.0);
            rank[p] = r;
        }
        // Up from it: the largest void is filled next.
        for r in placed..CELLS {
            let p = emptiest(&on, &energy);
            on[p] = true;
            change(&mut energy, p, 1.0);
            rank[p] = r;
        }
        Self {
            thresholds: rank.iter().map(|&r| (r * 256 / CELLS) as u8).collect(),
        }
    }

    /// Canvas pixel (`x`, `y`)'s threshold, 0..=255.
    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.thresholds[(y % TILE) * TILE + x % TILE]
    }

    /// Row `y`'s thresholds across the tile.
    #[inline(always)]
    pub fn row(&self, y: usize) -> &[u8] {
        let r = (y % TILE) * TILE;
        &self.thresholds[r..r + TILE]
    }
}

/// The grade: a tone curve a channel, then a 16³ colour lookup, both on deep values.
pub struct Grade {
    /// Each channel's curve at every whole 8-bit step and one past: deep values.
    curve: [[i32; 257]; 3],
    /// The lookup's nodes, red fastest, then green, then blue: deep red, green and blue.
    lut: Vec<[i32; 3]>,
    /// Whether it changes nothing: then the finish passes deep values straight through.
    identity: bool,
}

impl Grade {
    /// The grade that changes nothing.
    pub fn identity() -> Self {
        let line: [i32; 257] = std::array::from_fn(|i| (i as i32 * 256).min(TOP));
        let lut = (0..NODES * NODES * NODES)
            .map(|i| {
                let (r, g, b) = (i % NODES, i / NODES % NODES, i / (NODES * NODES));
                [r, g, b].map(|n| n as i32 * STEP)
            })
            .collect();
        Self {
            curve: [line; 3],
            lut,
            identity: true,
        }
    }

    /// A grade from `curve` (each channel's map of 0..=1 to 0..=1) and `lut` (red, green and
    /// blue each 0..=1 to a colour 0..=1), sampled at their nodes.
    pub fn new(curve: impl Fn(usize, f32) -> f32, lut: impl Fn([f32; 3]) -> [f32; 3]) -> Self {
        let deep = |v: f32| (v.clamp(0.0, 1.0) * TOP as f32).round() as i32;
        let curve = std::array::from_fn(|c| {
            std::array::from_fn(|i| deep(curve(c, (i as f32 * 256.0).min(TOP as f32) / TOP as f32)))
        });
        let lut = (0..NODES * NODES * NODES)
            .map(|i| {
                let n = [i % NODES, i / NODES % NODES, i / (NODES * NODES)];
                lut(n.map(|n| n as f32 / (NODES - 1) as f32)).map(deep)
            })
            .collect();
        Self {
            curve,
            lut,
            identity: false,
        }
    }

    pub fn is_identity(&self) -> bool {
        self.identity
    }

    /// One deep pixel graded: through each channel's curve, then the lookup, trilinear.
    #[inline]
    pub fn apply(&self, p: [i32; 3]) -> [i32; 3] {
        let toned: [i32; 3] = std::array::from_fn(|c| {
            let v = p[c].clamp(0, TOP);
            let (i, f) = ((v >> 8) as usize, v & 255);
            let (a, b) = (self.curve[c][i], self.curve[c][(i + 1).min(256)]);
            a + (((b - a) * f) >> 8)
        });
        let split = |v: i32| {
            let i = (v / STEP).min(NODES as i32 - 2);
            (i as usize, v - i * STEP)
        };
        let ((ri, rf), (gi, gf), (bi, bf)) = (split(toned[0]), split(toned[1]), split(toned[2]));
        let node = |r: usize, g: usize, b: usize| self.lut[(b * NODES + g) * NODES + r];
        let lerp = |a: [i32; 3], b: [i32; 3], f: i32| -> [i32; 3] {
            std::array::from_fn(|c| a[c] + (b[c] - a[c]) * f / STEP)
        };
        let along_r = |g: usize, b: usize| lerp(node(ri, g, b), node(ri + 1, g, b), rf);
        let near = lerp(along_r(gi, bi), along_r(gi + 1, bi), gf);
        let far = lerp(along_r(gi, bi + 1), along_r(gi + 1, bi + 1), gf);
        lerp(near, far, bf).map(|v| v.clamp(0, TOP))
    }

    /// A row of deep pixels graded in place: nothing to do for the identity.
    pub fn row(&self, deep: &mut [[u16; 4]]) {
        if self.identity {
            return;
        }
        for p in deep {
            let out = self.apply([p[RED], p[GREEN], p[BLUE]].map(i32::from));
            (p[RED], p[GREEN], p[BLUE]) = (out[0] as u16, out[1] as u16, out[2] as u16);
        }
    }
}

/// An 8-bit half-resolution row (0xAARRGGBB) as deep values: exact.
pub fn deepen(row: &[u32], deep: &mut [[u16; 4]]) {
    for (d, &p) in deep.iter_mut().zip(row) {
        *d = p.to_le_bytes().map(|b| u16::from(b) << 8);
    }
}

/// Canvas row `y` from deep half-resolution row `deep`: each deep pixel across two canvas
/// pixels, each dithered to eight bits by its own threshold, opaque. The canvas row's pixels
/// are little-endian 0xAARRGGBB.
pub fn pack_row(deep: &[[u16; 4]], noise: &BlueNoise, y: usize, out: &mut [u8]) {
    let thresholds = noise.row(y);
    // Four canvas pixels at a time, the rest one by one.
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of every x86_64 processor.
    let done = unsafe { pack_sse2(deep, thresholds, out) };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    pack_plain(deep, thresholds, out, done);
}

/// [`pack_row`] one canvas pixel at a time from canvas pixel `from`.
fn pack_plain(deep: &[[u16; 4]], thresholds: &[u8], out: &mut [u8], from: usize) {
    for (x, px) in out.chunks_exact_mut(4).enumerate().skip(from) {
        let Some(d) = deep.get(x / 2) else {
            break;
        };
        let t = u32::from(thresholds[x % TILE]);
        for c in 0..3 {
            px[c] = ((u32::from(d[c]) + t) >> 8).min(255) as u8;
        }
        px[3] = 0xff;
    }
}

/// [`pack_row`]'s body four canvas pixels at a time, two deep pixels doubled: each lane
/// `(deep + threshold) >> 8`, which never passes 255 as the deep top is 255·256. Returns the
/// canvas pixels done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn pack_sse2(deep: &[[u16; 4]], thresholds: &[u8], out: &mut [u8]) -> usize {
    use std::arch::x86_64::*;
    let quads = (out.len() / 16).min(deep.len() / 2);
    let opaque = _mm_set1_epi32(0xff00_0000_u32 as i32);
    for q in 0..quads {
        // SAFETY: deep pixels 2q and 2q + 1 and canvas bytes 16q.. are in range, as quads
        // says; four thresholds from 4q mod 64, which is a multiple of four.
        unsafe {
            let d = _mm_loadu_si128(deep.as_ptr().add(2 * q).cast());
            let (lo, hi) = (_mm_unpacklo_epi64(d, d), _mm_unpackhi_epi64(d, d));
            let t4 = (4 * q) % TILE;
            let t = _mm_cvtsi32_si128(i32::from_le_bytes(
                thresholds[t4..t4 + 4].try_into().unwrap_unchecked(),
            ));
            // Four thresholds as u16s, then each across a pixel's four channels.
            let t = _mm_unpacklo_epi8(t, _mm_setzero_si128());
            let t = _mm_unpacklo_epi16(t, t);
            let (tlo, thi) = (_mm_unpacklo_epi32(t, t), _mm_unpackhi_epi32(t, t));
            let a = _mm_srli_epi16::<8>(_mm_add_epi16(lo, tlo));
            let b = _mm_srli_epi16::<8>(_mm_add_epi16(hi, thi));
            let px = _mm_or_si128(_mm_packus_epi16(a, b), opaque);
            _mm_storeu_si128(out.as_mut_ptr().add(16 * q).cast(), px);
        }
    }
    4 * quads
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tile_holds_every_threshold_equally_and_spreads_them_like_blue_noise() {
        let noise = blue_noise();
        let mut counts = [0usize; 256];
        for y in 0..TILE {
            for x in 0..TILE {
                counts[usize::from(noise.at(x, y))] += 1;
            }
        }
        assert!(counts.iter().all(|&n| n == CELLS / 256), "{counts:?}");
        // Blue: the blocks' means scatter round the middle far less than white noise's
        // (73.9 / side), and less still, relatively, the bigger the block: the low frequencies
        // are nearly empty.
        let scatter = |side: usize| {
            let blocks = (TILE / side) * (TILE / side);
            let sq: f32 = (0..blocks)
                .map(|b| {
                    let (bx, by) = (b % (TILE / side) * side, b / (TILE / side) * side);
                    let sum: f32 = (0..side * side)
                        .map(|k| f32::from(noise.at(bx + k % side, by + k / side)))
                        .sum();
                    (sum / (side * side) as f32 - 127.5).powi(2)
                })
                .sum();
            (sq / blocks as f32).sqrt()
        };
        let (eight, sixteen) = (scatter(8), scatter(16));
        assert!(eight < 0.4 * 73.9 / 8.0, "8 x 8 blocks scatter {eight}");
        assert!(
            sixteen < 0.3 * 73.9 / 16.0,
            "16 x 16 blocks scatter {sixteen}"
        );
        // And at a tenth's level its points keep apart: none touch.
        let few: Vec<(usize, usize)> = (0..CELLS)
            .map(|i| (i % TILE, i / TILE))
            .filter(|&(x, y)| noise.at(x, y) < 26)
            .collect();
        for (k, &(x, y)) in few.iter().enumerate() {
            for &(u, v) in &few[k + 1..] {
                let wrap = |d: usize| d.min(TILE - d);
                let (dx, dy) = (wrap(x.abs_diff(u)), wrap(y.abs_diff(v)));
                assert!(dx * dx + dy * dy > 1, "({x},{y}) and ({u},{v}) touch");
            }
        }
    }

    #[test]
    fn the_dither_gives_back_whole_steps_and_keeps_the_mean_between_them() {
        let noise = blue_noise();
        let mut out = vec![0u8; 2 * TILE * 4];
        for v in [
            0u16,
            1,
            77,
            128,
            200,
            255,
            256,
            3 * 256 + 37,
            40 * 256 + 255,
            TOP as u16,
        ] {
            let deep = vec![[v / 3, v / 2, v, 0]; TILE];
            let (mut sum, mut lo, mut hi) = (0u64, u8::MAX, 0u8);
            for y in 0..TILE {
                pack_row(&deep, noise, y, &mut out);
                for px in out.chunks_exact(4) {
                    sum += u64::from(px[2]);
                    lo = lo.min(px[2]);
                    hi = hi.max(px[2]);
                    assert_eq!(px[3], 0xff);
                }
            }
            let cells = (2 * TILE * TILE) as u64;
            // Only the steps either side, and on average exactly where the deep value lies.
            assert!(hi - lo <= 1, "{v}: {lo}..{hi}");
            assert_eq!(sum, u64::from(v) * cells / 256, "{v}");
            if v % 256 == 0 {
                assert_eq!((lo, hi), ((v / 256) as u8, (v / 256) as u8), "{v}");
            }
        }
    }

    #[test]
    fn the_identity_grade_changes_nothing_and_a_grade_does_what_it_says() {
        let identity = Grade::identity();
        assert!(identity.is_identity());
        let mut rng = Rng::new(3);
        for _ in 0..20_000 {
            let p = [0, 0, 0].map(|_: i32| rng.below(TOP as usize + 1) as i32);
            assert_eq!(identity.apply(p), p);
        }
        // A grade swapping red and blue and halving green, with a curve that leaves blue alone
        // and squares red and green: exactly at the nodes, closely between.
        let grade = Grade::new(
            |c, v| if c == 2 { v } else { v * v },
            |[r, g, b]| [b, 0.5 * g, r],
        );
        assert!(!grade.is_identity());
        for _ in 0..2000 {
            let p = [0, 0, 0].map(|_: i32| rng.below(TOP as usize + 1) as i32);
            let want = {
                let f = |v: i32| v as f32 / TOP as f32;
                [f(p[2]), 0.5 * f(p[1]).powi(2), f(p[0]).powi(2)]
            };
            let got = grade.apply(p).map(|v| v as f32 / TOP as f32);
            for c in 0..3 {
                assert!(
                    (got[c] - want[c]).abs() < 0.004,
                    "{p:?}: {got:?} vs {want:?}"
                );
            }
        }
        // In place on a row; the identity leaves it be.
        // Blue 200, green 10, red 100: red takes blue's 200, blue red's 100 squared.
        let mut row = vec![[256u16 * 200, 256 * 10, 256 * 100, 0]; 3];
        identity.row(&mut row);
        assert_eq!(row[0], [256 * 200, 256 * 10, 256 * 100, 0]);
        grade.row(&mut row);
        assert!(
            u32::from(row[0][RED]) > 3 * u32::from(row[0][BLUE]),
            "{:?}",
            row[0]
        );
    }

    #[test]
    fn deepened_rows_pack_back_to_the_same_bytes() {
        let noise = blue_noise();
        let mut rng = Rng::new(9);
        let row: Vec<u32> = (0..200)
            .map(|_| 0xff00_0000 | rng.next_u64() as u32 & 0xff_ffff)
            .collect();
        let mut deep = vec![[0u16; 4]; row.len()];
        deepen(&row, &mut deep);
        let mut out = vec![0u8; row.len() * 2 * 4];
        for y in [0, 1, 63, 64, 1000] {
            pack_row(&deep, noise, y, &mut out);
            for (x, px) in out.chunks_exact(4).enumerate() {
                assert_eq!(u32::from_le_bytes(px.try_into().unwrap()), row[x / 2]);
            }
        }
    }

    #[test]
    fn the_quick_pack_lays_the_same_bytes_as_the_plain_one() {
        let noise = blue_noise();
        let mut rng = Rng::new(11);
        for (k, width) in [1usize, 2, 7, 8, 9, 63, 64, 130, 1921]
            .into_iter()
            .enumerate()
        {
            let deep: Vec<[u16; 4]> = (0..width.div_ceil(2))
                .map(|_| [0; 4].map(|_: u16| rng.below(TOP as usize + 1) as u16))
                .collect();
            for y in [k, 64 + 3 * k] {
                let (mut quick, mut plain) = (vec![0u8; width * 4], vec![0u8; width * 4]);
                pack_row(&deep, noise, y, &mut quick);
                pack_plain(&deep, noise.row(y), &mut plain, 0);
                assert!(quick == plain, "width {width}, row {y}");
            }
        }
    }
}

#[cfg(test)]
mod probe {
    use super::*;
    use crate::skyfall::palette::bayer_threshold;

    /// Writes `pixels` (64 x 64, little-endian 0xAARRGGBB) as a binary PPM.
    fn ppm(path: &str, pixels: &[u8]) {
        let mut out = format!("P6\n{TILE} {TILE}\n255\n").into_bytes();
        for px in pixels.chunks_exact(4) {
            out.extend([px[2], px[1], px[0]]);
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    #[ignore = "a probe: writes a dark gradient rounded, ordered-dithered and blue-noise dithered"]
    fn probe_dither_crops() {
        let dir = std::env::var("PROBE_OUT").unwrap_or_else(|_| ".".into());
        // A night sky's blue, from about 1 % to 3 % luma left to right, deep.
        let deep_at = |x: usize| -> [u16; 4] {
            let v = 2.5 + 5.5 * x as f32 / (TILE - 1) as f32;
            [v * 1.6, v * 0.95, v * 0.7, 255.0].map(|c| (c * 256.0) as u16)
        };
        let row: Vec<[u16; 4]> = (0..TILE / 2).map(|x| deep_at(2 * x)).collect();
        let (mut rounded, mut ordered, mut blue) = (
            vec![0u8; TILE * TILE * 4],
            vec![0u8; TILE * TILE * 4],
            vec![0u8; TILE * TILE * 4],
        );
        for y in 0..TILE {
            let at = y * TILE * 4;
            pack_row(&row, blue_noise(), y, &mut blue[at..at + TILE * 4]);
            for x in 0..TILE {
                let d = row[x / 2];
                // Before: rounded to eight bits, and the old way, an ordered threshold at half
                // resolution, doubled.
                let t = (bayer_threshold(x / 2, y / 2) * 256.0) as u32;
                for c in 0..3 {
                    rounded[at + 4 * x + c] = ((u32::from(d[c]) + 128) >> 8) as u8;
                    ordered[at + 4 * x + c] = ((u32::from(d[c]) + t) >> 8).min(255) as u8;
                }
            }
        }
        ppm(&format!("{dir}/gradient-rounded.ppm"), &rounded);
        ppm(&format!("{dir}/gradient-ordered.ppm"), &ordered);
        ppm(&format!("{dir}/gradient-blue-noise.ppm"), &blue);
    }
}
