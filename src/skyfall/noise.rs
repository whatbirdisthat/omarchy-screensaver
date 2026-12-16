//! Seeded, deterministic randomness: a SplitMix64 generator and gradient noise (Perlin 2D and
//! 3D, fBm, ridged multifractal, and domain warp).

/// SplitMix64: small, fast, and the same sequence for a seed on every machine.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in [lo, hi).
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// Uniform in 0..n.
    pub fn below(&mut self, n: usize) -> usize {
        (((self.next_u64() >> 32) * n as u64) >> 32) as usize
    }
}

/// Improved Perlin noise over a seeded permutation, repeating every 256 units on each axis.
pub struct Perlin {
    perm: [u8; 512],
}

impl Perlin {
    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut table: [u8; 256] = std::array::from_fn(|i| i as u8);
        for i in (1..256).rev() {
            table.swap(i, rng.below(i + 1));
        }
        Self {
            perm: std::array::from_fn(|i| table[i & 255]),
        }
    }

    fn hash(&self, i: i32) -> usize {
        usize::from(self.perm[(i & 255) as usize])
    }

    /// 2D noise in [-1, 1], zero at integer points.
    pub fn noise2(&self, x: f32, y: f32) -> f32 {
        let (xi, yi) = (x.floor() as i32, y.floor() as i32);
        let (xf, yf) = (x - x.floor(), y - y.floor());
        let (u, v) = (fade(xf), fade(yf));
        let corner = |dx: i32, dy: i32| {
            let h = self.hash(self.hash(xi + dx) as i32 + yi + dy);
            grad2(h, xf - dx as f32, yf - dy as f32)
        };
        let a = lerp(corner(0, 0), corner(1, 0), u);
        let b = lerp(corner(0, 1), corner(1, 1), u);
        lerp(a, b, v).clamp(-1.0, 1.0)
    }

    /// 3D noise in [-1, 1], zero at integer points.
    pub fn noise3(&self, x: f32, y: f32, z: f32) -> f32 {
        let (xi, yi, zi) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
        let (xf, yf, zf) = (x - x.floor(), y - y.floor(), z - z.floor());
        let (u, v, w) = (fade(xf), fade(yf), fade(zf));
        let corner = |dx: i32, dy: i32, dz: i32| {
            let h = self.hash(self.hash(self.hash(xi + dx) as i32 + yi + dy) as i32 + zi + dz);
            grad3(h, xf - dx as f32, yf - dy as f32, zf - dz as f32)
        };
        let x00 = lerp(corner(0, 0, 0), corner(1, 0, 0), u);
        let x10 = lerp(corner(0, 1, 0), corner(1, 1, 0), u);
        let x01 = lerp(corner(0, 0, 1), corner(1, 0, 1), u);
        let x11 = lerp(corner(0, 1, 1), corner(1, 1, 1), u);
        lerp(lerp(x00, x10, v), lerp(x01, x11, v), w).clamp(-1.0, 1.0)
    }

    /// Fractal Brownian motion: `octaves` of 2D noise, each `lacunarity` times the frequency
    /// and `gain` times the amplitude of the last, normalised back into [-1, 1].
    pub fn fbm2(&self, x: f32, y: f32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
        let (mut sum, mut norm, mut amp, mut freq) = (0.0, 0.0, 1.0, 1.0);
        for octave in 0..octaves {
            // Each octave is offset so their zeros at integer points don't line up.
            let shift = octave as f32 * 17.13;
            sum += amp * self.noise2(x * freq + shift, y * freq - shift);
            norm += amp;
            amp *= gain;
            freq *= lacunarity;
        }
        if norm > 0.0 { sum / norm } else { 0.0 }
    }

    /// 3D fBm, as [`Perlin::fbm2`].
    pub fn fbm3(&self, x: f32, y: f32, z: f32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
        let (mut sum, mut norm, mut amp, mut freq) = (0.0, 0.0, 1.0, 1.0);
        for octave in 0..octaves {
            let shift = octave as f32 * 17.13;
            sum += amp * self.noise3(x * freq + shift, y * freq - shift, z * freq + shift);
            norm += amp;
            amp *= gain;
            freq *= lacunarity;
        }
        if norm > 0.0 { sum / norm } else { 0.0 }
    }

    /// Ridged multifractal in [0, 1]: sharp crests where the noise crosses zero, each octave
    /// weighted by the one before so detail gathers on the ridges.
    pub fn ridged2(&self, x: f32, y: f32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
        let (mut sum, mut norm, mut amp, mut freq, mut weight) = (0.0, 0.0, 1.0, 1.0, 1.0f32);
        for octave in 0..octaves {
            let shift = octave as f32 * 17.13;
            let ridge = 1.0 - self.noise2(x * freq + shift, y * freq - shift).abs();
            let ridge = ridge * ridge * weight;
            weight = (ridge * 2.0).clamp(0.0, 1.0);
            sum += amp * ridge;
            norm += amp;
            amp *= gain;
            freq *= lacunarity;
        }
        if norm > 0.0 {
            (sum / norm).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// fBm sampled at a point pushed by `strength` times two further fBm fields: the domain
    /// warp that turns blobs into swirls. In [-1, 1].
    pub fn warp2(&self, x: f32, y: f32, strength: f32, octaves: u32) -> f32 {
        let wx = self.fbm2(x + 5.2, y + 1.3, octaves, 2.0, 0.5);
        let wy = self.fbm2(x - 1.7, y + 9.2, octaves, 2.0, 0.5);
        self.fbm2(x + strength * wx, y + strength * wy, octaves, 2.0, 0.5)
    }
}

fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn grad2(hash: usize, x: f32, y: f32) -> f32 {
    match hash & 7 {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
        4 => x,
        5 => -x,
        6 => y,
        _ => -y,
    }
}

fn grad3(hash: usize, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples() -> impl Iterator<Item = (f32, f32, f32)> {
        (0..4000).map(|i| {
            let i = i as f32;
            (i * 0.137 - 91.0, i * 0.071 + 13.0, i * 0.053 - 7.0)
        })
    }

    #[test]
    fn noise_is_deterministic_for_a_seed_and_differs_between_seeds() {
        let (a, b, c) = (Perlin::new(5), Perlin::new(5), Perlin::new(6));
        let mut differs = false;
        for (x, y, z) in samples() {
            assert_eq!(a.noise2(x, y), b.noise2(x, y));
            assert_eq!(a.noise3(x, y, z), b.noise3(x, y, z));
            assert_eq!(a.warp2(x, y, 1.5, 3), b.warp2(x, y, 1.5, 3));
            differs |= a.noise2(x, y) != c.noise2(x, y);
        }
        assert!(differs);
        let (mut r, mut s) = (Rng::new(9), Rng::new(9));
        assert!((0..100).all(|_| r.next_u64() == s.next_u64()));
    }

    #[test]
    fn noise_stays_in_range_and_uses_it() {
        let p = Perlin::new(1);
        let (mut lo, mut hi) = (0.0f32, 0.0f32);
        for (x, y, z) in samples() {
            for v in [
                p.noise2(x, y),
                p.noise3(x, y, z),
                p.fbm2(x, y, 5, 2.0, 0.5),
                p.fbm3(x, y, z, 4, 2.0, 0.5),
                p.warp2(x, y, 2.0, 3),
            ] {
                assert!((-1.0..=1.0).contains(&v), "{v}");
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let r = p.ridged2(x, y, 5, 2.0, 0.5);
            assert!((0.0..=1.0).contains(&r), "{r}");
        }
        assert!(lo < -0.4 && hi > 0.4, "noise spans only {lo}..{hi}");
        assert_eq!(p.noise2(3.0, -7.0), 0.0);
        assert_eq!(p.noise3(3.0, -7.0, 2.0), 0.0);
    }

    #[test]
    fn noise_is_continuous() {
        let p = Perlin::new(2);
        for (x, y, z) in samples() {
            assert!((p.noise2(x, y) - p.noise2(x + 1e-3, y)).abs() < 0.01);
            assert!((p.noise3(x, y, z) - p.noise3(x, y, z + 1e-3)).abs() < 0.01);
        }
    }

    #[test]
    fn rng_ranges_hold() {
        let mut rng = Rng::new(3);
        for _ in 0..10_000 {
            let u = rng.unit();
            assert!((0.0..1.0).contains(&u));
            assert!(rng.below(7) < 7);
            let r = rng.range(-2.0, 3.0);
            assert!((-2.0..3.0).contains(&r));
        }
    }
}
