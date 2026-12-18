//! A radix-2 complex FFT, in 1D and in 2D (rows then columns), done in place in caller-owned
//! buffers, and the spectral synthesis of tileable 1/f^β fields with it.

use super::noise::Rng;

/// The plan for transforms of one power-of-two length.
pub struct Fft {
    n: usize,
    bit_reverse: Vec<u32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Fft {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two(), "FFT length {n} is not a power of two");
        let bits = n.trailing_zeros();
        let bit_reverse = (0..n as u32)
            .map(|i| {
                if bits == 0 {
                    0
                } else {
                    i.reverse_bits() >> (32 - bits)
                }
            })
            .collect();
        let angle = |k: usize| -2.0 * std::f64::consts::PI * k as f64 / n as f64;
        Self {
            n,
            bit_reverse,
            cos: (0..n / 2).map(|k| angle(k).cos() as f32).collect(),
            sin: (0..n / 2).map(|k| angle(k).sin() as f32).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Transforms `re` + i`im` in place. The inverse divides by the length, so forward then
    /// inverse returns the input.
    pub fn transform(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        assert!(
            re.len() == n && im.len() == n,
            "FFT buffers must hold {n} values"
        );
        for i in 0..n {
            let j = self.bit_reverse[i] as usize;
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { -1.0 } else { 1.0 };
        let mut size = 2;
        while size <= n {
            let half = size / 2;
            let stride = n / size;
            for start in (0..n).step_by(size) {
                for k in 0..half {
                    let (wr, wi) = (self.cos[k * stride], sign * self.sin[k * stride]);
                    let (a, b) = (start + k, start + k + half);
                    let tr = wr * re[b] - wi * im[b];
                    let ti = wr * im[b] + wi * re[b];
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            size *= 2;
        }
        if inverse {
            let scale = 1.0 / n as f32;
            re.iter_mut().chain(im.iter_mut()).for_each(|v| *v *= scale);
        }
    }
}

/// 2D transforms of an n x n row-major grid, with the column scratch preallocated.
pub struct Fft2 {
    fft: Fft,
    column_re: Vec<f32>,
    column_im: Vec<f32>,
}

impl Fft2 {
    pub fn new(n: usize) -> Self {
        Self {
            fft: Fft::new(n),
            column_re: vec![0.0; n],
            column_im: vec![0.0; n],
        }
    }

    /// Transforms every row, then every column, in place.
    pub fn transform(&mut self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.fft.len();
        assert!(
            re.len() == n * n && im.len() == n * n,
            "2D FFT buffers must hold {n}x{n}"
        );
        for (row_re, row_im) in re.chunks_exact_mut(n).zip(im.chunks_exact_mut(n)) {
            self.fft.transform(row_re, row_im, inverse);
        }
        for x in 0..n {
            for y in 0..n {
                self.column_re[y] = re[y * n + x];
                self.column_im[y] = im[y * n + x];
            }
            self.fft
                .transform(&mut self.column_re, &mut self.column_im, inverse);
            for y in 0..n {
                re[y * n + x] = self.column_re[y];
                im[y * n + x] = self.column_im[y];
            }
        }
    }
}

/// Two independent tileable n x n fields with a 1/f^β power spectrum: random phases with
/// amplitude f^(-β/2), DC removed, inverse transformed; the real and imaginary parts are the
/// two fields. Each is normalised to zero mean and unit standard deviation.
pub fn spectral_pair(fft: &mut Fft2, beta: f32, rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
    stretched_pair(fft, beta, 1.0, rng)
}

/// As [`spectral_pair`], with vertical frequencies counted `stretch` times over: power falls
/// away fast along y, so the fields stay smooth down a column and fine across it, in streaks.
pub fn stretched_pair(
    fft: &mut Fft2,
    beta: f32,
    stretch: f32,
    rng: &mut Rng,
) -> (Vec<f32>, Vec<f32>) {
    let n = fft.fft.len();
    let mut re = vec![0.0f32; n * n];
    let mut im = vec![0.0f32; n * n];
    let wrapped = |k: usize| k.min(n - k) as f32;
    for ky in 0..n {
        for kx in 0..n {
            let f = (wrapped(kx).powi(2) + (wrapped(ky) * stretch).powi(2)).sqrt();
            let phase = rng.unit() * std::f32::consts::TAU;
            if f == 0.0 {
                continue;
            }
            let amplitude = f.powf(-beta / 2.0);
            re[ky * n + kx] = amplitude * phase.cos();
            im[ky * n + kx] = amplitude * phase.sin();
        }
    }
    fft.transform(&mut re, &mut im, true);
    normalise(&mut re);
    normalise(&mut im);
    (re, im)
}

/// Two independent tileable n x n fields whose power lies on a ring: amplitude
/// exp(-(f - k0)^2 / 2 width^2), with vertical frequencies counted `stretch` times over. Cells
/// about n / k0 texels across, in rows along x when `stretch` is over 1: a mackerel sky.
pub fn ring_pair(
    fft: &mut Fft2,
    k0: f32,
    width: f32,
    stretch: f32,
    rng: &mut Rng,
) -> (Vec<f32>, Vec<f32>) {
    let n = fft.fft.len();
    let mut re = vec![0.0f32; n * n];
    let mut im = vec![0.0f32; n * n];
    let wrapped = |k: usize| k.min(n - k) as f32;
    for ky in 0..n {
        for kx in 0..n {
            let f = (wrapped(kx).powi(2) + (wrapped(ky) * stretch).powi(2)).sqrt();
            let phase = rng.unit() * std::f32::consts::TAU;
            if f == 0.0 {
                continue;
            }
            let off = (f - k0) / width;
            let amplitude = (-0.5 * off * off).exp();
            re[ky * n + kx] = amplitude * phase.cos();
            im[ky * n + kx] = amplitude * phase.sin();
        }
    }
    fft.transform(&mut re, &mut im, true);
    normalise(&mut re);
    normalise(&mut im);
    (re, im)
}

/// Shifts and scales `field` to zero mean and unit standard deviation.
pub fn normalise(field: &mut [f32]) {
    if field.is_empty() {
        return;
    }
    let n = field.len() as f64;
    let mean = field.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = field
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    let scale = if var > 0.0 { 1.0 / var.sqrt() } else { 0.0 };
    for v in field.iter_mut() {
        *v = ((f64::from(*v) - mean) * scale) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(n: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Rng::new(seed);
        (
            (0..n).map(|_| rng.range(-1.0, 1.0)).collect(),
            (0..n).map(|_| rng.range(-1.0, 1.0)).collect(),
        )
    }

    #[test]
    fn forward_then_inverse_returns_the_input() {
        for n in [1, 2, 8, 64, 256] {
            let fft = Fft::new(n);
            let (re0, im0) = signal(n, n as u64);
            let (mut re, mut im) = (re0.clone(), im0.clone());
            fft.transform(&mut re, &mut im, false);
            fft.transform(&mut re, &mut im, true);
            for i in 0..n {
                assert!((re[i] - re0[i]).abs() < 1e-4 && (im[i] - im0[i]).abs() < 1e-4);
            }
        }
        let mut fft2 = Fft2::new(256);
        let (re0, im0) = signal(256 * 256, 7);
        let (mut re, mut im) = (re0.clone(), im0.clone());
        fft2.transform(&mut re, &mut im, false);
        fft2.transform(&mut re, &mut im, true);
        let worst = re
            .iter()
            .zip(&re0)
            .chain(im.iter().zip(&im0))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "2D round trip is off by {worst}");
    }

    #[test]
    fn matches_a_direct_dft() {
        let n = 16;
        let (re0, im0) = signal(n, 3);
        let (mut re, mut im) = (re0.clone(), im0.clone());
        Fft::new(n).transform(&mut re, &mut im, false);
        for k in 0..n {
            let (mut sr, mut si) = (0.0f64, 0.0f64);
            for t in 0..n {
                let a = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
                sr += f64::from(re0[t]) * a.cos() - f64::from(im0[t]) * a.sin();
                si += f64::from(re0[t]) * a.sin() + f64::from(im0[t]) * a.cos();
            }
            assert!((re[k] as f64 - sr).abs() < 1e-4 && (im[k] as f64 - si).abs() < 1e-4);
        }
    }

    fn mean_step(field: &[f32], pairs: impl Iterator<Item = (usize, usize)>) -> f32 {
        let (mut sum, mut count) = (0.0, 0);
        for (a, b) in pairs {
            sum += (field[a] - field[b]).abs();
            count += 1;
        }
        sum / count as f32
    }

    #[test]
    fn synthesised_fields_tile_seamlessly() {
        let n = 256;
        let mut fft = Fft2::new(n);
        let (a, b) = spectral_pair(&mut fft, 2.7, &mut Rng::new(11));
        for field in [&a, &b] {
            let mean = field.iter().sum::<f32>() / field.len() as f32;
            let var = field.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / field.len() as f32;
            assert!(
                mean.abs() < 1e-4 && (var - 1.0).abs() < 1e-3,
                "{mean} {var}"
            );
            // Across the wrap (last column to first, last row to first) against the interior.
            let wrap_x = mean_step(field, (0..n).map(|y| (y * n + n - 1, y * n)));
            let wrap_y = mean_step(field, (0..n).map(|x| ((n - 1) * n + x, x)));
            let inner_x = mean_step(field, (0..n).map(|y| (y * n + n / 2, y * n + n / 2 + 1)));
            let inner_y = mean_step(
                field,
                (0..n).map(|x| ((n / 2) * n + x, (n / 2 + 1) * n + x)),
            );
            for (wrap, inner) in [(wrap_x, inner_x), (wrap_y, inner_y)] {
                let ratio = wrap / inner;
                assert!(
                    (0.6..1.6).contains(&ratio),
                    "wrap {wrap} vs interior {inner}"
                );
            }
        }
        // The two halves of the pair are different fields.
        let corr = a.iter().zip(&b).map(|(x, y)| x * y).sum::<f32>() / a.len() as f32;
        assert!(corr.abs() < 0.2, "{corr}");
    }

    #[test]
    fn a_ring_spectrum_makes_cells_of_its_size() {
        // Along x, a field of cells 16 texels across correlates negatively at half a cell
        // and positively again at a whole one; a 1/f field only falls away.
        let n = 128;
        let mut fft = Fft2::new(n);
        let mut rng = Rng::new(9);
        let (cells, _) = ring_pair(&mut fft, n as f32 / 16.0, 1.5, 1.0, &mut rng);
        let (smooth, _) = spectral_pair(&mut fft, 3.0, &mut rng);
        let lag = |field: &[f32], d: usize| {
            (0..n * n)
                .map(|i| field[i] * field[(i / n) * n + (i % n + d) % n])
                .sum::<f32>()
                / (n * n) as f32
        };
        let (half, whole) = (lag(&cells, 8), lag(&cells, 16));
        eprintln!(
            "RING lag 8 {half:.3}, lag 16 {whole:.3}; 1/f lag 8 {:.3}",
            lag(&smooth, 8)
        );
        // Measured -0.36 and 0.13: the ring's width loosens the cells' period a little.
        assert!(half < -0.2 && whole > 0.05, "{half} {whole}");
        assert!(lag(&smooth, 8) > 0.0);
    }

    #[test]
    fn steeper_spectra_are_smoother() {
        let n = 128;
        let mut fft = Fft2::new(n);
        let mut step = |beta| {
            let (field, _) = spectral_pair(&mut fft, beta, &mut Rng::new(4));
            mean_step(&field, (0..n * n - 1).map(|i| (i, i + 1)))
        };
        assert!(step(3.0) < step(2.4));
    }
}
