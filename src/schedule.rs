//! Sampling schedule, timestep conditioning and noise.
use crate::{
    cuda::Result,
    host::{self, rb, Store},
};

/// Inverse of the standard normal CDF in f64: Acklam's approximation and one Halley step.
pub fn ndtri(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
                         -3.066479806614716e+01, 2.506628277459239e+00];
    const B: [f64; 5] = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
                         -1.328068155288572e+01];
    const C: [f64; 6] = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
                         4.374664141464968e+00, 2.938163982698783e+00];
    const D: [f64; 4] = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    let mut x = if p < 0.02425 {
        tail((-2.0 * p.ln()).sqrt())
    } else if p <= 1.0 - 0.02425 {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    };
    // Halley refinement to full double precision.
    let e = 0.5 * libm::erfc(-x / std::f64::consts::SQRT_2) - p;
    let u = e * (2.0 * std::f64::consts::PI).sqrt() * (x * x / 2.0).exp();
    x -= u / (1.0 + x * u / 2.0);
    x
}

/// The flow-matching times of a sampling run: entry i is the schedule at step interval i/steps,
/// as the reference computes it (float32 linspace, float64 schedule, float32 result).
pub fn times(width: usize, height: usize, steps: usize, mu: f64, std: f64, alpha: f64) -> Vec<f32> {
    let mean = mu + alpha * ((width * height) as f64 / (512.0 * 512.0)).ln();
    let t_min = 1.0 / (1.0 + (0.5 * 18.0f64).exp());
    let t_max = 1.0 / (1.0 + (0.5 * -15.0f64).exp());
    let step = 1.0f32 / steps as f32;
    let half = (steps + 1) / 2;
    (0..=steps)
        .map(|i| {
            // torch.linspace(0, 1, steps + 1) in float32.
            let u = if i < half { step * i as f32 } else { 1.0 - step * (steps - i) as f32 };
            let y = mean + std * ndtri(u as f64);
            let t = 1.0 - 1.0 / (1.0 + (-y).exp());
            t.clamp(t_min, t_max) as f32
        })
        .collect()
}

pub const LAYERS: usize = 34;
pub const DIM: usize = 4608;
const ADA: usize = 512;

/// AdaLN values for every step of a run, BF16-rounded like the reference's BF16 Linears.
/// layer[s][l] = [1 + scale_msa, tanh(gate_msa), 1 + scale_mlp, tanh(gate_mlp)] (4 x DIM);
/// last[s] = 1 + final scale (DIM).
pub struct Mods {
    pub t: Vec<f32>,
    /// Euler step sizes: the next time minus this one, in f64, then f32 (like the reference).
    pub dt: Vec<f32>,
    pub layer: Vec<f32>,
    pub last: Vec<f32>,
}

/// Step s runs the model at t = times[steps - s] and moves to times[steps - s - 1].
pub fn mods(store: &Store, times: &[f32]) -> Result<Mods> {
    let steps = times.len() - 1;
    let ts: Vec<f32> = (0..steps).map(|s| times[steps - s]).collect();
    // Timestep embedding: t is cast to BF16 by the model, then embedded in float32.
    let half = DIM / 2;
    let freq = (1e4f64).ln() / (half - 1) as f64;
    let mut emb = vec![0f32; steps * DIM];
    for (s, &t) in ts.iter().enumerate() {
        let scaled = 1e4f32 * rb(t);
        for i in 0..half {
            let f = ((i as f32) * (-freq as f32)).exp();
            let a = scaled * f;
            emb[s * DIM + i] = rb((a as f64).sin() as f32);
            emb[s * DIM + half + i] = rb((a as f64).cos() as f32);
        }
    }
    let w = |n: &str, shape: &[usize]| store.bf16(n, shape);
    let h = host::linear(&emb, steps, w("t_embedding.mlp_in.weight", &[DIM, DIM])?,
                         Some(w("t_embedding.mlp_in.bias", &[DIM])?), DIM, DIM);
    let h: Vec<f32> = h.iter().map(|&x| rb(host::silu(x))).collect();
    let h = host::linear(&h, steps, w("t_embedding.mlp_out.weight", &[DIM, DIM])?,
                         Some(w("t_embedding.mlp_out.bias", &[DIM])?), DIM, DIM);
    let a = host::linear(&h, steps, w("adaln_proj.weight", &[ADA, DIM])?, Some(w("adaln_proj.bias", &[ADA])?), ADA, DIM);
    let ada: Vec<f32> = a.iter().map(|&x| rb(host::silu(x))).collect();

    let mut layer = vec![0f32; steps * LAYERS * 4 * DIM];
    for l in 0..LAYERS {
        let m = host::linear(&ada, steps, w(&format!("layers.{l}.adaln_modulation.weight"), &[4 * DIM, ADA])?,
                             Some(w(&format!("layers.{l}.adaln_modulation.bias"), &[4 * DIM])?), 4 * DIM, ADA);
        for s in 0..steps {
            let src = &m[s * 4 * DIM..(s + 1) * 4 * DIM];
            let dst = &mut layer[(s * LAYERS + l) * 4 * DIM..(s * LAYERS + l + 1) * 4 * DIM];
            for c in 0..4 * DIM {
                dst[c] = if (c / DIM) % 2 == 0 { rb(1.0 + src[c]) } else { rb(src[c].tanh()) };
            }
        }
    }
    let c: Vec<f32> = ada.iter().map(|&x| rb(host::silu(x))).collect();
    let f = host::linear(&c, steps, w("final_layer.adaln_modulation.weight", &[DIM, ADA])?,
                         Some(w("final_layer.adaln_modulation.bias", &[DIM])?), DIM, ADA);
    let last = f.iter().map(|&x| rb(1.0 + x)).collect();
    let dt = (0..steps).map(|s| (times[steps - s - 1] as f64 - times[steps - s] as f64) as f32).collect();
    Ok(Mods { t: ts, dt, layer, last })
}

/// xoshiro256++ seeded through SplitMix64, with Box-Muller normals.
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        Rng { s: [next(), next(), next(), next()] }
    }

    fn next(&mut self) -> u64 {
        let r = (self.s[0].wrapping_add(self.s[3])).rotate_left(23).wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }

    /// Uniform in (0, 1].
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) + 1) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    pub fn normals(&mut self, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n + 1);
        while out.len() < n {
            let r = (-2.0 * self.uniform().ln()).sqrt();
            let a = 2.0 * std::f64::consts::PI * self.uniform();
            out.push((r * a.cos()) as f32);
            out.push((r * a.sin()) as f32);
        }
        out.truncate(n);
        out
    }
}
