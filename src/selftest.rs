//! Kernel checks against CPU references on random data. `ideogram-serve selftest`.
use crate::{
    ck,
    cuda::{self, Dev, Result},
    host::{self, bf16_to_f32, e4m3_to_f32, f32_to_bf16, rb},
    schedule::Rng,
    stack::{self, Ctx, Format, Plan},
};
use std::ptr::{null, null_mut};

struct T {
    ctx: Ctx,
    rng: Rng,
    failed: usize,
    /// The FP8 GEMMs are CUTLASS SM120 kernels: checked on RTX 50 and RTX PRO Blackwell only.
    fp8: bool,
}

impl T {
    fn bf16(&mut self, n: usize, scale: f32) -> Vec<u16> {
        self.rng.normals(n).iter().map(|&x| f32_to_bf16(x * scale)).collect()
    }
    fn up16(&self, v: &[u16]) -> Result<Dev> {
        Dev::from_host(host::as_bytes(v), self.ctx.s)
    }
    fn down16(&self, d: &Dev, n: usize) -> Result<Vec<f32>> {
        let mut b = vec![0u8; n * 2];
        d.download(&mut b, self.ctx.s)?;
        Ok((0..n).map(|i| host::bf16_at(&b, i)).collect())
    }
    fn down32(&self, d: &Dev, n: usize) -> Result<Vec<f32>> {
        let mut b = vec![0u8; n * 4];
        d.download(&mut b, self.ctx.s)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    /// Max |got - want| relative to max |want|.
    fn check(&mut self, name: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len());
        let peak = want.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-6);
        let err = got.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let bad = got.iter().any(|x| !x.is_finite());
        let ok = !bad && err / peak <= tol;
        if !ok {
            self.failed += 1;
        }
        println!("{} {name}: max err {:.3e} (relative {:.2e}, tolerance {tol:.0e}){}", if ok { "ok  " } else { "FAIL" },
                 err, err / peak, if bad { " NON-FINITE" } else { "" });
    }
    /// Relative L2 error, for 8-bit paths whose worst element says little.
    fn check_l2(&mut self, name: &str, got: &[f32], want: &[f32], tol: f64) {
        assert_eq!(got.len(), want.len());
        let num: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum::<f64>().max(1e-30);
        let rel = (num / den).sqrt();
        let ok = rel.is_finite() && rel <= tol;
        if !ok {
            self.failed += 1;
        }
        println!("{} {name}: relative L2 err {rel:.2e} (tolerance {tol:.0e})", if ok { "ok  " } else { "FAIL" });
    }
}

fn f(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| bf16_to_f32(b)).collect()
}

pub fn run(device: i32) -> Result<()> {
    cuda::set_device(device)?;
    let (major, minor) = cuda::compute_capability(device)?;
    let mut t = T { ctx: Ctx::new()?, rng: Rng::new(7), failed: 0, fp8: major == 12 };
    println!("sm_{major}{minor}{}", if t.fp8 { "" } else { ": FP8 GEMM checks skipped, they need SM120" });
    e4m3(&mut t)?;
    gemms(&mut t)?;
    attention(&mut t, false)?;
    attention(&mut t, true)?;
    if t.fp8 {
        attention8(&mut t)?;
    }
    norms(&mut t)?;
    conv(&mut t)?;
    println!("{}", if t.failed == 0 { "all checks passed".to_string() } else { format!("{} checks FAILED", t.failed) });
    if t.failed == 0 { Ok(()) } else { Err("selftest failed".into()) }
}

fn e4m3(t: &mut T) -> Result<()> {
    // Every representable magnitude, midpoints between them, and random values.
    let mut vals: Vec<f32> = (0..=0x7eu8).map(e4m3_to_f32).collect();
    let mids: Vec<f32> = vals.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    vals.extend(mids);
    vals.extend([500.0, 1e9, f32::INFINITY, 1e-30, 0.0]);
    vals.extend(t.rng.normals(10000).iter().map(|x| x * 100.0));
    let n = vals.len();
    let all: Vec<f32> = vals.iter().copied().chain(vals.iter().map(|x| -x)).collect();
    let mismatch = all.iter().filter(|&&x| host::e4m3(x) != stack::e4m3_fast(x)).count();
    println!("{} e4m3 host encoders agree on {} values ({mismatch} differ)", if mismatch == 0 { "ok  " } else { "FAIL" },
             2 * n);
    t.failed += (mismatch != 0) as usize;

    // GPU weight quantization must produce the same bytes and scales as CPU packing.
    let (rows, k) = (96, 512);
    let w = t.bf16(rows * k, 0.05);
    let mut p = Plan::default();
    let at = p.mat(rows, k, Format::Fp8);
    let mut blob = vec![0u8; p.size];
    stack::pack_mat(&mut blob, at, Format::Fp8, &[host::as_bytes(&w)]);
    let dw = t.up16(&w)?;
    let q = Dev::new(rows * k)?;
    let sc = Dev::new(rows * 4)?;
    ck!(cuda::ig_quant_weight(rows as i32, k as i32, dw.ptr, q.ptr, sc.f32(), t.ctx.s));
    let mut gq = vec![0u8; rows * k];
    q.download(&mut gq, t.ctx.s)?;
    let gs = t.down32(&sc, rows)?;
    let cs: Vec<f32> = blob[at.s..at.s + rows * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let same = gq == blob[at.w..at.w + rows * k] && gs == cs;
    println!("{} E4M3 weight packing: GPU and CPU bytes {}", if same { "ok  " } else { "FAIL" },
             if same { "identical" } else { "differ" });
    t.failed += (!same) as usize;
    Ok(())
}

fn gemms(t: &mut T) -> Result<()> {
    let s = t.ctx.s;
    for &(m, n, k) in &[(300usize, 384usize, 512usize), (40, 256, 4608), (1100, 640, 1024)] {
        let x = t.bf16(m * k, 1.0);
        let w = t.bf16(n * k, 0.05);
        let bias = t.bf16(n, 0.5);
        let (dx, dw, db) = (t.up16(&x)?, t.up16(&w)?, t.up16(&bias)?);
        let (xf, wf) = (f(&x), f(&w));
        // BF16 with bias.
        let y = Dev::new(m * n * 2)?;
        t.ctx.gemm(m, dx.ptr, k, dw.ptr, n, k, db.ptr, y.ptr, n)?;
        let got = t.down16(&y, m * n)?;
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let d: f64 = (0..k).map(|l| xf[i * k + l] as f64 * wf[j * k + l] as f64).sum();
                want[i * n + j] = (d + bf16_to_f32(bias[j]) as f64) as f32;
            }
        }
        t.check(&format!("bf16 gemm {m}x{n}x{k} + bias"), &got, &want, 1e-2);
        if !t.fp8 {
            continue;
        }

        // FP8: quantize x on the GPU (per row), w on the CPU (per output channel).
        let xq = Dev::new(m * k)?;
        let xs = Dev::new(m * 4)?;
        ck!(cuda::ig_quant_rows(m as i32, k as i32, dx.ptr, xq.ptr, xs.f32(), s));
        let mut p = Plan::default();
        let at = p.mat(n, k, Format::Fp8);
        let mut blob = vec![0u8; p.size];
        stack::pack_mat(&mut blob, at, Format::Fp8, &[host::as_bytes(&w)]);
        let dblob = Dev::from_host(&blob, s)?;
        let (wq, ws) = stack::w_at(dblob.ptr as *const u8, at);
        t.ctx.gemm_fp8(m, xq.ptr, xs.f32(), wq, ws, n, k, y.ptr, n)?;
        let got = t.down16(&y, m * n)?;
        let mut hq = vec![0u8; m * k];
        xq.download(&mut hq, s)?;
        let hs = t.down32(&xs, m)?;
        let wsc: Vec<f32> =
            blob[at.s..at.s + n * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let d: f64 = (0..k)
                    .map(|l| e4m3_to_f32(hq[i * k + l]) as f64 * e4m3_to_f32(blob[at.w + j * k + l]) as f64)
                    .sum();
                want[i * n + j] = (d * hs[i] as f64 * wsc[j] as f64) as f32;
            }
        }
        t.check(&format!("fp8 gemm {m}x{n}x{k} (exact operands)"), &got, &want, 1e-2);
        // And against the unquantized product: the FP8 error itself.
        let mut full = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                full[i * n + j] = (0..k).map(|l| xf[i * k + l] as f64 * wf[j * k + l] as f64).sum::<f64>() as f32;
            }
        }
        t.check(&format!("fp8 gemm {m}x{n}x{k} vs bf16 math"), &got, &full, 8e-2);
    }
    // k x n weights, FP32 output (the VAE attention products).
    let (m, n, k) = (130, 512, 300);
    let x = t.bf16(m * k, 1.0);
    let w = t.bf16(k * n, 0.1);
    let (dx, dw) = (t.up16(&x)?, t.up16(&w)?);
    let y = Dev::new(m * n * 4)?;
    ck!(cuda::ig_gemm_bf16(t.ctx.lt, m as i32, n as i32, k as i32, dx.ptr, k as i32, dw.ptr, n as i32, 1, null(), y.ptr,
                           n as i32, 1, 1.0, 0.0, t.ctx.work.ptr, t.ctx.work.bytes, s));
    let got = t.down32(&y, m * n)?;
    let (xf, wf) = (f(&x), f(&w));
    let want: Vec<f32> = (0..m * n)
        .map(|e| (0..k).map(|l| xf[(e / n) * k + l] as f64 * wf[l * n + e % n] as f64).sum::<f64>() as f32)
        .collect();
    t.check("bf16 gemm k-major weights, f32 out", &got, &want, 1e-4);
    Ok(())
}

fn attention(t: &mut T, text: bool) -> Result<()> {
    let (n, qh, kh, d) = if text { (150usize, 4usize, 2usize, 128usize) } else { (200, 2, 2, 256) };
    let width = (qh + 2 * kh) * d;
    let qkv = t.bf16(n * width, 1.0);
    let dq = t.up16(&qkv)?;
    let out = Dev::new(n * qh * d * 2)?;
    if text {
        ck!(cuda::ig_attention_text(dq.ptr, out.ptr, n as i32, qh as i32, kh as i32, t.ctx.s));
    } else {
        ck!(cuda::ig_attention_dit(dq.ptr, out.ptr, n as i32, qh as i32, t.ctx.s));
    }
    let got = t.down16(&out, n * qh * d)?;
    let x = f(&qkv);
    let mut want = vec![0f32; n * qh * d];
    let scale = 1.0 / (d as f64).sqrt();
    for h in 0..qh {
        let kvh = h / (qh / kh);
        for i in 0..n {
            let keys = if text { i + 1 } else { n };
            let q = &x[i * width + h * d..][..d];
            let sc: Vec<f64> = (0..keys)
                .map(|j| {
                    let kk = &x[j * width + (qh + kvh) * d..][..d];
                    q.iter().zip(kk).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale
                })
                .collect();
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
            let sum: f64 = e.iter().sum();
            for c in 0..d {
                let v: f64 = (0..keys).map(|j| e[j] * x[j * width + (qh + kh + kvh) * d + c] as f64).sum();
                want[i * qh * d + h * d + c] = (v / sum) as f32;
            }
        }
    }
    t.check(if text { "attention text causal GQA d128" } else { "attention dit d256" }, &got, &want, 2e-2);
    Ok(())
}

/// The FP8 transformer's 8-bit attention (QK norm + RoPE fused) against the BF16 path on the same input.
fn attention8(t: &mut T) -> Result<()> {
    let s = t.ctx.s;
    let (n, heads, d) = (200usize, 2usize, 256usize);
    let stride = 3 * heads * d;
    let qkv = t.bf16(n * stride, 1.0);
    let (gq, gk) = (t.bf16(d, 2.0), t.bf16(d, 2.0));
    let ang: Vec<f32> = t.rng.normals(n * d / 2).iter().map(|a| a * 3.0).collect();
    let mut cs = vec![0f32; n * d];
    for p in 0..n {
        for j in 0..d / 2 {
            cs[p * d + j] = rb(ang[p * d / 2 + j].cos());
            cs[p * d + d / 2 + j] = rb(ang[p * d / 2 + j].sin());
        }
    }
    let (dqkv, dgq, dgk, dcs) = (t.up16(&qkv)?, t.up16(&gq)?, t.up16(&gk)?, stack::dev_f32(&cs, s)?);
    let (mut qk8, mut v8) = (0usize, 0usize);
    unsafe { cuda::ig_attention8_bytes(n as i32, heads as i32, &mut qk8, &mut v8) };
    let (qkb, vb, out, want) = (Dev::new(qk8)?, Dev::new(v8)?, Dev::new(n * heads * d * 2)?, Dev::new(n * heads * d * 2)?);
    ck!(cuda::ig_attention8(dqkv.ptr, out.ptr, n as i32, heads as i32, dgq.ptr, dgk.ptr, dcs.f32(), 1e-5, qkb.ptr, qk8,
                            vb.ptr, v8, s));
    let got = t.down16(&out, n * heads * d)?;

    // Split across two GPUs: each quantizes its rows into the shared buffers, then computes its queries; the result
    // must be the same bytes.
    let out2 = Dev::new(n * heads * d * 2)?;
    qkb.zero(s)?;
    vb.zero(s)?;
    let parts = [(0usize, 128usize), (128, n.next_multiple_of(64))];
    for (r0, r1) in parts {
        ck!(cuda::ig_attention8_prep(dqkv.at(r0 * stride * 2), r0 as i32, r1 as i32, n as i32, heads as i32, dgq.ptr,
                                     dgk.ptr, dcs.f32(), 1e-5, qkb.ptr, qk8, vb.ptr, v8, s));
    }
    for (r0, r1) in parts {
        ck!(cuda::ig_attention8_rows(r0 as i32, r1 as i32, n as i32, heads as i32, qkb.ptr, vb.ptr,
                                     out2.at(r0 * heads * d * 2), s));
    }
    let split = t.down16(&out2, n * heads * d)?;
    let same = split.iter().zip(&got).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    println!("{} attention dit 8-bit in two row ranges gives the same bytes ({same} of {})",
             if same == got.len() { "ok  " } else { "FAIL" }, got.len());
    t.failed += (same != got.len()) as usize;

    ck!(cuda::ig_qk_norm_rope(n as i32, dqkv.ptr, stride as i32, heads as i32, heads as i32, d as i32, dgq.ptr, dgk.ptr,
                              dcs.f32(), 1e-5, s));
    ck!(cuda::ig_attention_dit(dqkv.ptr, want.ptr, n as i32, heads as i32, s));
    let want = t.down16(&want, n * heads * d)?;
    t.check_l2("attention dit 8-bit (int8 qk, e4m3 pv) vs bf16", &got, &want, 1e-1);
    Ok(())
}

fn norms(t: &mut T) -> Result<()> {
    let s = t.ctx.s;
    let (rows, width) = (7usize, 4608usize);
    let x = t.bf16(rows * width, 2.0);
    let g = t.bf16(width, 0.3);
    let m: Vec<f32> = t.rng.normals(width).iter().map(|v| rb(1.0 + 0.2 * v)).collect();
    let (dx, dg, dm) = (t.up16(&x)?, t.up16(&g)?, stack::dev_f32(&m, s)?);
    let y = Dev::new(rows * width * 2)?;
    ck!(cuda::ig_rms_mod(rows as i32, width as i32, dx.ptr, dg.ptr, dm.f32(), 1e-5, y.ptr, null_mut(), null_mut(), s));
    let got = t.down16(&y, rows * width)?;
    let (xf, gf) = (f(&x), f(&g));
    let mut want = vec![0f32; rows * width];
    for r in 0..rows {
        let row = &xf[r * width..][..width];
        let inv = 1.0 / ((row.iter().map(|v| v * v).sum::<f32>() / width as f32 + 1e-5).sqrt());
        for c in 0..width {
            want[r * width + c] = rb(rb(rb(row[c] * inv) * gf[c]) * m[c]);
        }
    }
    t.check("rms norm * gain * (1 + scale)", &got, &want, 1e-2);

    // q/k RMSNorm + rotary on a [q | k | v] row layout.
    let (n, heads, d) = (9usize, 3usize, 256usize);
    let stride = 3 * heads * d;
    let qkv = t.bf16(n * stride, 1.0);
    let gq = t.bf16(d, 0.5);
    let gk = t.bf16(d, 0.5);
    let ang: Vec<f32> = t.rng.normals(n * d / 2).iter().map(|a| a * 3.0).collect();
    let mut cs = vec![0f32; n * d];
    for p in 0..n {
        for j in 0..d / 2 {
            cs[p * d + j] = rb(ang[p * d / 2 + j].cos());
            cs[p * d + d / 2 + j] = rb(ang[p * d / 2 + j].sin());
        }
    }
    let (dqkv, dgq, dgk, dcs) = (t.up16(&qkv)?, t.up16(&gq)?, t.up16(&gk)?, stack::dev_f32(&cs, s)?);
    ck!(cuda::ig_qk_norm_rope(n as i32, dqkv.ptr, stride as i32, heads as i32, heads as i32, d as i32, dgq.ptr, dgk.ptr,
                              dcs.f32(), 1e-5, s));
    let got = t.down16(&dqkv, n * stride)?;
    let mut want = f(&qkv);
    let half = d / 2;
    for p in 0..n {
        for h in 0..2 * heads {
            let g = if h < heads { f(&gq) } else { f(&gk) };
            let o = p * stride + h * d;
            let v: Vec<f32> = want[o..o + d].to_vec();
            let inv = 1.0 / ((v.iter().map(|a| a * a).sum::<f32>() / d as f32 + 1e-5).sqrt());
            let nv: Vec<f32> = (0..d).map(|j| rb(rb(v[j] * inv) * g[j])).collect();
            for j in 0..half {
                let (c, sn) = (cs[p * d + j], cs[p * d + half + j]);
                want[o + j] = rb(rb(nv[j] * c) + rb(-nv[half + j] * sn));
                want[o + half + j] = rb(rb(nv[half + j] * c) + rb(nv[j] * sn));
            }
        }
    }
    t.check("qk rms norm + rope", &got, &want, 1e-2);

    // SwiGLU to E4M3 rows: compare the dequantized result.
    let (rows, ff) = (5usize, 12288usize);
    let ab = t.bf16(rows * 2 * ff, 2.0);
    let dab = t.up16(&ab)?;
    let q = Dev::new(rows * ff)?;
    let qs = Dev::new(rows * 4)?;
    ck!(cuda::ig_swiglu(rows as i32, ff as i32, dab.ptr, null_mut(), q.ptr, qs.f32(), s));
    let mut hq = vec![0u8; rows * ff];
    q.download(&mut hq, s)?;
    let hs = t.down32(&qs, rows)?;
    let got: Vec<f32> = (0..rows * ff).map(|i| e4m3_to_f32(hq[i]) * hs[i / ff]).collect();
    let abf = f(&ab);
    let want: Vec<f32> = (0..rows * ff)
        .map(|i| {
            let (r, c) = (i / ff, i % ff);
            let a = abf[r * 2 * ff + c];
            rb(rb(host::silu(a)) * abf[r * 2 * ff + ff + c])
        })
        .collect();
    t.check("swiglu -> e4m3 rows", &got, &want, 7e-2);
    Ok(())
}

fn conv(t: &mut T) -> Result<()> {
    let s = t.ctx.s;
    // (h, w, c, k, pad, stride, output rows per band; 0 leaves one band at these sizes).
    for &(h, w, c, k, pad, st, rows) in &[(12usize, 10usize, 32usize, 16usize, 1usize, 1usize, 0i32), (9, 11, 8, 8, 1, 1, 0),
                                          (16, 16, 64, 128, 1, 1, 0), (17, 13, 32, 32, 0, 2, 0), (17, 13, 32, 32, 1, 1, 4),
                                          (17, 13, 32, 32, 0, 2, 3), (12, 10, 8, 8, 1, 1, 5)] {
        let (oh, ow) = ((h + 2 * pad - 3) / st + 1, (w + 2 * pad - 3) / st + 1);
        let x = t.bf16(h * w * c, 1.0);
        let wt = t.bf16(k * 9 * c, 0.1);
        let b = t.bf16(k, 0.5);
        let (dx, dw, db) = (t.up16(&x)?, t.up16(&wt)?, t.up16(&b)?);
        let y = Dev::new(oh * ow * k * 2)?;
        ck!(cuda::ig_conv2d_rows(rows, h as i32, w as i32, c as i32, k as i32, 3, pad as i32, st as i32, dx.ptr, dw.ptr,
                                 db.ptr, 1, y.ptr, t.ctx.work.ptr, t.ctx.work.bytes, s));
        let got = t.down16(&y, oh * ow * k)?;
        let (xf, wf, bf) = (f(&x), f(&wt), f(&b));
        let mut want = vec![0f32; oh * ow * k];
        for oy in 0..oh {
            for ox in 0..ow {
                for o in 0..k {
                    let mut acc = bf[o] as f64;
                    for r in 0..3 {
                        for q in 0..3 {
                            let (iy, ix) = ((oy * st) as i64 + r as i64 - pad as i64, (ox * st) as i64 + q as i64 - pad as i64);
                            if iy < 0 || ix < 0 || iy >= h as i64 || ix >= w as i64 {
                                continue;
                            }
                            for i in 0..c {
                                acc += xf[((iy as usize) * w + ix as usize) * c + i] as f64
                                    * wf[((o * 3 + r) * 3 + q) * c + i] as f64;
                            }
                        }
                    }
                    want[(oy * ow + ox) * k + o] = acc as f32;
                }
            }
        }
        t.check(&format!("conv3x3 {h}x{w} {c}->{k} pad {pad} stride {st} bands of {rows} rows"), &got, &want, 1e-2);
    }
    // GroupNorm(32) + SiLU.
    let (px, c) = (1000usize, 128usize);
    let x = t.bf16(px * c, 3.0);
    let g = t.bf16(c, 1.0);
    let b = t.bf16(c, 0.5);
    let (dx, dg, db) = (t.up16(&x)?, t.up16(&g)?, t.up16(&b)?);
    let part = Dev::new(2 * 32 * 256 * 4)?;
    let stats = Dev::new(64 * 4)?;
    let y = Dev::new(px * c * 2)?;
    ck!(cuda::ig_group_norm(px as i64, c as i32, dx.ptr, dg.ptr, db.ptr, 1, 1e-6, part.f32(), stats.f32(), y.ptr, s));
    let got = t.down16(&y, px * c)?;
    let (xf, gf, bf) = (f(&x), f(&g), f(&b));
    let cpg = c / 32;
    let mut want = vec![0f32; px * c];
    for grp in 0..32 {
        let vals: Vec<f64> = (0..px).flat_map(|p| (0..cpg).map(move |i| (p, grp * cpg + i))).map(|(p, ch)| xf[p * c + ch] as f64).collect();
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
        for p in 0..px {
            for i in 0..cpg {
                let ch = grp * cpg + i;
                let v = ((xf[p * c + ch] as f64 - mean) / (var + 1e-6).sqrt()) as f32 * gf[ch] + bf[ch];
                want[p * c + ch] = v / (1.0 + (-v).exp());
            }
        }
    }
    t.check("group norm + silu", &got, &want, 1e-2);
    Ok(())
}
