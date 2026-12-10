//! Per-op timing of one transformer block at a given sequence length. `ideogram-serve kbench --tokens N`.
use crate::{
    ck,
    cuda::{self, Dev, Pinned, Result},
    dit::{FF, HEAD, HEADS},
    schedule::DIM,
    stack::Ctx,
};
use std::ptr::{null, null_mut};

pub fn run(device: i32, n: usize, reps: usize) -> Result<()> {
    cuda::set_device(device)?;
    let ctx = Ctx::new()?;
    let s = ctx.s;
    let chunk = 2048.min(n);
    // Buffers filled with small values so nothing overflows (contents do not matter for timing).
    let fill = |bytes: usize| -> Result<Dev> {
        let d = Dev::new(bytes)?;
        let v = vec![0x3cu8; bytes]; // BF16 0x3c3c ~ 0.0115, E4M3 0x3c = 1.5
        d.upload(&v, s)?;
        Ok(d)
    };
    let h = fill(n * DIM * 2)?;
    let big = fill((n * 3 * DIM).max(chunk * 2 * FF) * 2)?;
    let att = fill(n * DIM * 2)?;
    let y = fill(n * DIM * 2)?;
    let xa = fill((n * DIM).max(chunk * FF) * 2)?;
    let xs = Dev::new(n * 4)?;
    let w_qkv = fill(3 * DIM * DIM * 2)?;
    let w_o = fill(DIM * DIM * 2)?;
    let w13 = fill(2 * FF * DIM * 2)?;
    let w2 = fill(DIM * FF * 2)?;
    let ws = fill(2 * FF * 4)?;
    let gain = fill(DIM * 2)?;
    let modv = fill(DIM * 4)?;
    let cs = fill(n * HEAD * 4)?;
    let ni = n as i32;
    let ci = chunk as i32;
    let (e0, e1) = (cuda::event(true)?, cuda::event(true)?);
    let time = |name: &str, flop: f64, f: &dyn Fn() -> Result<()>| -> Result<f64> {
        f()?;
        cuda::record(e0, s)?;
        for _ in 0..reps {
            f()?;
        }
        cuda::record(e1, s)?;
        cuda::sync(s)?;
        let ms = cuda::elapsed_ms(e0, e1) as f64 / reps as f64;
        if flop > 0.0 {
            println!("{name:<34} {ms:8.3} ms  {:7.1} TFLOPS", flop / ms / 1e9);
        } else {
            println!("{name:<34} {ms:8.3} ms");
        }
        Ok(ms)
    };
    let g = |m: usize, nn: usize, k: usize| 2.0 * m as f64 * nn as f64 * k as f64;
    let ffn_chunks = n.div_ceil(chunk) as f64;
    println!("one transformer block, {n} tokens, FFN in chunks of {chunk} rows");
    let mut fp8 = 0.0;
    fp8 += time("rms_mod -> e4m3", 0.0, &|| {
        ck!(cuda::ig_rms_mod(ni, DIM as i32, h.ptr, gain.ptr, modv.f32(), 1e-5, null_mut(), xa.ptr, xs.f32(), s));
        Ok(())
    })?;
    fp8 += time("fp8 gemm qkv", g(n, 3 * DIM, DIM), &|| {
        ctx.gemm_fp8(n, xa.ptr, xs.f32(), w_qkv.ptr, ws.f32(), 3 * DIM, DIM, big.ptr, 3 * DIM)
    })?;
    let (mut qk8, mut v8) = (0usize, 0usize);
    unsafe { cuda::ig_attention8_bytes(ni, HEADS as i32, &mut qk8, &mut v8) };
    let (qkb, vb) = (Dev::new(qk8)?, Dev::new(v8)?);
    fp8 += time("attention 8-bit + qk norm, rope", 4.0 * (n * n) as f64 * DIM as f64, &|| {
        ck!(cuda::ig_attention8(big.ptr, att.ptr, ni, HEADS as i32, gain.ptr, gain.ptr, cs.f32(), 1e-5, qkb.ptr,
                                qkb.bytes, vb.ptr, vb.bytes, s));
        Ok(())
    })?;
    fp8 += time("quant rows", 0.0, &|| {
        ck!(cuda::ig_quant_rows(ni, DIM as i32, att.ptr, xa.ptr, xs.f32(), s));
        Ok(())
    })?;
    fp8 += time("fp8 gemm o", g(n, DIM, DIM), &|| {
        ctx.gemm_fp8(n, xa.ptr, xs.f32(), w_o.ptr, ws.f32(), DIM, DIM, y.ptr, DIM)
    })?;
    fp8 += time("residual", 0.0, &|| {
        ck!(cuda::ig_residual(ni, DIM as i32, h.ptr, y.ptr, gain.ptr, modv.f32(), 1e-5, s));
        Ok(())
    })?;
    let per_chunk = time("ffn: rms_mod (chunk)", 0.0, &|| {
        ck!(cuda::ig_rms_mod(ci, DIM as i32, h.ptr, gain.ptr, modv.f32(), 1e-5, null_mut(), xa.ptr, xs.f32(), s));
        Ok(())
    })? + time("ffn: fp8 gemm w13 (chunk)", g(chunk, 2 * FF, DIM), &|| {
        ctx.gemm_fp8(chunk, xa.ptr, xs.f32(), w13.ptr, ws.f32(), 2 * FF, DIM, big.ptr, 2 * FF)
    })? + time("ffn: swiglu -> e4m3 (chunk)", 0.0, &|| {
        ck!(cuda::ig_swiglu(ci, FF as i32, big.ptr, null_mut(), xa.ptr, xs.f32(), s));
        Ok(())
    })? + time("ffn: fp8 gemm w2 (chunk)", g(chunk, DIM, FF), &|| {
        ctx.gemm_fp8(chunk, xa.ptr, xs.f32(), w2.ptr, ws.f32(), DIM, FF, y.ptr, DIM)
    })? + time("ffn: residual (chunk)", 0.0, &|| {
        ck!(cuda::ig_residual(ci, DIM as i32, h.ptr, y.ptr, gain.ptr, modv.f32(), 1e-5, s));
        Ok(())
    })?;
    fp8 += per_chunk * ffn_chunks;
    println!("fp8 block total (estimated)        {fp8:8.3} ms  -> {:.0} ms per step of 34 blocks", fp8 * 34.0);

    println!("\nbf16 (cuBLASLt) for comparison");
    let mut bf = 0.0;
    bf += time("bf16 gemm qkv", g(n, 3 * DIM, DIM), &|| {
        ctx.gemm(n, xa.ptr, DIM, w_qkv.ptr, 3 * DIM, DIM, null(), big.ptr, 3 * DIM)
    })?;
    bf += time("bf16 gemm o", g(n, DIM, DIM), &|| ctx.gemm(n, att.ptr, DIM, w_o.ptr, DIM, DIM, null(), y.ptr, DIM))?;
    bf += ffn_chunks
        * (time("bf16 gemm w13 (chunk)", g(chunk, 2 * FF, DIM), &|| {
            ctx.gemm(chunk, xa.ptr, DIM, w13.ptr, 2 * FF, DIM, null(), big.ptr, 2 * FF)
        })? + time("bf16 gemm w2 (chunk)", g(chunk, DIM, FF), &|| {
            ctx.gemm(chunk, xa.ptr, FF, w2.ptr, DIM, FF, null(), y.ptr, DIM)
        })?);
    println!("bf16 gemms per block (estimated)   {bf:8.3} ms");
    time("bf16: qk norm + rope", 0.0, &|| {
        ck!(cuda::ig_qk_norm_rope(ni, big.ptr, (3 * DIM) as i32, HEADS as i32, HEADS as i32, HEAD as i32, gain.ptr,
                                  gain.ptr, cs.f32(), 1e-5, s));
        Ok(())
    })?;
    time("bf16: attention", 4.0 * (n * n) as f64 * DIM as f64, &|| {
        ck!(cuda::ig_attention_dit(big.ptr, att.ptr, ni, HEADS as i32, s));
        Ok(())
    })?;

    // Weight streaming: one FP8 layer (255 MB) from pinned memory.
    let layer = 3 * DIM * DIM + DIM * DIM + 2 * FF * DIM + DIM * FF;
    let mut host = Pinned::new(layer)?;
    host.slice_mut().fill(1);
    let slot = Dev::new(layer)?;
    time(&format!("h2d copy of one fp8 layer ({} MB)", layer / 1_000_000), 0.0, &|| {
        cuda::copy(slot.ptr, host.ptr as _, layer, s)
    })?;
    Ok(())
}
