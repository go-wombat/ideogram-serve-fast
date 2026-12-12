//! The Ideogram 4.6 transformer: 34 single-stream blocks over [text tokens | image tokens].
use crate::{
    ck,
    cuda::{self, Dev, Pinned, Result},
    host::{self, Store},
    schedule::{Mods, DIM, LAYERS},
    stack::{self, Ctx, Format, MatAt, Plan, Stack},
    text::FEATURES,
    vae::REF_DIM,
};
use std::{path::Path, ptr::null, ptr::null_mut, sync::Arc};

pub const HEADS: usize = 18;
pub const HEAD: usize = 256;
pub const FF: usize = 12288;
pub const LATENT: usize = 128;
const EPS: f32 = 1e-5;
const IMAGE_POS: u32 = 65536;
/// Rows of the FFN processed at once; bounds the 2 x 12288-wide intermediate.
const FFN_ROWS: usize = 2048;
/// Output rows of the text projection streamed at once.
const PROJ_ROWS: usize = 1152;

struct At {
    qkv: MatAt,
    o: MatAt,
    w13: MatAt,
    w2: MatAt,
    an1: usize,
    an2: usize,
    fn1: usize,
    fn2: usize,
    nq: usize,
    nk: usize,
}

/// Bytes of one layer's blob in this format.
pub fn layer_bytes(fmt: Format) -> usize {
    plan(fmt).1
}

fn plan(fmt: Format) -> (At, usize) {
    let mut p = Plan::default();
    let at = At {
        qkv: p.mat(3 * DIM, DIM, fmt),
        o: p.mat(DIM, DIM, fmt),
        w13: p.mat(2 * FF, DIM, fmt),
        w2: p.mat(DIM, FF, fmt),
        an1: p.vec(DIM * 2),
        an2: p.vec(DIM * 2),
        fn1: p.vec(DIM * 2),
        fn2: p.vec(DIM * 2),
        nq: p.vec(HEAD * 2),
        nk: p.vec(HEAD * 2),
    };
    (at, p.size)
}

pub struct Dit {
    pub fmt: Format,
    pub store: Arc<Store>,
    at: At,
    pub(crate) stack: Stack,
    input_w: Dev,
    input_b: Dev,
    final_w: Dev,
    final_b: Dev,
    e_img: Dev,
    e_ref: Dev,
    llm_norm: Dev,
    llm_b: Dev,
    llm_w: Pinned,
    ref_w: Dev,
    ref_b: Dev,
}

/// One generation's state on the GPU. The sequence is [text | reference latents | image].
pub struct Run {
    /// Text and reference rows: fixed for the whole run.
    pub n_cond: usize,
    pub gh: usize,
    pub gw: usize,
    pub(crate) h_cond: Dev,
    pub(crate) cs: Dev,
    pub(crate) mods: Dev,
    pub(crate) last: Dev,
    pub(crate) dts: Vec<f32>,
    pub z: Dev,
    pub(crate) zb: Dev,
}

impl Run {
    pub fn n_img(&self) -> usize {
        self.gh * self.gw
    }
}

impl Dit {
    pub fn load(model: &Path, fmt: Format, ram_layers: usize, ctx: &Ctx) -> Result<Dit> {
        let store = Arc::new(Store::open_dir(&model.join("transformer"))?);
        let (at, size) = plan(fmt);
        let host = stack::build(LAYERS, size, |l, blob| {
            let w = |name: &str, shape: &[usize]| store.bf16(&format!("layers.{l}.{name}"), shape);
            if l + 1 < LAYERS {
                for name in ["attention.to_q.weight", "feed_forward.w1.weight", "feed_forward.w2.weight"] {
                    store.will_need(&format!("layers.{}.{name}", l + 1));
                }
            }
            let sq = [DIM, DIM];
            stack::pack_mat(blob, at.qkv, fmt, &[w("attention.to_q.weight", &sq)?, w("attention.to_k.weight", &sq)?,
                                                 w("attention.to_v.weight", &sq)?]);
            stack::pack_mat(blob, at.o, fmt, &[w("attention.to_out.0.weight", &sq)?]);
            stack::pack_mat(blob, at.w13, fmt, &[w("feed_forward.w1.weight", &[FF, DIM])?,
                                                 w("feed_forward.w3.weight", &[FF, DIM])?]);
            stack::pack_mat(blob, at.w2, fmt, &[w("feed_forward.w2.weight", &[DIM, FF])?]);
            stack::put(blob, at.an1, w("attention_norm1.weight", &[DIM])?);
            stack::put(blob, at.an2, w("attention_norm2.weight", &[DIM])?);
            stack::put(blob, at.fn1, w("ffn_norm1.weight", &[DIM])?);
            stack::put(blob, at.fn2, w("ffn_norm2.weight", &[DIM])?);
            stack::put(blob, at.nq, w("attention.norm_q.weight", &[HEAD])?);
            stack::put(blob, at.nk, w("attention.norm_k.weight", &[HEAD])?);
            Ok(())
        })?;
        let s = ctx.s;
        let up = |name: &str, shape: &[usize]| -> Result<Dev> { stack::dev_bf16(store.bf16(name, shape)?, s) };
        let llm = store.bf16("llm_cond_proj.weight", &[DIM, FEATURES])?;
        let mut llm_w = Pinned::new(llm.len())?;
        llm_w.slice_mut().copy_from_slice(llm);
        let dit = Dit {
            fmt,
            at,
            stack: Stack::new(host, ram_layers)?,
            input_w: up("input_proj.weight", &[DIM, LATENT])?,
            input_b: up("input_proj.bias", &[DIM])?,
            final_w: up("final_layer.linear.weight", &[LATENT, DIM])?,
            final_b: up("final_layer.linear.bias", &[LATENT])?,
            e_img: up("embed_image_indicator.weight", &[2, DIM])?,
            e_ref: up("reference_latent_indicator.weight", &[2, DIM])?,
            llm_norm: up("llm_cond_norm.weight", &[FEATURES])?,
            llm_b: up("llm_cond_proj.bias", &[DIM])?,
            llm_w,
            ref_w: up("ref_latent_proj.weight", &[DIM, REF_DIM])?,
            ref_b: up("ref_latent_proj.bias", &[DIM])?,
            store,
        };
        cuda::sync(s)?;
        Ok(dit)
    }

    pub fn host_bytes(&self) -> usize {
        self.stack.host_bytes() + self.llm_w.bytes
    }

    pub fn device_bytes(&self) -> usize {
        self.stack.device_bytes()
    }

    /// Set up a generation: project the text features and reference latents (n_ref x 512 FP32) into
    /// the fixed rows of the sequence, and upload the rotary table for `pos` (one (t, h, w) per token),
    /// the AdaLN values and the starting noise.
    #[allow(clippy::too_many_arguments)]
    pub fn begin(&self, ctx: &Ctx, feats: &Dev, n_text: usize, refs: Option<(&Dev, usize)>, pos: &[[u32; 3]], gh: usize,
                 gw: usize, mods: &Mods, noise: &[f32]) -> Result<Run> {
        let s = ctx.s;
        let n_ref = refs.map_or(0, |r| r.1);
        let n_cond = n_text + n_ref;
        let n_img = gh * gw;
        if pos.len() != n_cond + n_img {
            return Err(format!("{} positions for {} tokens", pos.len(), n_cond + n_img));
        }
        let h_cond = Dev::temp(n_cond * DIM * 2, s)?;
        // Text rows: RMSNorm over the 53,248 features, then the projection streamed in row blocks.
        let normed = Dev::temp(n_text * FEATURES * 2, s)?;
        ck!(cuda::ig_rms_wide(n_text as i32, FEATURES as i32, feats.ptr, self.llm_norm.ptr, 1e-6, normed.ptr, s));
        let slot = Dev::temp(PROJ_ROWS * FEATURES * 2, s)?;
        for r0 in (0..DIM).step_by(PROJ_ROWS) {
            let bytes = PROJ_ROWS * FEATURES * 2;
            cuda::copy(slot.ptr, unsafe { self.llm_w.ptr.add(r0 * FEATURES * 2) } as _, bytes, s)?;
            ctx.gemm(n_text, normed.ptr, FEATURES, slot.ptr, PROJ_ROWS, FEATURES, self.llm_b.at(r0 * 2), h_cond.at(r0 * 2),
                     DIM)?;
        }
        drop((normed, slot));
        ck!(cuda::ig_add2(n_text as i32, DIM as i32, h_cond.ptr, self.e_img.ptr, self.e_ref.ptr, s));
        // Reference rows: the latent tokens in BF16, projected, tagged as references.
        if let Some((tokens, n_ref)) = refs {
            let tb = Dev::temp(n_ref * REF_DIM * 2, s)?;
            ck!(cuda::ig_f32_to_bf16((n_ref * REF_DIM) as i64, tokens.f32(), tb.ptr, s));
            let rows = h_cond.at(n_text * DIM * 2);
            ctx.gemm(n_ref, tb.ptr, REF_DIM, self.ref_w.ptr, DIM, REF_DIM, self.ref_b.ptr, rows, DIM)?;
            ck!(cuda::ig_add2(n_ref as i32, DIM as i32, rows, self.e_img.ptr, self.e_ref.at(DIM * 2), s));
        }

        let dts = mods.dt.clone();
        let z = stack::dev_f32(noise, s)?;
        let zb = Dev::temp(n_img * LATENT * 2, s)?;
        ck!(cuda::ig_f32_to_bf16((n_img * LATENT) as i64, z.f32(), zb.ptr, s));
        Ok(Run {
            n_cond,
            gh,
            gw,
            h_cond,
            cs: stack::dev_f32(&rope(pos), s)?,
            mods: stack::dev_f32(&mods.layer, s)?,
            last: stack::dev_f32(&mods.last, s)?,
            dts,
            z,
            zb,
        })
    }

    /// All sampling steps; leaves the final latent tokens in run.z.
    pub fn sample(&mut self, ctx: &Ctx, run: &Run, mut on_step: impl FnMut(usize)) -> Result<()> {
        let s = ctx.s;
        let (n_cond, n_img) = (run.n_cond, run.n_img());
        let n = n_cond + n_img;
        let steps = run.dts.len();
        // Equal FFN chunks of at most FFN_ROWS rows (no small tail GEMM).
        let chunk = host::round_up(n.div_ceil(n.div_ceil(FFN_ROWS)), 64).min(n);
        let ab = self.fmt.bytes();
        let h = Dev::temp(n * DIM * 2, s)?;
        let big = Dev::temp((n * 3 * DIM).max(chunk * 2 * FF) * 2, s)?;
        let att = Dev::temp(n * DIM * 2, s)?;
        // With the FP8 transformer the 8-bit attention keeps its INT8 Q/K in y and its E4M3 V in xa, idle while it runs.
        let (mut qk8, mut v8) = (0usize, 0usize);
        if self.fmt == Format::Fp8 {
            unsafe { cuda::ig_attention8_bytes(n as i32, HEADS as i32, &mut qk8, &mut v8) };
        }
        let y = Dev::temp((n * DIM * 2).max(qk8), s)?;
        let xa = Dev::temp(((n * DIM).max(chunk * FF) * ab).max(v8), s)?;
        let xs = Dev::temp(n * 4, s)?;
        let v = Dev::temp(n_img * LATENT * 2, s)?;
        let h_img = h.at(n_cond * DIM * 2);
        self.stack.start(steps * LAYERS)?;
        for step in 0..steps {
            cuda::copy(h.ptr, run.h_cond.ptr, n_cond * DIM * 2, s)?;
            ctx.gemm(n_img, run.zb.ptr, LATENT, self.input_w.ptr, DIM, LATENT, self.input_b.ptr, h_img, DIM)?;
            ck!(cuda::ig_add2(n_img as i32, DIM as i32, h_img, self.e_img.at(DIM * 2), self.e_ref.ptr, s));
            for l in 0..LAYERS {
                let g = step * LAYERS + l;
                let base = self.stack.get(g, s)?;
                let mods = unsafe { run.mods.f32().add(g * 4 * DIM) };
                self.block(ctx, base, mods, run, n, chunk, &h, &big, &att, &y, &xa, &xs)?;
                self.stack.release(g, s)?;
            }
            let last = unsafe { run.last.f32().add(step * DIM) };
            ck!(cuda::ig_layer_norm_mod(n_img as i32, DIM as i32, h_img, last, att.ptr, s));
            ctx.gemm(n_img, att.ptr, DIM, self.final_w.ptr, LATENT, DIM, self.final_b.ptr, v.ptr, LATENT)?;
            ck!(cuda::ig_euler((n_img * LATENT) as i64, run.z.f32(), v.ptr, run.dts[step], run.zb.ptr, s));
            on_step(step);
        }
        self.stack.close()?;
        Ok(())
    }

    /// y = x W^T for a layer matrix; x is BF16 (xa) or E4M3 rows (xa, xs) depending on the format.
    fn mm(&self, ctx: &Ctx, m: usize, xa: *const std::ffi::c_void, xs: *const f32, base: *const u8, at: MatAt,
          y: *mut std::ffi::c_void, ldy: usize) -> Result<()> {
        let (w, ws) = stack::w_at(base, at);
        match self.fmt {
            Format::Bf16 => ctx.gemm(m, xa, at.k, w, at.n, at.k, null(), y, ldy),
            Format::Fp8 => ctx.gemm_fp8(m, xa, xs, w, ws, at.n, at.k, y, ldy),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn block(&self, ctx: &Ctx, base: *const u8, mods: *const f32, run: &Run, n: usize, chunk: usize, h: &Dev, big: &Dev,
             att: &Dev, y: &Dev, xa: &Dev, xs: &Dev) -> Result<()> {
        let s = ctx.s;
        let at = &self.at;
        let p = |off| stack::ptr(base, off);
        let fp8 = self.fmt == Format::Fp8;
        // Normalized rows go out as E4M3 + scales for FP8 GEMMs, as BF16 otherwise.
        let (ob, oq, os) = if fp8 { (null_mut(), xa.ptr, xs.f32()) } else { (xa.ptr, null_mut(), null_mut()) };
        let (scale_msa, gate_msa, scale_mlp, gate_mlp) =
            unsafe { (mods, mods.add(DIM), mods.add(2 * DIM), mods.add(3 * DIM)) };
        let ni = n as i32;
        let d = DIM as i32;

        ck!(cuda::ig_rms_mod(ni, d, h.ptr, p(at.an1), scale_msa, EPS, ob, oq, os, s));
        self.mm(ctx, n, xa.ptr, xs.f32(), base, at.qkv, big.ptr, 3 * DIM)?;
        if fp8 {
            // QK norm, RoPE and attention on 8-bit tensor cores (INT8 QK^T, E4M3 P.V); scratch in y and xa.
            ck!(cuda::ig_attention8(big.ptr, att.ptr, ni, HEADS as i32, p(at.nq), p(at.nk), run.cs.f32(), EPS, y.ptr,
                                    y.bytes, xa.ptr, xa.bytes, s));
            ck!(cuda::ig_quant_rows(ni, d, att.ptr, xa.ptr, xs.f32(), s));
            self.mm(ctx, n, xa.ptr, xs.f32(), base, at.o, y.ptr, DIM)?;
        } else {
            ck!(cuda::ig_qk_norm_rope(ni, big.ptr, (3 * DIM) as i32, HEADS as i32, HEADS as i32, HEAD as i32, p(at.nq),
                                      p(at.nk), run.cs.f32(), EPS, s));
            ck!(cuda::ig_attention_dit(big.ptr, att.ptr, ni, HEADS as i32, s));
            self.mm(ctx, n, att.ptr, null(), base, at.o, y.ptr, DIM)?;
        }
        ck!(cuda::ig_residual(ni, d, h.ptr, y.ptr, p(at.an2), gate_msa, EPS, s));

        for r0 in (0..n).step_by(chunk) {
            let rows = chunk.min(n - r0);
            let ri = rows as i32;
            let hr = h.at(r0 * DIM * 2);
            let yr = y.at(r0 * DIM * 2);
            ck!(cuda::ig_rms_mod(ri, d, hr, p(at.fn1), scale_mlp, EPS, ob, oq, os, s));
            self.mm(ctx, rows, xa.ptr, xs.f32(), base, at.w13, big.ptr, 2 * FF)?;
            ck!(cuda::ig_swiglu(ri, FF as i32, big.ptr, ob, oq, os, s));
            self.mm(ctx, rows, xa.ptr, xs.f32(), base, at.w2, yr, DIM)?;
            ck!(cuda::ig_residual(ri, d, hr, yr, p(at.fn2), gate_mlp, EPS, s));
        }
        Ok(())
    }
}

/// (t, h, w) positions of the sequence [text | references | image], as the reference pipeline builds
/// them: text at (p, p, p); each reference grid one position past the previous one's block (Qwen-VL
/// style), the whole run moved to start at n_text; image tokens at IMAGE_POS + (0, row, col).
pub fn positions(n_text: usize, ref_grids: &[(usize, usize)], gh: usize, gw: usize) -> Vec<[u32; 3]> {
    let mut pos: Vec<[u32; 3]> = (0..n_text as u32).map(|p| [p; 3]).collect();
    let mut refs = Vec::new();
    let mut next = 0u32;
    for &(h, w) in ref_grids {
        let off = next + 1;
        for r in 0..h as u32 {
            for c in 0..w as u32 {
                refs.push([off, off + r, off + c]);
            }
        }
        next = off + h.max(w) as u32;
    }
    let min = refs.iter().flatten().copied().min().unwrap_or(0);
    pos.extend(refs.iter().map(|p| p.map(|v| v - min + n_text as u32)));
    for i in 0..(gh * gw) as u32 {
        pos.push([IMAGE_POS, IMAGE_POS + i / gw as u32, IMAGE_POS + i % gw as u32]);
    }
    pos
}

/// MRoPE cos and sin (128 each, BF16-rounded) per token. Frequencies 1, 4, ..., 58 take the h
/// position, 2, 5, ..., 59 the w position, the rest the t position.
fn rope(positions: &[[u32; 3]]) -> Vec<f32> {
    let half = HEAD / 2;
    let inv: Vec<f32> = (0..half).map(|j| 1.0 / 5_000_000f32.powf((2 * j) as f32 / HEAD as f32)).collect();
    let mut cs = vec![0f32; positions.len() * HEAD];
    host::par_chunks(&mut cs, HEAD, |t, row| {
        let pos = positions[t].map(|v| v as f32);
        for j in 0..half {
            let axis = if j < 60 && j % 3 == 1 { 1 } else if j < 60 && j % 3 == 2 { 2 } else { 0 };
            let a = pos[axis] * inv[j];
            row[j] = host::rb((a as f64).cos() as f32);
            row[half + j] = host::rb((a as f64).sin() as f32);
        }
    });
    cs
}

/// One GPU's share of a transformer split by rows (split.rs): its m rows of the sequence and the attention buffers
/// for all n rows (INT8 Q/K and E4M3 V^T as ig_attention8 lays them out).
pub struct Rows {
    pub m: usize,
    chunk: usize,
    h: Dev,
    big: Dev,
    att: Dev,
    y: Dev,
    xa: Dev,
    xs: Dev,
    v: Dev,
    pub qk: Dev,
    pub vb: Dev,
}

impl Rows {
    /// Buffers for m rows of an n-row sequence, `img` of them image rows, on the current device.
    pub fn new(m: usize, img: usize, n: usize, s: cuda::Stream) -> Result<Rows> {
        let chunk = host::round_up(m.div_ceil(m.div_ceil(FFN_ROWS)), 64).min(m);
        let (mut qk8, mut v8) = (0usize, 0usize);
        unsafe { cuda::ig_attention8_bytes(n as i32, HEADS as i32, &mut qk8, &mut v8) };
        Ok(Rows {
            m,
            chunk,
            h: Dev::temp(m * DIM * 2, s)?,
            big: Dev::temp((m * 3 * DIM).max(chunk * 2 * FF) * 2, s)?,
            att: Dev::temp(m * DIM * 2, s)?,
            y: Dev::temp(m * DIM * 2, s)?,
            xa: Dev::temp((m * DIM).max(chunk * FF), s)?,
            xs: Dev::temp(m * 4, s)?,
            v: Dev::temp(img * LATENT * 2, s)?,
            qk: Dev::temp(qk8, s)?,
            vb: Dev::temp(v8, s)?,
        })
    }
}

impl Dit {
    /// Split by rows, start of a step: the first `cond` rows from h_cond (text and references), then `img` image rows
    /// embedded from zb (BF16 latents), of `all_img` image rows in all.
    pub fn rows_embed(&self, ctx: &Ctx, r: &Rows, h_cond: Option<&Dev>, cond: usize, zb: *const std::ffi::c_void,
                      img: usize, all_img: usize) -> Result<()> {
        let s = ctx.s;
        if let Some(hc) = h_cond {
            cuda::copy(r.h.ptr, hc.ptr, cond * DIM * 2, s)?;
        }
        let h_img = r.h.at(cond * DIM * 2);
        ctx.gemm_as(img, all_img, zb, LATENT, self.input_w.ptr, DIM, LATENT, self.input_b.ptr, h_img, DIM)?;
        ck!(cuda::ig_add2(img as i32, DIM as i32, h_img, self.e_img.at(DIM * 2), self.e_ref.ptr, s));
        Ok(())
    }

    /// Split by rows, first half of a block: rows [r0, r0 + m) of the n-row sequence up to their Q, K and V quantized
    /// into the full-sequence attention buffers (r1: r0 + m rounded up to 64, the sequence's padded end for the last
    /// share).
    #[allow(clippy::too_many_arguments)]
    pub fn rows_pre(&self, ctx: &Ctx, base: *const u8, mods: *const f32, r: &Rows, r0: usize, r1: usize, n: usize,
                    cs: *const f32) -> Result<()> {
        let s = ctx.s;
        let at = &self.at;
        let p = |off| stack::ptr(base, off);
        ck!(cuda::ig_rms_mod(r.m as i32, DIM as i32, r.h.ptr, p(at.an1), mods, EPS, null_mut(), r.xa.ptr, r.xs.f32(), s));
        self.mm(ctx, r.m, r.xa.ptr, r.xs.f32(), base, at.qkv, r.big.ptr, 3 * DIM)?;
        ck!(cuda::ig_attention8_prep(r.big.ptr, r0 as i32, r1 as i32, n as i32, HEADS as i32, p(at.nq), p(at.nk), cs, EPS,
                                     r.qk.ptr, r.qk.bytes, r.vb.ptr, r.vb.bytes, s));
        Ok(())
    }

    /// Split by rows, second half of a block, once every row's K and V are in: attention for the queries [r0, r1),
    /// `attended` (to record an event once the attention buffers are free again), the output projection and the FFN.
    #[allow(clippy::too_many_arguments)]
    pub fn rows_post(&self, ctx: &Ctx, base: *const u8, mods: *const f32, r: &Rows, r0: usize, r1: usize, n: usize,
                     attended: impl FnOnce() -> Result<()>) -> Result<()> {
        let s = ctx.s;
        let at = &self.at;
        let p = |off| stack::ptr(base, off);
        let (gate_msa, scale_mlp, gate_mlp) = unsafe { (mods.add(DIM), mods.add(2 * DIM), mods.add(3 * DIM)) };
        let (mi, d) = (r.m as i32, DIM as i32);
        ck!(cuda::ig_attention8_rows(r0 as i32, r1 as i32, n as i32, HEADS as i32, r.qk.ptr, r.vb.ptr, r.att.ptr, s));
        attended()?;
        ck!(cuda::ig_quant_rows(mi, d, r.att.ptr, r.xa.ptr, r.xs.f32(), s));
        self.mm(ctx, r.m, r.xa.ptr, r.xs.f32(), base, at.o, r.y.ptr, DIM)?;
        ck!(cuda::ig_residual(mi, d, r.h.ptr, r.y.ptr, p(at.an2), gate_msa, EPS, s));
        for c0 in (0..r.m).step_by(r.chunk) {
            let rows = r.chunk.min(r.m - c0);
            let ri = rows as i32;
            let (hr, yr) = (r.h.at(c0 * DIM * 2), r.y.at(c0 * DIM * 2));
            ck!(cuda::ig_rms_mod(ri, d, hr, p(at.fn1), scale_mlp, EPS, null_mut(), r.xa.ptr, r.xs.f32(), s));
            self.mm(ctx, rows, r.xa.ptr, r.xs.f32(), base, at.w13, r.big.ptr, 2 * FF)?;
            ck!(cuda::ig_swiglu(ri, FF as i32, r.big.ptr, null_mut(), r.xa.ptr, r.xs.f32(), s));
            self.mm(ctx, rows, r.xa.ptr, r.xs.f32(), base, at.w2, yr, DIM)?;
            ck!(cuda::ig_residual(ri, d, hr, yr, p(at.fn2), gate_mlp, EPS, s));
        }
        Ok(())
    }

    /// Split by rows, end of a step: the velocity of the `img` image rows after `cond` others, of `all_img` in all, and the
    /// Euler step of their latents z (FP32) and zb (BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn rows_final(&self, ctx: &Ctx, r: &Rows, cond: usize, img: usize, all_img: usize, last: *const f32, z: *mut f32,
                      dt: f32, zb: *mut std::ffi::c_void) -> Result<()> {
        let s = ctx.s;
        let h_img = r.h.at(cond * DIM * 2);
        ck!(cuda::ig_layer_norm_mod(img as i32, DIM as i32, h_img, last, r.att.ptr, s));
        ctx.gemm_as(img, all_img, r.att.ptr, DIM, self.final_w.ptr, LATENT, DIM, self.final_b.ptr, r.v.ptr, LATENT)?;
        ck!(cuda::ig_euler((img * LATENT) as i64, z, r.v.ptr, dt, zb, s));
        Ok(())
    }
}
