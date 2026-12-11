//! Qwen3-VL-8B language model, run once per prompt to produce the DiT's text features.
use crate::{
    ck,
    cuda::{self, Dev, Result},
    host::{self, Store},
    stack::{self, Ctx, Format, MatAt, Plan, Stack},
};
use std::{path::Path, sync::Arc};

pub const LAYERS: usize = 36;
pub const HID: usize = 4096;
pub const Q_HEADS: usize = 32;
pub const KV_HEADS: usize = 8;
pub const HEAD: usize = 128;
pub const FF: usize = 12288;
const QKV: usize = (Q_HEADS + 2 * KV_HEADS) * HEAD;
pub const TAPS: [usize; 13] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];
pub const FEATURES: usize = HID * TAPS.len();
pub const MAX_TOKENS: usize = 2048;
const EPS: f32 = 1e-6;
const THETA: f32 = 5_000_000.0;

struct At {
    qkv: MatAt,
    o: MatAt,
    gu: MatAt,
    down: MatAt,
    ln1: usize,
    ln2: usize,
    qn: usize,
    kn: usize,
}

/// Bytes of one layer's blob in this format.
pub fn layer_bytes(fmt: Format) -> usize {
    plan(fmt).1
}

fn plan(fmt: Format) -> (At, usize) {
    let mut p = Plan::default();
    let at = At {
        qkv: p.mat(QKV, HID, fmt),
        o: p.mat(HID, Q_HEADS * HEAD, fmt),
        gu: p.mat(2 * FF, HID, fmt),
        down: p.mat(HID, FF, fmt),
        ln1: p.vec(HID * 2),
        ln2: p.vec(HID * 2),
        qn: p.vec(HEAD * 2),
        kn: p.vec(HEAD * 2),
    };
    (at, p.size)
}

pub struct TextEncoder {
    tok: tokenizers::Tokenizer,
    store: Arc<Store>,
    at: At,
    stack: Stack,
    fmt: Format,
}

impl TextEncoder {
    pub fn load(model: &Path, fmt: Format, ram_layers: usize) -> Result<TextEncoder> {
        let tok = tokenizers::Tokenizer::from_file(model.join("tokenizer/tokenizer.json"))
            .map_err(|e| format!("tokenizer: {e}"))?;
        let store = Arc::new(Store::open_dir(&model.join("text_encoder"))?);
        let (at, size) = plan(fmt);
        let host = stack::build(LAYERS, size, |l, blob| {
            let w = |name: &str, shape: &[usize]| store.bf16(&format!("language_model.layers.{l}.{name}"), shape);
            stack::pack_mat(blob, at.qkv, fmt, &[
                w("self_attn.q_proj.weight", &[Q_HEADS * HEAD, HID])?,
                w("self_attn.k_proj.weight", &[KV_HEADS * HEAD, HID])?,
                w("self_attn.v_proj.weight", &[KV_HEADS * HEAD, HID])?,
            ]);
            stack::pack_mat(blob, at.o, fmt, &[w("self_attn.o_proj.weight", &[HID, Q_HEADS * HEAD])?]);
            stack::pack_mat(blob, at.gu, fmt, &[w("mlp.gate_proj.weight", &[FF, HID])?, w("mlp.up_proj.weight", &[FF, HID])?]);
            stack::pack_mat(blob, at.down, fmt, &[w("mlp.down_proj.weight", &[HID, FF])?]);
            stack::put(blob, at.ln1, w("input_layernorm.weight", &[HID])?);
            stack::put(blob, at.ln2, w("post_attention_layernorm.weight", &[HID])?);
            stack::put(blob, at.qn, w("self_attn.q_norm.weight", &[HEAD])?);
            stack::put(blob, at.kn, w("self_attn.k_norm.weight", &[HEAD])?);
            Ok(())
        })?;
        store.info("language_model.embed_tokens.weight")?;
        Ok(TextEncoder { tok, store, at, stack: Stack::new(host, ram_layers)?, fmt })
    }

    /// Chat-formatted token ids. Text-to-image prompts end with the assistant turn opened; prompts
    /// with reference images do not.
    pub fn tokenize(&self, prompt: &str, generation_prompt: bool) -> Result<Vec<u32>> {
        let mut text = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
        if generation_prompt {
            text.push_str("<|im_start|>assistant\n");
        }
        let enc = self.tok.encode(text, false).map_err(|e| format!("tokenize: {e}"))?;
        let ids = enc.get_ids().to_vec();
        if ids.len() > MAX_TOKENS {
            return Err(format!("prompt has {} tokens, more than {MAX_TOKENS}", ids.len()));
        }
        Ok(ids)
    }

    /// y = x * W^T for a matrix of the layer blob at `base`. E4M3 weights are expanded to BF16 in
    /// blocks of rows first (weight-only FP8).
    fn mm(&self, ctx: &Ctx, scratch: &Dev, m: usize, x: &Dev, ldx: usize, base: *const u8, at: MatAt, y: &Dev,
          ldy: usize) -> Result<()> {
        let (w, s) = stack::w_at(base, at);
        match self.fmt {
            Format::Bf16 => ctx.gemm(m, x.ptr, ldx, w, at.n, at.k, std::ptr::null(), y.ptr, ldy),
            Format::Fp8 => {
                let block = scratch.bytes / (at.k * 2);
                let mut r0 = 0;
                while r0 < at.n {
                    let rows = block.min(at.n - r0);
                    let q = unsafe { (w as *const u8).add(r0 * at.k) };
                    ck!(cuda::ig_dequant_weight(rows as i32, at.k as i32, q as _, s.wrapping_add(r0), scratch.ptr, ctx.s));
                    ctx.gemm(m, x.ptr, ldx, scratch.ptr, rows, at.k, std::ptr::null(), y.at(r0 * 2), ldy)?;
                    r0 += rows;
                }
                Ok(())
            }
        }
    }

    /// Text features for the DiT: n x 13*4096 BF16, feature[h * 13 + tap].
    pub fn encode(&mut self, ctx: &Ctx, ids: &[u32]) -> Result<Dev> {
        let n = ids.len();
        let s = ctx.s;
        let table = self.store.bytes("language_model.embed_tokens.weight")?;
        let mut emb = vec![0u8; n * HID * 2];
        for (i, &id) in ids.iter().enumerate() {
            let id = id as usize;
            emb[i * HID * 2..(i + 1) * HID * 2].copy_from_slice(&table[id * HID * 2..(id + 1) * HID * 2]);
        }
        let h = Dev::temp(n * HID * 2, s)?;
        h.upload(&emb, s)?;
        let cs = stack::dev_f32(&rope(n), s)?;
        let x = Dev::temp(n * HID * 2, s)?;
        let qkv = Dev::temp(n * QKV * 2, s)?;
        let att = Dev::temp(n * HID * 2, s)?;
        let y = Dev::temp(n * HID * 2, s)?;
        let big = Dev::temp(n * 2 * FF * 2, s)?;
        let act = Dev::temp(n * FF * 2, s)?;
        let feats = Dev::temp(n * FEATURES * 2, s)?;
        let scratch = Dev::temp(if self.fmt == Format::Fp8 { 4096 * HID * 2 } else { 0 }, s)?;
        let (ni, at) = (n as i32, &self.at);
        let null = std::ptr::null_mut();
        self.stack.start(LAYERS)?;
        for l in 0..LAYERS {
            let base = self.stack.get(l, s)?;
            let p = |off| stack::ptr(base, off);
            ck!(cuda::ig_rms_mod(ni, HID as i32, h.ptr, p(at.ln1), std::ptr::null(), EPS, x.ptr, null, null as _, s));
            self.mm(ctx, &scratch, n, &x, HID, base, at.qkv, &qkv, QKV)?;
            ck!(cuda::ig_qk_norm_rope(ni, qkv.ptr, QKV as i32, Q_HEADS as i32, KV_HEADS as i32, HEAD as i32, p(at.qn),
                                      p(at.kn), cs.f32(), EPS, s));
            ck!(cuda::ig_attention_text(qkv.ptr, att.ptr, ni, Q_HEADS as i32, KV_HEADS as i32, s));
            self.mm(ctx, &scratch, n, &att, HID, base, at.o, &y, HID)?;
            ck!(cuda::ig_residual(ni, HID as i32, h.ptr, y.ptr, std::ptr::null(), std::ptr::null(), 0.0, s));
            ck!(cuda::ig_rms_mod(ni, HID as i32, h.ptr, p(at.ln2), std::ptr::null(), EPS, x.ptr, null, null as _, s));
            self.mm(ctx, &scratch, n, &x, HID, base, at.gu, &big, 2 * FF)?;
            ck!(cuda::ig_swiglu(ni, FF as i32, big.ptr, act.ptr, null, null as _, s));
            self.mm(ctx, &scratch, n, &act, FF, base, at.down, &y, HID)?;
            ck!(cuda::ig_residual(ni, HID as i32, h.ptr, y.ptr, std::ptr::null(), std::ptr::null(), 0.0, s));
            self.stack.release(l, s)?;
            if let Some(tap) = TAPS.iter().position(|&t| t == l) {
                ck!(cuda::ig_tap_features(ni, HID as i32, h.ptr, feats.ptr, TAPS.len() as i32, tap as i32, s));
            }
        }
        self.stack.close()?;
        Ok(feats)
    }

    pub fn host_bytes(&self) -> usize {
        self.stack.host_bytes()
    }

    pub fn device_bytes(&self) -> usize {
        self.stack.device_bytes()
    }

    /// Spare-VRAM cache of streamed layers (see Stack::cache_fill).
    pub fn cache_fill(&mut self, budget: usize) -> Result<usize> {
        self.stack.cache_fill(budget)
    }

    pub fn cache_drop(&mut self, bytes: usize) -> Result<usize> {
        self.stack.cache_drop(bytes)
    }

    pub fn cache_wait(&self) -> Result<()> {
        self.stack.cache_wait()
    }

    pub fn cached_bytes(&self) -> usize {
        self.stack.cached_bytes()
    }

    pub fn uncached_bytes(&self) -> usize {
        self.stack.uncached_bytes()
    }

    pub fn layer_bytes(&self) -> usize {
        self.stack.layer_bytes
    }
}

/// cos and sin (64 each, BF16-rounded) per position for the 1-D rotary embedding the text model
/// gets when all three MRoPE axes carry the same position.
fn rope(n: usize) -> Vec<f32> {
    let half = HEAD / 2;
    let inv: Vec<f32> = (0..half).map(|j| 1.0 / THETA.powf((2 * j) as f32 / HEAD as f32)).collect();
    let mut cs = vec![0f32; n * HEAD];
    for p in 0..n {
        for j in 0..half {
            let a = p as f32 * inv[j];
            cs[p * HEAD + j] = host::rb((a as f64).cos() as f32);
            cs[p * HEAD + half + j] = host::rb((a as f64).sin() as f32);
        }
    }
    cs
}
