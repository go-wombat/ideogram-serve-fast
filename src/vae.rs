//! Flux2 KL autoencoder, NHWC BF16: the decoder for outputs and the encoder for reference images.
use crate::{
    ck,
    cuda::{self, Dev, Result},
    host::{self, Store},
    latent_norm::{SCALE, SHIFT},
    stack::{self, Ctx},
};
use std::{collections::HashMap, ffi::c_void, path::Path};

const EPS: f32 = 1e-6;
/// Up-block output channels in execution order (diffusers up_blocks 0..3).
const UP: [usize; 4] = [512, 512, 256, 128];
/// Down-block output channels.
const DOWN: [usize; 4] = [128, 256, 512, 512];
/// Channels of a reference token: 32 latent channels x a 4 x 4 latent patch.
pub const REF_DIM: usize = 512;

/// One half of the autoencoder's weights, packed for the kernels (3x3 filters as [K][3][3][C]).
struct Part {
    blob: Vec<u8>,
    offs: HashMap<String, usize>,
}

impl Part {
    fn pack(store: &Store, prefixes: &[&str]) -> Result<Part> {
        let mut names: Vec<&String> = store.names().filter(|n| prefixes.iter().any(|p| n.starts_with(p))).collect();
        names.sort();
        let mut blob = Vec::new();
        let mut offs = HashMap::new();
        for name in names {
            let info = store.info(name)?;
            if info.dtype != "BF16" {
                return Err(format!("{name}: expected BF16, found {}", info.dtype));
            }
            let src = store.bytes(name)?;
            let shape = info.shape.clone();
            // The kernels need channel counts that are multiples of 8: the decoder's RGB output and the
            // encoder's RGB input are padded with zeros.
            let pad_k = name.starts_with("decoder.conv_out.");
            let pad_c = name.starts_with("encoder.conv_in.");
            let data = if shape.len() == 4 && shape[2] == 3 {
                let (k, c) = (shape[0], shape[1]);
                let kp = if pad_k { 8 } else { k };
                let cp = if pad_c { 8 } else { c };
                let mut out = vec![0u8; kp * 9 * cp * 2];
                for o in 0..k {
                    for i in 0..c {
                        for r in 0..9 {
                            let s = ((o * c + i) * 9 + r) * 2;
                            let d = ((o * 9 + r) * cp + i) * 2;
                            out[d..d + 2].copy_from_slice(&src[s..s + 2]);
                        }
                    }
                }
                out
            } else if pad_k && shape.len() == 1 {
                let mut out = vec![0u8; 16];
                out[..src.len()].copy_from_slice(src);
                out
            } else {
                src.to_vec()
            };
            offs.insert(name.clone(), blob.len());
            blob.extend_from_slice(&data);
            blob.resize(host::round_up(blob.len(), 256), 0);
        }
        Ok(Part { blob, offs })
    }

    fn net<'a>(&'a self, ctx: &'a Ctx) -> Result<Net<'a>> {
        let s = ctx.s;
        let w = Dev::temp(self.blob.len(), s)?;
        w.upload(&self.blob, s)?;
        Ok(Net {
            ctx,
            w,
            offs: &self.offs,
            part: Dev::temp(2 * 32 * 256 * 4, s)?,
            stats: Dev::temp(64 * 4, s)?,
        })
    }
}

pub struct Vae {
    dec: Part,
    enc: Part,
}

impl Vae {
    pub fn load(model: &Path) -> Result<Vae> {
        let store = Store::open(&[model.join("vae/diffusion_pytorch_model.safetensors")])?;
        Ok(Vae {
            dec: Part::pack(&store, &["decoder.", "post_quant_conv."])?,
            enc: Part::pack(&store, &["encoder.", "quant_conv."])?,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.dec.blob.len() + self.enc.blob.len()
    }

    /// Final latent tokens (gh x gw x 128, FP32, normalized) to RGB bytes of (16 gh) x (16 gw).
    pub fn decode(&self, ctx: &Ctx, z: &Dev, gh: usize, gw: usize) -> Result<Vec<u8>> {
        let s = ctx.s;
        let d = self.dec.net(ctx)?;
        let shift = stack::dev_f32(&SHIFT, s)?;
        let scale = stack::dev_f32(&SCALE, s)?;
        let (mut h, mut wd) = (2 * gh, 2 * gw);
        let lat = Dev::temp(h * wd * 32 * 2, s)?;
        ck!(cuda::ig_unpatch(gh as i32, gw as i32, z.f32(), shift.f32(), scale.f32(), lat.ptr, s));
        let x = d.conv1(&lat, h * wd, 32, "post_quant_conv", 32)?;
        drop(lat);
        let x2 = d.conv(&x, h, wd, 32, "decoder.conv_in", 512, 1, 1)?;
        drop(x);
        let x = d.resnet(x2, h, wd, 512, 512, "decoder.mid_block.resnets.0")?;
        let x = d.attn(x, h, wd, 512, "decoder.mid_block.attentions.0")?;
        let mut x = d.resnet(x, h, wd, 512, 512, "decoder.mid_block.resnets.1")?;
        let mut c = 512;
        for (up, &out) in UP.iter().enumerate() {
            for r in 0..3 {
                x = d.resnet(x, h, wd, c, out, &format!("decoder.up_blocks.{up}.resnets.{r}"))?;
                c = out;
            }
            if up < 3 {
                let u = Dev::temp(4 * h * wd * c * 2, s)?;
                ck!(cuda::ig_upsample2(1, h as i32, wd as i32, c as i32, x.ptr, u.ptr, s));
                drop(x);
                h *= 2;
                wd *= 2;
                x = d.conv(&u, h, wd, c, &format!("decoder.up_blocks.{up}.upsamplers.0.conv"), c, 1, 1)?;
            }
        }
        d.gn(x.ptr, x.ptr, h * wd, c, "decoder.conv_norm_out", true)?;
        let out = d.conv(&x, h, wd, c, "decoder.conv_out", 8, 1, 1)?;
        drop(x);
        let rgb = Dev::temp(h * wd * 3, s)?;
        ck!(cuda::ig_rgb_out((h * wd) as i64, out.ptr, rgb.ptr, s));
        let mut bytes = vec![0u8; h * wd * 3];
        rgb.download(&mut bytes, s)?;
        Ok(bytes)
    }

    /// A reference image (RGB bytes, sides multiples of 32) to normalized latent patch tokens:
    /// (h/32 * w/32) x 512 FP32, written at `out` (device).
    pub fn encode(&self, ctx: &Ctx, rgb: &[u8], width: usize, height: usize, out: *mut f32) -> Result<()> {
        let s = ctx.s;
        let d = self.enc.net(ctx)?;
        let (mut h, mut w) = (height, width);
        let px = Dev::temp(rgb.len(), s)?;
        px.upload(rgb, s)?;
        let x8 = Dev::temp(h * w * 8 * 2, s)?;
        ck!(cuda::ig_rgb_in((h * w) as i64, px.ptr, x8.ptr, s));
        drop(px);
        let mut x = d.conv(&x8, h, w, 8, "encoder.conv_in", 128, 1, 1)?;
        drop(x8);
        let mut c = 128;
        for (lvl, &out_c) in DOWN.iter().enumerate() {
            for r in 0..2 {
                x = d.resnet(x, h, w, c, out_c, &format!("encoder.down_blocks.{lvl}.resnets.{r}"))?;
                c = out_c;
            }
            if lvl < 3 {
                // Zero row and column at the bottom and right, then a stride-2 3x3 convolution.
                let p = Dev::temp((h + 1) * (w + 1) * c * 2, s)?;
                ck!(cuda::ig_pad_br(1, h as i32, w as i32, c as i32, x.ptr, p.ptr, s));
                drop(x);
                x = d.conv(&p, h + 1, w + 1, c, &format!("encoder.down_blocks.{lvl}.downsamplers.0.conv"), c, 0, 2)?;
                h /= 2;
                w /= 2;
            }
        }
        let x = d.resnet(x, h, w, 512, 512, "encoder.mid_block.resnets.0")?;
        let x = d.attn(x, h, w, 512, "encoder.mid_block.attentions.0")?;
        let x = d.resnet(x, h, w, 512, 512, "encoder.mid_block.resnets.1")?;
        d.gn(x.ptr, x.ptr, h * w, 512, "encoder.conv_norm_out", true)?;
        let m = d.conv(&x, h, w, 512, "encoder.conv_out", 64, 1, 1)?;
        drop(x);
        let moments = d.conv1(&m, h * w, 64, "quant_conv", 64)?;
        drop(m);
        let shift = stack::dev_f32(&SHIFT, s)?;
        let scale = stack::dev_f32(&SCALE, s)?;
        ck!(cuda::ig_patch_ref(h as i32, w as i32, moments.ptr, shift.f32(), scale.f32(), out, s));
        Ok(())
    }
}

/// The autoencoder's layers bound to one upload of a weight half.
struct Net<'a> {
    ctx: &'a Ctx,
    w: Dev,
    offs: &'a HashMap<String, usize>,
    part: Dev,
    stats: Dev,
}

impl Net<'_> {
    fn p(&self, name: &str) -> Result<*const c_void> {
        let off = self.offs.get(name).ok_or_else(|| format!("missing VAE tensor {name}"))?;
        Ok(self.w.at(*off) as *const c_void)
    }

    /// 3x3 convolution plus bias; returns the output ((h + 2 pad - 3) / stride + 1 rows, likewise columns).
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, x: &Dev, h: usize, w: usize, c: usize, name: &str, k: usize, pad: usize, stride: usize) -> Result<Dev> {
        let s = self.ctx.s;
        let (oh, ow) = ((h + 2 * pad - 3) / stride + 1, (w + 2 * pad - 3) / stride + 1);
        let y = Dev::temp(oh * ow * k * 2, s)?;
        let work = &self.ctx.work;
        let status = unsafe {
            cuda::ig_conv2d(1, h as i32, w as i32, c as i32, k as i32, 3, pad as i32, stride as i32, x.ptr,
                            self.p(&format!("{name}.weight"))?, self.p(&format!("{name}.bias"))?, 1, y.ptr, work.ptr,
                            work.bytes, s)
        };
        if status != 0 {
            return Err(format!("VAE convolution {name} ({h}x{w}x{c} -> {k}, pad {pad}, stride {stride}): status {status}"));
        }
        Ok(y)
    }

    /// 1x1 convolution (or Linear over channels) plus bias, as a GEMM over pixels.
    fn conv1(&self, x: &Dev, px: usize, c: usize, name: &str, k: usize) -> Result<Dev> {
        let y = Dev::temp(px * k * 2, self.ctx.s)?;
        self.ctx.gemm(px, x.ptr, c, self.p(&format!("{name}.weight"))?, k, c, self.p(&format!("{name}.bias"))?, y.ptr, k)?;
        Ok(y)
    }

    /// GroupNorm(32) (+ SiLU) from x to y; x == y is allowed.
    fn gn(&self, x: *const c_void, y: *mut c_void, px: usize, c: usize, name: &str, silu: bool) -> Result<()> {
        ck!(cuda::ig_group_norm(px as i64, c as i32, x, self.p(&format!("{name}.weight"))?,
                                self.p(&format!("{name}.bias"))?, silu as i32, EPS, self.part.f32(), self.stats.f32(), y,
                                self.ctx.s));
        Ok(())
    }

    fn resnet(&self, x: Dev, h: usize, w: usize, cin: usize, cout: usize, p: &str) -> Result<Dev> {
        let s = self.ctx.s;
        let px = h * w;
        // The residual: x itself, or its 1x1 projection (then x can be normalized in place).
        let (t, res) = if cin != cout {
            let r = self.conv1(&x, px, cin, &format!("{p}.conv_shortcut"), cout)?;
            self.gn(x.ptr, x.ptr, px, cin, &format!("{p}.norm1"), true)?;
            (x, r)
        } else {
            let t = Dev::temp(px * cin * 2, s)?;
            self.gn(x.ptr, t.ptr, px, cin, &format!("{p}.norm1"), true)?;
            (t, x)
        };
        let t2 = self.conv(&t, h, w, cin, &format!("{p}.conv1"), cout, 1, 1)?;
        drop(t);
        self.gn(t2.ptr, t2.ptr, px, cout, &format!("{p}.norm2"), true)?;
        let t3 = self.conv(&t2, h, w, cout, &format!("{p}.conv2"), cout, 1, 1)?;
        drop(t2);
        ck!(cuda::ig_add_inplace((px * cout) as i64, res.ptr, t3.ptr, s));
        Ok(res)
    }

    /// Single-head self-attention over all pixels, in row chunks of the score matrix.
    fn attn(&self, x: Dev, h: usize, w: usize, c: usize, p: &str) -> Result<Dev> {
        let s = self.ctx.s;
        let px = h * w;
        let t = Dev::temp(px * c * 2, s)?;
        self.gn(x.ptr, t.ptr, px, c, &format!("{p}.group_norm"), false)?;
        let q = self.conv1(&t, px, c, &format!("{p}.to_q"), c)?;
        let k = self.conv1(&t, px, c, &format!("{p}.to_k"), c)?;
        let v = self.conv1(&t, px, c, &format!("{p}.to_v"), c)?;
        drop(t);
        let o = Dev::temp(px * c * 2, s)?;
        // Score rows per chunk: about 96 MiB of FP32 scores + BF16 probabilities.
        let rows = ((96 << 20) / (px * 6)).clamp(64, px.max(64)) / 64 * 64;
        let sc = Dev::temp(rows * px * 4, s)?;
        let pm = Dev::temp(rows * px * 2, s)?;
        let work = &self.ctx.work;
        let scale = 1.0 / (c as f32).sqrt();
        for r0 in (0..px).step_by(rows) {
            let r = rows.min(px - r0) as i32;
            ck!(cuda::ig_gemm_bf16(self.ctx.lt, r, px as i32, c as i32, q.at(r0 * c * 2), c as i32, k.ptr, c as i32, 0,
                                   std::ptr::null(), sc.ptr, px as i32, 1, 1.0, 0.0, work.ptr, work.bytes, s));
            ck!(cuda::ig_softmax_rows(r, px as i32, sc.f32(), scale, pm.ptr, s));
            ck!(cuda::ig_gemm_bf16(self.ctx.lt, r, c as i32, px as i32, pm.ptr, px as i32, v.ptr, c as i32, 1,
                                   std::ptr::null(), o.at(r0 * c * 2), c as i32, 0, 1.0, 0.0, work.ptr, work.bytes, s));
        }
        drop((q, k, v, sc, pm));
        let out = self.conv1(&o, px, c, &format!("{p}.to_out.0"), c)?;
        ck!(cuda::ig_add_inplace((px * c) as i64, x.ptr, out.ptr, s));
        Ok(x)
    }
}
