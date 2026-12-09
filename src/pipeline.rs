//! Text-to-image generation: prompt -> text features -> 12 DiT steps -> VAE decode.
use crate::{
    cuda::{self, Dev, Result},
    dit::{self, Dit},
    snapback,
    vae::REF_DIM,
    schedule::{self, Mods, Rng},
    stack::{Ctx, Format},
    text::TextEncoder,
    vae::Vae,
};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

#[derive(Clone, Debug)]
pub struct Options {
    pub model: PathBuf,
    pub dit: Format,
    pub text: Format,
    /// Keep all DiT layers on the GPU instead of streaming them from pinned host memory.
    pub resident: bool,
    pub device: i32,
}

/// An RGB8 image.
#[derive(Clone, Debug)]
pub struct Rgb {
    pub data: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    /// Output size; 0 x 0 with reference images means the first reference's own size.
    pub width: usize,
    pub height: usize,
    /// Seed of the first image; image i uses seed + i.
    pub seed: u64,
    pub steps: usize,
    pub num_images: usize,
    /// Reference images to edit or draw from; the first one is the image edited.
    pub refs: Vec<Rgb>,
    /// Keep mask for the first reference, one byte per pixel (nonzero keeps the reference pixel):
    /// only the rest changes. Needs the output at the first reference's own size.
    pub mask: Option<Vec<u8>>,
    /// Restore pixels the edit did not change from the first reference (when sizes match).
    pub snapback: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub tokens: usize,
    pub ref_tokens: usize,
    pub text_ms: f64,
    pub prep_ms: f64,
    pub steps_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
    /// Most device memory held by engine buffers during the request (bytes), and per phase: text
    /// encoder; reference encoding and the transformer; VAE decode.
    pub peak_buffers: usize,
    pub peak_text: usize,
    pub peak_dit: usize,
    pub peak_vae: usize,
    /// Device memory in use when the request started, as cudaMemGetInfo reports it (bytes).
    pub used_before: usize,
}

pub struct Image {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub timings: Timings,
}

pub struct Engine {
    pub opts: Options,
    ctx: Ctx,
    te: TextEncoder,
    dit: Dit,
    vae: Vae,
    mods: HashMap<(usize, usize, usize), Arc<Mods>>,
    pub load_ms: f64,
}

pub const MU: f64 = 1.25;
pub const STD: f64 = 2.25;
pub const ALPHA: f64 = 0.25;

impl Engine {
    pub fn load(opts: Options) -> Result<Engine> {
        let t0 = Instant::now();
        cuda::set_device(opts.device)?;
        let ctx = Ctx::new()?;
        eprintln!("loading text encoder ({:?})", opts.text);
        let te = TextEncoder::load(&opts.model, opts.text, false)?;
        eprintln!("loading transformer ({:?}, {})", opts.dit, if opts.resident { "resident" } else { "streamed" });
        let dit = Dit::load(&opts.model, opts.dit, opts.resident, &ctx)?;
        let vae = Vae::load(&opts.model)?;
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "loaded in {:.1} s: text {:.2} GB + transformer {:.2} GB pinned, VAE {:.0} MB",
            load_ms / 1e3,
            te.host_bytes() as f64 / 1e9,
            dit.host_bytes() as f64 / 1e9,
            vae.weight_bytes() as f64 / 1e6
        );
        Ok(Engine { opts, ctx, te, dit, vae, mods: HashMap::new(), load_ms })
    }

    pub fn check_size(width: usize, height: usize) -> Result<()> {
        let (lo, hi) = (width.min(height), width.max(height));
        if width % 16 != 0 || height % 16 != 0 {
            return Err(format!("width and height must be multiples of 16; got {width}x{height}"));
        }
        if lo < 256 || hi > 8192 || width * height > 4096 * 4096 || hi as f64 > 6.0 * lo as f64 {
            return Err(format!(
                "{width}x{height} is outside the supported sizes: sides 256..8192, at most 4096*4096 pixels, aspect <= 6"
            ));
        }
        Ok(())
    }

    /// Generates `req.num_images` images (seeds `seed`, `seed + 1`, ...). The prompt and the reference
    /// images are encoded once for all of them.
    pub fn generate(&mut self, req: &Request, mut on_step: impl FnMut(usize, usize)) -> Result<Vec<Image>> {
        if req.steps == 0 || req.steps > 100 {
            return Err("steps must be 1..100".into());
        }
        if req.num_images == 0 || req.num_images > MAX_IMAGES {
            return Err(format!("num_images must be 1..{MAX_IMAGES}"));
        }
        // Reference images are snapped to the 32-pixel token grid. An edit without a size is made at the
        // first reference's snapped size and returned at its own size (scaled down past 4096 x 4096 pixels).
        let snapped: Vec<(usize, usize)> = req.refs.iter().map(|r| snap_reference(r.width, r.height)).collect();
        for (i, &(w, h)) in snapped.iter().enumerate() {
            Engine::check_size(w, h).map_err(|e| format!("reference image {i}: {e}"))?;
        }
        let n_ref: usize = snapped.iter().map(|&(w, h)| (w / 32) * (h / 32)).sum();
        if n_ref > MAX_REF_TOKENS {
            return Err(format!("reference images need {n_ref} tokens, more than {MAX_REF_TOKENS}"));
        }
        let (width, height, restore) = if req.width == 0 && req.height == 0 {
            let r = req.refs.first().ok_or("width and height are required without reference images")?;
            (snapped[0].0, snapped[0].1, Some(source_size(r.width, r.height)))
        } else {
            (req.width, req.height, None)
        };
        Engine::check_size(width, height)?;
        if let Some(m) = &req.mask {
            let r = req.refs.first().ok_or("a mask needs a source image")?;
            if restore != Some((r.width, r.height)) || m.len() != r.width * r.height {
                return Err("a mask needs the output at the first source image's own size".into());
            }
        }
        let t0 = Instant::now();
        let s = self.ctx.s;
        let (free, total) = cuda::mem_info();
        cuda::reset_peak();
        let ids = self.te.tokenize(&req.prompt, req.refs.is_empty())?;
        let feats = self.te.encode(&self.ctx, &ids)?;
        cuda::sync(s)?;
        let peak_text = cuda::peak_bytes();
        cuda::reset_peak();
        let t_text = t0.elapsed().as_secs_f64() * 1e3;

        let refs = if req.refs.is_empty() {
            None
        } else {
            let toks = Dev::temp(n_ref * REF_DIM * 4, s)?;
            let mut off = 0;
            for (r, &(w, h)) in req.refs.iter().zip(&snapped) {
                let data = if (w, h) == (r.width, r.height) { r.data.clone() } else { resize(&r.data, r.width, r.height, w, h) };
                self.vae.encode(&self.ctx, &data, w, h, unsafe { toks.f32().add(off * REF_DIM) })?;
                off += (w / 32) * (h / 32);
            }
            Some(toks)
        };
        let key = (width, height, req.steps);
        let mods = match self.mods.get(&key) {
            Some(m) => m.clone(),
            None => {
                let times = schedule::times(width, height, req.steps, MU, STD, ALPHA);
                let m = Arc::new(schedule::mods(&self.dit.store, &times)?);
                self.mods.insert(key, m.clone());
                m
            }
        };
        let (gh, gw) = (height / 16, width / 16);
        let grids: Vec<(usize, usize)> = snapped.iter().map(|&(w, h)| (h / 32, w / 32)).collect();
        let pos = dit::positions(ids.len(), &grids, gh, gw);

        let mut images = Vec::with_capacity(req.num_images);
        let mut t_start = t0;
        for i in 0..req.num_images {
            let noise = Rng::new(req.seed.wrapping_add(i as u64)).normals(gh * gw * dit::LATENT);
            let run = self.dit.begin(&self.ctx, &feats, ids.len(), refs.as_ref().map(|t| (t, n_ref)), &pos, gh, gw,
                                     &mods, &noise)?;
            cuda::sync(s)?;
            let t_prep = t_start.elapsed().as_secs_f64() * 1e3;

            let steps = req.steps;
            self.dit.sample(&self.ctx, &run, |j| on_step(j, steps))?;
            cuda::sync(s)?;
            let peak_dit = cuda::peak_bytes();
            cuda::reset_peak();
            let t_steps = t_start.elapsed().as_secs_f64() * 1e3;

            let mut rgb = self.vae.decode(&self.ctx, &run.z, gh, gw)?;
            drop(run);
            cuda::sync(s)?;
            let peak_vae = cuda::peak_bytes();
            cuda::reset_peak();
            let (mut ow, mut oh) = (width, height);
            if let Some((rw, rh)) = restore {
                if (rw, rh) != (width, height) {
                    rgb = resize(&rgb, width, height, rw, rh);
                    (ow, oh) = (rw, rh);
                }
            }
            if let Some(keep) = &req.mask {
                let src = &req.refs[0].data;
                for (p, &k) in keep.iter().enumerate() {
                    if k != 0 {
                        rgb[3 * p..3 * p + 3].copy_from_slice(&src[3 * p..3 * p + 3]);
                    }
                }
            } else if req.snapback && req.refs.first().is_some_and(|r| (r.width, r.height) == (ow, oh)) {
                rgb = snapback::snapback(&rgb, &req.refs[0].data, ow, oh);
            }
            let t_end = t_start.elapsed().as_secs_f64() * 1e3;
            let text_ms = if i == 0 { t_text } else { 0.0 };
            images.push(Image {
                rgb,
                width: ow,
                height: oh,
                seed: req.seed.wrapping_add(i as u64),
                timings: Timings {
                    tokens: ids.len(),
                    ref_tokens: n_ref,
                    text_ms,
                    prep_ms: t_prep - text_ms,
                    steps_ms: t_steps - t_prep,
                    decode_ms: t_end - t_steps,
                    total_ms: t_end,
                    peak_buffers: peak_text.max(peak_dit).max(peak_vae),
                    peak_text,
                    peak_dit,
                    peak_vae,
                    used_before: total - free,
                },
            });
            t_start = Instant::now();
        }
        Ok(images)
    }
}

pub const MAX_REF_TOKENS: usize = 20480;
pub const MAX_IMAGES: usize = 8;

/// The size an edit returns at with `source` sizing: the first source's own size, scaled down to at most
/// 4096 x 4096 pixels keeping its proportions.
pub fn source_size(w: usize, h: usize) -> (usize, usize) {
    let scale = (4096.0 * 4096.0 / (w * h) as f64).sqrt().min(1.0);
    (((w as f64 * scale).round() as usize).max(1), ((h as f64 * scale).round() as usize).max(1))
}

/// A reference image's size on the 32-pixel token grid, at most 4096 * 4096 pixels.
pub fn snap_reference(w: usize, h: usize) -> (usize, usize) {
    let scale = (4096.0 * 4096.0 / (w * h) as f64).sqrt().min(1.0);
    let snap = |v: usize| (((v as f64 * scale) as usize) / 32 * 32).max(32);
    (snap(w), snap(h))
}

/// Bicubic resize of RGB bytes.
pub fn resize(rgb: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    let img = image::RgbImage::from_raw(w as u32, h as u32, rgb.to_vec()).expect("image size");
    image::imageops::resize(&img, nw as u32, nh as u32, image::imageops::FilterType::CatmullRom).into_raw()
}

/// Decode PNG/JPEG/WebP bytes to RGB.
pub fn decode_rgb(bytes: &[u8]) -> Result<Rgb> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("image: {e}"))?.to_rgb8();
    Ok(Rgb { width: img.width() as usize, height: img.height() as usize, data: img.into_raw() })
}

pub fn load_rgb(path: &str) -> Result<Rgb> {
    decode_rgb(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)
}
