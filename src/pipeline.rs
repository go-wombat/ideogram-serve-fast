//! Text-to-image generation: prompt -> text features -> 12 DiT steps -> VAE decode.
use crate::{
    cuda::{self, Dev, Result},
    dit::{self, Dit},
    gpus::{self, Card},
    split::Split,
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

/// Where the weights live. `auto` keeps as much as fits on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    Auto,
    /// Everything on the GPU.
    Gpu,
    /// Text encoder in RAM, transformer on the GPU.
    Fast,
    /// Text encoder and half of the transformer layers in RAM.
    Balanced,
    /// Text encoder and every transformer layer in RAM.
    Minimal,
}

impl Memory {
    pub fn parse(s: &str) -> Result<Memory> {
        Ok(match s {
            "auto" => Memory::Auto,
            "gpu" => Memory::Gpu,
            "fast" => Memory::Fast,
            "balanced" => Memory::Balanced,
            "minimal" => Memory::Minimal,
            m => return Err(format!("unknown memory mode {m} (auto, gpu, fast, balanced or minimal)")),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Memory::Auto => "auto",
            Memory::Gpu => "gpu",
            Memory::Fast => "fast",
            Memory::Balanced => "balanced",
            Memory::Minimal => "minimal",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub model: PathBuf,
    /// Transformer precision; None picks FP8 on SM120 GPUs and BF16 elsewhere.
    pub dit: Option<Format>,
    pub text: Format,
    pub memory: Memory,
    /// Transformer layers kept in RAM, instead of the mode's number. Any positive value also keeps the text
    /// encoder in RAM.
    pub ram_layers: Option<usize>,
    /// GPU memory `auto` may plan for, in MiB; 0 means what is free at startup.
    pub vram_mib: usize,
    /// The lead GPU; None: the one with the fastest link to RAM (gpus.rs).
    pub device: Option<i32>,
    /// How more than one GPU is used.
    pub multi_gpu: gpus::Mode,
}

/// What `Engine::load` chose from the options.
#[derive(Clone, Debug)]
pub struct Placement {
    pub memory: Memory,
    pub dit: Format,
    pub text_ram_layers: usize,
    pub dit_ram_layers: usize,
}

/// Device memory `auto` leaves for a request's buffers: what a 2048 x 2048 request needs besides the weights,
/// with headroom. Measured on an RTX 5060 Ti: 5,492 MiB for the whole process in `minimal`, the VAE decode the most.
pub const WORK_BYTES: usize = WORK_MIB << 20;
pub const WORK_MIB: usize = 5632;

/// Picks the transformer precision and the layers kept in RAM.
fn place(opts: &Options, sm120: bool, free: usize) -> Result<Placement> {
    let dit_fmt = opts.dit.unwrap_or(if sm120 { Format::Fp8 } else { Format::Bf16 });
    if !sm120 && (dit_fmt == Format::Fp8 || opts.text == Format::Fp8) {
        return Err("FP8 needs an SM120 GPU (RTX 50 or RTX PRO Blackwell); use bf16".into());
    }
    let (nt, nd) = (crate::text::LAYERS, schedule::LAYERS);
    let (tl, dl) = (crate::text::layer_bytes(opts.text), dit::layer_bytes(dit_fmt));
    let (mut text_ram, mut dit_ram) = match opts.memory {
        Memory::Gpu => (0, 0),
        Memory::Fast => (nt, 0),
        Memory::Balanced => (nt, nd / 2),
        Memory::Minimal => (nt, nd),
        Memory::Auto => {
            let budget = if opts.vram_mib > 0 { opts.vram_mib << 20 } else { free };
            if nt * tl + nd * dl + WORK_BYTES <= budget {
                (0, 0)
            } else {
                // The fewest transformer layers in RAM that fit; streaming needs two layer slots.
                let fits = |k: usize| (nd - k) * dl + if k > 0 { 2 * dl } else { 0 } + WORK_BYTES <= budget;
                (nt, (0..=nd).find(|&k| fits(k)).unwrap_or(nd))
            }
        }
    };
    if let Some(r) = opts.ram_layers {
        dit_ram = r.min(nd);
        if r > 0 {
            text_ram = nt;
        }
    }
    let memory = match (opts.memory, text_ram, dit_ram) {
        (Memory::Auto, ..) => Memory::Auto,
        (_, 0, 0) => Memory::Gpu,
        (_, _, 0) => Memory::Fast,
        (_, _, r) if r == nd => Memory::Minimal,
        (m, ..) => m,
    };
    Ok(Placement { memory, dit: dit_fmt, text_ram_layers: text_ram, dit_ram_layers: dit_ram })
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
    /// Text encoder layers that were cached in spare VRAM when the prompt was encoded (bytes).
    pub text_cached: usize,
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
    pub placement: Placement,
    /// Its GPU, and the one that helps with the split.
    pub device: i32,
    pub helper: Option<i32>,
    ctx: Ctx,
    te: TextEncoder,
    dit: Dit,
    split: Option<Split>,
    vae: Vae,
    mods: HashMap<(usize, usize, usize), Arc<Mods>>,
    /// `auto` with the transformer on the GPU: text encoder layers stay in spare VRAM between requests.
    text_cache: bool,
    /// Device bytes each request shape needed beyond the weights at its peak (width, height, reference tokens,
    /// prompt tokens / 64), measured.
    need: HashMap<(usize, usize, usize, usize), usize>,
    pub load_ms: f64,
}

/// Free device memory the text encoder cache leaves untouched.
const CACHE_MARGIN: usize = 768 << 20;

pub const MU: f64 = 1.25;
pub const STD: f64 = 2.25;
pub const ALPHA: f64 = 0.25;

/// The engines for the server: one, on the lead GPU and split with a second when one can help, or with
/// `--multi-gpu parallel` one per GPU, each taking its own requests.
pub fn load_engines(opts: Options) -> Result<Vec<Engine>> {
    let cards = gpus::cards(opts.multi_gpu, opts.device)?;
    if opts.multi_gpu != gpus::Mode::Parallel || cards.len() == 1 {
        let e = Engine::load_on(opts, &cards[0], &cards[1..])?;
        gpus::release(&cards, &[Some(e.device), e.helper].into_iter().flatten().collect::<Vec<_>>())?;
        return Ok(vec![e]);
    }
    let mut engines = vec![Engine::load_on(opts.clone(), &cards[0], &[])?];
    let pinned = engines[0].host_bytes();
    for c in &cards[1..] {
        if let Some(avail) = gpus::ram_available().filter(|&a| a < pinned + (2 << 30)) {
            eprintln!("{} left out: {:.1} GB of RAM available, and each engine pins {:.1} GB", c.label(),
                      avail as f64 / 1e9, pinned as f64 / 1e9);
            continue;
        }
        match Engine::load_on(opts.clone(), c, &[]) {
            Ok(e) => engines.push(e),
            Err(e) => {
                cuda::clear_error();
                eprintln!("{} left out: {e}", c.label());
            }
        }
    }
    gpus::release(&cards, &engines.iter().map(|e| e.device).collect::<Vec<_>>())?;
    eprintln!("parallel: {} engines (GPU {}), one request each at a time", engines.len(),
              engines.iter().map(|e| e.device.to_string()).collect::<Vec<_>>().join(", GPU "));
    Ok(engines)
}

impl Engine {
    /// One engine, for `generate` and `bench`: on the lead GPU, split with a second when one can help (`parallel`
    /// counts as `split` here).
    pub fn load(opts: Options) -> Result<Engine> {
        let mut opts = opts;
        if opts.multi_gpu == gpus::Mode::Parallel {
            opts.multi_gpu = gpus::Mode::Split;
        }
        Ok(load_engines(opts)?.remove(0))
    }

    /// An engine on `lead`; the first of `helpers` that can take a share of every image splits it with `lead`.
    fn load_on(opts: Options, lead: &Card, helpers: &[Card]) -> Result<Engine> {
        let t0 = Instant::now();
        let device = lead.index;
        cuda::set_device(device)?;
        let ctx = Ctx::new()?;
        let (major, minor) = cuda::compute_capability(device)?;
        let placement = place(&opts, major == 12, cuda::mem_info().0)?;
        let p = &placement;
        eprintln!(
            "{}, sm_{major}{minor}, memory {}: text encoder {:?} with {}/{} layers in RAM, transformer {:?} with {}/{} \
             layers in RAM",
            lead.label(), p.memory.name(), opts.text, p.text_ram_layers, crate::text::LAYERS, p.dit, p.dit_ram_layers,
            schedule::LAYERS
        );
        let te = TextEncoder::load(&opts.model, opts.text, p.text_ram_layers)?;
        let dit = Dit::load(&opts.model, p.dit, p.dit_ram_layers, &ctx)?;
        let mut split = None;
        let mut helper = None;
        if !helpers.is_empty() {
            if p.dit != Format::Fp8 {
                eprintln!("one GPU: the split needs the FP8 transformer (sm_120 cards)");
            } else if p.dit_ram_layers > 0 {
                eprintln!("one GPU: memory {} keeps transformer layers in RAM; the split needs them all on the GPU",
                          p.memory.name());
            } else {
                for c in helpers {
                    let why = match gpus::unfit_helper(lead, c, dit.device_bytes())? {
                        Some(why) => why,
                        None => match Split::load(&opts.model, p.dit, lead, c) {
                            Ok(sp) => {
                                let pct = |side: usize| 100.0 * sp.share(side * side / 256 + 128);
                                eprintln!("split: GPU {device} computes {:.0}% of the rows at 1024x1024, {:.0}% at \
                                           2048x2048; {} the rest", pct(1024), pct(2048), c.label());
                                split = Some(sp);
                                helper = Some(c.index);
                                break;
                            }
                            Err(e) => {
                                cuda::clear_error();
                                e
                            }
                        },
                    };
                    eprintln!("{} stays out of the split: {why}", c.label());
                }
                cuda::set_device(device)?;
            }
        }
        let vae = Vae::load(&opts.model)?;
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "loaded in {:.1} s: {:.2} GB pinned RAM (text {:.2}, transformer {:.2}), {:.2} GB of weights on the GPU, \
             VAE {:.0} MB",
            load_ms / 1e3,
            (te.host_bytes() + dit.host_bytes()) as f64 / 1e9,
            te.host_bytes() as f64 / 1e9,
            dit.host_bytes() as f64 / 1e9,
            (te.device_bytes() + dit.device_bytes()) as f64 / 1e9,
            vae.weight_bytes() as f64 / 1e6
        );
        // In `auto` with the whole transformer on the GPU, PCIe idles while it denoises: text encoder layers are
        // uploaded into spare VRAM then, so the next prompt copies fewer. Planned for a 1024 x 1024 request first.
        let text_cache = p.memory == Memory::Auto && p.dit_ram_layers == 0 && p.text_ram_layers > 0;
        let mut engine = Engine { opts, placement, device, helper, ctx, te, dit, split, vae, mods: HashMap::new(),
                                  text_cache, need: HashMap::new(), load_ms };
        if text_cache {
            let need = engine.need_estimate(1024, 1024, 0, 64);
            let budget = engine.cache_budget(cuda::mem_info().0.saturating_sub(need), need);
            let added = engine.te.cache_fill(budget)?;
            engine.te.cache_wait()?;
            eprintln!("auto: {} MiB of text encoder layers cached in spare VRAM", added >> 20);
        }
        engine.load_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(engine)
    }

    /// Pinned RAM its weights hold.
    pub fn host_bytes(&self) -> usize {
        self.te.host_bytes() + self.dit.host_bytes()
    }

    /// Bytes beyond the weights a request is expected to need at its peak, before one of its shape has run:
    /// the text encoder's two layer slots and activations for the longest prompt, or the VAE (about 1.1 GiB per
    /// megapixel) and the transformer's buffers.
    fn need_estimate(&self, width: usize, height: usize, ref_tokens: usize, tokens: usize) -> usize {
        let text = 2 * self.te.layer_bytes() + (640 << 20);
        let mp = (width * height + ref_tokens * 32 * 32) as f64 / (1 << 20) as f64;
        let image = (mp * 1.25 * (1u64 << 30) as f64) as usize + (256 << 20) + (tokens + ref_tokens) * (96 << 10);
        text.max(image)
    }

    /// Cache bytes that fit in `room` (free device memory beyond what the request still needs), less the margin
    /// and within --vram-mib, `need` being the request's peak beyond the weights.
    fn cache_budget(&self, room: usize, need: usize) -> usize {
        let mut budget = room.saturating_sub(CACHE_MARGIN);
        if self.opts.vram_mib > 0 {
            let held = cuda::live_bytes() + need;
            budget = budget.min((self.opts.vram_mib << 20).saturating_sub(held + CACHE_MARGIN));
        }
        budget
    }

    /// Generates `req.num_images` images (seeds `seed`, `seed + 1`, ...). The prompt and the reference
    /// images are encoded once for all of them. If the GPU runs out of memory with text encoder layers cached,
    /// they are dropped and the request runs again.
    pub fn generate(&mut self, req: &Request, mut on_step: impl FnMut(usize, usize)) -> Result<Vec<Image>> {
        match self.generate_once(req, &mut on_step, true) {
            Err(e) if e.contains("CUDA error 2 (") && self.te.cached_bytes() > 0 => {
                cuda::clear_error();
                let freed = self.te.cache_drop(usize::MAX)?;
                eprintln!("{e}: dropped {} MiB of cached text encoder layers, running the request again", freed >> 20);
                self.generate_once(req, &mut on_step, false)
            }
            r => r,
        }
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

    /// One attempt at `generate`; `fill`: top up the text encoder cache while the transformer runs.
    fn generate_once(&mut self, req: &Request, on_step: &mut impl FnMut(usize, usize), fill: bool)
                     -> Result<Vec<Image>> {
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
        // Start from what the weights and the cache hold: the pool gives back what earlier requests freed.
        cuda::sync(s)?;
        cuda::trim();
        let ids = self.te.tokenize(&req.prompt, req.refs.is_empty())?;
        // Room for this request's peak: cached text encoder layers give way to it.
        let shape = (width, height, n_ref, ids.len().div_ceil(64));
        let need = match self.need.get(&shape) {
            Some(&b) => b,
            None => self.need_estimate(width, height, n_ref, ids.len()),
        };
        if self.te.cached_bytes() > 0 {
            let free = cuda::mem_info().0;
            if free < need + CACHE_MARGIN {
                self.te.cache_drop(need + CACHE_MARGIN - free)?;
            }
        }
        let cached_text = self.te.cached_bytes();
        let base = cuda::live_bytes() - cached_text;
        let (free, total) = cuda::mem_info();
        cuda::reset_peak();
        let feats = self.te.encode(&self.ctx, &ids)?;
        cuda::sync(s)?;
        let peak_text = cuda::peak_bytes();
        let mut used = peak_text - base - cached_text;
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
            let top_up = fill && self.text_cache && i == 0;
            let (vram, c_before) = (self.opts.vram_mib, self.te.cached_bytes());
            let te = &mut self.te;
            let (mut pre_peak, mut filled) = (0, Ok(0));
            let mut step = |j: usize| {
                if j == 0 && top_up {
                    // The transformer's buffers are all allocated now; the VAE and the next prompt need the rest
                    // of `need`. Text encoder layers fill what is left, uploaded while the transformer computes.
                    pre_peak = cuda::peak_bytes();
                    let rest = need.saturating_sub(cuda::live_bytes().saturating_sub(base + c_before));
                    let mut budget = cuda::mem_info().0.saturating_sub(rest + CACHE_MARGIN);
                    if vram > 0 {
                        budget = budget.min((vram << 20).saturating_sub(cuda::live_bytes() + rest + CACHE_MARGIN));
                    }
                    filled = te.cache_fill(budget);
                    cuda::reset_peak();
                }
                on_step(j, steps)
            };
            let split = match &mut self.split {
                Some(sp) if sp.boundary(run.n_cond, run.n_img()).is_some() => {
                    sp.sample(&mut self.dit, &self.ctx, &run, &mut step)?
                }
                _ => false,
            };
            if !split {
                self.dit.sample(&self.ctx, &run, &mut step)?;
            }
            filled?;
            cuda::sync(s)?;
            let c_after = self.te.cached_bytes();
            let post_peak = cuda::peak_bytes();
            let peak_dit = pre_peak.max(post_peak);
            used = used.max(pre_peak.saturating_sub(base + c_before)).max(post_peak.saturating_sub(base + c_after));
            cuda::reset_peak();
            let t_steps = t_start.elapsed().as_secs_f64() * 1e3;

            let mut rgb = self.vae.decode(&self.ctx, &run.z, gh, gw)?;
            drop(run);
            cuda::sync(s)?;
            let peak_vae = cuda::peak_bytes();
            used = used.max(peak_vae.saturating_sub(base + c_after));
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
                    text_cached: cached_text,
                },
            });
            t_start = Instant::now();
        }
        if self.text_cache {
            self.need.insert(shape, used);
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
