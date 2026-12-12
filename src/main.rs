//! ideogram-serve: Rust + CUDA inference for Ideogram 4.6 dev.
mod cuda;
mod dit;
mod gpus;
mod host;
mod http;
mod kbench;
mod latent_norm;
mod pipeline;
mod schedule;
mod snapback;
mod split;
mod selftest;
mod stack;
mod text;
mod vae;

use pipeline::{Engine, Memory, Options, Request};
use stack::Format;
use std::{collections::HashMap, path::PathBuf, time::Instant};

const USAGE: &str = "usage: ideogram-serve <command> [options]

commands:
  generate  --prompt TEXT [--width 1024 --height 1024 --seed 0 --steps 12] --out FILE.png
            [--num-images N  seeds seed, seed + 1, ...: FILE.png, FILE-1.png, ...]
            [--ref A.png,B.png  reference images to edit; size defaults to the first one's]
            [--snapback true|false  restore unchanged pixels of the first reference]
  bench     --prompt TEXT | --prompts FILE [--sizes 1024x1024,512x512 --runs 2 --seed 0] [--log FILE.jsonl --out-dir DIR]
  serve     [--listen 0.0.0.0:8080]  the Ideogram 4.6 API: POST /v2/image/generate/ideogram-4-6
            [--api-key KEY  require this Api-Key header (or set IDEOGRAM_API_KEY)]
            [--public-url URL  base of returned image URLs (default: from the request's Host)]
            [--max-queue 16  requests waiting or running before 429]
            [--keep-images-mib 512  generated images kept for their URLs]
  compare   --a A.png --b B.png  (PSNR and pixel differences)
  montage   --in A.png,B.png [--height 768] --out FILE.jpg  (side by side for review)
  selftest  (kernel checks against CPU references; needs no model)
  kbench    [--tokens 4135 --reps 10]  (time each op of one transformer block)

options:
  --model DIR        model directory (default /models/ideogram-4.6-dev)
  --memory auto|gpu|fast|balanced|minimal  where the weights live (default auto: as much as fits on the GPU)
  --ram-layers N     transformer layers kept in RAM (0-34), instead of the mode's number
  --vram-mib N       GPU memory auto may plan for (default: what is free at startup)
  --precision auto|fp8|bf16  transformer (default auto: FP8 on SM120, BF16 elsewhere)
  --text-precision bf16|fp8  text encoder weights (default bf16)
  --multi-gpu split|parallel|off  more than one GPU: each request on two (default), one request per GPU, or one GPU
  --device N         the lead GPU (default: the one with the fastest link to RAM)

Every option can also be set as IDEOGRAM_<NAME>, e.g. IDEOGRAM_MEMORY=minimal or IDEOGRAM_API_KEY.";

fn parse(args: &[String]) -> Result<(String, HashMap<String, String>), String> {
    let cmd = args.first().cloned().ok_or(USAGE)?;
    let mut opts = HashMap::new();
    let mut i = 1;
    while i < args.len() {
        let key = args[i].strip_prefix("--").ok_or_else(|| format!("unexpected argument {}\n\n{USAGE}", args[i]))?;
        let val = args.get(i + 1).ok_or_else(|| format!("--{key} needs a value"))?;
        opts.insert(key.to_string(), val.clone());
        i += 2;
    }
    Ok((cmd, opts))
}

fn get<T: std::str::FromStr>(o: &HashMap<String, String>, key: &str, default: T) -> Result<T, String> {
    match o.get(key) {
        Some(v) => v.parse().map_err(|_| format!("bad value for --{key}: {v}")),
        None => Ok(default),
    }
}

/// A flag's value, else its IDEOGRAM_* environment variable (as Docker Compose sets them), else the default.
fn setting<T: std::str::FromStr>(o: &HashMap<String, String>, key: &str, default: T) -> Result<T, String> {
    let env = format!("IDEOGRAM_{}", key.to_uppercase().replace('-', "_"));
    match o.get(key).cloned().or_else(|| std::env::var(&env).ok().filter(|v| !v.trim().is_empty())) {
        Some(v) => v.trim().parse().map_err(|_| format!("bad value for --{key} / {env}: {v}")),
        None => Ok(default),
    }
}

/// A GPU number, or none when the option is absent or empty.
fn device_opt(o: &HashMap<String, String>, key: &str) -> Result<Option<i32>, String> {
    let v: String = setting(o, key, String::new())?;
    if v.is_empty() { Ok(None) } else { v.parse().map(Some).map_err(|_| format!("bad value for --{key}: {v}")) }
}

fn options(o: &HashMap<String, String>) -> Result<Options, String> {
    let precision: String = setting(o, "precision", "auto".to_string())?;
    let ram_layers: String = setting(o, "ram-layers", String::new())?;
    Ok(Options {
        model: PathBuf::from(setting(o, "model", "/models/ideogram-4.6-dev".to_string())?),
        dit: if precision == "auto" { None } else { Some(Format::parse(&precision)?) },
        text: Format::parse(&setting(o, "text-precision", "bf16".to_string())?)?,
        memory: Memory::parse(&setting(o, "memory", "auto".to_string())?)?,
        ram_layers: if ram_layers.is_empty() {
            None
        } else {
            Some(ram_layers.parse().map_err(|_| format!("bad value for --ram-layers: {ram_layers}"))?)
        },
        vram_mib: setting(o, "vram-mib", 0)?,
        device: device_opt(o, "device")?,
        multi_gpu: gpus::Mode::parse(&setting(o, "multi-gpu", "split".to_string())?)?,
    })
}

pub fn save_png(path: &std::path::Path, rgb: &[u8], w: usize, h: usize) -> Result<(), String> {
    image::save_buffer(path, rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8)
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (cmd, o) = parse(&args)?;
    match cmd.as_str() {
        "generate" => {
            let refs = match o.get("ref") {
                Some(list) => list.split(',').map(pipeline::load_rgb).collect::<Result<Vec<_>, _>>()?,
                None => Vec::new(),
            };
            // Edits default to the first reference's size.
            let size = if refs.is_empty() { 1024 } else { 0 };
            let mut engine = Engine::load(options(&o)?)?;
            let req = Request {
                prompt: o.get("prompt").ok_or("--prompt is required")?.clone(),
                width: get(&o, "width", size)?,
                height: get(&o, "height", size)?,
                seed: get(&o, "seed", 0)?,
                steps: get(&o, "steps", 12)?,
                num_images: get(&o, "num-images", 1)?,
                refs,
                mask: None,
                snapback: get(&o, "snapback", true)?,
            };
            let out = PathBuf::from(o.get("out").map_or("out.png", |s| s.as_str()));
            for (i, img) in engine.generate(&req, |_, _| {})?.iter().enumerate() {
                // More than one image: FILE.png, FILE-1.png, FILE-2.png, ...
                let path = match i {
                    0 => out.clone(),
                    _ => out.with_file_name(format!("{}-{i}.png", out.file_stem().unwrap_or_default().to_string_lossy())),
                };
                save_png(&path, &img.rgb, img.width, img.height)?;
                let t = &img.timings;
                eprintln!(
                    "{} (seed {}): {} tokens, text {:.0} ms, prep {:.0} ms, steps {:.0} ms, decode {:.0} ms, \
                     total {:.0} ms, peak buffers {:.0} MiB",
                    path.display(), img.seed, t.tokens, t.text_ms, t.prep_ms, t.steps_ms, t.decode_ms, t.total_ms,
                    t.peak_buffers as f64 / 1048576.0
                );
            }
            Ok(())
        }
        "bench" => bench(&o),
        "compare" => compare(&o),
        "montage" => montage(&o),
        "serve" => {
            let cfg = http::Config {
                listen: o.get("listen").cloned().unwrap_or_else(|| "0.0.0.0:8080".into()),
                api_key: Some(setting(&o, "api-key", String::new())?).filter(|k| !k.is_empty()),
                public_url: Some(setting(&o, "public-url", String::new())?)
                    .filter(|u| !u.is_empty())
                    .map(|u| u.trim_end_matches('/').to_string()),
                max_queue: setting(&o, "max-queue", 16)?,
                keep_images_bytes: setting::<usize>(&o, "keep-images-mib", 512)? << 20,
            };
            http::serve(pipeline::load_engines(options(&o)?)?, cfg)
        }
        "selftest" => selftest::run(get(&o, "device", 0)?),
        "kbench" => kbench::run(get(&o, "device", 0)?, get(&o, "tokens", 4135)?, get(&o, "reps", 10)?),
        _ => Err(USAGE.into()),
    }
}

fn bench(o: &HashMap<String, String>) -> Result<(), String> {
    let opts = options(o)?;
    // --prompts FILE (one prompt per line) or --prompt TEXT.
    let prompts: Vec<String> = match (o.get("prompts"), o.get("prompt")) {
        (Some(f), _) => std::fs::read_to_string(f)
            .map_err(|e| format!("{f}: {e}"))?
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(String::from)
            .collect(),
        (None, Some(p)) => vec![p.clone()],
        _ => return Err("--prompt or --prompts is required".into()),
    };
    let runs: usize = get(o, "runs", 2)?;
    let seed: u64 = get(o, "seed", 0)?;
    let sizes = o.get("sizes").map_or("1024x1024", |s| s.as_str()).to_string();
    let out_dir = o.get("out-dir").map(PathBuf::from);
    let log = o.get("log").map(PathBuf::from);
    let mut engine = Engine::load(opts.clone())?;
    let (_, total) = cuda::mem_info();
    for size in sizes.split(',') {
        let (w, h) = size.split_once('x').ok_or("sizes look like 1024x1024")?;
        let (width, height) = (w.parse().map_err(|_| "bad width")?, h.parse().map_err(|_| "bad height")?);
        for (pi, prompt) in prompts.iter().enumerate() {
        for r in 0..runs {
            let req = Request {
                prompt: prompt.clone(),
                width,
                height,
                seed,
                steps: get(o, "steps", 12)?,
                num_images: 1,
                refs: Vec::new(),
                mask: None,
                snapback: true,
            };
            let t0 = Instant::now();
            let img = engine.generate(&req, |_, _| {})?.remove(0);
            let wall = t0.elapsed().as_secs_f64() * 1e3;
            let t = &img.timings;
            let line = serde_json::json!({
                "size": size, "prompt_index": pi, "run": r, "seed": seed, "steps": req.steps,
                "dit": format!("{:?}", engine.placement.dit), "text": format!("{:?}", opts.text),
                "memory": engine.placement.memory.name(), "text_ram_layers": engine.placement.text_ram_layers,
                "dit_ram_layers": engine.placement.dit_ram_layers,
                "device": engine.device, "split_device": engine.helper, "tokens": t.tokens,
                "text_ms": t.text_ms, "prep_ms": t.prep_ms, "steps_ms": t.steps_ms,
                "step_ms": t.steps_ms / req.steps as f64, "decode_ms": t.decode_ms, "total_ms": t.total_ms,
                "wall_ms": wall, "peak_buffers_mib": t.peak_buffers as f64 / 1048576.0,
                "peak_text_mib": t.peak_text as f64 / 1048576.0, "peak_dit_mib": t.peak_dit as f64 / 1048576.0,
                "peak_vae_mib": t.peak_vae as f64 / 1048576.0,
                "used_before_mib": t.used_before as f64 / 1048576.0, "device_total_mib": total as f64 / 1048576.0,
                "text_cached_mib": t.text_cached as f64 / 1048576.0,
                "load_ms": engine.load_ms, "prompt": prompt,
            });
            println!("{line}");
            if let Some(log) = &log {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new().create(true).append(true).open(log)
                    .map_err(|e| format!("{}: {e}", log.display()))?;
                writeln!(f, "{line}").map_err(|e| e.to_string())?;
            }
            if let Some(dir) = &out_dir {
                let name = format!("{:?}-ram{}-p{pi}-{size}-seed{seed}-run{r}.png", engine.placement.dit, engine.placement.dit_ram_layers)
                    .to_lowercase();
                save_png(&dir.join(name), &img.rgb, img.width, img.height)?;
            }
        }
        }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// PSNR and pixel differences between two images of the same size.
fn compare(o: &HashMap<String, String>) -> Result<(), String> {
    let load = |k: &str| -> Result<image::RgbImage, String> {
        let p = o.get(k).ok_or(format!("--{k} FILE is required"))?;
        Ok(image::open(p).map_err(|e| format!("{p}: {e}"))?.to_rgb8())
    };
    let (a, b) = (load("a")?, load("b")?);
    if a.dimensions() != b.dimensions() {
        return Err(format!("sizes differ: {:?} vs {:?}", a.dimensions(), b.dimensions()));
    }
    let (mut se, mut sum, mut max) = (0f64, 0f64, 0u8);
    let mut over = 0usize;
    for (x, y) in a.as_raw().iter().zip(b.as_raw()) {
        let d = x.abs_diff(*y);
        se += (d as f64) * (d as f64);
        sum += d as f64;
        max = max.max(d);
        over += (d > 16) as usize;
    }
    let n = a.as_raw().len() as f64;
    let mse = se / n;
    let psnr = if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0 * 255.0 / mse).log10() };
    println!("{}", serde_json::json!({
        "a": o["a"], "b": o["b"], "psnr_db": psnr, "mean_abs_diff": sum / n, "max_diff": max,
        "fraction_diff_over_16": over as f64 / n,
    }));
    Ok(())
}

/// Images side by side (scaled to a common height), saved as JPEG for review.
fn montage(o: &HashMap<String, String>) -> Result<(), String> {
    let files: Vec<&str> = o.get("in").ok_or("--in A.png,B.png,... is required")?.split(',').collect();
    let height: u32 = get(o, "height", 768)?;
    let imgs: Vec<image::RgbImage> = files
        .iter()
        .map(|p| {
            let i = image::open(p).map_err(|e| format!("{p}: {e}"))?.to_rgb8();
            let w = (i.width() as u64 * height as u64 / i.height() as u64) as u32;
            Ok(image::imageops::resize(&i, w, height, image::imageops::FilterType::Triangle))
        })
        .collect::<Result<_, String>>()?;
    let total: u32 = imgs.iter().map(|i| i.width() + 8).sum::<u32>() - 8;
    let mut out = image::RgbImage::from_pixel(total, height, image::Rgb([255, 255, 255]));
    let mut x = 0;
    for i in &imgs {
        image::imageops::replace(&mut out, i, x as i64, 0);
        x += i.width() + 8;
    }
    let path = o.get("out").ok_or("--out FILE.jpg is required")?;
    let mut f = std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?;
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut f, 88)
        .encode_image(&out)
        .map_err(|e| e.to_string())
}
