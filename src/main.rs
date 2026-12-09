//! ideogram-serve: Rust + CUDA inference for Ideogram 4.6 dev.
mod cuda;
mod dit;
mod host;
mod http;
mod kbench;
mod latent_norm;
mod pipeline;
mod schedule;
mod snapback;
mod selftest;
mod stack;
mod text;
mod vae;

use pipeline::{Engine, Options, Request};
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
  --dit fp8|bf16     transformer weights and GEMMs (default fp8)
  --text bf16|fp8    text encoder weights (default bf16)
  --memory stream|gpu  stream transformer layers from pinned RAM (default) or keep them on the GPU
  --device N         CUDA device (default 0)";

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

fn options(o: &HashMap<String, String>) -> Result<Options, String> {
    Ok(Options {
        model: PathBuf::from(o.get("model").map_or("/models/ideogram-4.6-dev", |s| s.as_str())),
        dit: Format::parse(o.get("dit").map_or("fp8", |s| s.as_str()))?,
        text: Format::parse(o.get("text").map_or("bf16", |s| s.as_str()))?,
        resident: match o.get("memory").map_or("stream", |s| s.as_str()) {
            "stream" => false,
            "gpu" => true,
            m => return Err(format!("unknown --memory {m} (stream or gpu)")),
        },
        device: get(o, "device", 0)?,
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
                api_key: o.get("api-key").cloned().or_else(|| std::env::var("IDEOGRAM_API_KEY").ok()),
                public_url: o.get("public-url").map(|u| u.trim_end_matches('/').to_string()),
                max_queue: get(&o, "max-queue", 16)?,
                keep_images_bytes: get::<usize>(&o, "keep-images-mib", 512)? << 20,
            };
            let engine = Engine::load(options(&o)?)?;
            http::serve(engine, cfg)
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
                "dit": format!("{:?}", opts.dit), "text": format!("{:?}", opts.text), "resident": opts.resident,
                "device": opts.device, "tokens": t.tokens,
                "text_ms": t.text_ms, "prep_ms": t.prep_ms, "steps_ms": t.steps_ms,
                "step_ms": t.steps_ms / req.steps as f64, "decode_ms": t.decode_ms, "total_ms": t.total_ms,
                "wall_ms": wall, "peak_buffers_mib": t.peak_buffers as f64 / 1048576.0,
                "peak_text_mib": t.peak_text as f64 / 1048576.0, "peak_dit_mib": t.peak_dit as f64 / 1048576.0,
                "peak_vae_mib": t.peak_vae as f64 / 1048576.0,
                "used_before_mib": t.used_before as f64 / 1048576.0, "device_total_mib": total as f64 / 1048576.0,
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
                let name = format!("{:?}-{}-p{pi}-{size}-seed{seed}-run{r}.png", opts.dit, if opts.resident { "gpu" } else { "stream" })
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
