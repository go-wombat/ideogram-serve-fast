//! HTTP API: Ideogram's API for Ideogram 4.6 (https://developer.ideogram.ai/llms.txt), same paths, fields
//! and responses.
//!
//!   POST /v2/image/generate/ideogram-4-6       generate, or edit with `images` (and a `mask`)
//!   POST /v2/image/precise-edit/ideogram-4-6   edit `image`, keeping its size
//!   GET  /v2/generations/{generation_id}       a generation's status and result
//!   GET  /api/images/ephemeral/{id}.png        the images the `url` fields point to
//!   GET  /health                               status and active settings
//!
//! One GPU worker thread runs requests in order; connections are served by tokio.
use crate::pipeline::{self, Engine, Image, Request, Rgb, MAX_IMAGES};
use base64::Engine as _;
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::{body::Incoming, header, HeaderMap, Method, Response, StatusCode};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    convert::Infallible,
    sync::{
        atomic::{AtomicUsize, Ordering::SeqCst},
        mpsc, Arc, Mutex,
    },
};
use tokio::sync::oneshot;

pub struct Config {
    pub listen: String,
    /// Required `Api-Key` header value, if set.
    pub api_key: Option<String>,
    /// Base of the image URLs in responses; by default taken from the request's Host header.
    pub public_url: Option<String>,
    /// Requests waiting or running before new ones get 429.
    pub max_queue: usize,
    /// Encoded images kept in memory for their URLs; the oldest go first.
    pub keep_images_bytes: usize,
}

/// The hosted API's limits.
const MAX_PROMPT: usize = 10000;
const MAX_SEED: u64 = 2147483647;
const MAX_FILE: usize = 25 << 20;
const MAX_EDIT_FILE: usize = 50 << 20;
const MAX_EDIT_PIXELS: usize = 67108864;
const MAX_BODY: usize = 300 << 20;
/// Generations remembered for GET /v2/generations.
const KEEP_GENERATIONS: usize = 1024;
/// The engine's largest render: larger edits are made at this size and scaled back.
const MAX_RENDER: usize = 4096 * 4096;

type Resp = Response<Full<Bytes>>;
/// An error status and its JSON body: {"error": ...}, plus `reject_reason` and its fields for 429.
type Fail = (StatusCode, Value);
type Reply = oneshot::Receiver<Result<Vec<Image>, String>>;

struct Job {
    req: Request,
    reply: oneshot::Sender<Result<Vec<Image>, String>>,
}

enum Status {
    Pending,
    Completed(Vec<Value>),
    Failed(String),
}

struct Generation {
    created: String,
    status: Status,
}

#[derive(Default)]
struct Images {
    map: HashMap<String, Bytes>,
    order: VecDeque<String>,
    bytes: usize,
}

#[derive(Default)]
struct Generations {
    map: HashMap<String, Generation>,
    order: VecDeque<String>,
}

struct State {
    tx: Mutex<mpsc::Sender<Job>>,
    cfg: Config,
    queued: Arc<AtomicUsize>,
    images: Mutex<Images>,
    generations: Mutex<Generations>,
    health: String,
}

pub fn serve(engines: Vec<Engine>, cfg: Config) -> Result<(), String> {
    let e0 = &engines[0];
    let p = &e0.placement;
    let health = json!({
        "status": "ok", "model": "Ideogram 4.6 dev", "memory": p.memory.name(),
        "precision": format!("{:?}", p.dit).to_lowercase(), "text_precision": format!("{:?}", e0.opts.text).to_lowercase(),
        "ram_layers": p.dit_ram_layers, "text_ram_layers": p.text_ram_layers, "device": e0.device,
        "multi_gpu": e0.opts.multi_gpu.name(), "split_device": e0.helper,
        "devices": engines.iter().map(|e| e.device).collect::<Vec<_>>(),
        "max_queue": cfg.max_queue, "api_key_required": cfg.api_key.is_some(),
    })
    .to_string();
    let (tx, rx) = mpsc::channel::<Job>();
    let rx = Arc::new(Mutex::new(rx));
    let queued = Arc::new(AtomicUsize::new(0));
    let several = engines.len() > 1;
    // One worker per engine; each takes the next request when it is free.
    for mut engine in engines {
        let (rx, worker_queued) = (rx.clone(), queued.clone());
        std::thread::spawn(move || {
            if let Err(e) = crate::cuda::set_device(engine.device) {
                eprintln!("worker: {e}");
                return;
            }
            let gpu = if several { format!("GPU {}: ", engine.device) } else { String::new() };
            loop {
                let job = match rx.lock().map(|r| r.recv()) {
                    Ok(Ok(job)) => job,
                    _ => return,
                };
                let out = engine.generate(&job.req, |_, _| {});
                match &out {
                    Ok(imgs) => {
                        for img in imgs {
                            let t = &img.timings;
                            eprintln!("{gpu}{}x{} seed {}: {} tokens, {:.0} ms (text {:.0}, steps {:.0}, decode {:.0})",
                                      img.width, img.height, img.seed, t.tokens, t.total_ms, t.text_ms, t.steps_ms,
                                      t.decode_ms);
                        }
                    }
                    Err(e) => eprintln!("{gpu}request failed: {e}"),
                }
                worker_queued.fetch_sub(1, SeqCst);
                let _ = job.reply.send(out);
            }
        });
    }
    let st = Arc::new(State {
        tx: Mutex::new(tx),
        cfg,
        queued,
        images: Mutex::new(Images::default()),
        generations: Mutex::new(Generations::default()),
        health,
    });
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
    rt.block_on(async move {
        let listen = st.cfg.listen.clone();
        let listener = tokio::net::TcpListener::bind(&listen).await.map_err(|e| format!("{listen}: {e}"))?;
        eprintln!("listening on http://{listen}");
        loop {
            let (stream, _) = match listener.accept().await {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("accept: {e}");
                    continue;
                }
            };
            let st = st.clone();
            tokio::spawn(async move {
                let io = hyper_util::rt::TokioIo::new(stream);
                let svc = hyper::service::service_fn(move |req| handle(req, st.clone()));
                let _ = hyper::server::conn::http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    })
}

fn reply(status: StatusCode, kind: &str, body: impl Into<Bytes>) -> Resp {
    Response::builder().status(status).header(header::CONTENT_TYPE, kind).body(Full::new(body.into())).unwrap()
}

fn send_json(status: StatusCode, v: &Value) -> Resp {
    reply(status, "application/json", v.to_string())
}

fn fail(status: StatusCode, msg: impl Into<String>) -> Fail {
    (status, json!({ "error": msg.into() }))
}

fn bad(msg: impl Into<String>) -> Fail {
    fail(StatusCode::BAD_REQUEST, msg)
}

fn message(f: &Fail) -> String {
    f.1["error"].as_str().unwrap_or("").to_string()
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Generate,
    PreciseEdit,
}

async fn handle(req: hyper::Request<Incoming>, st: Arc<State>) -> Result<Resp, Infallible> {
    let path = req.uri().path().to_string();
    let authorized = auth(&st, req.headers());
    let out = match (req.method().clone(), path.as_str()) {
        (Method::GET, "/health") => Ok(reply(StatusCode::OK, "application/json", st.health.clone())),
        (Method::GET, p) if p.starts_with("/api/images/ephemeral/") => image(&st, &p["/api/images/ephemeral/".len()..]),
        (Method::POST, "/v2/image/generate/ideogram-4-6") => match authorized {
            Ok(()) => endpoint(req, st.clone(), Kind::Generate).await,
            Err(e) => Err(e),
        },
        (Method::POST, "/v2/image/precise-edit/ideogram-4-6") => match authorized {
            Ok(()) => endpoint(req, st.clone(), Kind::PreciseEdit).await,
            Err(e) => Err(e),
        },
        (Method::GET, p) if p.starts_with("/v2/generations/") => {
            authorized.and_then(|()| generation(&st, &p["/v2/generations/".len()..]))
        }
        _ => Err(fail(StatusCode::NOT_FOUND, "Not found.")),
    };
    Ok(out.unwrap_or_else(|(status, body)| {
        let mut resp = send_json(status, &body);
        if status == StatusCode::TOO_MANY_REQUESTS {
            resp.headers_mut().insert(header::RETRY_AFTER, "10".parse().unwrap());
        }
        resp
    }))
}

fn auth(st: &State, headers: &HeaderMap) -> Result<(), Fail> {
    match &st.cfg.api_key {
        Some(key) if headers.get("api-key").and_then(|v| v.to_str().ok()) != Some(key.as_str()) => {
            Err(fail(StatusCode::UNAUTHORIZED, "Invalid or missing Api-Key header."))
        }
        _ => Ok(()),
    }
}

/// Queues a request on the GPU worker, or refuses it as the hosted API does when too many are in flight.
fn submit(st: &State, req: Request) -> Result<Reply, Fail> {
    if st.queued.fetch_add(1, SeqCst) >= st.cfg.max_queue {
        st.queued.fetch_sub(1, SeqCst);
        let body = json!({
            "error": format!("{} requests are already waiting or running", st.cfg.max_queue),
            "reject_reason": "inflight_limit", "max_inflight_requests": st.cfg.max_queue,
            "task_completion_speed": "slow",
        });
        return Err((StatusCode::TOO_MANY_REQUESTS, body));
    }
    let (otx, orx) = oneshot::channel();
    if st.tx.lock().unwrap().send(Job { req, reply: otx }).is_err() {
        st.queued.fetch_sub(1, SeqCst);
        return Err(fail(StatusCode::SERVICE_UNAVAILABLE, "worker stopped"));
    }
    Ok(orx)
}

/// The engine's errors about the request itself (sizes, prompt length) are the client's.
fn engine_error(e: String) -> Fail {
    let client = ["must be", "more than", "outside the supported", "needs", "required"].iter().any(|k| e.contains(k));
    fail(if client { StatusCode::BAD_REQUEST } else { StatusCode::INTERNAL_SERVER_ERROR }, e)
}

async fn wait(rx: Reply) -> Result<Vec<Image>, Fail> {
    rx.await.map_err(|_| fail(StatusCode::INTERNAL_SERVER_ERROR, "worker failed"))?.map_err(engine_error)
}

// ---- Request bodies ----

/// Form fields and files, from multipart/form-data or from JSON (files as base64 strings there).
#[derive(Default)]
struct Form {
    fields: HashMap<String, String>,
    files: Vec<(String, Vec<u8>)>,
}

impl Form {
    fn get(&self, k: &str) -> Option<&str> {
        self.fields.get(k).map(|s| s.as_str()).filter(|s| !s.is_empty())
    }
    fn lower(&self, k: &str) -> Option<String> {
        self.get(k).map(|s| s.trim().to_ascii_lowercase())
    }
    fn flag(&self, k: &str) -> Result<bool, Fail> {
        match self.lower(k).as_deref() {
            None | Some("null") => Ok(false),
            Some("true" | "1") => Ok(true),
            Some("false" | "0") => Ok(false),
            Some(v) => Err(bad(format!("{k} must be true or false, not {v}"))),
        }
    }
    fn int(&self, k: &str, lo: u64, hi: u64) -> Result<Option<u64>, Fail> {
        match self.get(k) {
            None => Ok(None),
            Some(v) => match v.trim().parse::<u64>() {
                Ok(n) if (lo..=hi).contains(&n) => Ok(Some(n)),
                _ => Err(bad(format!("{k} must be an integer from {lo} to {hi}"))),
            },
        }
    }
    fn files(&self, name: &str) -> impl Iterator<Item = &Vec<u8>> {
        self.files.iter().filter(move |(n, _)| n == name).map(|(_, d)| d)
    }
}

async fn read_form(req: hyper::Request<Incoming>) -> Result<Form, Fail> {
    let ctype = req.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let body = Limited::new(req.into_body(), MAX_BODY).collect().await.map_err(|e| bad(format!("body: {e}")))?.to_bytes();
    let lower = ctype.to_ascii_lowercase();
    if lower.starts_with("multipart/form-data") {
        let boundary = ctype
            .split(';')
            .find_map(|p| p.trim().strip_prefix("boundary="))
            .map(|b| b.trim_matches('"').to_string())
            .ok_or_else(|| bad("multipart/form-data without a boundary"))?;
        return multipart(&body, &boundary);
    }
    if lower.starts_with("application/json") || lower.is_empty() {
        let v: Value = serde_json::from_slice(&body).map_err(|e| bad(format!("json: {e}")))?;
        let obj = v.as_object().ok_or_else(|| bad("the body must be a JSON object"))?;
        let mut form = Form::default();
        for (k, v) in obj {
            match (k.as_str(), v) {
                ("images" | "reference_images", Value::Array(list)) => {
                    for (i, b) in list.iter().enumerate() {
                        let s = b.as_str().ok_or_else(|| bad(format!("{k}[{i}] must be a base64 string")))?;
                        form.files.push((k.clone(), base64_file(s).map_err(|e| bad(format!("{k}[{i}]: {e}")))?));
                    }
                }
                ("images" | "reference_images" | "image" | "mask", Value::String(s)) => {
                    form.files.push((k.clone(), base64_file(s).map_err(|e| bad(format!("{k}: {e}")))?));
                }
                (_, Value::String(s)) => {
                    form.fields.insert(k.clone(), s.clone());
                }
                (_, Value::Null) => {}
                (_, Value::Number(_) | Value::Bool(_)) => {
                    form.fields.insert(k.clone(), v.to_string());
                }
                // A structured prompt sent as a JSON object rather than as a string.
                ("prompt", _) => {
                    form.fields.insert(k.clone(), v.to_string());
                }
                _ => return Err(bad(format!("unexpected value for {k}"))),
            }
        }
        return Ok(form);
    }
    Err(bad("Content-Type must be multipart/form-data or application/json"))
}

fn base64_file(s: &str) -> Result<Vec<u8>, String> {
    let s = s.split_once("base64,").map_or(s, |(_, d)| d);
    base64::engine::general_purpose::STANDARD.decode(s.trim()).map_err(|e| e.to_string())
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > hay.len() {
        return None;
    }
    hay[from..].windows(needle.len()).position(|w| w == needle).map(|i| i + from)
}

/// A small multipart/form-data parser: parts with a filename, and parts named like the file fields,
/// become files; the rest become string fields.
fn multipart(body: &[u8], boundary: &str) -> Result<Form, Fail> {
    let delim = format!("--{boundary}").into_bytes();
    let next = [b"\r\n".as_slice(), delim.as_slice()].concat();
    let mut form = Form::default();
    let mut pos = find(body, &delim, 0).ok_or_else(|| bad("multipart: boundary not found"))? + delim.len();
    loop {
        if body[pos..].starts_with(b"--") {
            break;
        }
        if !body[pos..].starts_with(b"\r\n") {
            return Err(bad("multipart: malformed part"));
        }
        pos += 2;
        let head_end = find(body, b"\r\n\r\n", pos).ok_or_else(|| bad("multipart: part without headers"))?;
        let head = String::from_utf8_lossy(&body[pos..head_end]).to_string();
        let start = head_end + 4;
        let end = find(body, &next, start).ok_or_else(|| bad("multipart: unterminated part"))?;
        let mut name = None;
        let mut has_filename = false;
        for line in head.lines() {
            if line.to_ascii_lowercase().starts_with("content-disposition:") {
                for p in line.split(';').skip(1) {
                    let (k, v) = p.trim().split_once('=').unwrap_or((p.trim(), ""));
                    match k.to_ascii_lowercase().as_str() {
                        "name" => name = Some(v.trim_matches('"').to_string()),
                        "filename" | "filename*" => has_filename = true,
                        _ => {}
                    }
                }
            }
        }
        let name = name.ok_or_else(|| bad("multipart: part without a name"))?;
        let name = name.trim_end_matches("[]").to_string();
        let data = &body[start..end];
        if has_filename || ["images", "reference_images", "image", "mask"].contains(&name.as_str()) {
            form.files.push((name, data.to_vec()));
        } else {
            form.fields.insert(name, String::from_utf8_lossy(data).to_string());
        }
        pos = end + next.len();
    }
    Ok(form)
}

// ---- Fields ----

/// What one request asks for.
struct Params {
    req: Request,
    is_async: bool,
    billing: &'static str,
    /// A precise edit: paste the result into the full image at this window.
    paste: Option<Paste>,
}

struct Paste {
    full: Rgb,
    x: usize,
    y: usize,
    /// The window's own size; the engine may have rendered it smaller.
    w: usize,
    h: usize,
    /// Keep mask of the window at full resolution (1 = keep).
    keep: Option<Vec<u8>>,
}

fn common(form: &Form) -> Result<(String, u64, usize, usize, bool), Fail> {
    let prompt = form.get("prompt").ok_or_else(|| bad("prompt is required"))?.to_string();
    if prompt.chars().count() > MAX_PROMPT {
        return Err(bad(format!("prompt is longer than {MAX_PROMPT} characters")));
    }
    if form.flag("enable_copyright_detection")? {
        return Err(bad("enable_copyright_detection is not available on this server"));
    }
    if form.get("webhook_url").is_some() {
        return Err(bad("webhook_url is not available on this server; use async and GET /v2/generations/{generation_id}"));
    }
    let steps = match form.lower("quality").as_deref() {
        Some("very_low") => 6,
        Some("low") => 8,
        None | Some("medium") => 12,
        Some("high") => 20,
        Some(v) => return Err(bad(format!("quality must be very_low, low, medium or high, not {v}"))),
    };
    let seed = match form.int("seed", 0, MAX_SEED)? {
        Some(s) => s,
        None => u64::from(u32::from_le_bytes(random_bytes::<4>()) & 0x7fff_ffff),
    };
    let num_images = form.int("num_images", 1, MAX_IMAGES as u64)?.unwrap_or(1) as usize;
    Ok((prompt, seed, steps, num_images, form.flag("async")?))
}

fn decode(name: &str, data: &[u8], max_bytes: usize) -> Result<Rgb, Fail> {
    if data.len() > max_bytes {
        return Err(bad(format!("{name}: larger than {} MB", max_bytes >> 20)));
    }
    let img = pipeline::decode_rgb(data).map_err(|e| bad(format!("{name}: {e}")))?;
    let (lo, hi) = (img.width.min(img.height), img.width.max(img.height));
    if hi > 6 * lo {
        return Err(bad(format!("{name}: the aspect ratio must be between 1:6 and 6:1")));
    }
    Ok(img)
}

/// A mask file as keep flags (white = keep, black = edit, in between to the nearer one).
fn decode_mask(data: &[u8], w: usize, h: usize, max_bytes: usize) -> Result<Vec<u8>, Fail> {
    if data.len() > max_bytes {
        return Err(bad(format!("mask: larger than {} MB", max_bytes >> 20)));
    }
    let m = image::load_from_memory(data).map_err(|e| bad(format!("mask: {e}")))?.to_luma8();
    if (m.width() as usize, m.height() as usize) != (w, h) {
        return Err(bad("the mask must be the same size as the image it edits"));
    }
    let keep: Vec<u8> = m.into_raw().into_iter().map(|v| u8::from(v >= 128)).collect();
    if keep.iter().all(|&k| k == 1) || keep.iter().all(|&k| k == 0) {
        return Err(bad("the mask must contain both black (edit) and white (keep)"));
    }
    Ok(keep)
}

fn generate_params(form: &Form) -> Result<Params, Fail> {
    let (prompt, seed, steps, num_images, is_async) = common(form)?;
    match form.lower("magic_prompt").as_deref() {
        None | Some("auto" | "off") => {}
        Some("on") => return Err(bad("magic_prompt \"on\" is not available on this server yet; use \"auto\" or \"off\"")),
        Some(v) => return Err(bad(format!("magic_prompt must be auto, on or off, not {v}"))),
    }
    match form.lower("background").as_deref() {
        None | Some("auto" | "opaque") => {}
        Some("transparent") => return Err(bad("background \"transparent\" is not available: this model draws opaque images")),
        Some(v) => return Err(bad(format!("background must be auto, transparent or opaque, not {v}"))),
    }
    let mut refs = Vec::new();
    for (i, data) in form.files("images").enumerate() {
        refs.push(decode(&format!("images[{i}]"), data, MAX_FILE)?);
    }
    if refs.len() > 5 {
        return Err(bad("at most 5 images"));
    }
    if let Some((name, _)) = form.files.iter().find(|(n, _)| n != "images" && n != "mask") {
        return Err(bad(format!("unexpected file field {name}")));
    }
    let very_low = form.lower("quality").as_deref() == Some("very_low");
    let mask = match form.files("mask").next() {
        None => None,
        Some(data) => {
            let first = refs.first().ok_or_else(|| bad("a mask needs images"))?;
            if refs.len() > 4 {
                return Err(bad("a masked request takes at most three images besides the one edited"));
            }
            if form.get("size").is_some() {
                return Err(bad("size cannot be set with a mask: the output is the first image's size"));
            }
            Some(decode_mask(data, first.width, first.height, MAX_FILE)?)
        }
    };
    let (width, height) = if mask.is_some() { (0, 0) } else { size(form.get("size"), &refs, very_low)? };
    Ok(Params {
        req: Request { prompt, width, height, seed, steps, num_images, refs, mask, snapback: true },
        is_async,
        billing: "ideogram_4_6_generate",
        paste: None,
    })
}

/// The output size for `size`: `auto` renders at the default 2K (2048 x 2048 pixels, in the first image's
/// proportions when there is one), `auto_2k` at 2K, `auto_4k` at 4096 x 4096 pixels, `source` at the first
/// image's own size (0 x 0 here: the engine scales it down if it is larger than it renders).
fn size(size: Option<&str>, refs: &[Rgb], very_low: bool) -> Result<(usize, usize), Fail> {
    let side = match size.map(str::trim).unwrap_or("auto") {
        "auto" | "auto_2k" => 2048,
        "auto_4k" if very_low => return Err(bad("size auto_4k is not available at quality very_low")),
        "auto_4k" => 4096,
        "source" if refs.is_empty() => return Err(bad("size \"source\" needs images")),
        "source" => return Ok((0, 0)),
        exact => {
            let (w, h): (usize, usize) = exact
                .split_once(['x', 'X'])
                .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
                .ok_or_else(|| bad(format!("size must be auto, auto_2k, auto_4k, source or WIDTHxHEIGHT, not {exact}")))?;
            if w % 32 != 0 || h % 32 != 0 {
                return Err(bad(format!("size {w}x{h}: both sides must be multiples of 32")));
            }
            if very_low && (w * h > 2048 * 2048 || w.max(h) > 4608) {
                return Err(bad("at quality very_low, sizes are at most 2048x2048 pixels with sides up to 4608"));
            }
            Engine::check_size(w, h).map_err(bad)?;
            return Ok((w, h));
        }
    };
    let Some(first) = refs.first() else { return Ok((side, side)) };
    // The first image's proportions at side x side pixels, on the 32-pixel grid.
    let area = side * side;
    let scale = (area as f64 / (first.width * first.height) as f64).sqrt();
    let snap = |v: usize| ((v as f64 * scale / 32.0).round() as usize * 32).max(256);
    let (mut w, mut h) = (snap(first.width), snap(first.height));
    while w * h > area {
        if w >= h {
            w -= 32
        } else {
            h -= 32
        }
    }
    Engine::check_size(w, h).map_err(bad)?;
    Ok((w, h))
}

fn precise_edit_params(form: &Form) -> Result<Params, Fail> {
    let (prompt, seed, steps, num_images, is_async) = common(form)?;
    let mut images = form.files("image");
    let data = images.next().ok_or_else(|| bad("image is required"))?;
    if images.next().is_some() {
        return Err(bad("send one image; more go in reference_images"));
    }
    let full = decode("image", data, MAX_EDIT_FILE)?;
    if full.width * full.height > MAX_EDIT_PIXELS {
        return Err(bad(format!("image: more than {MAX_EDIT_PIXELS} pixels")));
    }
    let mut refs = Vec::new();
    for (i, data) in form.files("reference_images").enumerate() {
        refs.push(decode(&format!("reference_images[{i}]"), data, MAX_EDIT_FILE)?);
    }
    if refs.len() > 4 {
        return Err(bad("at most 4 reference_images"));
    }
    if let Some((name, _)) = form.files.iter().find(|(n, _)| !["image", "reference_images", "mask"].contains(&n.as_str())) {
        return Err(bad(format!("unexpected file field {name}")));
    }
    let keep = match form.files("mask").next() {
        None => None,
        Some(m) => {
            if refs.len() > 3 {
                return Err(bad("a masked request takes at most 3 reference_images"));
            }
            Some(decode_mask(m, full.width, full.height, MAX_EDIT_FILE)?)
        }
    };
    let (x, y, w, h) = window(form.get("context_window").unwrap_or("auto"), &full, keep.as_deref())?;
    let crop = crop_rgb(&full, x, y, w, h);
    let crop_keep = keep.as_ref().map(|k| crop_plane(k, full.width, x, y, w, h));
    // The engine renders up to 4096 x 4096 pixels: a larger window is edited smaller and scaled back.
    let scale = (MAX_RENDER as f64 / (w * h) as f64).sqrt().min(1.0);
    let (rw, rh) = (((w as f64 * scale) as usize).max(1), ((h as f64 * scale) as usize).max(1));
    let (first, mask) = if (rw, rh) == (w, h) {
        (crop, crop_keep.clone())
    } else {
        let small = Rgb { data: pipeline::resize(&crop.data, w, h, rw, rh), width: rw, height: rh };
        let mask = crop_keep.as_ref().map(|k| resize_plane(k, w, h, rw, rh));
        (small, mask)
    };
    refs.insert(0, first);
    Ok(Params {
        req: Request { prompt, width: 0, height: 0, seed, steps, num_images, refs, mask, snapback: true },
        is_async,
        billing: "ideogram_4_6_precise_edit",
        paste: Some(Paste { full, x, y, w, h, keep: crop_keep }),
    })
}

/// The part of the image the model sees: `none` the whole image; `auto` the area around the mask's edit
/// region (the whole image without a mask); or `x,y,width,height`.
fn window(spec: &str, img: &Rgb, keep: Option<&[u8]>) -> Result<(usize, usize, usize, usize), Fail> {
    let (iw, ih) = (img.width, img.height);
    match spec.trim() {
        "none" => Ok((0, 0, iw, ih)),
        "auto" => {
            let Some(keep) = keep else { return Ok((0, 0, iw, ih)) };
            let (mut x0, mut y0, mut x1, mut y1) = (iw, ih, 0, 0);
            for (i, _) in keep.iter().enumerate().filter(|(_, k)| **k == 0) {
                let (x, y) = (i % iw, i / iw);
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
            }
            // The edit region with as much context again around it, at least 512 pixels a side.
            let grow = |a: usize, b: usize, n: usize| {
                let side = (2 * (b - a)).max(512).min(n);
                let start = ((a + b) / 2).saturating_sub(side / 2).min(n - side);
                (start, side)
            };
            let ((x, w), (y, h)) = (grow(x0, x1, iw), grow(y0, y1, ih));
            Ok((x, y, w, h))
        }
        s => {
            let v: Vec<usize> = s.split(',').map(|p| p.trim().parse().ok()).collect::<Option<_>>()
                .ok_or_else(|| bad("context_window must be none, auto or x,y,width,height"))?;
            let [x, y, w, h] = v[..] else { return Err(bad("context_window must be none, auto or x,y,width,height")) };
            if w < 256 || h < 256 || x + w > iw || y + h > ih {
                return Err(bad(format!("context_window must lie inside the {iw}x{ih} image, at least 256 pixels a side")));
            }
            Ok((x, y, w, h))
        }
    }
}

fn crop_rgb(img: &Rgb, x: usize, y: usize, w: usize, h: usize) -> Rgb {
    let mut data = Vec::with_capacity(w * h * 3);
    for r in y..y + h {
        data.extend_from_slice(&img.data[3 * (r * img.width + x)..3 * (r * img.width + x + w)]);
    }
    Rgb { data, width: w, height: h }
}

fn crop_plane(p: &[u8], pw: usize, x: usize, y: usize, w: usize, h: usize) -> Vec<u8> {
    (y..y + h).flat_map(|r| p[r * pw + x..r * pw + x + w].iter().copied()).collect()
}

/// Nearest-neighbour resize of a one-byte-per-pixel plane.
fn resize_plane(p: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    (0..nh).flat_map(|y| (0..nw).map(move |x| p[(y * h / nh) * w + x * w / nw])).collect()
}

/// Puts a precise edit's window back into the full image, at the window's own size.
fn paste(p: &Paste, img: &Image) -> (Vec<u8>, usize, usize) {
    let mut win = if (img.width, img.height) == (p.w, p.h) {
        img.rgb.clone()
    } else {
        pipeline::resize(&img.rgb, img.width, img.height, p.w, p.h)
    };
    let orig = crop_rgb(&p.full, p.x, p.y, p.w, p.h);
    match &p.keep {
        Some(keep) => {
            for (i, &k) in keep.iter().enumerate() {
                if k != 0 {
                    win[3 * i..3 * i + 3].copy_from_slice(&orig.data[3 * i..3 * i + 3]);
                }
            }
        }
        // Rendered smaller: restore what the edit did not change at full resolution.
        None if (img.width, img.height) != (p.w, p.h) => win = crate::snapback::snapback(&win, &orig.data, p.w, p.h),
        None => {}
    }
    let mut out = p.full.data.clone();
    for r in 0..p.h {
        let at = 3 * ((p.y + r) * p.full.width + p.x);
        out[at..at + 3 * p.w].copy_from_slice(&win[3 * r * p.w..3 * (r + 1) * p.w]);
    }
    (out, p.full.width, p.full.height)
}

// ---- Responses ----

fn random_bytes<const N: usize>() -> [u8; N] {
    use std::io::Read;
    let mut b = [0u8; N];
    if std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_err() {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
        for (i, x) in b.iter_mut().enumerate() {
            *x = (t >> (8 * (i % 16))) as u8;
        }
    }
    b
}

fn random_id() -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(random_bytes::<16>())
}

/// UTC now as RFC 3339, e.g. 2026-12-10T09:30:00Z.
fn now_rfc3339() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Where clients reach this server: the public URL setting, else the request's (forwarded) host.
fn base_url(st: &State, headers: &HeaderMap) -> String {
    if let Some(u) = &st.cfg.public_url {
        return u.clone();
    }
    let h = |k: &str| {
        headers.get(k).and_then(|v| v.to_str().ok()).map(|s| s.split(',').next().unwrap_or("").trim().to_string())
    };
    let scheme = h("x-forwarded-proto").unwrap_or_else(|| "http".into());
    let host = h("x-forwarded-host").or_else(|| h("host")).unwrap_or_else(|| "localhost".into());
    format!("{scheme}://{host}")
}

/// Stores the images as PNG for their URLs; returns the `GeneratedImageObject`s.
fn store(st: &State, base: &str, p: &Params, imgs: &[Image]) -> Result<Vec<Value>, Fail> {
    let mut data = Vec::new();
    for img in imgs {
        let (rgb, w, h) = match &p.paste {
            Some(paste_at) => paste(paste_at, img),
            None => (img.rgb.clone(), img.width, img.height),
        };
        let png = encode_png(&rgb, w, h).map_err(|e| fail(StatusCode::INTERNAL_SERVER_ERROR, e))?;
        let id = format!("{}.png", random_id());
        let mut images = st.images.lock().unwrap();
        images.bytes += png.len();
        images.map.insert(id.clone(), Bytes::from(png));
        images.order.push_back(id.clone());
        while images.bytes > st.cfg.keep_images_bytes && images.order.len() > 1 {
            let old = images.order.pop_front().unwrap();
            if let Some(b) = images.map.remove(&old) {
                images.bytes -= b.len();
            }
        }
        data.push(json!({
            "url": format!("{base}/api/images/ephemeral/{id}"), "prompt": p.req.prompt,
            "resolution": format!("{w}x{h}"), "is_image_safe": true, "seed": img.seed,
        }));
    }
    Ok(data)
}

fn remember(st: &State, gid: &str, status: Status) {
    let mut g = st.generations.lock().unwrap();
    if let Some(e) = g.map.get_mut(gid) {
        e.status = status;
        return;
    }
    g.map.insert(gid.to_string(), Generation { created: now_rfc3339(), status });
    g.order.push_back(gid.to_string());
    while g.order.len() > KEEP_GENERATIONS {
        let old = g.order.pop_front().unwrap();
        g.map.remove(&old);
    }
}

async fn endpoint(req: hyper::Request<Incoming>, st: Arc<State>, kind: Kind) -> Result<Resp, Fail> {
    let dry_run = req.uri().query().unwrap_or("").split('&').any(|kv| kv == "dry_run=true" || kv == "dry_run=1");
    let base = base_url(&st, req.headers());
    let form = read_form(req).await?;
    let p = match kind {
        Kind::Generate => generate_params(&form)?,
        Kind::PreciseEdit => precise_edit_params(&form)?,
    };
    if dry_run {
        // A self-hosted generation costs nothing.
        return Ok(send_json(StatusCode::OK, &json!({
            "object": "price_quote", "billing_identifier": p.billing, "quantity": p.req.num_images,
            "usd_micros": 0, "credit_millis": 0, "qualifier": "exact",
        })));
    }
    let gid = random_id();
    let seed = p.req.seed;
    let envelope = |data: Option<Vec<Value>>| {
        let mut v = json!({"generation_kind": "sampling", "generation_id": gid, "seed": seed});
        if let Some(d) = data {
            v["data"] = d.into();
        }
        v
    };
    let rx = submit(&st, p.req.clone())?;
    remember(&st, &gid, Status::Pending);
    if p.is_async {
        let (st2, gid2) = (st.clone(), gid.clone());
        tokio::spawn(async move {
            let status = match wait(rx).await.and_then(|imgs| store(&st2, &base, &p, &imgs)) {
                Ok(data) => Status::Completed(data),
                Err(f) => Status::Failed(message(&f)),
            };
            remember(&st2, &gid2, status);
        });
        return Ok(send_json(StatusCode::OK, &envelope(None)));
    }
    let result = wait(rx).await.and_then(|imgs| store(&st, &base, &p, &imgs).map(|d| (d, imgs)));
    match result {
        Ok((data, imgs)) => {
            remember(&st, &gid, Status::Completed(data.clone()));
            let total: f64 = imgs.iter().map(|i| i.timings.total_ms).sum();
            let mut resp = send_json(StatusCode::OK, &envelope(Some(data)));
            resp.headers_mut().insert("x-generation-ms", format!("{total:.0}").parse().unwrap());
            Ok(resp)
        }
        Err(f) => {
            remember(&st, &gid, Status::Failed(message(&f)));
            Err(f)
        }
    }
}

/// GET /v2/generations/{generation_id}: the hosted API's `GenerationResponse`.
fn generation(st: &State, id: &str) -> Result<Resp, Fail> {
    let g = st.generations.lock().unwrap();
    let e = g.map.get(id).ok_or_else(|| fail(StatusCode::NOT_FOUND, "Generation not found."))?;
    let mut v = json!({"generation_id": id, "created": e.created});
    match &e.status {
        Status::Pending => v["status"] = "pending".into(),
        Status::Completed(data) => {
            v["status"] = "completed".into();
            v["response_type"] = "url".into();
            let items: Vec<Value> = data
                .iter()
                .map(|d| {
                    let mut d = d.clone();
                    d["object_type"] = "image.generation".into();
                    d
                })
                .collect();
            v["data"] = items.into();
        }
        Status::Failed(reason) => {
            v["status"] = "failed".into();
            v["failure_reason"] = reason.clone().into();
        }
    }
    Ok(send_json(StatusCode::OK, &v))
}

fn image(st: &State, id: &str) -> Result<Resp, Fail> {
    let images = st.images.lock().unwrap();
    let bytes = images.map.get(id).ok_or_else(|| fail(StatusCode::NOT_FOUND, "Image not found or expired."))?;
    let mut resp = reply(StatusCode::OK, "image/png", bytes.clone());
    resp.headers_mut().insert(header::CACHE_CONTROL, "private, max-age=86400, immutable".parse().unwrap());
    Ok(resp)
}

fn encode_png(rgb: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    use image::ImageEncoder;
    let mut buf = Vec::new();
    image::codecs::png::PngEncoder::new(&mut buf)
        .write_image(rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8)
        .map_err(|e| e.to_string())?;
    Ok(buf)
}
