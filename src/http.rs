//! HTTP API, following Ideogram's hosted API for Ideogram 4.6
//! (https://developer.ideogram.ai/api-reference/images/generate/ideogram-4-6):
//!
//!   POST /v2/image/generate/ideogram-4-6   multipart/form-data or JSON
//!        -> {"generation_kind", "generation_id", "seed", "data": [{"prompt", "resolution", "is_image_safe", "seed", "url"}]}
//!   GET  /v2/generations/{generation_id}   an async generation's status and result
//!   GET  /v2/images/{id}.{png,jpg,webp}     the images the `url` fields point to
//!   POST /generate                          JSON in, the image file out
//!   GET  /health                            status and active settings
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

/// Source images: at most five, 25 MB each (the hosted API's limits).
const MAX_SOURCES: usize = 5;
const MAX_FILE: usize = 25 << 20;
const MAX_BODY: usize = 200 << 20;
/// Async generations remembered for GET /v2/generations.
const KEEP_GENERATIONS: usize = 1024;

type Resp = Response<Full<Bytes>>;
/// An error status and its JSON body: {"error": ...}, plus the hosted API's reject fields for 429.
type Fail = (StatusCode, Value);
type Reply = oneshot::Receiver<Result<Vec<Image>, String>>;

struct Job {
    req: Request,
    reply: oneshot::Sender<Result<Vec<Image>, String>>,
}

enum Generation {
    Pending(u64),
    Done(Value),
    Failed(u64, String),
}

#[derive(Default)]
struct Images {
    map: HashMap<String, (Bytes, &'static str)>,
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

pub fn serve(mut engine: Engine, cfg: Config) -> Result<(), String> {
    let o = &engine.opts;
    let health = json!({
        "status": "ok", "model": "Ideogram 4.6 dev", "api": "/v2/image/generate/ideogram-4-6",
        "transformer": format!("{:?}", o.dit).to_lowercase(), "text_encoder": format!("{:?}", o.text).to_lowercase(),
        "memory": if o.resident { "gpu" } else { "stream" }, "device": o.device,
        "max_queue": cfg.max_queue, "api_key_required": cfg.api_key.is_some(),
    })
    .to_string();
    let (tx, rx) = mpsc::channel::<Job>();
    let queued = Arc::new(AtomicUsize::new(0));
    let worker_queued = queued.clone();
    std::thread::spawn(move || {
        if let Err(e) = crate::cuda::set_device(engine.opts.device) {
            eprintln!("worker: {e}");
            return;
        }
        for job in rx {
            let out = engine.generate(&job.req, |_, _| {});
            match &out {
                Ok(imgs) => {
                    for img in imgs {
                        let t = &img.timings;
                        eprintln!("{}x{} seed {}: {} tokens, {:.0} ms (text {:.0}, steps {:.0}, decode {:.0})", img.width,
                                  img.height, img.seed, t.tokens, t.total_ms, t.text_ms, t.steps_ms, t.decode_ms);
                    }
                }
                Err(e) => eprintln!("request failed: {e}"),
            }
            worker_queued.fetch_sub(1, SeqCst);
            let _ = job.reply.send(out);
        }
    });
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

async fn handle(req: hyper::Request<Incoming>, st: Arc<State>) -> Result<Resp, Infallible> {
    let path = req.uri().path().to_string();
    let authorized = auth(&st, req.headers());
    let out = match (req.method().clone(), path.as_str()) {
        (Method::GET, "/health") => Ok(reply(StatusCode::OK, "application/json", st.health.clone())),
        (Method::GET, p) if p.starts_with("/v2/images/") => image(&st, &p["/v2/images/".len()..]),
        (Method::POST, "/v2/image/generate/ideogram-4-6") => match authorized {
            Ok(()) => generate_v2(req, st.clone()).await,
            Err(e) => Err(e),
        },
        (Method::GET, p) if p.starts_with("/v2/generations/") => {
            authorized.and_then(|()| generation(&st, &p["/v2/generations/".len()..]))
        }
        (Method::POST, "/generate") => match authorized {
            Ok(()) => generate_simple(req, st.clone()).await,
            Err(e) => Err(e),
        },
        _ => Err(fail(StatusCode::NOT_FOUND, "not found")),
    };
    Ok(out.unwrap_or_else(|(status, body)| send_json(status, &body)))
}

fn auth(st: &State, headers: &HeaderMap) -> Result<(), Fail> {
    match &st.cfg.api_key {
        Some(key) if headers.get("api-key").and_then(|v| v.to_str().ok()) != Some(key.as_str()) => {
            Err(fail(StatusCode::UNAUTHORIZED, "missing or invalid Api-Key header"))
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

// ---- Ideogram 4.6 API ----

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
    fn flag(&self, k: &str, default: bool) -> Result<bool, Fail> {
        match self.lower(k).as_deref() {
            None => Ok(default),
            Some("true" | "1") => Ok(true),
            Some("false" | "0") => Ok(false),
            Some(v) => Err(bad(format!("{k} must be true or false, not {v}"))),
        }
    }
    fn int(&self, k: &str) -> Result<Option<u64>, Fail> {
        self.get(k).map(|v| v.trim().parse::<u64>().map_err(|_| bad(format!("{k} must be a non-negative integer")))).transpose()
    }
}

struct Params {
    req: Request,
    format: String,
    is_async: bool,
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
                ("images", Value::Array(list)) => {
                    for (i, b) in list.iter().enumerate() {
                        let s = b.as_str().ok_or_else(|| bad(format!("images[{i}] must be a base64 string")))?;
                        form.files.push(("images".into(), base64_file(s).map_err(|e| bad(format!("images[{i}]: {e}")))?));
                    }
                }
                ("images" | "mask", Value::String(s)) => {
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

/// A small multipart/form-data parser: fields become strings; parts with a filename, and parts named
/// `images` or `mask`, become files.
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
        if has_filename || name == "images" || name == "mask" {
            form.files.push((name, data.to_vec()));
        } else {
            form.fields.insert(name, String::from_utf8_lossy(data).to_string());
        }
        pos = end + next.len();
    }
    Ok(form)
}

fn params(form: &Form) -> Result<Params, Fail> {
    let prompt = form.get("prompt").ok_or_else(|| bad("prompt is required"))?.to_string();
    match form.lower("magic_prompt").as_deref() {
        None | Some("auto" | "off") => {}
        Some("on") => return Err(bad("magic_prompt \"on\" is not available on this server yet; use \"auto\" or \"off\"")),
        Some(v) => return Err(bad(format!("magic_prompt must be auto, on or off, not {v}"))),
    }
    match form.lower("background").as_deref() {
        None | Some("auto" | "opaque") => {}
        Some("transparent") => return Err(bad("background \"transparent\" is not supported: the model draws opaque images")),
        Some(v) => return Err(bad(format!("background must be transparent, opaque or auto, not {v}"))),
    }
    if form.flag("enable_copyright_detection", false)? {
        return Err(bad("enable_copyright_detection is not available on this server"));
    }
    if form.get("webhook_url").is_some() {
        return Err(bad("webhook_url is not supported; use async and GET /v2/generations/{generation_id}"));
    }
    // quality sets the number of sampling steps; `steps` (an extension) sets it directly.
    let mut steps = match form.lower("quality").as_deref() {
        Some("very_low") => 6,
        Some("low") => 8,
        None | Some("medium") => 12,
        Some("high") => 20,
        Some(v) => return Err(bad(format!("quality must be very_low, low, medium or high, not {v}"))),
    };
    if let Some(s) = form.int("steps")? {
        steps = s as usize;
    }
    let seed = match form.int("seed")? {
        Some(s) => s,
        None => u64::from(u32::from_le_bytes(random_bytes::<4>()) & 0x7fff_ffff),
    };
    let num_images = form.int("num_images")?.unwrap_or(1) as usize;
    if num_images == 0 || num_images > MAX_IMAGES {
        return Err(bad(format!("num_images must be 1..{MAX_IMAGES}")));
    }

    let mut refs: Vec<Rgb> = Vec::new();
    let mut mask_file: Option<&[u8]> = None;
    for (name, data) in &form.files {
        if data.len() > MAX_FILE {
            return Err(bad(format!("{name}: files are limited to 25 MB")));
        }
        match name.as_str() {
            "images" => {
                let i = refs.len();
                let img = pipeline::decode_rgb(data).map_err(|e| bad(format!("images[{i}]: {e}")))?;
                let (lo, hi) = (img.width.min(img.height), img.width.max(img.height));
                if hi > 6 * lo {
                    return Err(bad(format!("images[{i}]: the aspect ratio must be between 1:6 and 6:1")));
                }
                refs.push(img);
            }
            "mask" => mask_file = Some(data),
            other => return Err(bad(format!("unexpected file field {other}"))),
        }
    }
    if refs.len() > MAX_SOURCES {
        return Err(bad(format!("at most {MAX_SOURCES} images")));
    }
    let mask = match mask_file {
        None => None,
        Some(data) => {
            let first = refs.first().ok_or_else(|| bad("a mask needs source images"))?;
            if refs.len() > 4 {
                return Err(bad("a masked request takes at most three images besides the one edited"));
            }
            if form.get("size").is_some() {
                return Err(bad("size cannot be set with a mask: the output is the first image's size"));
            }
            let m = image::load_from_memory(data).map_err(|e| bad(format!("mask: {e}")))?.to_luma8();
            if (m.width() as usize, m.height() as usize) != (first.width, first.height) {
                return Err(bad("the mask must be the same size as the first image"));
            }
            // Black is edited, white is kept; values in between go to the nearer one.
            let keep: Vec<u8> = m.into_raw().into_iter().map(|v| u8::from(v >= 128)).collect();
            if keep.iter().all(|&k| k == 1) || keep.iter().all(|&k| k == 0) {
                return Err(bad("the mask must contain both black (edit) and white (keep)"));
            }
            Some(keep)
        }
    };
    let (width, height) = if mask.is_some() { (0, 0) } else { size(form.get("size"), &refs)? };
    let format = form.lower("format").unwrap_or_else(|| "png".into());
    if !["png", "jpeg", "jpg", "webp"].contains(&format.as_str()) {
        return Err(bad("format must be png, jpeg or webp"));
    }
    Ok(Params {
        req: Request { prompt, width, height, seed, steps, num_images, refs, mask, snapback: form.flag("snapback", true)? },
        format,
        is_async: form.flag("async", false)?,
    })
}

/// The output size for the `size` field; 0 x 0 means the first source image's own size.
/// `auto`: 1024 x 1024 without source images (the hosted API renders at 2K); with them, the first
/// image's own size up to 2048 x 2048 pixels, past that its proportions at 2048 x 2048 pixels.
fn size(size: Option<&str>, refs: &[Rgb]) -> Result<(usize, usize), Fail> {
    let (side, own) = match size.map(str::trim).unwrap_or("auto") {
        "auto" if refs.is_empty() => (1024, false),
        "auto" => (2048, true),
        "auto_2k" => (2048, false),
        "auto_4k" => (4096, false),
        "source" if refs.is_empty() => return Err(bad("size \"source\" needs source images")),
        "source" => return Ok((0, 0)),
        exact => {
            let (w, h) = exact
                .split_once(['x', 'X'])
                .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
                .ok_or_else(|| bad(format!("size must be auto, auto_2k, auto_4k, source or WIDTHxHEIGHT, not {exact}")))?;
            if w % 32 != 0 || h % 32 != 0 {
                return Err(bad(format!("size {w}x{h}: both sides must be multiples of 32")));
            }
            Engine::check_size(w, h).map_err(bad)?;
            return Ok((w, h));
        }
    };
    let Some(first) = refs.first() else { return Ok((side, side)) };
    let area = side * side;
    if own && first.width * first.height <= area {
        return Ok((0, 0));
    }
    // The first image's proportions at side x side pixels, on the 32-pixel grid.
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

/// Where clients reach this server: --public-url, else the request's (forwarded) host.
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

/// Stores the images for their URLs and builds the hosted API's response.
fn response(st: &State, base: &str, gid: &str, p: &Params, imgs: &[Image]) -> Result<Value, Fail> {
    let mut data = Vec::new();
    for img in imgs {
        let (bytes, kind) = encode(img, &p.format).map_err(bad)?;
        let ext = if kind == "image/jpeg" { "jpg" } else { p.format.as_str() };
        let id = format!("{}.{ext}", random_id());
        let mut store = st.images.lock().unwrap();
        store.bytes += bytes.len();
        store.map.insert(id.clone(), (Bytes::from(bytes), kind));
        store.order.push_back(id.clone());
        while store.bytes > st.cfg.keep_images_bytes && store.order.len() > 1 {
            let old = store.order.pop_front().unwrap();
            if let Some((b, _)) = store.map.remove(&old) {
                store.bytes -= b.len();
            }
        }
        data.push(json!({
            "prompt": p.req.prompt, "resolution": format!("{}x{}", img.width, img.height),
            "is_image_safe": true, "seed": img.seed, "url": format!("{base}/v2/images/{id}"),
        }));
    }
    Ok(json!({"generation_kind": "sampling", "generation_id": gid, "seed": p.req.seed, "data": data}))
}

async fn generate_v2(req: hyper::Request<Incoming>, st: Arc<State>) -> Result<Resp, Fail> {
    let dry_run = req.uri().query().unwrap_or("").split('&').any(|kv| kv == "dry_run=true" || kv == "dry_run=1");
    let base = base_url(&st, req.headers());
    let p = params(&read_form(req).await?)?;
    if dry_run {
        // Validated; nothing is generated. Self-hosted generations cost nothing.
        return Ok(send_json(StatusCode::OK, &json!({
            "dry_run": true, "num_images": p.req.num_images, "price": {"amount": 0, "currency": "USD"},
        })));
    }
    let gid = random_id();
    let seed = p.req.seed;
    let rx = submit(&st, p.req.clone())?;
    if p.is_async {
        {
            let mut g = st.generations.lock().unwrap();
            g.map.insert(gid.clone(), Generation::Pending(seed));
            g.order.push_back(gid.clone());
            while g.order.len() > KEEP_GENERATIONS {
                let old = g.order.pop_front().unwrap();
                g.map.remove(&old);
            }
        }
        let (st2, gid2) = (st.clone(), gid.clone());
        tokio::spawn(async move {
            let done = match wait(rx).await.and_then(|imgs| response(&st2, &base, &gid2, &p, &imgs)) {
                Ok(v) => Generation::Done(v),
                Err(f) => Generation::Failed(seed, message(&f)),
            };
            let mut g = st2.generations.lock().unwrap();
            if g.map.contains_key(&gid2) {
                g.map.insert(gid2, done);
            }
        });
        return Ok(send_json(StatusCode::OK, &json!({"generation_kind": "sampling", "generation_id": gid, "seed": seed})));
    }
    let imgs = wait(rx).await?;
    let total: f64 = imgs.iter().map(|i| i.timings.total_ms).sum();
    let mut resp = send_json(StatusCode::OK, &response(&st, &base, &gid, &p, &imgs)?);
    resp.headers_mut().insert("x-generation-ms", format!("{total:.0}").parse().unwrap());
    Ok(resp)
}

fn generation(st: &State, id: &str) -> Result<Resp, Fail> {
    let g = st.generations.lock().unwrap();
    let v = match g.map.get(id) {
        None => return Err(fail(StatusCode::NOT_FOUND, "unknown generation_id")),
        Some(Generation::Pending(seed)) => json!({
            "generation_kind": "sampling", "generation_id": id, "seed": seed, "status": "pending",
        }),
        Some(Generation::Done(v)) => {
            let mut v = v.clone();
            v["status"] = "completed".into();
            v
        }
        Some(Generation::Failed(seed, e)) => json!({
            "generation_kind": "sampling", "generation_id": id, "seed": seed, "status": "failed", "error": e,
        }),
    };
    Ok(send_json(StatusCode::OK, &v))
}

fn image(st: &State, id: &str) -> Result<Resp, Fail> {
    let store = st.images.lock().unwrap();
    let (bytes, kind) = store.map.get(id).ok_or_else(|| fail(StatusCode::NOT_FOUND, "image not found or expired"))?;
    let mut resp = reply(StatusCode::OK, kind, bytes.clone());
    resp.headers_mut().insert(header::CACHE_CONTROL, "private, max-age=86400, immutable".parse().unwrap());
    Ok(resp)
}

// ---- POST /generate: JSON in, the image file out ----

async fn generate_simple(req: hyper::Request<Incoming>, st: Arc<State>) -> Result<Resp, Fail> {
    let body = Limited::new(req.into_body(), MAX_BODY).collect().await.map_err(|e| bad(format!("body: {e}")))?;
    let v: Value = serde_json::from_slice(&body.to_bytes()).map_err(|e| bad(format!("json: {e}")))?;
    let prompt = v["prompt"].as_str().ok_or_else(|| bad("prompt is required"))?.to_string();
    let num = |k: &str, d: u64| v.get(k).map_or(Some(d), |x| x.as_u64()).ok_or_else(|| bad(format!("{k} must be a number")));
    // "images": base64 PNG/JPEG/WebP reference images (edits); size then defaults to the first one's.
    let mut refs = Vec::new();
    for (i, b) in v["images"].as_array().map_or(&[][..], |a| a.as_slice()).iter().enumerate() {
        let s = b.as_str().ok_or_else(|| bad(format!("images[{i}] must be a base64 string")))?;
        let bytes = base64_file(s).map_err(|e| bad(format!("images[{i}]: {e}")))?;
        refs.push(pipeline::decode_rgb(&bytes).map_err(|e| bad(format!("images[{i}]: {e}")))?);
    }
    let size = if refs.is_empty() { 1024 } else { 0 };
    let r = Request {
        prompt,
        width: num("width", size)? as usize,
        height: num("height", size)? as usize,
        seed: num("seed", 0)?,
        steps: num("steps", 12)? as usize,
        num_images: 1,
        refs,
        mask: None,
        snapback: v["snapback"].as_bool().unwrap_or(true),
    };
    if r.width != 0 || r.height != 0 {
        Engine::check_size(r.width, r.height).map_err(bad)?;
    }
    let format = v["format"].as_str().unwrap_or("png").to_string();
    let as_json = v["response"].as_str() == Some("json");
    let img = wait(submit(&st, r.clone())?).await?.remove(0);
    let (bytes, kind) = encode(&img, &format).map_err(bad)?;
    let t = &img.timings;
    if as_json {
        let body = json!({
            "image": base64::engine::general_purpose::STANDARD.encode(&bytes),
            "format": format, "width": img.width, "height": img.height, "seed": r.seed, "steps": r.steps,
            "timings_ms": {"text": t.text_ms, "prep": t.prep_ms, "steps": t.steps_ms, "decode": t.decode_ms,
                           "total": t.total_ms},
            "tokens": t.tokens,
        });
        return Ok(send_json(StatusCode::OK, &body));
    }
    let mut resp = reply(StatusCode::OK, kind, bytes);
    resp.headers_mut().insert("x-generation-ms", format!("{:.0}", t.total_ms).parse().unwrap());
    Ok(resp)
}

fn encode(img: &Image, format: &str) -> Result<(Vec<u8>, &'static str), String> {
    use image::ImageEncoder;
    let mut buf = Vec::new();
    let (w, h, t) = (img.width as u32, img.height as u32, image::ExtendedColorType::Rgb8);
    let kind = match format {
        "png" => {
            image::codecs::png::PngEncoder::new(&mut buf).write_image(&img.rgb, w, h, t).map_err(|e| e.to_string())?;
            "image/png"
        }
        "jpeg" | "jpg" => {
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 95)
                .write_image(&img.rgb, w, h, t)
                .map_err(|e| e.to_string())?;
            "image/jpeg"
        }
        "webp" => {
            image::codecs::webp::WebPEncoder::new_lossless(&mut buf).write_image(&img.rgb, w, h, t).map_err(|e| e.to_string())?;
            "image/webp"
        }
        f => return Err(format!("unknown format {f} (png, jpeg or webp)")),
    };
    Ok((buf, kind))
}
