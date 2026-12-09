//! HTTP API. One GPU worker thread runs requests in order; connections are served by tokio.
//!
//!   GET  /health
//!   POST /generate  {"prompt": "...", "width": 1024, "height": 1024, "seed": 0, "steps": 12,
//!                    "images": [base64 reference images, for edits], "snapback": true,
//!                    "format": "png" | "jpeg" | "webp", "response": "image" | "json"}
use crate::pipeline::{Engine, Image, Request};
use base64::Engine as _;
use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::{body::Incoming, header, Method, Response, StatusCode};
use std::{convert::Infallible, sync::mpsc};
use tokio::sync::oneshot;

struct Job {
    req: Request,
    reply: oneshot::Sender<Result<Image, String>>,
}

pub fn serve(mut engine: Engine, listen: &str) -> Result<(), String> {
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || {
        if let Err(e) = crate::cuda::set_device(engine.opts.device) {
            eprintln!("worker: {e}");
            return;
        }
        for job in rx {
            let out = engine.generate(&job.req, |_, _| {});
            if let Ok(img) = &out {
                let t = &img.timings;
                eprintln!("{}x{} seed {}: {} tokens, {:.0} ms (text {:.0}, steps {:.0}, decode {:.0})", img.width,
                          img.height, job.req.seed, t.tokens, t.total_ms, t.text_ms, t.steps_ms, t.decode_ms);
            }
            let _ = job.reply.send(out);
        }
    });
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
    let listen = listen.to_string();
    rt.block_on(async move {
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
            let tx = tx.clone();
            tokio::spawn(async move {
                let io = hyper_util::rt::TokioIo::new(stream);
                let svc = hyper::service::service_fn(move |req| handle(req, tx.clone()));
                let _ = hyper::server::conn::http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    })
}

fn reply(status: StatusCode, kind: &str, body: impl Into<Bytes>) -> Response<Full<Bytes>> {
    Response::builder().status(status).header(header::CONTENT_TYPE, kind).body(Full::new(body.into())).unwrap()
}

fn error(status: StatusCode, msg: &str) -> Response<Full<Bytes>> {
    reply(status, "application/json", serde_json::json!({ "error": msg }).to_string())
}

async fn handle(req: hyper::Request<Incoming>, tx: mpsc::Sender<Job>) -> Result<Response<Full<Bytes>>, Infallible> {
    Ok(match (req.method(), req.uri().path()) {
        (&Method::GET, "/health") => reply(StatusCode::OK, "application/json", r#"{"ok":true}"#),
        (&Method::POST, "/generate") => match generate(req, tx).await {
            Ok(r) => r,
            Err((status, msg)) => error(status, &msg),
        },
        _ => error(StatusCode::NOT_FOUND, "not found"),
    })
}

async fn generate(req: hyper::Request<Incoming>, tx: mpsc::Sender<Job>)
                  -> Result<Response<Full<Bytes>>, (StatusCode, String)> {
    let bad = |m: String| (StatusCode::BAD_REQUEST, m);
    let body = Limited::new(req.into_body(), 64 << 20).collect().await.map_err(|e| bad(format!("body: {e}")))?;
    let v: serde_json::Value = serde_json::from_slice(&body.to_bytes()).map_err(|e| bad(format!("json: {e}")))?;
    let prompt = v["prompt"].as_str().ok_or_else(|| bad("prompt is required".into()))?.to_string();
    let num = |k: &str, d: u64| v.get(k).map_or(Some(d), |x| x.as_u64()).ok_or_else(|| bad(format!("{k} must be a number")));
    // "images": base64 PNG/JPEG/WebP reference images (edits); size then defaults to the first one's.
    let mut refs = Vec::new();
    for (i, b) in v["images"].as_array().map_or(&[][..], |a| a.as_slice()).iter().enumerate() {
        let s = b.as_str().ok_or_else(|| bad(format!("images[{i}] must be a base64 string")))?;
        let s = s.split_once("base64,").map_or(s, |(_, d)| d);
        let bytes = base64::engine::general_purpose::STANDARD.decode(s.trim()).map_err(|e| bad(format!("images[{i}]: {e}")))?;
        refs.push(crate::pipeline::decode_rgb(&bytes).map_err(|e| bad(format!("images[{i}]: {e}")))?);
    }
    let size = if refs.is_empty() { 1024 } else { 0 };
    let r = Request {
        prompt,
        width: num("width", size)? as usize,
        height: num("height", size)? as usize,
        seed: num("seed", 0)?,
        steps: num("steps", 12)? as usize,
        refs,
        snapback: v["snapback"].as_bool().unwrap_or(true),
    };
    if r.width != 0 || r.height != 0 {
        Engine::check_size(r.width, r.height).map_err(bad)?;
    }
    let format = v["format"].as_str().unwrap_or("png").to_string();
    let as_json = v["response"].as_str() == Some("json");
    let (otx, orx) = oneshot::channel();
    tx.send(Job { req: r.clone(), reply: otx }).map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, "worker stopped".into()))?;
    let img = orx
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "worker failed".into()))?
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let (bytes, kind) = encode(&img, &format).map_err(bad)?;
    let t = &img.timings;
    if as_json {
        let body = serde_json::json!({
            "image": base64::engine::general_purpose::STANDARD.encode(&bytes),
            "format": format, "width": img.width, "height": img.height, "seed": r.seed, "steps": r.steps,
            "timings_ms": {"text": t.text_ms, "prep": t.prep_ms, "steps": t.steps_ms, "decode": t.decode_ms,
                           "total": t.total_ms},
            "tokens": t.tokens,
        });
        return Ok(reply(StatusCode::OK, "application/json", body.to_string()));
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
