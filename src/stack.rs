//! Layer weights in one blob per layer, packed on the CPU, kept in pinned host memory and streamed
//! into two device slots while the previous layer computes (or uploaded once and kept resident).
use crate::{
    ck,
    cuda::{self, Dev, Event, Lt, Pinned, Result, Stream},
    host::{self, bf16_at},
};
use std::{cell::RefCell, ffi::c_void};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Bf16,
    Fp8,
}

impl Format {
    pub fn parse(s: &str) -> Result<Format> {
        match s {
            "bf16" => Ok(Format::Bf16),
            "fp8" => Ok(Format::Fp8),
            _ => Err(format!("unknown weight format {s} (bf16 or fp8)")),
        }
    }
    pub fn bytes(self) -> usize {
        match self {
            Format::Bf16 => 2,
            Format::Fp8 => 1,
        }
    }
}

/// Where a matrix sits in a layer blob: n output rows of k inputs, plus one f32 scale per row for E4M3.
#[derive(Clone, Copy, Debug)]
pub struct MatAt {
    pub w: usize,
    pub s: usize,
    pub n: usize,
    pub k: usize,
}

/// Lays out a blob section by section, each 256-byte aligned.
#[derive(Default)]
pub struct Plan {
    pub size: usize,
}

impl Plan {
    fn take(&mut self, bytes: usize) -> usize {
        let at = self.size;
        self.size = host::round_up(at + bytes, 256);
        at
    }
    pub fn mat(&mut self, n: usize, k: usize, fmt: Format) -> MatAt {
        let w = self.take(n * k * fmt.bytes());
        let s = if fmt == Format::Fp8 { self.take(n * 4) } else { 0 };
        MatAt { w, s, n, k }
    }
    pub fn vec(&mut self, bytes: usize) -> usize {
        self.take(bytes)
    }
}

/// Write a matrix whose rows are the concatenation of BF16 sources (each rows x k) into a blob.
pub fn pack_mat(blob: &mut [u8], at: MatAt, fmt: Format, parts: &[&[u8]]) {
    let k = at.k;
    let rows: usize = parts.iter().map(|p| p.len() / (2 * k)).sum();
    assert_eq!(rows, at.n, "matrix rows");
    let row = |r: usize| -> &[u8] {
        let mut r = r;
        for p in parts {
            let n = p.len() / (2 * k);
            if r < n {
                return &p[r * 2 * k..(r + 1) * 2 * k];
            }
            r -= n;
        }
        unreachable!()
    };
    match fmt {
        Format::Bf16 => {
            let dst = &mut blob[at.w..at.w + at.n * k * 2];
            let per = 64;
            host::par_chunks(dst, per * k * 2, |c, out| {
                for (i, o) in out.chunks_mut(k * 2).enumerate() {
                    o.copy_from_slice(row(c * per + i));
                }
            });
        }
        Format::Fp8 => {
            let mut scales = vec![0f32; at.n];
            host::par_chunks(&mut scales, 64, |c, out| {
                for (i, s) in out.iter_mut().enumerate() {
                    let src = row(c * 64 + i);
                    let peak = (0..k).map(|j| bf16_at(src, j).abs()).fold(0f32, f32::max);
                    *s = peak.max(1e-12) * (1.0f32 / 448.0);
                }
            });
            // Plan::mat puts the scales right after the weights.
            let (head, tail) = blob.split_at_mut(at.s);
            let dst = &mut head[at.w..at.w + at.n * k];
            let per = 64;
            host::par_chunks(dst, per * k, |c, out| {
                for (i, o) in out.chunks_mut(k).enumerate() {
                    let r = c * per + i;
                    let src = row(r);
                    let inv = 1.0f32 / scales[r];
                    for (j, q) in o.iter_mut().enumerate() {
                        *q = e4m3_fast(bf16_at(src, j) * inv);
                    }
                }
            });
            tail[..at.n * 4].copy_from_slice(host::as_bytes(&scales));
        }
    }
}

/// E4M3, round to nearest even, saturating (same result as host::e4m3, without float division).
#[inline]
pub fn e4m3_fast(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let a = f32::from_bits(bits & 0x7fff_ffff);
    if a.is_nan() {
        return 0x7f;
    }
    if a < 0.015625 {
        return sign | (a * 512.0).round_ties_even() as u8;
    }
    let ab = a.to_bits();
    let e = (ab >> 23) as i32 - 127;
    let mant = ab & 0x7f_ffff;
    let keep = mant >> 20;
    let rest = mant & 0xf_ffff;
    let up = (rest > 0x8_0000 || (rest == 0x8_0000 && keep & 1 == 1)) as u32;
    let code = (e + 7) * 8 + (keep + up) as i32;
    sign | code.min(0x7e) as u8
}

/// The compute stream, cuBLASLt and a shared workspace.
pub struct Ctx {
    pub s: Stream,
    pub lt: Lt,
    pub work: Dev,
    /// Unit block scales (bytes 0x7f, 2^0) for the MXFP8 GEMM kernels, grown on demand.
    ones: RefCell<Dev>,
}

// CUDA handles may be used from any thread (each thread sets its device first).
unsafe impl Send for Ctx {}

pub const WORKSPACE: usize = 64 << 20;

impl Ctx {
    pub fn new() -> Result<Ctx> {
        Ok(Ctx { s: cuda::stream()?, lt: cuda::lt()?, work: Dev::new(WORKSPACE)?, ones: RefCell::new(Dev::new(0)?) })
    }

    /// y[m x n] (row stride ldy) = x[m x k] (row stride ldx) * W^T (+ bias); W is BF16 n x k.
    pub fn gemm(&self, m: usize, x: *const c_void, ldx: usize, w: *const c_void, n: usize, k: usize,
                bias: *const c_void, y: *mut c_void, ldy: usize) -> Result<()> {
        ck!(cuda::ig_gemm_bf16(self.lt, m as i32, n as i32, k as i32, x, ldx as i32, w, k as i32, 0, bias, y,
                               ldy as i32, 0, 1.0, 0.0, self.work.ptr, self.work.bytes, self.s));
        Ok(())
    }

    /// gemm with the algorithm cuBLASLt picks for m_algo rows, so a share of the rows rounds as all of them would.
    pub fn gemm_as(&self, m: usize, m_algo: usize, x: *const c_void, ldx: usize, w: *const c_void, n: usize, k: usize,
                   bias: *const c_void, y: *mut c_void, ldy: usize) -> Result<()> {
        ck!(cuda::ig_gemm_bf16_as(self.lt, m as i32, m_algo as i32, n as i32, k as i32, x, ldx as i32, w, k as i32, 0, bias,
                                  y, ldy as i32, 0, 1.0, 0.0, self.work.ptr, self.work.bytes, self.s));
        Ok(())
    }

    /// y = x * W^T with E4M3 rows x (scales xs) and E4M3 weights (scales ws).
    pub fn gemm_fp8(&self, m: usize, xq: *const c_void, xs: *const f32, w: *const c_void, ws: *const f32, n: usize,
                    k: usize, y: *mut c_void, ldy: usize) -> Result<()> {
        // One scale byte per 32 values of K, rows padded to 128, scale columns to 4 (the SM120 block-scale layout).
        let need = m.max(n).next_multiple_of(128) * (k / 32).next_multiple_of(4);
        if m > 64 && self.ones.borrow().bytes < need {
            let ones = Dev::new(need)?;
            ones.fill(0x7f, self.s)?;
            *self.ones.borrow_mut() = ones; // dropping the old buffer waits for the GPU (cudaFree)
        }
        let ones = self.ones.borrow();
        ck!(cuda::ig_gemm_fp8(m as i32, n as i32, k as i32, xq, w, xs, ws, y, ldy as i32, ones.ptr, ones.bytes,
                              self.work.ptr, self.work.bytes, self.s));
        Ok(())
    }
}

/// A matrix inside a device copy of a layer blob.
pub fn w_at(base: *const u8, at: MatAt) -> (*const c_void, *const f32) {
    unsafe { (base.add(at.w) as *const c_void, base.add(at.s) as *const f32) }
}

pub fn ptr(base: *const u8, off: usize) -> *const c_void {
    unsafe { base.add(off) as *const c_void }
}

/// Per-layer blobs: some resident on the GPU, the rest kept in pinned host memory and streamed through two
/// device slots while the previous layer computes. Streamed layers can also be cached in spare VRAM between
/// passes, which their copies then skip.
pub struct Stack {
    /// Resident layers' device copies (None for streamed layers).
    dev: Vec<Option<Dev>>,
    /// Streamed layers' pinned copies (None for resident layers).
    host: Vec<Option<Pinned>>,
    /// Layers kept in host memory, spread over the stack.
    streamed: Vec<usize>,
    /// Cached copies of streamed layers, and the events that mark their uploads.
    cache: Vec<Option<Dev>>,
    cache_ev: Vec<Event>,
    /// The streamed layers the current pass copies (the uncached ones) in order, and each layer's index there.
    active: Vec<usize>,
    pos: Vec<Option<usize>>,
    slots: Vec<Dev>,
    copy: Stream,
    ready: [Event; 2],
    free: [Event; 2],
    /// Copied uses in the current pass, and how many copies have been issued.
    total: usize,
    issued: usize,
    pub layer_bytes: usize,
}
unsafe impl Send for Stack {}

/// Which of `layers` layers to stream when `ram` of them stay in host memory: spread evenly, so each copy
/// overlaps the compute of the resident layers before it.
pub fn streamed_layers(layers: usize, ram: usize) -> Vec<usize> {
    let ram = ram.min(layers);
    (0..ram).map(|k| (k * layers + layers / 2) / ram.max(1)).map(|l| l.min(layers - 1)).collect()
}

impl Stack {
    /// `ram`: how many layers stay in pinned host memory (0: all on the GPU; all: everything streamed).
    pub fn new(host: Vec<Pinned>, ram: usize) -> Result<Stack> {
        let layers = host.len();
        let layer_bytes = host[0].bytes;
        let streamed = streamed_layers(layers, ram);
        let copy = cuda::stream()?;
        let mut dev = Vec::with_capacity(layers);
        let mut kept = Vec::with_capacity(layers);
        for (l, h) in host.into_iter().enumerate() {
            if streamed.contains(&l) {
                dev.push(None);
                kept.push(Some(h));
            } else {
                let d = Dev::new(layer_bytes)?;
                d.upload(h.slice(), copy)?;
                cuda::sync(copy)?;
                dev.push(Some(d));
                kept.push(None);
            }
        }
        Ok(Stack {
            dev,
            host: kept,
            streamed,
            cache: (0..layers).map(|_| None).collect(),
            cache_ev: vec![std::ptr::null_mut(); layers],
            active: Vec::new(),
            pos: vec![None; layers],
            slots: Vec::new(),
            copy,
            ready: [cuda::event(false)?, cuda::event(false)?],
            free: [cuda::event(false)?, cuda::event(false)?],
            total: 0,
            issued: 0,
            layer_bytes,
        })
    }

    pub fn layers(&self) -> usize {
        self.dev.len()
    }

    /// Pinned host bytes and resident device bytes.
    pub fn host_bytes(&self) -> usize {
        self.streamed.len() * self.layer_bytes
    }

    pub fn device_bytes(&self) -> usize {
        (self.layers() - self.streamed.len()) * self.layer_bytes
    }

    /// Device bytes of the cached streamed layers.
    pub fn cached_bytes(&self) -> usize {
        self.cache.iter().filter(|c| c.is_some()).count() * self.layer_bytes
    }

    /// Bytes of streamed layers not cached yet.
    pub fn uncached_bytes(&self) -> usize {
        self.host_bytes() - self.cached_bytes()
    }

    /// Cache streamed layers on the GPU, up to `budget` bytes, uploading them on the copy stream behind any
    /// copy already queued. Stops at the first allocation that fails. Returns the bytes added.
    pub fn cache_fill(&mut self, mut budget: usize) -> Result<usize> {
        let mut added = 0;
        for i in 0..self.streamed.len() {
            let l = self.streamed[i];
            if self.cache[l].is_some() {
                continue;
            }
            if budget < self.layer_bytes {
                break;
            }
            let Ok(d) = Dev::new(self.layer_bytes) else {
                cuda::clear_error();
                break;
            };
            let h = self.host[l].as_ref().unwrap();
            cuda::copy(d.ptr, h.ptr as *const c_void, h.bytes, self.copy)?;
            if self.cache_ev[l].is_null() {
                self.cache_ev[l] = cuda::event(false)?;
            }
            cuda::record(self.cache_ev[l], self.copy)?;
            self.cache[l] = Some(d);
            budget -= self.layer_bytes;
            added += self.layer_bytes;
        }
        Ok(added)
    }

    /// Wait for the cache uploads (and any copy) queued so far.
    pub fn cache_wait(&self) -> Result<()> {
        cuda::sync(self.copy)
    }

    /// Free cached layers, the last ones first, until at least `bytes` are freed (usize::MAX: all). Only between
    /// passes. Returns the bytes freed.
    pub fn cache_drop(&mut self, bytes: usize) -> Result<usize> {
        cuda::sync(self.copy)?;
        let mut freed = 0;
        for i in (0..self.streamed.len()).rev() {
            if freed >= bytes {
                break;
            }
            if self.cache[self.streamed[i]].take().is_some() {
                freed += self.layer_bytes;
            }
        }
        Ok(freed)
    }

    /// Allocate the two streaming slots (no-op when the pass copies no layer).
    pub fn open(&mut self) -> Result<()> {
        if !self.active.is_empty() && self.slots.is_empty() {
            self.slots = vec![Dev::new(self.layer_bytes)?, Dev::new(self.layer_bytes)?];
        }
        Ok(())
    }

    /// Free the streaming slots after a pass.
    pub fn close(&mut self) -> Result<()> {
        if !self.slots.is_empty() {
            cuda::sync(self.copy)?;
            self.slots.clear();
        }
        Ok(())
    }

    /// Begin `uses` layer uses in order (layer = use % layers), prefetching the first two copied ones.
    pub fn start(&mut self, uses: usize) -> Result<()> {
        self.active = self.streamed.iter().copied().filter(|&l| self.cache[l].is_none()).collect();
        self.pos = vec![None; self.layers()];
        for (i, &l) in self.active.iter().enumerate() {
            self.pos[l] = Some(i);
        }
        self.open()?;
        let (layers, ram) = (self.layers(), self.active.len());
        // Copied uses among the first `uses`: whole passes plus the copied layers of the last partial one.
        self.total = uses / layers * ram + self.active.iter().filter(|&&l| l < uses % layers).count();
        self.issued = 0;
        for _ in 0..2.min(self.total) {
            self.prefetch()?;
        }
        Ok(())
    }

    fn prefetch(&mut self) -> Result<()> {
        let j = self.issued;
        let slot = j % 2;
        if j >= 2 {
            cuda::wait(self.copy, self.free[slot])?;
        }
        let h = self.host[self.active[j % self.active.len()]].as_ref().unwrap();
        cuda::copy(self.slots[slot].ptr, h.ptr as *const c_void, h.bytes, self.copy)?;
        cuda::record(self.ready[slot], self.copy)?;
        self.issued += 1;
        Ok(())
    }

    /// Index of use g among the copied uses, if its layer is copied.
    fn streamed_use(&self, g: usize) -> Option<usize> {
        let layers = self.layers();
        self.pos[g % layers].map(|p| g / layers * self.active.len() + p)
    }

    /// Device address of use g's layer, once its copy has landed (ordered on stream s).
    pub fn get(&mut self, g: usize, s: Stream) -> Result<*const u8> {
        let l = g % self.layers();
        if let Some(d) = &self.cache[l] {
            cuda::wait(s, self.cache_ev[l])?;
            return Ok(d.ptr as *const u8);
        }
        match self.streamed_use(g) {
            None => Ok(self.dev[l].as_ref().unwrap().ptr as *const u8),
            Some(j) => {
                cuda::wait(s, self.ready[j % 2])?;
                Ok(self.slots[j % 2].ptr as *const u8)
            }
        }
    }

    /// Use g is done with its layer (after the work already queued on s); start the next copy.
    pub fn release(&mut self, g: usize, s: Stream) -> Result<()> {
        if let Some(j) = self.streamed_use(g) {
            cuda::record(self.free[j % 2], s)?;
            if self.issued < self.total {
                self.prefetch()?;
            }
        }
        Ok(())
    }
}

/// Pinned blobs for `layers` layers of `size` bytes, each filled by `fill(layer, blob)`.
pub fn build(layers: usize, size: usize, fill: impl Fn(usize, &mut [u8]) -> Result<()>) -> Result<Vec<Pinned>> {
    let mut out = Vec::with_capacity(layers);
    for i in 0..layers {
        let mut p = Pinned::new(size)?;
        p.slice_mut().fill(0);
        fill(i, p.slice_mut())?;
        out.push(p);
    }
    Ok(out)
}

/// Copy BF16 bytes into a blob at an offset.
pub fn put(blob: &mut [u8], at: usize, src: &[u8]) {
    blob[at..at + src.len()].copy_from_slice(src);
}

pub fn dev_bf16(src: &[u8], s: Stream) -> Result<Dev> {
    let d = Dev::from_host(src, s)?;
    Ok(d)
}

pub fn dev_f32(v: &[f32], s: Stream) -> Result<Dev> {
    Dev::from_host(host::as_bytes(v), s)
}
