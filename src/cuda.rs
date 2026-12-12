//! CUDA runtime, cuBLASLt and kernel bindings, with owned device and pinned host buffers.
#![allow(clippy::too_many_arguments)]
use std::{
    ffi::c_void,
    ptr,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

pub type Stream = *mut c_void;
pub type Event = *mut c_void;
pub type Lt = *mut c_void;
type P = *const c_void;
type M = *mut c_void;

unsafe extern "C" {
    fn cudaSetDevice(device: i32) -> i32;
    fn cudaGetDevice(device: *mut i32) -> i32;
    fn cudaGetDeviceCount(count: *mut i32) -> i32;
    fn cudaGetDeviceProperties(prop: *mut u8, device: i32) -> i32;
    fn cudaDeviceReset() -> i32;
    fn cudaMalloc(p: *mut M, bytes: usize) -> i32;
    fn cudaFree(p: M) -> i32;
    fn cudaMallocAsync(p: *mut M, bytes: usize, stream: Stream) -> i32;
    fn cudaDeviceGetDefaultMemPool(pool: *mut M, device: i32) -> i32;
    fn cudaMemPoolGetAttribute(pool: M, attr: i32, value: *mut c_void) -> i32;
    fn cudaMemPoolSetAttribute(pool: M, attr: i32, value: *mut c_void) -> i32;
    fn cudaMemPoolTrimTo(pool: M, keep: usize) -> i32;
    fn cudaFreeAsync(p: M, stream: Stream) -> i32;
    fn cudaHostAlloc(p: *mut M, bytes: usize, flags: u32) -> i32;
    fn cudaFreeHost(p: M) -> i32;
    fn cudaMemcpyAsync(dst: M, src: P, bytes: usize, kind: i32, stream: Stream) -> i32;
    fn cudaMemcpyPeerAsync(dst: M, dst_device: i32, src: P, src_device: i32, bytes: usize, stream: Stream) -> i32;
    fn cudaMemcpy2DAsync(dst: M, dpitch: usize, src: P, spitch: usize, width: usize, height: usize, kind: i32,
                         stream: Stream) -> i32;
    fn cudaMemsetAsync(dst: M, value: i32, bytes: usize, stream: Stream) -> i32;
    fn cudaStreamCreateWithFlags(stream: *mut Stream, flags: u32) -> i32;
    fn cudaStreamSynchronize(stream: Stream) -> i32;
    fn cudaStreamWaitEvent(stream: Stream, event: Event, flags: u32) -> i32;
    fn cudaEventCreateWithFlags(event: *mut Event, flags: u32) -> i32;
    fn cudaEventRecord(event: Event, stream: Stream) -> i32;
    fn cudaEventSynchronize(event: Event) -> i32;
    fn cudaEventElapsedTime(ms: *mut f32, start: Event, end: Event) -> i32;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn cudaGetLastError() -> i32;
    fn cudaDeviceGetAttribute(value: *mut i32, attr: i32, device: i32) -> i32;
    fn cudaGetErrorString(code: i32) -> *const std::ffi::c_char;
    fn cudaDeviceSynchronize() -> i32;

    pub fn ig_lt_create(handle: *mut Lt) -> i32;
    pub fn ig_gemm_bf16(lt: Lt, m: i32, n: i32, k: i32, x: P, ldx: i32, w: P, ldw: i32, w_kn: i32, bias: P, y: M,
                        ldy: i32, out_f32: i32, alpha: f32, beta: f32, work: M, bytes: usize, s: Stream) -> i32;
    pub fn ig_gemm_bf16_as(lt: Lt, m: i32, m_algo: i32, n: i32, k: i32, x: P, ldx: i32, w: P, ldw: i32, w_kn: i32, bias: P,
                           y: M, ldy: i32, out_f32: i32, alpha: f32, beta: f32, work: M, bytes: usize, s: Stream) -> i32;
    pub fn ig_gemm_fp8(m: i32, n: i32, k: i32, x: P, w: P, xs: *const f32, ws: *const f32, y: M, ldy: i32, sf: P,
                       sf_bytes: usize, scratch: M, bytes: usize, s: Stream) -> i32;
    pub fn ig_rms_mod(rows: i32, width: i32, x: P, gain: P, modv: *const f32, eps: f32, out_b: M, out_q: M,
                      scales: *mut f32, s: Stream) -> i32;
    pub fn ig_quant_rows(rows: i32, width: i32, x: P, out_q: M, scales: *mut f32, s: Stream) -> i32;
    pub fn ig_swiglu(rows: i32, f: i32, x: P, out_b: M, out_q: M, scales: *mut f32, s: Stream) -> i32;
    pub fn ig_residual(rows: i32, width: i32, h: M, y: P, gain: P, gate: *const f32, eps: f32, s: Stream) -> i32;
    pub fn ig_qk_norm_rope(n: i32, qkv: M, stride: i32, q_heads: i32, k_heads: i32, dim: i32, gq: P, gk: P,
                           cs: *const f32, eps: f32, s: Stream) -> i32;
    pub fn ig_layer_norm_mod(rows: i32, width: i32, x: P, modv: *const f32, out: M, s: Stream) -> i32;
    pub fn ig_add2(rows: i32, width: i32, x: M, e1: P, e2: P, s: Stream) -> i32;
    pub fn ig_euler(n: i64, z: *mut f32, v: P, dt: f32, zb: M, s: Stream) -> i32;
    pub fn ig_f32_to_bf16(n: i64, x: *const f32, y: M, s: Stream) -> i32;
    pub fn ig_tap_features(rows: i32, width: i32, h: P, features: M, taps: i32, tap: i32, s: Stream) -> i32;
    pub fn ig_rms_wide(rows: i32, width: i32, x: P, gain: P, eps: f32, out: M, s: Stream) -> i32;
    pub fn ig_quant_weight(rows: i32, k: i32, w: P, q: M, scales: *mut f32, s: Stream) -> i32;
    pub fn ig_dequant_weight(rows: i32, k: i32, q: P, scales: *const f32, w: M, s: Stream) -> i32;
    pub fn ig_attention_dit(qkv: P, out: M, n: i32, heads: i32, s: Stream) -> i32;
    pub fn ig_attention8_bytes(n: i32, heads: i32, qk_bytes: *mut usize, v_bytes: *mut usize);
    pub fn ig_attention8(qkv: P, out: M, n: i32, heads: i32, gq: P, gk: P, cs: *const f32, eps: f32, qk: M, qk_bytes: usize,
                         v: M, v_bytes: usize, s: Stream) -> i32;
    pub fn ig_attention8_prep(qkv: P, r0: i32, r1: i32, n: i32, heads: i32, gq: P, gk: P, cs: *const f32, eps: f32, qk: M,
                              qk_bytes: usize, v: M, v_bytes: usize, s: Stream) -> i32;
    pub fn ig_attention8_rows(r0: i32, r1: i32, n: i32, heads: i32, qk: M, v: M, out: M, s: Stream) -> i32;
    pub fn ig_attention8_layout(n: i32, heads: i32, k: *mut usize, sk: *mut usize, vt: *mut usize, sf: *mut usize);
    pub fn ig_attention_text(qkv: P, out: M, n: i32, q_heads: i32, kv_heads: i32, s: Stream) -> i32;
    pub fn ig_conv2d(n: i32, h: i32, w: i32, c: i32, k: i32, r: i32, pad: i32, stride: i32, x: P, wt: P, cptr: P,
                     c_is_bias: i32, y: M, work: M, bytes: usize, s: Stream) -> i32;
    pub fn ig_conv2d_rows(rows: i32, h: i32, w: i32, c: i32, k: i32, r: i32, pad: i32, stride: i32, x: P, wt: P,
                          cptr: P, c_is_bias: i32, y: M, work: M, bytes: usize, s: Stream) -> i32;
    pub fn ig_group_norm(pixels: i64, c: i32, x: P, gamma: P, beta: P, silu: i32, eps: f32, part: *mut f32,
                         stats: *mut f32, y: M, s: Stream) -> i32;
    pub fn ig_upsample2(n: i32, h: i32, w: i32, c: i32, x: P, y: M, s: Stream) -> i32;
    pub fn ig_pad_br(n: i32, h: i32, w: i32, c: i32, x: P, y: M, s: Stream) -> i32;
    pub fn ig_add_bias(pixels: i64, c: i32, x: M, bias: P, s: Stream) -> i32;
    pub fn ig_add_inplace(n: i64, x: M, y: P, s: Stream) -> i32;
    pub fn ig_softmax_rows(rows: i32, n: i32, sc: *const f32, scale: f32, p: M, s: Stream) -> i32;
    pub fn ig_rgb_in(pixels: i64, rgb: P, x: M, s: Stream) -> i32;
    pub fn ig_rgb_out(pixels: i64, x: P, rgb: M, s: Stream) -> i32;
    pub fn ig_unpatch(gh: i32, gw: i32, z: *const f32, shift: *const f32, scale: *const f32, lat: M, s: Stream)
        -> i32;
    pub fn ig_patch_ref(h: i32, w: i32, moments: P, shift: *const f32, scale: *const f32, tok: *mut f32, s: Stream)
        -> i32;
}

pub type Result<T> = std::result::Result<T, String>;

pub fn err(code: i32, what: &str) -> String {
    if code > 0 && code < 1000 {
        let msg = unsafe { std::ffi::CStr::from_ptr(cudaGetErrorString(code)) };
        format!("{what}: CUDA error {code} ({})", msg.to_string_lossy())
    } else {
        format!("{what}: status {code}")
    }
}

/// Turn a status into a Result, naming the call.
#[macro_export]
macro_rules! ck {
    ($e:expr) => {{
        let code = unsafe { $e };
        if code != 0 {
            return Err($crate::cuda::err(code as i32, stringify!($e)));
        }
    }};
}

pub fn set_device(device: i32) -> Result<()> {
    ck!(cudaSetDevice(device));
    Ok(())
}

/// The calling thread's current device.
pub fn device() -> usize {
    let mut d = 0;
    unsafe { cudaGetDevice(&mut d) };
    d as usize
}

/// GPUs this process can see.
pub fn device_count() -> Result<i32> {
    let mut n = 0;
    ck!(cudaGetDeviceCount(&mut n));
    Ok(n)
}

/// The device's name, e.g. "NVIDIA GeForce RTX 5060 Ti" (the first field of cudaDeviceProp).
pub fn device_name(device: i32) -> String {
    let mut prop = vec![0u8; 16 << 10];
    if unsafe { cudaGetDeviceProperties(prop.as_mut_ptr(), device) } != 0 {
        return format!("GPU {device}");
    }
    let end = prop[..256].iter().position(|&b| b == 0).unwrap_or(256);
    String::from_utf8_lossy(&prop[..end]).into_owned()
}

/// Streaming multiprocessors.
pub fn sm_count(device: i32) -> Result<i32> {
    let mut n = 0;
    ck!(cudaDeviceGetAttribute(&mut n, 16, device));
    Ok(n)
}

/// Drops this process's context on the current device, and everything in it.
pub fn reset_device() {
    unsafe { cudaDeviceReset() };
}

/// The device's compute capability, e.g. (12, 0) for RTX 50 and RTX PRO Blackwell.
pub fn compute_capability(device: i32) -> Result<(i32, i32)> {
    let (mut major, mut minor) = (0, 0);
    ck!(cudaDeviceGetAttribute(&mut major, 75, device));
    ck!(cudaDeviceGetAttribute(&mut minor, 76, device));
    Ok((major, minor))
}

pub fn mem_info() -> (usize, usize) {
    let (mut free, mut total) = (0, 0);
    unsafe { cudaMemGetInfo(&mut free, &mut total) };
    (free, total)
}

/// Reset the last-error state after an allocation that was allowed to fail.
pub fn clear_error() {
    unsafe { cudaGetLastError() };
}

pub fn sync_device() -> Result<()> {
    ck!(cudaDeviceSynchronize());
    Ok(())
}

// Bytes of device memory the engine holds, and the most it has held, per device (the current one's are read): its
// cudaMalloc buffers counted here, plus what the stream-ordered pool has reserved for its temporary buffers. The pool
// keeps freed blocks until the stream synchronizes, so it can hold more than the live temporaries add up to.
const DEVICES: usize = 16;
static LIVE: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static PEAK: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];

fn held(d: usize, bytes: usize) {
    let live = LIVE[d].fetch_add(bytes, Relaxed) + bytes;
    PEAK[d].fetch_max(live, Relaxed);
}
fn pool() -> M {
    let mut p = ptr::null_mut();
    unsafe { cudaDeviceGetDefaultMemPool(&mut p, device() as i32) };
    p
}
// cudaMemPoolAttrReservedMemCurrent, cudaMemPoolAttrReservedMemHigh.
const RESERVED: i32 = 5;
const RESERVED_HIGH: i32 = 6;
fn pool_attr(attr: i32) -> usize {
    let mut v = 0u64;
    unsafe { cudaMemPoolGetAttribute(pool(), attr, &mut v as *mut u64 as M) };
    v as usize
}
pub fn live_bytes() -> usize {
    LIVE[device().min(DEVICES - 1)].load(Relaxed) + pool_attr(RESERVED)
}
pub fn peak_bytes() -> usize {
    PEAK[device().min(DEVICES - 1)].load(Relaxed) + pool_attr(RESERVED_HIGH)
}
pub fn reset_peak() {
    let d = device().min(DEVICES - 1);
    PEAK[d].store(LIVE[d].load(Relaxed), Relaxed);
    let mut zero = 0u64;
    unsafe { cudaMemPoolSetAttribute(pool(), RESERVED_HIGH, &mut zero as *mut u64 as M) };
}
/// Returns the pool's free blocks to the device (after the streams that freed them have synchronized).
pub fn trim() {
    unsafe { cudaMemPoolTrimTo(pool(), 0) };
}

/// Owned device memory.
pub struct Dev {
    pub ptr: M,
    pub bytes: usize,
    stream: Option<Stream>,
    dev: usize,
}
unsafe impl Send for Dev {}
unsafe impl Sync for Dev {}

impl Dev {
    pub fn new(bytes: usize) -> Result<Dev> {
        let mut p = ptr::null_mut();
        let bytes = bytes.max(256);
        let code = unsafe { cudaMalloc(&mut p, bytes) };
        if code != 0 {
            return Err(format!("{} (allocating {} MiB)", err(code, "cudaMalloc"), bytes >> 20));
        }
        let dev = device().min(DEVICES - 1);
        held(dev, bytes);
        Ok(Dev { ptr: p, bytes, stream: None, dev })
    }
    /// Stream-ordered allocation, freed in stream order when dropped (no device synchronization).
    pub fn temp(bytes: usize, s: Stream) -> Result<Dev> {
        let mut p = ptr::null_mut();
        let bytes = bytes.max(256);
        let code = unsafe { cudaMallocAsync(&mut p, bytes, s) };
        if code != 0 {
            return Err(format!("{} (allocating {} MiB)", err(code, "cudaMallocAsync"), bytes >> 20));
        }
        Ok(Dev { ptr: p, bytes, stream: Some(s), dev: device().min(DEVICES - 1) })
    }
    pub fn from_host(data: &[u8], s: Stream) -> Result<Dev> {
        let d = Dev::new(data.len())?;
        d.upload(data, s)?;
        Ok(d)
    }
    pub fn upload(&self, data: &[u8], s: Stream) -> Result<()> {
        assert!(data.len() <= self.bytes);
        ck!(cudaMemcpyAsync(self.ptr, data.as_ptr() as P, data.len(), 1, s));
        Ok(())
    }
    pub fn upload_at(&self, offset: usize, data: &[u8], s: Stream) -> Result<()> {
        assert!(offset + data.len() <= self.bytes);
        ck!(cudaMemcpyAsync(self.at(offset), data.as_ptr() as P, data.len(), 1, s));
        Ok(())
    }
    pub fn download(&self, out: &mut [u8], s: Stream) -> Result<()> {
        assert!(out.len() <= self.bytes);
        ck!(cudaMemcpyAsync(out.as_mut_ptr() as M, self.ptr, out.len(), 2, s));
        ck!(cudaStreamSynchronize(s));
        Ok(())
    }
    pub fn zero(&self, s: Stream) -> Result<()> {
        self.fill(0, s)
    }
    pub fn fill(&self, byte: u8, s: Stream) -> Result<()> {
        ck!(cudaMemsetAsync(self.ptr, byte as i32, self.bytes, s));
        Ok(())
    }
    pub fn at(&self, offset: usize) -> M {
        unsafe { (self.ptr as *mut u8).add(offset) as M }
    }
    pub fn f32(&self) -> *mut f32 {
        self.ptr as *mut f32
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        match self.stream {
            Some(s) => unsafe { cudaFreeAsync(self.ptr, s) },
            None => {
                unsafe { cudaFree(self.ptr) };
                LIVE[self.dev].fetch_sub(self.bytes, Relaxed);
                0
            }
        };
    }
}

/// Device-to-device or host<->device copy of `bytes` on a stream.
pub fn copy(dst: M, src: P, bytes: usize, s: Stream) -> Result<()> {
    ck!(cudaMemcpyAsync(dst, src, bytes, 4, s)); // cudaMemcpyDefault: unified addressing decides
    Ok(())
}

/// Copy between two GPUs' memory (through the host when they have no peer access).
pub fn copy_peer(dst: M, dst_device: i32, src: P, src_device: i32, bytes: usize, s: Stream) -> Result<()> {
    ck!(cudaMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, s));
    Ok(())
}

pub fn copy_2d(dst: M, dpitch: usize, src: P, spitch: usize, width: usize, rows: usize, s: Stream) -> Result<()> {
    ck!(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, rows, 4, s));
    Ok(())
}

/// Page-locked host memory, so copies to the GPU run at full PCIe speed and asynchronously.
pub struct Pinned {
    pub ptr: *mut u8,
    pub bytes: usize,
}
unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

impl Pinned {
    pub fn new(bytes: usize) -> Result<Pinned> {
        let mut p = ptr::null_mut();
        let code = unsafe { cudaHostAlloc(&mut p, bytes.max(64), 0) };
        if code != 0 {
            return Err(format!("{} (pinning {} MiB)", err(code, "cudaHostAlloc"), bytes >> 20));
        }
        Ok(Pinned { ptr: p as *mut u8, bytes })
    }
    /// Pinned for every GPU, not only the current one (staging between two GPUs).
    pub fn portable(bytes: usize) -> Result<Pinned> {
        let mut p = ptr::null_mut();
        let code = unsafe { cudaHostAlloc(&mut p, bytes.max(64), 1) }; // cudaHostAllocPortable
        if code != 0 {
            return Err(format!("{} (pinning {} MiB)", err(code, "cudaHostAlloc"), bytes >> 20));
        }
        Ok(Pinned { ptr: p as *mut u8, bytes })
    }
    pub fn slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }
    pub fn slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { cudaFreeHost(self.ptr as M) };
    }
}

pub fn stream() -> Result<Stream> {
    let mut s = ptr::null_mut();
    ck!(cudaStreamCreateWithFlags(&mut s, 1)); // non-blocking
    Ok(s)
}

pub fn sync(s: Stream) -> Result<()> {
    ck!(cudaStreamSynchronize(s));
    Ok(())
}

pub fn event(timing: bool) -> Result<Event> {
    let mut e = ptr::null_mut();
    ck!(cudaEventCreateWithFlags(&mut e, if timing { 0 } else { 2 }));
    Ok(e)
}

pub fn record(e: Event, s: Stream) -> Result<()> {
    ck!(cudaEventRecord(e, s));
    Ok(())
}

pub fn wait(s: Stream, e: Event) -> Result<()> {
    ck!(cudaStreamWaitEvent(s, e, 0));
    Ok(())
}

pub fn event_sync(e: Event) -> Result<()> {
    ck!(cudaEventSynchronize(e));
    Ok(())
}

pub fn elapsed_ms(a: Event, b: Event) -> f32 {
    let mut ms = 0.0;
    unsafe { cudaEventElapsedTime(&mut ms, a, b) };
    ms
}

pub fn lt() -> Result<Lt> {
    let mut h = ptr::null_mut();
    ck!(ig_lt_create(&mut h));
    Ok(h)
}
