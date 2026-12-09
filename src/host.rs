//! CPU helpers: number formats, a scoped parallel loop, and safetensors files mapped into memory.
use crate::cuda::Result;
use memmap2::Mmap;
use std::{
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
};

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Round to nearest even, as the GPU does.
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Round through BF16, the way a PyTorch BF16 op stores its result.
#[inline]
pub fn rb(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

#[inline]
pub fn bf16_at(bytes: &[u8], i: usize) -> f32 {
    bf16_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

/// E4M3 with round to nearest even and saturation to +-448 (cvt.rn.satfinite.e4m3x2.f32).
pub fn e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a.is_nan() {
        return 0x7f;
    }
    if a >= 464.0 {
        return sign | 0x7e; // rounds past 448: saturate (also infinity)
    }
    if a < 0.015625 {
        // Subnormal: multiples of 2^-9; 8 of them is the smallest normal, code 0x08.
        return sign | (a as f64 * 512.0).round_ties_even() as u8;
    }
    let e = ((a.to_bits() >> 23) & 0xff) as i32 - 127;
    let m = (a as f64 / 2f64.powi(e) - 1.0) * 8.0;
    let (mut e, mut q) = (e, m.round_ties_even() as i32);
    if q == 8 {
        e += 1;
        q = 0;
    }
    let code = (e + 7) * 8 + q;
    sign | code.min(0x7e) as u8
}

pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let e = ((b >> 3) & 0xf) as i32;
    let m = (b & 7) as f32;
    if b & 0x7f == 0x7f {
        return f32::NAN;
    }
    sign * if e == 0 { m / 512.0 } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

pub fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8)
}

/// Run f over [0, n) split into contiguous ranges, one per thread.
pub fn par_ranges(n: usize, f: impl Fn(std::ops::Range<usize>) + Sync) {
    let t = threads().min(n.max(1));
    let per = n.div_ceil(t);
    std::thread::scope(|s| {
        for i in 0..t {
            let r = i * per..((i + 1) * per).min(n);
            if !r.is_empty() {
                let f = &f;
                s.spawn(move || f(r));
            }
        }
    });
}

/// Split `out` into chunks of `chunk` elements and fill them in parallel; f gets the chunk index.
pub fn par_chunks<T: Send>(out: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let pieces: Vec<(usize, &mut [T])> = out.chunks_mut(chunk).enumerate().collect();
    let t = threads();
    let mut groups: Vec<Vec<(usize, &mut [T])>> = (0..t).map(|_| Vec::new()).collect();
    for (i, p) in pieces.into_iter().enumerate() {
        groups[i % t].push(p);
    }
    std::thread::scope(|s| {
        for g in groups {
            let f = &f;
            s.spawn(move || {
                for (i, p) in g {
                    f(i, p);
                }
            });
        }
    });
}

pub struct Info {
    file: usize,
    start: usize,
    end: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
}

/// Every tensor of a set of safetensors files, mapped read-only.
pub struct Store {
    maps: Vec<Mmap>,
    index: HashMap<String, Info>,
}

impl Store {
    pub fn open(paths: &[PathBuf]) -> Result<Store> {
        let mut maps = Vec::new();
        let mut index = HashMap::new();
        for (file, path) in paths.iter().enumerate() {
            let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let map = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
            let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
            let header: serde_json::Value = serde_json::from_slice(&map[8..8 + n])
                .map_err(|e| format!("{}: bad safetensors header: {e}", path.display()))?;
            for (name, v) in header.as_object().ok_or("header is not an object")? {
                if name == "__metadata__" {
                    continue;
                }
                let off = &v["data_offsets"];
                let info = Info {
                    file,
                    start: 8 + n + off[0].as_u64().ok_or("offset")? as usize,
                    end: 8 + n + off[1].as_u64().ok_or("offset")? as usize,
                    dtype: v["dtype"].as_str().ok_or("dtype")?.to_string(),
                    shape: v["shape"].as_array().ok_or("shape")?.iter().map(|d| d.as_u64().unwrap() as usize).collect(),
                };
                index.insert(name.clone(), info);
            }
            maps.push(map);
        }
        Ok(Store { maps, index })
    }

    /// All .safetensors files directly inside a directory.
    pub fn open_dir(dir: &Path) -> Result<Store> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no .safetensors files in {}", dir.display()));
        }
        Store::open(&paths)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Result<&Info> {
        self.index.get(name).ok_or_else(|| format!("missing tensor {name}"))
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let i = self.info(name)?;
        Ok(&self.maps[i.file][i.start..i.end])
    }

    /// A BF16 tensor of exactly this shape.
    pub fn bf16(&self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        let i = self.info(name)?;
        if i.dtype != "BF16" || i.shape != shape {
            return Err(format!("{name}: expected BF16 {shape:?}, found {} {:?}", i.dtype, i.shape));
        }
        self.bytes(name)
    }

    /// Any float tensor as f32 values.
    pub fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        let i = self.info(name)?;
        let b = self.bytes(name)?;
        Ok(match i.dtype.as_str() {
            "BF16" => (0..b.len() / 2).map(|j| bf16_at(b, j)).collect(),
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            d => return Err(format!("{name}: unsupported dtype {d}")),
        })
    }

    /// Ask the kernel to read a tensor's pages ahead of use.
    pub fn will_need(&self, name: &str) {
        if let Ok(i) = self.info(name) {
            let page = 4096;
            let start = i.start / page * page;
            let _ = self.maps[i.file].advise_range(memmap2::Advice::WillNeed, start, i.end - start);
        }
    }
}

/// y[r][j] = rb(sum_k x[r][k] * w[j][k] + b[j]): a BF16 Linear evaluated on the CPU for a few rows,
/// accumulating in f32 like a tensor-core GEMM. w is BF16 bytes (n x k), x is rows x k.
pub fn linear(x: &[f32], rows: usize, w: &[u8], bias: Option<&[u8]>, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * k);
    assert_eq!(w.len(), n * k * 2);
    let mut y = vec![0f32; rows * n];
    // Transposed result buffer per thread chunk of output columns.
    let chunk = 64;
    let mut cols = vec![0f32; n * rows];
    par_chunks(&mut cols, chunk * rows, |c, out| {
        let mut wf = vec![0f32; k];
        for (jj, o) in out.chunks_mut(rows).enumerate() {
            let j = c * chunk + jj;
            let wr = &w[j * k * 2..(j + 1) * k * 2];
            for (i, v) in wf.iter_mut().enumerate() {
                *v = bf16_at(wr, i);
            }
            let b = bias.map_or(0.0, |b| bf16_at(b, j));
            for (r, o) in o.iter_mut().enumerate() {
                let xr = &x[r * k..(r + 1) * k];
                let mut acc = [0f32; 8];
                for (xs, ws) in xr.chunks_exact(8).zip(wf.chunks_exact(8)) {
                    for l in 0..8 {
                        acc[l] += xs[l] * ws[l];
                    }
                }
                let mut s: f32 = acc.iter().sum();
                for l in (k / 8) * 8..k {
                    s += xr[l] * wf[l];
                }
                *o = rb(s + b);
            }
        }
    });
    for j in 0..n {
        for r in 0..rows {
            y[r * n + j] = cols[j * rows + r];
        }
    }
    y
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Bytes of a slice of plain numbers.
pub fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub fn round_up(x: usize, to: usize) -> usize {
    x.div_ceil(to) * to
}
