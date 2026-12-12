//! The transformer split across two GPUs by rows of the sequence. GPU A takes rows [0, s): the text and reference rows
//! and the first image rows; GPU B the rest. Everything but attention works row by row, so each GPU runs its rows
//! through every block with its own copy of the weights. For attention each quantizes its rows' K and V, as the
//! one-GPU kernel would, packs them into one contiguous buffer and copies them to the other through pinned host memory
//! (GeForce cards have no peer access; 2D copies of 2 KB rows into a GPU run at half speed), in chunks of heads so that
//! the hops overlap; then each computes attention for its own queries over all keys.
//! s is a multiple of 64, so V's per-32-key scales and the query tiles fall as on one GPU.
//! Where s falls changes the time, not the image: each GPU gets the rows it finishes in the same time as the other.
use crate::{
    cuda::{self, Event, Pinned, Result, Stream},
    dit::{Dit, Rows, HEAD, HEADS, LATENT},
    gpus::Card,
    schedule::{DIM, LAYERS},
    stack::Ctx,
};

/// Chunks of heads per copy (18 heads: 6 each).
const CHUNKS: usize = 3;

/// One row through one layer on a 36-multiprocessor card (RTX 5060 Ti), in microseconds: ROW_US, plus ROW_US_PER_ROW
/// for every row of the sequence it attends to. Measured: 4.36 at 1024x1024, 6.08 at 2048x2048 (one GPU, FP8).
const REF_SMS: f64 = 36.0;
const ROW_US: f64 = 3.77;
const ROW_US_PER_ROW: f64 = 1.40e-4;

/// One GPU's streams and events for the copies.
struct Side {
    device: i32,
    down: Stream,
    up: Stream,
    /// Per chunk of heads: its rows packed, copied out to the host, the other GPU's copied in. Its attention done
    /// (the receive buffer may be written again).
    packed: [Event; CHUNKS],
    sent: [Event; CHUNKS],
    got: [Event; CHUNKS],
    attended: Event,
    finished: Event,
    /// Host staging for its rows, one per layer parity.
    stage: [Option<Pinned>; 2],
}
// CUDA handles may be used from any thread (each thread sets its device first).
unsafe impl Send for Side {}

impl Side {
    fn new(device: i32) -> Result<Side> {
        cuda::set_device(device)?;
        let ev = || cuda::event(false);
        Ok(Side {
            device,
            down: cuda::stream()?,
            up: cuda::stream()?,
            packed: [ev()?, ev()?, ev()?],
            sent: [ev()?, ev()?, ev()?],
            got: [ev()?, ev()?, ev()?],
            attended: ev()?,
            finished: ev()?,
            stage: [None, None],
        })
    }
}

/// The second GPU's copy of the transformer, and the copy machinery.
pub struct Split {
    pub ctx: Ctx,
    pub dit: Dit,
    sides: [Side; 2],
    /// Each GPU's speed against a 36-multiprocessor card, and its link from RAM (GB/s).
    speed: [f64; 2],
    link: [f64; 2],
}

/// Where K, its scales, V^T and its scales sit in the attention buffers (bytes from their starts).
#[derive(Clone, Copy)]
struct Layout {
    npad: usize,
    k: usize,
    sk: usize,
    vt: usize,
    sf: usize,
}

/// One 2D piece of a chunk: (offset in the Q/K or V buffer, pitch, width, rows, in the V buffer).
fn pieces(lay: Layout, a: usize, b: usize, h0: usize, h1: usize) -> [(usize, usize, usize, usize, bool); 4] {
    let (np, w, hs) = (lay.npad, b - a, h1 - h0);
    [
        (lay.k + (h0 * np + a) * HEAD, np * HEAD, w * HEAD, hs, false),
        (lay.sk + (h0 * np + a) * 4, np * 4, w * 4, hs, false),
        (lay.vt + h0 * HEAD * np + a, np, w, hs * HEAD, true),
        (lay.sf + (h0 * (np / 32) + a / 32) * HEAD, (np / 32) * HEAD, (w / 32) * HEAD, hs, true),
    ]
}

/// Packed bytes for rows [a, b).
fn stage_bytes(a: usize, b: usize) -> usize {
    let w = b - a;
    HEADS * (w * (2 * HEAD + 4) + (w / 32) * HEAD)
}

/// Where each chunk of heads starts in the packed rows [a, b), and the end.
fn chunk_offsets(lay: Layout, a: usize, b: usize) -> [usize; CHUNKS + 1] {
    let mut at = [0; CHUNKS + 1];
    for c in 0..CHUNKS {
        let (h0, h1) = (c * HEADS / CHUNKS, (c + 1) * HEADS / CHUNKS);
        at[c + 1] = at[c] + pieces(lay, a, b, h0, h1).iter().map(|p| p.2 * p.3).sum::<usize>();
    }
    at
}

impl Split {
    /// Loads the transformer onto `helper` as well (whole, in `fmt`), from `model`, to split with `main`.
    pub fn load(model: &std::path::Path, fmt: crate::stack::Format, main: &Card, helper: &Card) -> Result<Split> {
        cuda::set_device(helper.index)?;
        let ctx = Ctx::new()?;
        let dit = Dit::load(model, fmt, 0, &ctx)?;
        let sides = [Side::new(main.index)?, Side::new(helper.index)?];
        cuda::set_device(main.index)?;
        let speed = [main.sms as f64 / REF_SMS, helper.sms as f64 / REF_SMS];
        Ok(Split { ctx, dit, sides, speed, link: [main.link, helper.link] })
    }

    /// The main GPU's share of an n-row sequence, so that both finish a layer together. Rows take time by the GPU's
    /// multiprocessors, and every row of the helper's costs it more where its link is slower than the main GPU's:
    /// its own rows' keys and values and the main GPU's both cross it. On two RTX 5060 Ti, x16 and x4, this gives
    /// 0.64 at 1024x1024 and 0.60 at 2048x2048, where a sweep measured the best steps at 0.63 and 0.60.
    pub fn share(&self, n: usize) -> f64 {
        let row = ROW_US + ROW_US_PER_ROW * n as f64;
        let (main, helper) = (row / self.speed[0], row / self.speed[1]);
        let bytes = stage_bytes(0, 64) as f64 / 64.0;
        let link = 2.0 * bytes * (1.0 / self.link[1] - 1.0 / self.link[0]) / 1e3; // bytes / (GB/s) = ns
        ((helper + link) / (main + helper)).clamp(0.2, 0.8)
    }

    /// First row of the second GPU's share, if the split works for this sequence: both shares need rows, and the
    /// first one all of the text and reference rows. Any multiple of 64 gives the same image.
    pub fn boundary(&self, n_cond: usize, n_img: usize) -> Option<usize> {
        let n = n_cond + n_img;
        let s = ((n as f64 * self.share(n)) as usize).next_multiple_of(64).max((n_cond + 1).next_multiple_of(64));
        (s < n).then_some(s)
    }

    /// All sampling steps for `run` (set up on the main GPU by dit0.begin); leaves the latents in run.z there.
    /// Ok(false), with nothing done, when the second GPU is short of memory for this request (another process took
    /// some): the caller runs it on the main GPU alone.
    pub fn sample(&mut self, dit0: &mut Dit, ctx0: &Ctx, run: &crate::dit::Run, mut on_step: impl FnMut(usize))
                  -> Result<bool> {
        let (n_cond, n_img) = (run.n_cond, run.n_img());
        let n = n_cond + n_img;
        let s = self.boundary(n_cond, n_img).ok_or("this sequence cannot be split")?;
        let npad = n.next_multiple_of(64);
        let (mut k, mut sk, mut vt, mut sf) = (0, 0, 0, 0);
        unsafe { cuda::ig_attention8_layout(n as i32, HEADS as i32, &mut k, &mut sk, &mut vt, &mut sf) };
        let lay = Layout { npad, k, sk, vt, sf };
        let range = [(0, s), (s, npad)];
        let img = [s - n_cond, n - s];
        let steps = run.dts.len();
        let (main, other) = (self.sides[0].device, self.sides[1].device);
        let offs = [chunk_offsets(lay, range[0].0, range[0].1), chunk_offsets(lay, range[1].0, range[1].1)];

        // The staging and the second GPU's buffers: its rope table, modulations, its image rows' latents.
        let s1 = self.ctx.s;
        let helper = (|| -> Result<_> {
            for (i, side) in self.sides.iter_mut().enumerate() {
                let need = stage_bytes(range[i].0, range[i].1);
                for st in side.stage.iter_mut() {
                    if st.as_ref().is_none_or(|p| p.bytes < need) {
                        *st = None;
                        *st = Some(Pinned::portable(need)?);
                    }
                }
            }
            cuda::set_device(other)?;
            let dup = |src: &cuda::Dev, off: usize, bytes: usize| -> Result<cuda::Dev> {
                let d = cuda::Dev::temp(bytes, s1)?;
                cuda::copy_peer(d.ptr, other, src.at(off), main, bytes, s1)?;
                Ok(d)
            };
            let cs1 = dup(&run.cs, 0, run.cs.bytes)?;
            let mods1 = dup(&run.mods, 0, run.mods.bytes)?;
            let last1 = dup(&run.last, 0, run.last.bytes)?;
            let z1 = dup(&run.z, img[0] * LATENT * 4, img[1] * LATENT * 4)?;
            let zb1 = dup(&run.zb, img[0] * LATENT * 2, img[1] * LATENT * 2)?;
            let rows1 = Rows::new(n - s, img[1], n, s1)?;
            let (send1, recv1) = (cuda::Dev::temp(offs[1][CHUNKS], s1)?, cuda::Dev::temp(offs[0][CHUNKS], s1)?);
            cuda::sync(s1)?;
            Ok((cs1, mods1, last1, z1, zb1, rows1, send1, recv1))
        })();
        let (cs1, mods1, last1, z1, zb1, rows1, send1, recv1) = match helper {
            Ok(b) => b,
            Err(e) => {
                cuda::set_device(main)?;
                if !e.contains("CUDA error 2 (") {
                    return Err(e);
                }
                cuda::clear_error();
                eprintln!("GPU {other} is short of memory for this request ({e}): GPU {main} runs it alone");
                return Ok(false);
            }
        };
        cuda::set_device(other)?;
        self.dit.stack.start(steps * LAYERS)?;
        cuda::set_device(main)?;
        let rows0 = Rows::new(s, img[0], n, ctx0.s)?;
        let (send0, recv0) = (cuda::Dev::temp(offs[0][CHUNKS], ctx0.s)?, cuda::Dev::temp(offs[1][CHUNKS], ctx0.s)?);
        let send = [send0.ptr as usize, send1.ptr as usize];
        let recv = [recv0.ptr as usize, recv1.ptr as usize];
        dit0.stack.start(steps * LAYERS)?;

        let dits: [&mut Dit; 2] = [dit0, &mut self.dit];
        let ctxs = [ctx0, &self.ctx];
        let rows = [&rows0, &rows1];
        let cs = [run.cs.f32(), cs1.f32()];
        let mods = [run.mods.f32(), mods1.f32()];
        let last = [run.last.f32(), last1.f32()];
        let z = [run.z.f32(), z1.f32()];
        let zb = [run.zb.ptr, zb1.ptr];
        let qk = [rows0.qk.ptr as usize, rows1.qk.ptr as usize];
        let vb = [rows0.vb.ptr as usize, rows1.vb.ptr as usize];
        let sides = &self.sides;
        for step in 0..steps {
            for i in 0..2 {
                cuda::set_device(sides[i].device)?;
                let cond = if i == 0 { n_cond } else { 0 };
                let zb_in = zb[i] as *const std::ffi::c_void;
                dits[i].rows_embed(ctxs[i], rows[i], (i == 0).then_some(&run.h_cond), cond, zb_in, img[i], n_img)?;
            }
            for l in 0..LAYERS {
                let g = step * LAYERS + l;
                let par = g % 2;
                let mut base = [std::ptr::null(); 2];
                for i in 0..2 {
                    let side = &sides[i];
                    cuda::set_device(side.device)?;
                    let st = ctxs[i].s;
                    base[i] = dits[i].stack.get(g, st)?;
                    let m = unsafe { mods[i].add(g * 4 * DIM) };
                    dits[i].rows_pre(ctxs[i], base[i], m, rows[i], range[i].0, range[i].1, n, cs[i])?;
                    // Its own rows: packed chunk by chunk on the GPU, each chunk copied out whole.
                    let host = side.stage[par].as_ref().unwrap().ptr;
                    let at = offs[i];
                    for c in 0..CHUNKS {
                        let (h0, h1) = (c * HEADS / CHUNKS, (c + 1) * HEADS / CHUNKS);
                        let mut off = at[c];
                        for (pos, pitch, w, r, in_v) in pieces(lay, range[i].0, range[i].1, h0, h1) {
                            let src = (if in_v { vb[i] } else { qk[i] }) + pos;
                            cuda::copy_2d((send[i] + off) as _, w, src as _, pitch, w, r, st)?;
                            off += w * r;
                        }
                        cuda::record(side.packed[c], st)?;
                        cuda::wait(side.down, side.packed[c])?;
                        let bytes = at[c + 1] - at[c];
                        cuda::copy(unsafe { host.add(at[c]) } as _, (send[i] + at[c]) as _, bytes, side.down)?;
                        cuda::record(side.sent[c], side.down)?;
                    }
                }
                for i in 0..2 {
                    let (side, from) = (&sides[i], &sides[1 - i]);
                    cuda::set_device(side.device)?;
                    let st = ctxs[i].s;
                    // The other GPU's rows come in whole once this GPU's previous attention is done with the receive
                    // buffer, and are unpacked chunk by chunk as they land.
                    cuda::wait(side.up, side.attended)?;
                    let host = from.stage[par].as_ref().unwrap().ptr;
                    let at = offs[1 - i];
                    for c in 0..CHUNKS {
                        cuda::wait(side.up, from.sent[c])?;
                        let bytes = at[c + 1] - at[c];
                        cuda::copy((recv[i] + at[c]) as _, unsafe { host.add(at[c]) } as _, bytes, side.up)?;
                        cuda::record(side.got[c], side.up)?;
                    }
                    for c in 0..CHUNKS {
                        cuda::wait(st, side.got[c])?;
                        let (h0, h1) = (c * HEADS / CHUNKS, (c + 1) * HEADS / CHUNKS);
                        let mut off = at[c];
                        for (pos, pitch, w, r, in_v) in pieces(lay, range[1 - i].0, range[1 - i].1, h0, h1) {
                            let dst = (if in_v { vb[i] } else { qk[i] }) + pos;
                            cuda::copy_2d(dst as _, pitch, (recv[i] + off) as _, w, w, r, st)?;
                            off += w * r;
                        }
                    }
                    // Its own rows have left before the next layer packs over them.
                    cuda::wait(st, side.sent[CHUNKS - 1])?;
                    let m = unsafe { mods[i].add(g * 4 * DIM) };
                    dits[i].rows_post(ctxs[i], base[i], m, rows[i], range[i].0, range[i].1, n,
                                      || cuda::record(side.attended, st))?;
                    dits[i].stack.release(g, st)?;
                }
            }
            for i in 0..2 {
                cuda::set_device(sides[i].device)?;
                let cond = if i == 0 { n_cond } else { 0 };
                let lst = unsafe { last[i].add(step * DIM) };
                dits[i].rows_final(ctxs[i], rows[i], cond, img[i], n_img, lst, z[i], run.dts[step], zb[i])?;
            }
            cuda::set_device(main)?;
            on_step(step);
        }
        // The second GPU's latents join the first's.
        cuda::set_device(other)?;
        cuda::record(sides[1].finished, self.ctx.s)?;
        dits[1].stack.close()?;
        cuda::set_device(main)?;
        cuda::wait(ctx0.s, sides[1].finished)?;
        cuda::copy_peer(run.z.at(img[0] * LATENT * 4), main, z1.ptr, other, img[1] * LATENT * 4, ctx0.s)?;
        cuda::sync(ctx0.s)?;
        dits[0].stack.close()?;
        drop((rows0, send0, recv0));
        cuda::set_device(other)?;
        drop((rows1, send1, recv1, cs1, mods1, last1, z1, zb1));
        cuda::sync(self.ctx.s)?;
        cuda::set_device(main)?;
        Ok(true)
    }
}
