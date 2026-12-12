//! Which GPUs to use, decided at start (README, Two GPUs). Every card the process sees takes part unless it cannot
//! help; the log says in one line why one stays out.
//!
//! - split (the default): every request runs on two cards, each computing a share of the image rows. The lead also
//!   streams the text encoder from RAM and decodes the image, so it is the card with the fastest link to RAM.
//! - parallel: one engine per card, each taking its own requests.
//! - off: the lead card alone.
use crate::cuda::{self, Dev, Pinned, Result};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Split,
    Parallel,
    Off,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Mode> {
        match s {
            "split" => Ok(Mode::Split),
            "parallel" => Ok(Mode::Parallel),
            "off" => Ok(Mode::Off),
            _ => Err(format!("multi-gpu must be split, parallel or off, not {s}")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Split => "split",
            Mode::Parallel => "parallel",
            Mode::Off => "off",
        }
    }
}

/// The least a helper's link may move from RAM, GB/s. The split copies every layer's keys and values both ways: on a
/// PCIe 4.0 x4 link (7 GB/s) that took about a quarter of a step at 1024x1024, and at half that speed it would cost
/// about what the second card saves.
pub const MIN_HELPER_LINK: f64 = 5.0;

#[derive(Clone, Debug)]
pub struct Card {
    pub index: i32,
    pub name: String,
    pub major: i32,
    pub sms: i32,
    pub total: usize,
    /// Copy speed from pinned RAM to the card, GB/s; 0 when not measured.
    pub link: f64,
}

impl Card {
    fn read(index: i32) -> Result<Card> {
        cuda::set_device(index)?;
        let (major, _) = cuda::compute_capability(index)?;
        let name = cuda::device_name(index);
        let name = name.trim_start_matches("NVIDIA ").trim_start_matches("GeForce ").to_string();
        Ok(Card { index, name, major, sms: cuda::sm_count(index)?, total: cuda::mem_info().1, link: 0.0 })
    }

    pub fn label(&self) -> String {
        let link = if self.link > 0.0 { format!(", {:.1} GB/s from RAM", self.link) } else { String::new() };
        // CUDA reports a little under the size on the box (15.5 GiB for a 16 GB card).
        let gib = (self.total as f64 / (1u64 << 30) as f64).ceil();
        format!("GPU {} ({}, {} SMs, {gib:.0} GB{link})", self.index, self.name, self.sms)
    }
}

/// Copy speed from pinned RAM to the card: the best of three copies of `host`, after one to warm up.
fn link(index: i32, host: &Pinned) -> Result<f64> {
    cuda::set_device(index)?;
    let s = cuda::stream()?;
    let d = Dev::new(host.bytes)?;
    let mut best = f64::MAX;
    for i in 0..4 {
        let t = Instant::now();
        cuda::copy(d.ptr, host.ptr as _, host.bytes, s)?;
        cuda::sync(s)?;
        if i > 0 {
            best = best.min(t.elapsed().as_secs_f64());
        }
    }
    Ok(host.bytes as f64 / best / 1e9)
}

/// The cards to use, lead first, then the others by link speed. The lead is `lead` when the options name one, else
/// the card with the fastest link (links within 10% count as the same; then more multiprocessors, more memory, the
/// lower number). With `off` or one card only the lead is read and nothing is measured.
pub fn cards(mode: Mode, lead: Option<i32>) -> Result<Vec<Card>> {
    let n = cuda::device_count()?;
    if let Some(l) = lead.filter(|&l| l < 0 || l >= n) {
        return Err(format!("there is no GPU {l}: this process sees {n}"));
    }
    if mode == Mode::Off || n == 1 {
        return Ok(vec![Card::read(lead.unwrap_or(0))?]);
    }
    let host = Pinned::portable(64 << 20)?;
    let mut all = Vec::new();
    for i in 0..n {
        let mut c = Card::read(i)?;
        c.link = link(i, &host)?;
        all.push(c);
    }
    let best = all.iter().map(|c| c.link).fold(0.0, f64::max);
    let lead = lead.unwrap_or_else(|| {
        all.iter()
            .filter(|c| c.link >= 0.9 * best)
            .min_by_key(|c| (-c.sms, -((c.total >> 30) as i64), c.index))
            .map_or(0, |c| c.index)
    });
    let at = all.iter().position(|c| c.index == lead).unwrap_or(0);
    let mut out = vec![all.remove(at)];
    all.sort_by(|a, b| b.link.total_cmp(&a.link));
    out.extend(all);
    Ok(out)
}

/// Why `c` cannot help `lead` with the split, if it cannot; `weights`: the transformer's bytes on a GPU.
pub fn unfit_helper(lead: &Card, c: &Card, weights: usize) -> Result<Option<String>> {
    if c.major != 12 {
        return Ok(Some("the FP8 transformer runs on sm_120 cards only (RTX 50, RTX PRO Blackwell)".into()));
    }
    if c.link < MIN_HELPER_LINK {
        return Ok(Some(format!("its link moves {:.1} GB/s from RAM; the split needs {MIN_HELPER_LINK:.0}", c.link)));
    }
    if 2 * c.sms < lead.sms {
        return Ok(Some(format!("{} multiprocessors, under half the lead's {}", c.sms, lead.sms)));
    }
    cuda::set_device(c.index)?;
    let free = cuda::mem_info().0;
    if free < weights + (1 << 30) {
        return Ok(Some(format!("{:.1} GB free; the transformer needs {:.1} GB and room to work", free as f64 / 1e9,
                               weights as f64 / 1e9)));
    }
    Ok(None)
}

/// Lets go of the cards not in `used`: their contexts and the probe's memory.
pub fn release(cards: &[Card], used: &[i32]) -> Result<()> {
    for c in cards.iter().filter(|c| !used.contains(&c.index)) {
        cuda::set_device(c.index)?;
        cuda::reset_device();
    }
    cuda::set_device(used[0])
}

/// RAM this process may still pin, bytes: what the kernel reports available, within the container's memory limit.
pub fn ram_available() -> Option<usize> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: usize = info.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse().ok()?;
    let mut avail = kib << 10;
    let read = |f: &str| std::fs::read_to_string(format!("/sys/fs/cgroup/{f}")).ok()?.trim().parse::<usize>().ok();
    if let (Some(max), Some(cur)) = (read("memory.max"), read("memory.current")) {
        avail = avail.min(max.saturating_sub(cur));
    }
    Some(avail)
}
