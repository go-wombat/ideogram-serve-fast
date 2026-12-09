//! After an edit, restore the pixels the edit did not change from the reference image.
//! A port of the reference implementation's diff_snapback (OpenCV: GaussianBlur, distanceTransform
//! with the 5x5 L2 mask, elliptical dilation, float RGB <-> CIE Lab).
use crate::host;

const CHANGE_THRESHOLD: f32 = 15.0;
const BLUR: f64 = 8.0;
const FEATHER: f32 = 60.0;

/// `out` and `reference` are RGB bytes of the same w x h image; returns the blended image.
pub fn snapback(out: &[u8], reference: &[u8], w: usize, h: usize) -> Vec<u8> {
    let n = w * h;
    let mut d: Vec<f32> = (0..n)
        .map(|p| {
            (0..3).map(|c| (out[3 * p + c] as f32 - reference[3 * p + c] as f32).abs()).sum::<f32>() / 3.0
        })
        .collect();
    d = gaussian_blur(&d, w, h, BLUR);
    let core: Vec<bool> = d.iter().map(|&v| v >= CHANGE_THRESHOLD).collect();
    let dist = distance_5x5(&core, w, h);
    let alpha: Vec<f32> = dist
        .iter()
        .map(|&t| {
            let a = (1.0 - t / FEATHER).clamp(0.0, 1.0);
            a * a * (3.0 - 2.0 * a)
        })
        .collect();

    // Shade match: shift the output's Lab means on a ring around the changed region to the reference's.
    let mut shaded: Option<Vec<u8>> = None;
    if core.iter().any(|&c| c) {
        let r = FEATHER.round() as usize;
        let grown = dilate_ellipse(&core, w, h, r);
        let ring: Vec<bool> = grown.iter().zip(&core).map(|(&g, &c)| g && !c).collect();
        if ring.iter().filter(|&&x| x).count() > 50 {
            let lo: Vec<[f32; 3]> = (0..n).map(|p| rgb_to_lab(&out[3 * p..3 * p + 3])).collect();
            let lr: Vec<[f32; 3]> = (0..n).map(|p| rgb_to_lab(&reference[3 * p..3 * p + 3])).collect();
            let mut shift = [0f32; 3];
            let count = ring.iter().filter(|&&x| x).count() as f64;
            for c in 0..3 {
                let (mut so, mut sr) = (0f64, 0f64);
                for p in (0..n).filter(|&p| ring[p]) {
                    so += lo[p][c] as f64;
                    sr += lr[p][c] as f64;
                }
                shift[c] = (sr / count - so / count) as f32;
            }
            let mut v = vec![0u8; 3 * n];
            for p in 0..n {
                let lab = [lo[p][0] + shift[0], lo[p][1] + shift[1], lo[p][2] + shift[2]];
                v[3 * p..3 * p + 3].copy_from_slice(&lab_to_rgb(lab));
            }
            shaded = Some(v);
        }
    }
    let o = shaded.as_deref().unwrap_or(out);
    let mut res = vec![0u8; 3 * n];
    for p in 0..n {
        let a = alpha[p];
        for c in 0..3 {
            let v = reference[3 * p + c] as f32 * (1.0 - a) + o[3 * p + c] as f32 * a;
            res[3 * p + c] = v.clamp(0.0, 255.0) as u8;
        }
    }
    res
}

/// OpenCV GaussianBlur with ksize (0, 0) on a float image: 2 * round(4 sigma) + 1 taps, reflect-101 border.
fn gaussian_blur(x: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let k = ((sigma * 8.0 + 1.0).round() as usize) | 1;
    let r = (k / 2) as isize;
    let mut kern: Vec<f64> = (0..k).map(|i| (-((i as f64 - r as f64).powi(2)) / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f64 = kern.iter().sum();
    kern.iter_mut().for_each(|v| *v /= sum);
    let kern: Vec<f32> = kern.iter().map(|&v| v as f32).collect();
    let reflect = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let mut i = i;
        while i < 0 || i >= n {
            i = if i < 0 { -i } else { 2 * (n - 1) - i };
        }
        i as usize
    };
    let mut tmp = vec![0f32; w * h];
    host::par_chunks(&mut tmp, w, |y, row| {
        for (xx, o) in row.iter_mut().enumerate() {
            let mut s = 0f32;
            for (t, kv) in kern.iter().enumerate() {
                s += kv * x[y * w + reflect(xx as isize + t as isize - r, w)];
            }
            *o = s;
        }
    });
    let mut out = vec![0f32; w * h];
    host::par_chunks(&mut out, w, |y, row| {
        for (xx, o) in row.iter_mut().enumerate() {
            let mut s = 0f32;
            for (t, kv) in kern.iter().enumerate() {
                s += kv * tmp[reflect(y as isize + t as isize - r, h) * w + xx];
            }
            *o = s;
        }
    });
    out
}

/// Distance from each pixel outside `core` to the nearest core pixel (0 inside), using the 5x5
/// chamfer mask OpenCV uses for DIST_L2 (weights 1, 1.4, 2.1969). Large where there is no core.
fn distance_5x5(core: &[bool], w: usize, h: usize) -> Vec<f32> {
    const A: f32 = 1.0;
    const B: f32 = 1.4;
    const C: f32 = 2.1969;
    const FAR: f32 = 1e7;
    let mut d: Vec<f32> = core.iter().map(|&c| if c { 0.0 } else { FAR }).collect();
    let at = |d: &Vec<f32>, y: isize, x: isize| -> f32 {
        if y < 0 || x < 0 || y >= h as isize || x >= w as isize { FAR } else { d[y as usize * w + x as usize] }
    };
    let fwd = [(-2, -1, C), (-2, 1, C), (-1, -2, C), (-1, -1, B), (-1, 0, A), (-1, 1, B), (-1, 2, C), (0, -1, A)];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let i = y as usize * w + x as usize;
            if d[i] > 0.0 {
                let m = fwd.iter().map(|&(dy, dx, c)| at(&d, y + dy, x + dx) + c).fold(d[i], f32::min);
                d[i] = m;
            }
        }
    }
    for y in (0..h as isize).rev() {
        for x in (0..w as isize).rev() {
            let i = y as usize * w + x as usize;
            if d[i] > 0.0 {
                let m = fwd.iter().map(|&(dy, dx, c)| at(&d, y - dy, x - dx) + c).fold(d[i], f32::min);
                d[i] = m;
            }
        }
    }
    d
}

/// Binary dilation by OpenCV's MORPH_ELLIPSE element of size (2r + 1) x (2r + 1).
fn dilate_ellipse(src: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    // Row offset dy covers columns within round(sqrt(r^2 - dy^2)).
    let half: Vec<usize> = (0..=2 * r)
        .map(|i| {
            let dy = i as f64 - r as f64;
            (r as f64 * ((r * r) as f64 - dy * dy).max(0.0).sqrt() / r as f64).round() as usize
        })
        .collect();
    // Prefix counts per row, so each window test is O(1).
    let mut pre = vec![0u32; h * (w + 1)];
    for y in 0..h {
        for x in 0..w {
            pre[y * (w + 1) + x + 1] = pre[y * (w + 1) + x] + src[y * w + x] as u32;
        }
    }
    let mut out = vec![false; w * h];
    host::par_chunks(&mut out, w, |y, row| {
        for (i, &hw) in half.iter().enumerate() {
            let sy = y as isize + i as isize - r as isize;
            if sy < 0 || sy >= h as isize {
                continue;
            }
            let p = &pre[sy as usize * (w + 1)..(sy as usize + 1) * (w + 1)];
            for (x, o) in row.iter_mut().enumerate() {
                if !*o {
                    let (a, b) = (x.saturating_sub(hw), (x + hw + 1).min(w));
                    *o = p[b] > p[a];
                }
            }
        }
    });
    out
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// OpenCV COLOR_RGB2Lab on float input in [0, 1] (D65, sRGB gamma).
fn rgb_to_lab(px: &[u8]) -> [f32; 3] {
    let [r, g, b] = [0, 1, 2].map(|c| srgb_to_linear(px[c] as f32 / 255.0));
    let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.950456;
    let y = 0.212671 * r + 0.715160 * g + 0.072169 * b;
    let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.088754;
    let f = |t: f32| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
    let l = if y > 0.008856 { 116.0 * y.cbrt() - 16.0 } else { 903.3 * y };
    [l, 500.0 * (f(x) - f(y)), 200.0 * (f(y) - f(z))]
}

/// OpenCV COLOR_Lab2RGB to float, then clip to [0, 1], scale to 255 and round.
fn lab_to_rgb(lab: [f32; 3]) -> [u8; 3] {
    let [l, a, b] = lab;
    let (y, fy) = if l <= 7.9996 {
        let y = l / 903.3;
        (y, 7.787 * y + 16.0 / 116.0)
    } else {
        let fy = (l + 16.0) / 116.0;
        (fy * fy * fy, fy)
    };
    let inv = |f: f32| if f > 0.206893 { f * f * f } else { (f - 16.0 / 116.0) / 7.787 };
    let x = inv(a / 500.0 + fy) * 0.950456;
    let z = inv(fy - b / 200.0) * 1.088754;
    let rgb = [
        3.240479 * x - 1.53715 * y - 0.498535 * z,
        -0.969256 * x + 1.875991 * y + 0.041556 * z,
        0.055648 * x - 0.204043 * y + 1.057311 * z,
    ];
    rgb.map(|c| (linear_to_srgb(c.clamp(0.0, 1.0)).clamp(0.0, 1.0) * 255.0).round() as u8)
}
