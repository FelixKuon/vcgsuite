//! Globale Wellengrenzen Q3, T3 und M3 (`vcgsuite.annotation.global_boundaries`) und das gleitende Perzentil der R-Zacken-Suche.
use crate::geom::*;

/// Toleranz von Fenstergrenzen und Gleichstaenden [s], wie `vcgsuite._timeaxis.EDGE_S`.
pub const EDGE_S: f64 = 1e-6;
/// Erster Abtastpunkt mit t >= x (wie `first_index`).
pub fn first_index(t: &[f64], x: f64) -> usize { let y = x - EDGE_S; t.partition_point(|&a| a < y) }

const NAN: f64 = f64::NAN;

fn left(t: &[f64], x: f64) -> usize { first_index(t, x) }
fn ix(t: &[f64], x: f64) -> usize { left(t, x).min(t.len() - 1) }

/// Raumgeschwindigkeit |dV/dt| wie `np.gradient(Vs, axis=0) * fs`.
pub fn speed(vs: &[V3], fs: f64) -> Vec<f64> {
    let n = vs.len();
    (0..n).map(|i| {
        let g = if i == 0 { sub(vs[1], vs[0]) } else if i == n - 1 { sub(vs[n - 1], vs[n - 2]) } else { scale(sub(vs[i + 1], vs[i - 1]), 0.5) };
        norm(scale(g, fs))
    }).collect()
}

/// Erster Punkt des ersten Laufs von `need` Werten unter `thr` auf dem Weg `path`.
fn first_run(s: &[f64], path: impl Iterator<Item = usize>, thr: f64, need: usize) -> Option<usize> {
    let (mut run, mut j0) = (0, 0);
    for j in path {
        if s[j] < thr {
            if run == 0 { j0 = j; }
            run += 1;
            if run >= need { return Some(j0); }
        } else { run = 0; }
    }
    None
}

/// Q3: QRS-Beginn und -Ende einer R-Zacke; `s` = Raumgeschwindigkeit.
pub fn q3(t: &[f64], s: &[f64], r: f64, fs: f64, on_g: f64, off_g: f64) -> [f64; 2] {
    let ir = ix(t, r);
    let smax = s[ix(t, r - 0.060)..=ix(t, r + 0.060)].iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let at = |j: Option<usize>| j.map_or(NAN, |j| t[j]);
    [at(first_run(s, (ix(t, r - 0.150)..=ir).rev(), on_g * smax, (0.006 * fs) as usize)),
     at(first_run(s, ir..=ix(t, r + 0.200), off_g * smax, (0.008 * fs) as usize))]
}

/// Mittelvektor des flachsten 20-ms-Fensters vor dem QRS (`cs` = kumulierte Weglaenge).
pub fn t3_base(t: &[f64], vs: &[V3], cs: &[f64], r: f64, fs: f64) -> V3 {
    let (w, step) = ((0.020 * fs) as usize, ((0.002 * fs) as usize).max(1));
    let (lo, hi) = (ix(t, r - 0.150), ix(t, r - 0.030));
    let (mut best, mut i0) = (f64::INFINITY, lo);
    for i in (lo..hi.saturating_sub(w).max(lo + 1)).step_by(step) {
        if i + w > cs.len() { break; }
        let d = cs[i + w - 1] - cs[i];
        if d < best { best = d; i0 = i; }
    }
    mean(&vs[i0..(i0 + w).min(vs.len())])
}

/// T3: T-Ende per Tangente am absteigenden Schenkel von |V − b(t)|; `next` = (R, Grundlinie) des folgenden Schlags.
pub fn t3(t: &[f64], vs: &[V3], r: f64, base: V3, next: Option<(f64, V3)>, fs: f64) -> f64 {
    let a = ix(t, r + 0.150);
    let (z, e) = match next {
        Some((rn, _)) => (ix(t, r + (0.7 * (rn - r)).min(0.600)), ix(t, rn - 0.030)),
        None => (ix(t, r + 0.600), ix(t, r + 0.900)),
    };
    if z <= a || e < a { return NAN; }
    let tt = &t[a..=e];
    let d: Vec<f64> = (0..tt.len()).map(|i| {
        let b = match next { Some((rn, bn)) => add(base, scale(sub(bn, base), (tt[i] - r) / (rn - r))), None => base };
        norm(sub(vs[a + i], b))
    }).collect();
    let mut ja = 0;
    for i in 1..(z - a + 1).min(d.len()) { if d[i] > d[ja] { ja = i; } }
    let lim = next.map_or(tt[ja] + 0.300, |(rn, _)| (tt[ja] + 0.300).min(rn - 0.100));
    let end = (left(tt, lim) + 1).min(d.len());
    if end < ja + 3 { return NAN; }
    let s = &d[ja..end];
    let jm = (1..s.len() - 1).find(|&j| s[j] <= s[j - 1] && s[j] < s[j + 1]).unwrap_or(s.len() - 1);
    let s = &s[..=jm];
    if s.len() < 3 { return NAN; }
    let g = |j: usize| (if j == 0 { s[1] - s[0] } else if j == s.len() - 1 { s[j] - s[j - 1] } else { (s[j + 1] - s[j - 1]) / 2.0 }) * fs;
    let mut j = 0;
    for i in 1..s.len() { if g(i) < g(j) { j = i; } }
    if g(j) < 0.0 { (tt[ja + j] + s[j] / -g(j)).min(lim) } else { NAN }
}

/// M3: (P-Beginn, P-Spitze, P-Ende) eines Schlags.
pub fn m3(t: &[f64], v: &[V3], q_on: f64, prev: f64, fs: f64, f: f64) -> [f64; 3] {
    const W: f64 = 0.035;
    if !q_on.is_finite() { return [NAN; 3]; }
    let lo = if prev.is_finite() { (q_on - 0.250).max(prev + 0.020) } else { q_on - 0.250 };
    let hi = q_on - 0.035;
    let (b_lo, b_hi) = (if prev.is_finite() { prev + 0.030 } else { q_on - 0.250 }, q_on - 0.060);
    if hi - lo < 0.050 || b_hi - b_lo < W { return [NAN; 3]; }
    // flachstes 35-ms-Fenster, Start alle 5 ms (Startzeiten wie np.arange)
    let delta = (b_lo + 0.005) - b_lo;
    let count = ((b_hi - W + 1e-9 - b_lo) / 0.005).ceil().max(0.0) as usize;
    let (mut best, mut bs) = (f64::INFINITY, NAN);
    for i in 0..count {
        let s0 = b_lo + i as f64 * delta;
        let (i0, i1) = (left(t, s0), left(t, s0 + W));
        if i1 < i0 + 3 { continue; }
        let p: f64 = v[i0..i1].windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
        if p < best { best = p; bs = s0; }
    }
    if !bs.is_finite() { return [NAN; 3]; }
    let b = mean(&v[left(t, bs)..left(t, bs + 0.035)]);
    let (a, z) = (left(t, lo), left(t, q_on));
    let tt = &t[a..z];
    let raw: Vec<f64> = v[a..z].iter().map(|&x| norm(sub(x, b))).collect();
    let r = smooth_same(&raw, ((0.015 * fs).round_ties_even() as usize).max(1));
    if r.len() < 3 { return [NAN; 3]; }
    let mut jp = None;
    for j in 1..left(tt, hi).min(r.len() - 1) {
        if r[j] > r[j - 1] && r[j] >= r[j + 1] && jp.map_or(true, |k: usize| r[j] > r[k]) { jp = Some(j); }
    }
    let Some(jp) = jp else { return [NAN; 3] };
    let thr = f * r[jp];
    let stop = |j: usize| r[j] <= thr || (r[j] < r[j - 1] && r[j] <= r[j + 1]);
    let last = left(tt, q_on - 0.010).min(r.len() - 1);
    [tt[(1..jp).rev().find(|&j| stop(j)).unwrap_or(0)], tt[jp], tt[(jp + 1..last).find(|&j| stop(j)).unwrap_or(last)]]
}

/// Gleitendes Mittel ueber `w` Punkte wie `np.convolve(x, np.ones(w) / w, mode="same")` (am Rand mit Nullen).
pub fn smooth_same(x: &[f64], w: usize) -> Vec<f64> {
    let f = 1.0 / w as f64;
    (0..x.len()).map(|i| { let e = i + (w - 1) / 2; (e.saturating_sub(w - 1)..=e.min(x.len() - 1)).map(|k| x[k] * f).sum() }).collect()
}

/// `pd.Series(x).rolling(w, center=True, min_periods=w // 2).quantile(q)` mit linearer Interpolation; `x` ohne NaN.
/// Das Fenster steht als Fenwick-Baum ueber den Raengen des ganzen Signals: O(log n) je Schritt, unabhaengig von `w`.
pub fn rolling_quantile(x: &[f64], w: usize, q: f64) -> Vec<f64> {
    let (n, off) = (x.len(), (w - 1) / 2);
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_unstable_by(|&a, &b| x[a as usize].total_cmp(&x[b as usize]));
    let mut rank = vec![0usize; n];
    for (r, &i) in order.iter().enumerate() { rank[i as usize] = r + 1; }
    let mut tree = vec![0i32; n + 1];
    let top = if n > 0 { 1usize << n.ilog2() } else { 0 };
    fn put(tree: &mut [i32], mut r: usize, d: i32) { while r < tree.len() { tree[r] += d; r += r & r.wrapping_neg(); } }
    let kth = |tree: &[i32], k: usize| {                                     // Wert mit k kleineren im Fenster
        let (mut pos, mut left, mut step) = (0, k as i32 + 1, top);
        while step > 0 {
            if pos + step <= n && tree[pos + step] < left { pos += step; left -= tree[pos]; }
            step >>= 1;
        }
        x[order[pos] as usize]
    };
    let mut out = vec![NAN; n];
    let (mut end, mut len) = (0, 0usize);
    for i in 0..n {
        while end < (i + off + 1).min(n) { put(&mut tree, rank[end], 1); end += 1; len += 1; }
        if i + off >= w { put(&mut tree, rank[i + off - w], -1); len -= 1; }
        if len >= (w / 2).max(1) {
            let p = (len - 1) as f64 * q;
            let k = p as usize;
            let a = kth(&tree, k);
            out[i] = if k as f64 == p { a } else { a + (kth(&tree, k + 1) - a) * (p - k as f64) };
        }
    }
    out
}
