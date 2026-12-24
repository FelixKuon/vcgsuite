//! Schlagweise VCG-Merkmale (P-, QRS-, T-Schleife, VM_*, VD_*) fuer alle Schlaege in einem Aufruf.
//! Definitionen: `vcgsuite.features.loop` (p_wave, qrs_complex, t_wave, vcg_morph, vcg_dir). Python bleibt die Referenz.
mod bounds;
mod geom;
use bounds::{first_index, EDGE_S};
use geom::*;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyUntypedArrayMethods, PyReadonlyArray1, PyReadonlyArray2, ndarray::Array2};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;

const NAN: f64 = f64::NAN;

/// Merkmale eines Schlags: (Name, Wert) in Rechenreihenfolge.
struct Rec { v: Vec<(String, f64)>, qpk: Option<V3>, tpk: Option<V3> }
impl Rec {
    fn set(&mut self, n: &str, x: f64) { self.v.push((n.to_string(), x)); }
    fn xyz(&mut self, n: &str, v: V3) { for (c, a) in v.iter().zip(["x", "y", "z"]) { self.v.push((format!("{n}{a}"), *c)); } }
}

struct Ctx<'a> { t: &'a [f64], v: &'a [V3], dt: f64, dt_fs: f64 }
impl Ctx<'_> {
    /// Naechster Abtastpunkt, bei Gleichstand (bis auf EDGE_S) der erste (wie `nearest_index`).
    fn idx(&self, x: f64) -> usize {
        let (t, n) = (self.t, self.t.len());
        let j = t.partition_point(|&a| a < x);
        let mut k = j.min(n - 1);
        let best = (t[k] - x).abs().min(if j > 0 { (t[j - 1] - x).abs() } else { f64::INFINITY });
        while k > 0 && (t[k - 1] - x).abs() <= best + EDGE_S { k -= 1; }
        k
    }
    /// Abtastpunkte mit a <= t <= b.
    fn closed(&self, a: f64, b: f64) -> std::ops::Range<usize> {
        let i = first_index(self.t, a);
        i..self.t.partition_point(|&x| x <= b + EDGE_S).max(i)
    }
    fn k(&self, ms: f64) -> usize { ((ms / 1000.0 / self.dt * 1e4).round_ties_even() / 1e4).round_ties_even() as usize }
}

#[inline] fn seg(v: &[V3], a: usize, b: usize) -> &[V3] { &v[a..b.max(a).min(v.len())] }
fn steps(s: &[V3]) -> Vec<f64> { s.windows(2).map(|w| norm(sub(w[1], w[0]))).collect() }
fn sum(x: &[f64]) -> f64 { x.iter().sum() }
fn fmax(x: &[f64]) -> f64 { x.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)) }
fn argmax(x: &[f64]) -> usize { let mut k = 0; for i in 1..x.len() { if x[i] > x[k] { k = i } } k }
/// ∫(v − b) dt, Trapezregel.
fn integral(s: &[V3], t: &[f64], b: V3) -> V3 {
    let mut o = [0.0; 3];
    for i in 1..s.len() { let d = t[i] - t[i - 1]; for c in 0..3 { o[c] += d * ((s[i][c] - b[c]) + (s[i - 1][c] - b[c])) / 2.0; } }
    o
}
fn area3(s: &[V3]) -> f64 {
    if s.len() < 3 { return NAN; }
    0.5 * norm(s.windows(2).fold([0.0; 3], |a, w| add(a, cross(w[0], sub(w[1], w[0])))))
}
fn asym(s: &[V3]) -> f64 {
    let h = s.len() / 2;
    let (e, l) = (area3(&s[..h]), area3(&s[h..]));
    if (e + l).is_finite() && e + l > 0.0 { (l - e) / (e + l) } else { NAN }
}
fn dipol(s: &[V3], dt: f64) -> f64 {
    norm(s.windows(2).fold([0.0; 3], |a, w| add(a, scale(add(w[0], w[1]), dt / 2.0))))
}
fn roundness(st: &[f64]) -> f64 {
    let p = fmax(st);
    if p == 0.0 { NAN } else { st.iter().filter(|&&x| x >= p / 2.0).count() as f64 / st.len() as f64 }
}
fn unit(v: V3) -> V3 { let n = norm(v); if n > 0.0 { scale(v, 1.0 / n) } else { NAN3 } }
fn az_el(v: V3) -> (f64, f64) {
    let n = norm(v);
    if !(n > 0.0) { return (NAN, NAN); }
    (v[1].atan2(v[0]).to_degrees(), (v[2] / n).clamp(-1.0, 1.0).asin().to_degrees())
}
fn sign(x: f64) -> f64 { if x == 0.0 { 0.0 } else { x.signum() } }
/// Winkelgeschwindigkeit [°/s] zwischen aufeinanderfolgenden Richtungen.
fn omega(s: &[V3], dt: f64) -> Vec<f64> {
    s.windows(2).map(|w| dot(unit(w[0]), unit(w[1])).clamp(-1.0, 1.0).acos().to_degrees() / dt).collect()
}

/// Rundheit λ2/λ1, Planaritaet λ3/Σλ und Hauptachse einer Schleife.
struct Loop { area: f64, dip: f64, asym: f64, round: f64, rho: f64, phi: f64, axis: V3 }
fn loop_shape(s: &[V3], dt: f64) -> Loop {
    if s.len() < 4 { return Loop { area: NAN, dip: NAN, asym: NAN, round: NAN, rho: NAN, phi: NAN, axis: NAN3 }; }
    let (sv, ax) = svd(s);
    let l = [sv[0] * sv[0], sv[1] * sv[1], sv[2] * sv[2]];
    let tot = l[0] + l[1] + l[2];
    let (rho, phi) = if tot > 0.0 { (l[1] / l[0], l[2] / tot) } else { (NAN, NAN) };
    Loop { area: area3(s), dip: dipol(s, dt), asym: asym(s), round: roundness(&steps(s)), rho, phi, axis: ax[0] }
}

/// Zeitmarken eines Schlags (Reihenfolge der Spalten von `marks`).
struct M { sgn: [V3; 3], pon: f64, ppk: f64, poff: f64, qon: f64, qoff: f64, soff: f64, ton: f64, t1: f64, toff: f64, r: f64, prev_toff: f64 }

fn loops(c: &Ctx, m: &M, win: Option<(f64, f64, f64)>, o: &mut Rec) {
    let fin = |a: f64, b: f64| a.is_finite() && b.is_finite();
    let end = if m.soff.is_finite() { m.soff } else { m.qoff };
    let cut = |a: f64, b: f64| if fin(a, b) { seg(c.v, c.idx(a), c.idx(b) + 1) } else { &c.v[0..0] };
    let like = |mut l: Loop, r: V3| { if dot(l.axis, r) < 0.0 { l.axis = scale(l.axis, -1.0); } l };   // Vorzeichen der Referenz
    let p = like(loop_shape(cut(m.pon, m.poff), c.dt_fs), m.sgn[0]);
    let q = like(loop_shape(cut(m.qon, end), c.dt_fs), m.sgn[1]);
    let t = like(loop_shape(cut(m.ton, m.toff), c.dt_fs), m.sgn[2]);
    let q_soff = if m.soff.is_finite() { q.axis } else { NAN3 };           // theta_P_QRS kennt keinen Rueckfall auf Q_off
    o.set("P_dur_ms", (m.poff - m.pon) * 1000.0);
    o.set("PQ_ms", (m.qon - m.pon) * 1000.0);
    for (n, x) in [("P_area", p.area), ("P_rho", p.rho), ("P_phi", p.phi), ("P_asym", p.asym), ("P_dipol_norm", p.dip),
                   ("theta_P_QRS", angle(p.axis, q_soff))] { o.set(n, x); }
    for (n, x) in [("QRS_area", q.area), ("QRS_dipol_norm", q.dip), ("QRS_rho", q.rho), ("QRS_phi", q.phi), ("QRS_asym", q.asym),
                   ("theta_QRS_P", angle(q.axis, p.axis)), ("QRS_dur_ms", (end - m.qon) * 1000.0)] { o.set(n, x); }
    let (rise, fall) = ((m.r - m.qon) * 1000.0, (end - m.r) * 1000.0);
    o.set("QRS_sym", if rise + fall > 0.0 { rise / (rise + fall) } else { NAN });
    let qs = cut(m.qon, end);
    if qs.len() >= 4 {
        let st = steps(qs);
        o.set("QRS_max_speed", fmax(&st));
        o.set("QRS_mean_speed", sum(&st) / st.len() as f64);
        if m.r.is_finite() {
            let split = (c.idx(m.r) as i64 - c.idx(m.qon) as i64).clamp(1, qs.len() as i64 - 1) as usize;
            let (e, l) = (area3(&qs[..split]), area3(&qs[split..]));
            o.set("G_QRS", if fin(e, l) { l / (e + 1e-12) } else { NAN });
        }
    }
    // ── T-/QRS-Achsen als Integralvektoren, QT, Geschwindigkeiten (build_vagus_features) ──
    for (n, x) in [("T_area", t.area), ("T_dipol_norm", t.dip), ("T_rho", t.rho), ("T_phi", t.phi), ("T_asym_loop", t.asym),
                   ("T_round", t.round), ("theta_P_T", angle(p.axis, t.axis)), ("T_rise_ms", (m.t1 - m.ton) * 1000.0),
                   ("T_fall_ms", (m.toff - m.t1) * 1000.0)] { o.set(n, x); }
    if !fin(m.ton, m.toff) { return; }
    let r2 = |x: f64| (x * 100.0).round_ties_even() / 100.0;                // round(x, 2)
    o.set("T_width_ms", r2((m.toff - m.ton) * 1000.0));
    o.set("QT_ms", r2((m.toff - m.qon) * 1000.0));
    let it = c.closed(m.ton, m.toff);
    let iq = if fin(m.qon, m.soff) { c.closed(m.qon, m.soff) } else { 0..0 };
    let (ts, tq) = (&c.v[it.clone()], &c.v[iq.clone()]);
    let (tt, qt) = (&c.t[it.clone()], &c.t[iq.clone()]);
    let hat = |s: &[V3], t: &[f64]| if s.len() >= 3 { let e = integral(s, t, [0.0; 3]); scale(e, 1.0 / (norm(e) + 1e-12)) } else { NAN3 };
    let (et, eq) = (hat(ts, tt), hat(tq, qt));
    o.set("theta_QT_deg", if finite(et) && finite(eq) { dot(et, eq).clamp(-1.0, 1.0).acos().to_degrees() } else { NAN });
    if finite(et) && finite(q.axis) {
        o.set("theta_QRS_T_svd", angle(q.axis, et));
        if m.r.is_finite() {
            let ax = if dot(q.axis, c.v[c.idx(m.r)]) < 0.0 { scale(q.axis, -1.0) } else { q.axis };
            o.set("theta_QRS_T_svd_rcanon", angle(ax, et));
        }
    }
    let from = |b: V3| if tq.len() >= 3 && ts.len() >= 3 { angle(integral(tq, qt, b), integral(ts, tt, b)) } else { NAN };
    if let Some((a, b, kind)) = win {
        let base = mean(seg(c.v, first_index(c.t, a), first_index(c.t, b)));
        let th = from(base);
        o.set("theta_QT_D", th);
        o.set("theta_QT_D_kind", if th.is_nan() { NAN } else { kind });
    }
    if m.prev_toff < m.pon - 0.045 {
        let s = seg(c.v, first_index(c.t, m.pon - 0.040), first_index(c.t, m.pon - 0.005));
        if s.len() >= 3 { o.set("theta_QT_tp", from(mean(s))); }
    }
    if ts.len() >= 4 {
        let mid = if m.t1.is_nan() { (m.ton + m.toff) / 2.0 } else { m.t1 };
        let (mut ge, mut gl, mut ne, mut nl, mut se, mut sl) = (0.0, 0.0, 0, 0, 0.0, 0.0);
        for i in 0..ts.len() - 1 {
            let d = tt[i + 1] - tt[i];
            let sp = norm(scale(sub(ts[i + 1], ts[i]), 1.0 / (d + 1e-12)));
            if tt[i] <= mid { ge += sp * d; se += sp; ne += 1 } else { gl += sp * d; sl += sp; nl += 1 }
        }
        o.set("T_mean_speed", (se + sl) / (ne + nl) as f64);
        if ne > 0 && nl > 0 {
            o.set("G_APD", gl / (ge + 1e-12));
            if !m.t1.is_nan() { o.set("T_asym", (sl / nl as f64) / (se / ne as f64 + 1e-12)); }
        }
    }
}

fn signed_area(s: &[V3], i: usize, j: usize) -> f64 {
    let n = s.len();
    0.5 * (0..n).map(|k| { let w = s[(k + 1) % n]; s[k][i] * w[j] - w[i] * s[k][j] }).sum::<f64>()
}

fn morph(c: &Ctx, m: &M, b: Option<(V3, f64)>, o: &mut Rec) {
    let soff = if m.soff.is_finite() { m.soff } else { m.qoff };
    if !(m.qon.is_finite() && soff.is_finite() && soff > m.qon) { return; }
    let (i0, i1) = (c.idx(m.qon), c.idx(soff));
    let q = seg(c.v, i0, i1 + 1);
    if q.len() < 8 { return; }
    let last = q.len() - 1;
    for ms in [20.0, 30.0, 40.0] {
        let d = sub(q[c.k(ms).min(last)], q[0]);
        o.set(&format!("VM_init{ms}_mag"), norm(d));
        if ms == 40.0 { o.xyz("VM_init40_", d); }
    }
    for ms in [20.0, 40.0] {
        let d = sub(q[last], q[last.saturating_sub(c.k(ms))]);
        o.set(&format!("VM_term{ms}_mag"), norm(d));
        if ms == 40.0 { o.xyz("VM_term40_", d); }
    }
    let h = last as f64 / 3.0;
    let e = [0, h.round_ties_even() as usize, (2.0 * h).round_ties_even() as usize, last];
    let th = [sub(q[e[1]], q[e[0]]), sub(q[e[2]], q[e[1]]), sub(q[e[3]], q[e[2]])];
    for k in 0..3 { o.xyz(&format!("VM_third{}_", k + 1), th[k]); }
    o.set("VM_third12_ang", angle(th[0], th[1]));
    o.set("VM_third23_ang", angle(th[1], th[2]));
    let st = steps(q);
    let l = sum(&st);
    o.set("VM_qrs_path", l);
    if l > 0.0 {
        for (n, i, j) in [("xy", 0, 1), ("xz", 0, 2), ("yz", 1, 2)] {
            let a = signed_area(q, i, j);
            o.set(&format!("VM_area_{n}"), a);
            o.set(&format!("VM_area_{n}_n"), a / (l * l));
        }
        let (w, r) = (st.len() / 10, st.len() % 10);
        let mut a = 0;
        for k in 0..10 { let z = a + w + (k < r) as usize; o.set(&format!("VM_spd_dec{}", k + 1), sum(&st[a..z]) / l); a = z; }
        o.set("VM_spd_peak_frac", argmax(&st) as f64 / (st.len() - 1).max(1) as f64);
        o.set("VM_spd_peak", fmax(&st) / c.dt);
    }
    let qhull = hull3_volume(q);
    o.set("VM_qrs_hull_vol", qhull);
    let Some((b, kind)) = b else { return };
    o.set("VM_base_kind", kind);
    let qi = integral(q, &c.t[i0..=i1], b);
    if l > 0.0 {
        let mut oct = [0.0; 8];
        for i in 0..st.len() {
            let mid = scale(add(sub(q[i], b), sub(q[i + 1], b)), 0.5);
            oct[(mid[0] > 0.0) as usize * 4 + (mid[1] > 0.0) as usize * 2 + (mid[2] > 0.0) as usize] += st[i];
        }
        for k in 0..8 { o.set(&format!("VM_oct{k}"), oct[k] / l); }
    }
    let rmax = q.iter().map(|&x| norm(sub(x, b))).fold(0.0, f64::max);
    o.set("VM_R_mag", rmax);
    let at = |ms: f64| sub(c.v[c.idx(soff + ms / 1000.0)], b);
    for ms in [0.0, 20.0, 40.0, 60.0, 80.0] {
        o.set(&format!("VM_st{ms}_mag"), norm(at(ms)));
        if ms % 40.0 == 0.0 { o.xyz(&format!("VM_st{ms}_"), at(ms)); }
    }
    o.set("VM_st0_to_80_ang", angle(at(0.0), at(80.0)));
    if m.toff.is_finite() && m.toff > soff {
        let j1 = c.idx(m.toff);
        let s = seg(c.v, i1, j1 + 1);
        if s.len() > 3 {
            let si = integral(s, &c.t[i1..=j1], b);
            o.xyz("VM_stt_int_", si);
            o.set("VM_stt_int_mag", norm(si));
            let vg = add(qi, si);
            o.xyz("VM_VG_", vg);
            for (n, x) in [("VM_VG_mag", norm(vg)), ("VM_VG_ang_qrs", angle(vg, qi)), ("VM_VG_ang_stt", angle(vg, si)),
                           ("VM_qrs_stt_int_ratio", norm(qi) / (norm(si) + 1e-12))] { o.set(n, x); }
            let hv = hull3_volume(s);
            o.set("VM_stt_hull_vol", hv);
            o.set("VM_qrs_stt_vol_ratio", qhull / (hv + 1e-12));
            let tmax = s.iter().map(|&x| norm(sub(x, b))).fold(0.0, f64::max);
            o.set("VM_T_mag", tmax);
            o.set("VM_R_over_T", rmax / (tmax + 1e-12));
        }
    }
    if m.ton.is_finite() && m.toff.is_finite() && m.toff > m.ton {
        let s = seg(c.v, c.idx(m.ton), c.idx(m.toff) + 1);
        if s.len() >= 4 { let a = angle(svd(q).1[2], svd(s).1[2]); o.set("VM_dihedral", a.min(180.0 - a)); }
    }
}

fn add_vec(o: &mut Rec, tag: &str, v: V3, comps: bool, name: &str, r: V3) {
    o.set(&format!("VD_{tag}_mag"), norm(v));
    if comps { o.xyz(&format!("VD_{tag}_u"), unit(v)); }
    if !name.is_empty() { o.set(&format!("VD_{tag}_ang_{name}"), angle(v, r)); }
}
fn peak_vec(o: &mut Rec, tag: &str, mag: f64, v: V3) {
    o.set(&format!("VD_{tag}_mag"), mag);
    o.xyz(&format!("VD_{tag}_u"), unit(v));
    let (a, e) = az_el(v);
    o.set(&format!("VD_{tag}_az"), a);
    o.set(&format!("VD_{tag}_el"), e);
    o.xyz(&format!("VD_{tag}_s"), [sign(v[0]), sign(v[1]), sign(v[2])]);
}

fn dir(c: &Ctx, m: &M, b: V3, o: &mut Rec) {
    let (t, v, n) = (c.t, c.v, c.v.len());
    let soff = if m.soff.is_finite() { m.soff } else { m.qoff };
    if !(m.qon.is_finite() && soff.is_finite() && soff > m.qon) { return; }
    let (i0, i1) = (c.idx(m.qon), c.idx(soff));
    if i1 + 1 - i0 < 8 { return; }
    let q: Vec<V3> = v[i0..=i1].iter().map(|&x| sub(x, b)).collect();
    let mag: Vec<f64> = q.iter().map(|&x| norm(x)).collect();
    let qpk = q[argmax(&mag)];
    let qmax = fmax(&mag);
    peak_vec(o, "qpk", qmax, qpk);
    let back = |ms: f64| sub(v[i1], v[i1.saturating_sub(c.k(ms)).max(i0)]);
    for ms in [10.0, 20.0, 30.0, 40.0, 50.0, 60.0] { add_vec(o, &format!("term{ms}"), back(ms), ms % 20.0 == 0.0, "qpk", qpk); }
    o.set("VD_term_init_ang", angle(sub(q[c.k(40.0).min(q.len() - 1)], q[0]), back(40.0)));
    let st = steps(&q);
    let l = sum(&st);
    let tail = |k: usize| &st[st.len().saturating_sub(k)..];
    if l > 0.0 {
        o.set("VD_late_path_frac", sum(tail((st.len() / 4).max(1))) / l);
        let s = tail(c.k(30.0).max(1));
        o.set("VD_term_speed_ratio", sum(s) / s.len() as f64 / (fmax(&st) + 1e-12));
    }
    let mut ext = 0.0;
    for (k, a) in ["x", "y", "z"].iter().enumerate() {
        let (hi, lo) = q.iter().fold((f64::NEG_INFINITY, f64::INFINITY), |(h, l), x| (h.max(x[k]), l.min(x[k])));
        o.set(&format!("VD_q{a}_max"), hi);
        o.set(&format!("VD_q{a}_min"), lo);
        ext += hi.abs() + lo.abs();
    }
    o.set("VD_q_ext_sum", ext);
    let tq = &t[i0..=i1];
    o.set("VD_qint_mag", norm(integral(&q, tq, [0.0; 3])));
    o.set("VD_qrs_energy", (1..q.len()).map(|i| (tq[i] - tq[i - 1]) * (dot(q[i], q[i]) + dot(q[i - 1], q[i - 1])) / 2.0).sum());
    let ax = svd(&q).1;
    let cm = mean(&q);
    let mut p: Vec<[f64; 2]> = q.iter().map(|&x| { let d = sub(x, cm); [dot(d, ax[0]), dot(d, ax[1])] }).collect();
    let (ar, pe) = hull2(&mut p);
    o.set("VD_qplane_area", ar);
    o.set("VD_qplane_perim", pe);
    if pe > 0.0 { o.set("VD_qplane_ratio", ar / pe); }
    if m.r.is_finite() {
        let (a, z) = (c.idx(m.r - 0.150), c.idx(m.r + 0.150));
        let sp: Vec<f64> = steps(seg(v, a, z + 1)).iter().map(|x| x / c.dt).collect();
        let top = if sp.is_empty() { 0.0 } else { fmax(&sp) };
        if sp.len() > 10 && top > 0.0 {
            let on = t[a + sp.iter().position(|&x| x > 0.15 * top).unwrap()] - m.r;
            let off = t[a + sp.iter().rposition(|&x| x > 0.15 * top).unwrap()] - m.r;
            for (n, x) in [("VD_qrs_sp_on_ms", on), ("VD_qrs_sp_off_ms", off), ("VD_qrs_dur_sp_ms", off - on)] { o.set(n, x * 1000.0); }
        }
        o.set("VD_vmax_qrs", fmax(&st) / c.dt);
        let w = omega(&q, c.dt).iter().zip(&mag).filter(|(w, &g)| g > 0.10 * qmax && w.is_finite()).map(|(w, _)| *w).fold(NAN, f64::max);
        if !w.is_nan() { o.set("VD_omega_max_qrs", w); }
    }
    // ── T-Schleife mit signalbasiertem Ende ──
    let j0 = c.idx(soff + 0.060);
    let jm = if m.toff.is_finite() && m.toff > soff + 0.12 { c.idx(m.toff) } else { (j0 + c.k(380.0)).min(n - 1) };
    let jm = jm.min(j0 + c.k(450.0)).min(n - 1);
    if (jm as i64 - j0 as i64) < c.k(60.0) as i64 { return; }
    let raw: Vec<f64> = v[j0..=jm].iter().map(|&x| norm(sub(x, b))).collect();
    let w = c.k(15.0).max(1);
    let tm = bounds::smooth_same(&raw, w);
    let mut ip = None;
    for i in 2..tm.len().saturating_sub(2) {
        if tm[i] > tm[i - 1] && tm[i] >= tm[i + 1] && ip.map_or(true, |k: usize| tm[i] > tm[k]) { ip = Some(i); }
    }
    let Some(ip) = ip else { return };
    let jp = j0 + ip;
    let tmag = fmax(&raw[ip.saturating_sub(w)..(ip + w + 1).min(raw.len())]);
    let je = jp + tm[ip..].iter().position(|&x| x <= 0.10 * tmag).unwrap_or(jm - jp);
    let js = if m.ton.is_finite() && c.idx(m.ton) < jp { c.idx(m.ton) } else { j0 };
    if je - jp < 4 || jp - js < 4 { return; }
    let ts: Vec<V3> = v[js..=je].iter().map(|&x| sub(x, b)).collect();
    let tpk = sub(v[jp], b);
    peak_vec(o, "tpk", tmag, tpk);
    o.set("VD_tpk_rel_ms", (t[jp] - soff) * 1000.0);
    o.set("VD_tpk_qpk_ang", angle(tpk, qpk));
    o.set("VD_t_dur_sig_ms", (t[je] - t[js]) * 1000.0);
    let (early, late) = (sub(v[jp], v[js]), sub(v[je], v[jp]));
    add_vec(o, "tE", early, true, "tpk", tpk);
    add_vec(o, "tL", late, true, "tpk", tpk);
    o.set("VD_tEL_ang", angle(early, late));
    o.set("VD_t_early_late_path", sum(&steps(&v[js..=jp])) / (sum(&steps(&v[jp..=je])) + 1e-12));
    for ms in [20.0, 40.0, 60.0] {
        add_vec(o, &format!("ti{ms}"), sub(v[(js + c.k(ms)).min(je)], v[js]), ms == 40.0, "tpk", tpk);
        add_vec(o, &format!("te{ms}"), sub(v[je], v[je.saturating_sub(c.k(ms)).max(js)]), ms == 40.0, "tpk", tpk);
    }
    let (s, ax) = svd(&ts);
    let cm = mean(&ts);
    o.set("VD_teigenv", s[1] * s[1] / (s[0] * s[0] + 1e-12));
    o.set("VD_tavplan", ts.iter().map(|&x| dot(sub(x, cm), ax[2]).abs()).sum::<f64>() / ts.len() as f64 / (tmag + 1e-12));
    o.set("VD_vmax_t", fmax(&steps(&ts)) / c.dt);
    let om: Vec<f64> = omega(&ts, c.dt).iter().zip(&ts).filter(|(w, &x)| norm(x) > 0.10 * tmag && w.is_finite()).map(|(w, _)| *w).collect();
    if !om.is_empty() { o.set("VD_omega_max_t", fmax(&om)); o.set("VD_omega_mean_t", sum(&om) / om.len() as f64); }
    let (a, e) = az_el(integral(&v[i0..=je], &t[i0..=je], b));
    o.set("VD_vg_az", a);
    o.set("VD_vg_el", e);
    o.tpk = Some(tpk);
    o.qpk = Some(qpk);
}

/// Merkmale aller Schlaege. `marks`: P_on, P_peak, P_off, Q_on, Q_off, S_off, T_on, T_turn1, T_off, R_peak je Zeile (s).
/// `axes`: Referenz fuer das Vorzeichen der SVD-Hauptachsen von P, QRS und T (je drei Spalten); NaN = beliebig.
/// `base`: Fenster der Grundlinie D (Start, Ende, Art), NaN ohne Fenster. Rueckgabe: Spaltennamen und Matrix [Schlag x Merkmal].
#[pyfunction]
#[pyo3(signature = (t, xyz, marks, base, axes, dt, fs))]
fn loop_table<'py>(py: Python<'py>, t: PyReadonlyArray1<'py, f64>, xyz: PyReadonlyArray2<'py, f64>, marks: PyReadonlyArray2<'py, f64>,
                   base: PyReadonlyArray2<'py, f64>, axes: PyReadonlyArray2<'py, f64>, dt: f64, fs: f64) -> PyResult<(Vec<String>, Bound<'py, PyArray2<f64>>)> {
    let err = |m: &str| pyo3::exceptions::PyValueError::new_err(m.to_string());
    let t = t.as_array().to_vec();
    let (xyz, mk, ba, ax) = (xyz.as_array(), marks.as_array(), base.as_array(), axes.as_array());
    if xyz.shape() != [t.len(), 3] || mk.ncols() != 10 || ba.shape() != [mk.nrows(), 3] || ax.shape() != [mk.nrows(), 9] { return Err(err("Formen passen nicht zusammen")); }
    if t.len() < 2 || t.windows(2).any(|w| !(w[1] >= w[0])) { return Err(err("Zeitachse muss aufsteigend sein")); }
    let v: Vec<V3> = xyz.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect();
    let rows: Vec<(M, Option<(f64, f64, f64)>)> = (0..mk.nrows()).map(|i| {
        let g = |k| mk[[i, k]];
        (M { sgn: [0, 3, 6].map(|k| [ax[[i, k]], ax[[i, k + 1]], ax[[i, k + 2]]]), pon: g(0), ppk: g(1), poff: g(2), qon: g(3), qoff: g(4), soff: g(5), ton: g(6), t1: g(7), toff: g(8), r: g(9),
             prev_toff: if i > 0 { mk[[i - 1, 8]] } else { NAN } },
         ba[[i, 0]].is_finite().then(|| (ba[[i, 0]], ba[[i, 1]], ba[[i, 2]])))
    }).collect();
    let (names, out) = py.detach(|| {
        let c = Ctx { t: &t, v: &v, dt, dt_fs: 1.0 / fs };
        let recs: Vec<Rec> = rows.par_iter().map(|(m, win)| {
            let mut o = Rec { v: Vec::with_capacity(256), qpk: None, tpk: None };
            loops(&c, m, *win, &mut o);
            o.set("P_rise_ms", (m.ppk - m.pon) * 1000.0);
            let b = win.map(|(a, z, k)| (mean(seg(&v, c.idx(a), c.idx(z))), k));
            morph(&c, m, b, &mut o);
            if let Some((b, _)) = b { dir(&c, m, b, &mut o); }
            o
        }).collect();
        let mut pos: HashMap<&str, usize> = HashMap::new();
        let mut names: Vec<String> = Vec::new();
        for r in &recs { for (n, _) in &r.v { if !pos.contains_key(n.as_str()) { pos.insert(n, names.len()); names.push(n.clone()); } } }
        let extra = names.len();
        names.extend(["VD_tt_ang".into(), "VD_qq_ang".into()]);
        let mut a = Array2::from_elem((recs.len(), names.len()), NAN);
        for (i, r) in recs.iter().enumerate() {
            for (n, x) in &r.v { a[[i, pos[n.as_str()]]] = *x; }
            if i > 0 {
                if let (Some(x), Some(y)) = (r.tpk, recs[i - 1].tpk) { a[[i, extra]] = angle(x, y); }
                if let (Some(x), Some(y)) = (r.qpk, recs[i - 1].qpk) { a[[i, extra + 1]] = angle(x, y); }
            }
        }
        (names, a)
    });
    Ok((names, out.into_pyarray(py)))
}

fn points(a: &PyReadonlyArray2<f64>) -> Vec<V3> { a.as_array().rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect() }

/// Q3 und T3 je R-Zacke: Matrix [Schlag x (QRS_on, QRS_off, T_off)]. `q3_xyz`/`t3_xyz`: VCG, geglaettet wie in `qrs_bounds_q3` bzw. `t_off_t3`.
#[pyfunction]
fn qrs_t_bounds<'py>(py: Python<'py>, t: PyReadonlyArray1<'py, f64>, q3_xyz: PyReadonlyArray2<'py, f64>, t3_xyz: PyReadonlyArray2<'py, f64>,
                     r_peaks: PyReadonlyArray1<'py, f64>, fs: f64, on_g: f64, off_g: f64) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (t, r) = (t.as_array().to_vec(), r_peaks.as_array().to_vec());
    if t.len() < 3 || q3_xyz.shape() != [t.len(), 3] || t3_xyz.shape() != [t.len(), 3] {
        return Err(pyo3::exceptions::PyValueError::new_err("Formen passen nicht zusammen"));
    }
    let (vq, vt) = (points(&q3_xyz), points(&t3_xyz));
    let rows: Vec<[f64; 3]> = py.detach(|| {
        let s = bounds::speed(&vq, fs);
        let mut cs = vec![0.0; t.len()];
        for i in 1..t.len() { cs[i] = cs[i - 1] + norm(sub(vt[i], vt[i - 1])); }
        let base: Vec<V3> = r.par_iter().map(|&x| bounds::t3_base(&t, &vt, &cs, x, fs)).collect();
        (0..r.len()).into_par_iter().map(|k| {
            let q = bounds::q3(&t, &s, r[k], fs, on_g, off_g);
            let next = (k + 1 < r.len()).then(|| (r[k + 1], base[k + 1]));
            [q[0], q[1], bounds::t3(&t, &vt, r[k], base[k], next, fs)]
        }).collect()
    });
    Ok(Array2::from_shape_fn((rows.len(), 3), |(i, j)| rows[i][j]).into_pyarray(py))
}

/// M3 je Schlag: Matrix [Schlag x (P_on, P_peak, P_off)].
#[pyfunction]
fn p_bounds<'py>(py: Python<'py>, t: PyReadonlyArray1<'py, f64>, xyz: PyReadonlyArray2<'py, f64>, q_on: PyReadonlyArray1<'py, f64>,
                 t_off_prev: PyReadonlyArray1<'py, f64>, fs: f64, f: f64) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (t, q, p) = (t.as_array().to_vec(), q_on.as_array().to_vec(), t_off_prev.as_array().to_vec());
    if xyz.shape() != [t.len(), 3] || q.len() != p.len() { return Err(pyo3::exceptions::PyValueError::new_err("Formen passen nicht zusammen")); }
    let v = points(&xyz);
    let rows: Vec<[f64; 3]> = py.detach(|| q.par_iter().zip(&p).map(|(&q, &p)| bounds::m3(&t, &v, q, p, fs, f)).collect());
    Ok(Array2::from_shape_fn((rows.len(), 3), |(i, j)| rows[i][j]).into_pyarray(py))
}

/// Zentriertes gleitendes Perzentil wie pandas (`min_periods = w // 2`), fuer Signale ohne NaN.
#[pyfunction]
fn rolling_quantile<'py>(py: Python<'py>, x: PyReadonlyArray1<'py, f64>, w: usize, q: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let x = x.as_array().to_vec();
    if w == 0 || !(0.0..=1.0).contains(&q) || x.iter().any(|a| a.is_nan()) { return Err(pyo3::exceptions::PyValueError::new_err("w > 0, 0 <= q <= 1, kein NaN")); }
    Ok(py.detach(|| bounds::rolling_quantile(&x, w, q)).into_pyarray(py))
}

#[pymodule]
fn vcgcore(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(loop_table, m)?)?;
    m.add_function(wrap_pyfunction!(qrs_t_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(p_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(rolling_quantile, m)?)
}
