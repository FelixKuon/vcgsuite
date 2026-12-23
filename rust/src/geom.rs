//! Kleine Geometrie: Vektoren, SVD (einseitiges Jacobi), konvexe Huellen.
pub type V3 = [f64; 3];
pub const NAN3: V3 = [f64::NAN; 3];

#[inline] pub fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline] pub fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline] pub fn scale(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
#[inline] pub fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline] pub fn norm(a: V3) -> f64 { dot(a, a).sqrt() }
#[inline] pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn finite(a: V3) -> bool { a.iter().all(|x| x.is_finite()) }
pub fn mean(s: &[V3]) -> V3 { scale(s.iter().fold([0.0; 3], |m, &v| add(m, v)), 1.0 / s.len() as f64) }

/// Winkel in Grad; NaN bei Nullvektor oder nicht endlichem Betrag.
pub fn angle(a: V3, b: V3) -> f64 {
    let (na, nb) = (norm(a), norm(b));
    if !(na > 0.0 && na.is_finite() && nb > 0.0 && nb.is_finite()) { return f64::NAN; }
    (dot(a, b) / (na * nb)).clamp(-1.0, 1.0).acos().to_degrees()
}

/// SVD der um den Schwerpunkt zentrierten Punkte: Singulaerwerte (absteigend) und rechte Singulaervektoren.
/// Das Vorzeichen der Achsen ist wie bei LAPACK willkuerlich, aber nicht dasselbe.
pub fn svd(seg: &[V3]) -> (V3, [V3; 3]) {
    let m = mean(seg);
    let mut a: Vec<V3> = seg.iter().map(|&p| sub(p, m)).collect();
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];           // v[k] = Spalte k
    for _ in 0..40 {
        let mut off = 0.0f64;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let (mut al, mut be, mut ga) = (0.0, 0.0, 0.0);
            for r in &a { al += r[p] * r[p]; be += r[q] * r[q]; ga += r[p] * r[q]; }
            if ga == 0.0 { continue; }
            off = off.max(ga.abs() / (al * be).sqrt());
            let z = (be - al) / (2.0 * ga);
            let t = z.signum() / (z.abs() + (1.0 + z * z).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = c * t;
            for r in a.iter_mut() { let (x, y) = (r[p], r[q]); r[p] = c * x - s * y; r[q] = s * x + c * y; }
            for k in 0..3 { let (x, y) = (v[p][k], v[q][k]); v[p][k] = c * x - s * y; v[q][k] = s * x + c * y; }
        }
        if off < 1e-15 { break; }
    }
    let mut s = [0.0; 3];
    for k in 0..3 { s[k] = a.iter().map(|r| r[k] * r[k]).sum::<f64>().sqrt(); }
    let mut o = [0usize, 1, 2];
    o.sort_by(|&i, &j| s[j].total_cmp(&s[i]));
    ([s[o[0]], s[o[1]], s[o[2]]], [v[o[0]], v[o[1]], v[o[2]]])
}

/// Flaeche und Umfang der 2D-Huelle (Andrew); NaN, wenn die Punkte auf einer Geraden liegen.
pub fn hull2(pts: &mut Vec<[f64; 2]>) -> (f64, f64) {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 { return (f64::NAN, f64::NAN); }
    let cr = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<[f64; 2]> = Vec::with_capacity(2 * pts.len());
    for &q in pts.iter() {
        while h.len() >= 2 && cr(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 { h.pop(); }
        h.push(q);
    }
    let lower = h.len();
    for &q in pts.iter().rev().skip(1) {
        while h.len() > lower && cr(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 { h.pop(); }
        h.push(q);
    }
    h.pop();
    let (mut a, mut u) = (0.0, 0.0);
    for i in 0..h.len() {
        let (p, q) = (h[i], h[(i + 1) % h.len()]);
        a += p[0] * q[1] - q[0] * p[1];
        u += ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
    }
    if a > 0.0 { (0.5 * a, u) } else { (f64::NAN, f64::NAN) }
}

/// Volumen der 3D-Huelle (inkrementell); NaN, wenn die Punkte in einer Ebene liegen.
pub fn hull3_volume(p: &[V3]) -> f64 {
    let n = p.len();
    if n < 5 || !p.iter().all(|&v| finite(v)) { return f64::NAN; }
    let far = |f: &dyn Fn(V3) -> f64| (0..n).map(|i| (f(p[i]), i)).fold((-1.0, 0), |a, b| if b.0 > a.0 { b } else { a });
    let i0 = far(&|v| norm(sub(v, p[0]))).1;
    let (d1, i1) = far(&|v| norm(sub(v, p[i0])));
    if !(d1 > 0.0) { return f64::NAN; }
    let e = scale(sub(p[i1], p[i0]), 1.0 / d1);
    let (d2, i2) = far(&|v| norm(cross(sub(v, p[i0]), e)));
    if d2 <= 1e-13 * d1 { return f64::NAN; }
    let nn = cross(sub(p[i1], p[i0]), sub(p[i2], p[i0]));
    let nn = scale(nn, 1.0 / norm(nn));
    let (d3, i3) = far(&|v| dot(sub(v, p[i0]), nn).abs());
    if d3 <= 1e-13 * d1 { return f64::NAN; }
    let c = mean(&[p[i0], p[i1], p[i2], p[i3]]);
    struct Face { v: [usize; 3], n: V3, d: f64 }
    let face = |a: usize, b: usize, cc: usize| {
        let nr = cross(sub(p[b], p[a]), sub(p[cc], p[a]));
        let l = norm(nr);
        let nr = if l > 0.0 { scale(nr, 1.0 / l) } else { nr };
        Face { v: [a, b, cc], n: nr, d: dot(nr, p[a]) }
    };
    let outward = |f: Face| if dot(f.n, c) > f.d { face(f.v[0], f.v[2], f.v[1]) } else { f };
    let mut fs = vec![outward(face(i0, i1, i2)), outward(face(i0, i1, i3)), outward(face(i0, i2, i3)), outward(face(i1, i2, i3))];
    let eps = 1e-14 * d1;
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        if i == i0 || i == i1 || i == i2 || i == i3 { continue; }
        edges.clear();
        let mut k = 0;
        while k < fs.len() {
            if dot(fs[k].n, p[i]) - fs[k].d > eps {
                let v = fs[k].v;
                for (a, b) in [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])] {
                    if let Some(j) = edges.iter().position(|&x| x == (b, a)) { edges.swap_remove(j); } else { edges.push((a, b)); }
                }
                fs.swap_remove(k);
            } else { k += 1; }
        }
        for &(a, b) in &edges { fs.push(face(a, b, i)); }
    }
    fs.iter().map(|f| dot(sub(p[f.v[0]], c), cross(sub(p[f.v[1]], c), sub(p[f.v[2]], c)))).sum::<f64>() / 6.0
}
