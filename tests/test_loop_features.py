"""P-/QRS-/T-Loop-Features + Merge (vcgsuite.features.loop)."""

import numpy as np


def test_df_p_has_beat_id_and_is_not_empty(loop_features):
    df_p = loop_features["df_p"]
    assert "beat_id" in df_p.columns
    assert len(df_p) > 0


def test_df_qrs_has_beat_id_and_is_not_empty(loop_features):
    df_qrs = loop_features["df_qrs"]
    assert "beat_id" in df_qrs.columns
    assert len(df_qrs) > 0


def test_df_t_has_beat_id_and_is_not_empty(loop_features):
    df_t = loop_features["df_t"]
    assert "beat_id" in df_t.columns
    assert len(df_t) > 0


def test_merged_df_full_covers_all_beats(loop_features, df_annotations):
    df_full = loop_features["df_full"]
    # merge_loop_features nutzt outer joins auf 'beat_id' -> mindestens so
    # viele Zeilen wie die größte Einzeltabelle, i.d.R. = Anzahl Beats.
    assert len(df_full) >= len(df_annotations) * 0.9
    assert df_full["beat_id"].is_monotonic_increasing


def test_qrs_area_is_non_negative_where_present(loop_features):
    df_qrs = loop_features["df_qrs"]
    area = df_qrs["QRS_area"].dropna().to_numpy()
    assert len(area) > 0, "Keine einzige QRS_area berechnet"
    assert np.all(area >= 0)


def test_theta_qt_tp_is_valid_angle_and_mostly_available(loop_features):
    th = loop_features["df_t"]["theta_QT_tp"]
    assert "theta_QT_tp" in loop_features["df_full"].columns
    v = th.dropna().to_numpy()
    assert len(v) > 0.5 * len(th), "TP-Grundlinie fehlt bei mehr als der Haelfte der Beats"
    assert np.all((v >= 0) & (v <= 180))


def test_theta_qt_tp_is_invariant_to_dc_offset(df_kinematics, df_annotations):
    """Der Sinn der Variante: ein konstanter Versatz im Signal darf den Winkel nicht aendern,
    `theta_QT_deg` (ab Hochpass-Nullpunkt) dagegen schon."""
    from vcgsuite.features.loop.t_wave import build_vagus_features
    shifted = df_kinematics.copy()
    shifted[["X", "Y", "Z"]] += np.array([0.3, -0.2, 0.5])
    a = build_vagus_features(df_kinematics, df_annotations)
    b = build_vagus_features(shifted, df_annotations)
    both = a.theta_QT_tp.notna() & b.theta_QT_tp.notna()
    assert both.sum() > 10
    assert np.allclose(a.theta_QT_tp[both], b.theta_QT_tp[both], atol=1e-6)
    assert not np.allclose(a.theta_QT_deg.dropna(), b.theta_QT_deg.dropna(), atol=1e-3)


def test_theta_qrs_t_svd_rcanon_resolves_sign_ambiguity(loop_features):
    """Kanonisierte Spalte ist je Beat theta oder 180-theta des Rohwinkels (nur das Achsenvorzeichen unterscheidet sich)."""
    d = loop_features["df_qrs"][["theta_QRS_T_svd", "theta_QRS_T_svd_rcanon"]].dropna()
    assert len(d) > 0
    raw, can = d.theta_QRS_T_svd.to_numpy(), d.theta_QRS_T_svd_rcanon.to_numpy()
    assert np.all(np.isclose(can, raw, atol=1e-9) | np.isclose(can, 180.0 - raw, atol=1e-9))


def test_theta_qt_d_is_valid_angle_and_mostly_available(loop_features):
    d = loop_features["df_t"]
    assert "theta_QT_D" in loop_features["df_full"].columns
    v = d["theta_QT_D"].dropna().to_numpy()
    assert len(v) > 0.5 * len(d), "Grundlinie D fehlt bei mehr als der Haelfte der Beats"
    assert np.all((v >= 0) & (v <= 180))
    assert set(d["theta_QT_D_kind"].dropna().unique()) <= {1.0, 2.0}


def test_theta_qt_d_is_invariant_to_dc_offset(df_kinematics, df_annotations):
    from vcgsuite.features.loop.t_wave import build_vagus_features
    shifted = df_kinematics.copy()
    shifted[["X", "Y", "Z"]] += np.array([0.3, -0.2, 0.5])
    a = build_vagus_features(df_kinematics, df_annotations)
    b = build_vagus_features(shifted, df_annotations)
    both = a.theta_QT_D.notna() & b.theta_QT_D.notna()
    assert both.sum() > 10
    # Fensterwahl (flachstes Fenster) haengt nur an Differenzen, also nicht am Versatz
    assert np.allclose(a.theta_QT_D[both], b.theta_QT_D[both], atol=1e-6)


def test_geometry_frame_swaps_xyz_only(df_kinematics):
    from vcgsuite.features.loop import geometry_frame
    d = df_kinematics.drop(columns=["Xg", "Yg", "Zg"], errors="ignore")
    plain = d.copy()
    d[["Xg", "Yg", "Zg"]] = d[["X", "Y", "Z"]].to_numpy() + 1.0
    g = geometry_frame(d)
    assert np.allclose(g["X"], d["Xg"]) and np.allclose(g["Time"], d["Time"])
    assert np.allclose(g["r_raw"], d["r_raw"]) if "r_raw" in d else True
    assert np.allclose(geometry_frame(plain)["X"], plain["X"])
    d["II_g"] = d["II"].to_numpy() * 2.0 if "II" in d else 0.0
    if "II" in d:
        assert np.allclose(geometry_frame(d)["II"], 2.0 * d["II"])


def _cycle(loop_features, df_kinematics, df_annotations, df_r, **kw):
    from vcgsuite.features.loop import compute_cycle_features
    lf = loop_features
    return compute_cycle_features(df_kinematics, df_annotations, df_r, lf["df_qrs"], lf["df_t"], **kw)


def test_cycle_baseline_default_is_pq_and_D_differs(loop_features, df_kinematics, df_annotations, df_r):
    a = _cycle(loop_features, df_kinematics, df_annotations, df_r)
    b = _cycle(loop_features, df_kinematics, df_annotations, df_r, baseline="pq")
    d = _cycle(loop_features, df_kinematics, df_annotations, df_r, baseline="D")
    assert a.equals(b)
    assert d["PQ_baseline_std"].notna().sum() > 0.5 * len(d)
    assert not a["PQ_baseline_std"].fillna(-1).equals(d["PQ_baseline_std"].fillna(-1))


def test_cycle_baseline_rejects_unknown(loop_features, df_kinematics, df_annotations, df_r):
    import pytest
    with pytest.raises(ValueError):
        _cycle(loop_features, df_kinematics, df_annotations, df_r, baseline="x")


def test_vcg_morph_columns_availability_and_translation_invariance(df_kinematics, df_annotations):
    from vcgsuite.features.loop import compute_vcg_morph_features
    a = compute_vcg_morph_features(df_kinematics, df_annotations)
    assert len(a) == len(df_annotations)
    for c in ("VM_init40_mag", "VM_area_xy", "VM_spd_dec1", "VM_VG_mag", "VM_dihedral", "VM_st40_mag", "VM_oct0"):
        assert c in a.columns, c
        assert a[c].notna().mean() > 0.5, c
    dec = a[[f"VM_spd_dec{m}" for m in range(1, 11)]].dropna()
    assert np.allclose(dec.sum(axis=1), 1.0)
    octs = a[[f"VM_oct{o}" for o in range(8)]].dropna()
    assert np.allclose(octs.sum(axis=1), 1.0)
    assert ((a["VM_dihedral"].dropna() >= 0) & (a["VM_dihedral"].dropna() <= 90)).all()
    shifted = df_kinematics.copy()
    shifted[["X", "Y", "Z"]] += np.array([0.3, -0.2, 0.5])
    b = compute_vcg_morph_features(shifted, df_annotations)
    cols = [c for c in a.columns if c.startswith("VM_") and c != "VM_base_kind"]
    both = a[cols].notna() & b[cols].notna()
    assert np.allclose(a[cols].where(both).fillna(0), b[cols].where(both).fillna(0), atol=1e-6)


def test_vcg_dir_columns_translation_invariance_and_ranges(df_kinematics, df_annotations):
    from vcgsuite.features.loop import compute_vcg_dir_features
    a = compute_vcg_dir_features(df_kinematics, df_annotations)
    assert len(a) == len(df_annotations)
    for c in ("VD_qpk_mag", "VD_term40_mag", "VD_term40_ang_qpk", "VD_qrs_dur_sp_ms", "VD_tpk_mag", "VD_tE_ang_tpk", "VD_tL_ang_tpk", "VD_teigenv", "VD_tavplan",
              "VD_omega_max_t", "VD_vg_az", "VD_tt_ang", "VD_qplane_area"):
        assert c in a.columns, c
        assert a[c].notna().mean() > 0.5, c
    assert ((a["VD_term40_ang_qpk"].dropna() >= 0) & (a["VD_term40_ang_qpk"].dropna() <= 180)).all()
    assert (20 < a["VD_qrs_dur_sp_ms"].dropna()).all() and (a["VD_qrs_dur_sp_ms"].dropna() < 320).all()
    assert ((a["VD_teigenv"].dropna() >= 0) & (a["VD_teigenv"].dropna() <= 1 + 1e-9)).all()
    shifted = df_kinematics.copy()
    shifted[["X", "Y", "Z"]] += np.array([0.3, -0.2, 0.5])
    b = compute_vcg_dir_features(shifted, df_annotations)
    cols = [c for c in a.columns if c.startswith("VD_")]
    both = a[cols].notna() & b[cols].notna()
    assert np.allclose(a[cols].where(both).fillna(0), b[cols].where(both).fillna(0), atol=1e-6)


def test_signal_t_end_between_soff_and_library_toff_plus(df_kinematics, df_annotations):
    from vcgsuite.features.loop.baseline import baseline_d_window
    from vcgsuite.features.loop.vcg_dir import signal_t_end
    V = df_kinematics[["X", "Y", "Z"]].to_numpy(); t = df_kinematics["Time"].to_numpy()
    ann = df_annotations.sort_values("beat_id").reset_index(drop=True); prev = ann["t_T_off"].shift(1).to_numpy(); ends = []
    for (_, r), p in zip(ann.iterrows(), prev):
        w = baseline_d_window(df_kinematics, r["t_Q_on"], p)
        if w is None or not np.isfinite(r["t_S_off"]):
            continue
        b = V[np.searchsorted(t, w[0]):np.searchsorted(t, w[1])].mean(axis=0)
        e = signal_t_end(V, t, r["t_S_off"], r["t_T_off"], b)
        if np.isfinite(e):
            ends.append((e - r["t_S_off"], e - r["t_T_off"]))
    e = np.array(ends)
    assert len(e) > 10 and (e[:, 0] > 0.06).all() and (e[:, 0] < 0.6).all()
    assert (e[:, 1] <= 0.02).mean() > 0.95                      # praktisch nie nach dem Bibliotheks-T_off (Deckel, Rasterung)


def test_vcg_morph_and_dir_magnitudes_are_rotation_invariant(df_kinematics, df_annotations):
    """Beträge (``*_mag``) hängen nur von Vektorlängen ab: eine starre Drehung der Herzachse darf sie nicht ändern."""
    from scipy.spatial.transform import Rotation
    from vcgsuite.features.loop import compute_vcg_dir_features, compute_vcg_morph_features
    R = Rotation.from_euler("xyz", [25, -40, 60], degrees=True).as_matrix()
    rot = df_kinematics.copy(); rot[["X", "Y", "Z"]] = df_kinematics[["X", "Y", "Z"]].to_numpy() @ R.T
    for fn in (compute_vcg_morph_features, compute_vcg_dir_features):
        a, b = fn(df_kinematics, df_annotations), fn(rot, df_annotations)
        mags = [c for c in a.columns if c.endswith("_mag")]
        assert mags, fn.__name__
        for c in mags:
            assert np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True, rtol=1e-6, atol=1e-9), (fn.__name__, c)
