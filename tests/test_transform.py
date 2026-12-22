"""Transformationsmatrizen gegen die gedruckten Quellen (Vorzeichenfehler bis 0.4.0, siehe CHANGELOG 0.5.0)."""
import numpy as np
import pytest

from vcgsuite.transform.easi2frank import T, W, easi_to_frank_xyz
from vcgsuite.transform.ecg12_to_frank import MATRICES, ecg12_to_frank_xyz

LEADS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]

# Dower: Frank-XYZ -> 8 Ableitungen (Vondrak 2022, Review, Tab. 3; X von V5 dort 2.125, Druckfehler für 1.125). Z nach hinten positiv.
DOWER = np.array([[0.632, -0.235, 0.059], [0.235, 1.066, -0.132], [-0.515, 0.157, -0.917], [0.044, 0.164, -1.387],
                  [0.882, 0.098, -1.277], [1.213, 0.127, -0.604], [1.125, 0.127, -0.086], [0.831, 0.076, 0.230]])

# Gedruckte Tabellen, Z nach hinten positiv, Spalten wie LEADS.
PRINTED = {
    "IDT": [[0.156, -0.010, -0.172, -0.074, 0.122, 0.231, 0.239, 0.194], [-0.227, 0.887, 0.057, -0.019, -0.106, -0.022, 0.041, 0.048],
            [0.022, 0.102, -0.229, -0.310, -0.246, -0.063, 0.055, 0.108]],
    "KORS": [[0.38, -0.07, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54], [-0.07, 0.93, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13],
             [0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31]],
    "QLSV": [[0.370, -0.154, -0.266, 0.027, 0.065, 0.131, 0.203, 0.220], [-0.131, 0.717, 0.088, -0.088, 0.003, 0.042, 0.047, 0.067],
             [0.184, -0.114, -0.319, -0.198, -0.167, -0.099, -0.009, 0.060]],
    "PLSV": [[0.199, -0.018, -0.147, -0.058, 0.037, 0.139, 0.232, 0.226], [-0.164, 0.503, 0.023, -0.085, -0.003, 0.033, 0.060, 0.104],
             [0.085, -0.130, -0.184, -0.163, -0.190, -0.119, -0.023, 0.043]],
}


@pytest.mark.parametrize("name", sorted(PRINTED))
def test_matrix_matches_printed_table_with_z_flipped(name):
    np.testing.assert_allclose(MATRICES[name] * np.array([[1], [1], [-1]]), PRINTED[name], atol=1e-9)


def test_idt_inverts_dower():
    """IDT ist die Pseudoinverse der Dower-Matrix: ein Frank-VCG muss den Weg über die Ableitungen unverändert überstehen."""
    np.testing.assert_allclose(MATRICES["IDT"] @ DOWER, np.diag([1.0, 1.0, -1.0]), atol=0.005)


@pytest.mark.parametrize("name", sorted(PRINTED))
def test_dipole_along_each_axis_keeps_its_direction(name):
    """Ein Dipol entlang einer Körperachse muss auch nach der Transformation überwiegend auf dieser Achse und in derselben Richtung liegen."""
    P = MATRICES[name] @ DOWER * np.array([1.0, 1.0, -1.0])
    assert (np.diag(P) > 0.5).all()
    assert (np.abs(P).argmax(axis=0) == np.arange(3)).all()


def test_ecg12_uses_lead_order():
    leads = {l: np.array([float(i == k) for k in range(8)]) for i, l in enumerate(LEADS)}
    np.testing.assert_allclose(np.vstack(ecg12_to_frank_xyz(leads, method="KORS", lead_order=LEADS)), MATRICES["KORS"])


def test_easi_matches_patent_and_function():
    np.testing.assert_allclose(T, [[1.118, 0.0, 0.109], [-0.051, 0.933, -0.087], [-1.108, 0.0, 0.772]])
    e, a, s, i = np.random.default_rng(0).normal(size=(4, 5))
    xyz = np.vstack(easi_to_frank_xyz(i - s, e - s, a - s))
    np.testing.assert_allclose(xyz, T @ W @ np.vstack([a - i, e - i, s - i]))


def test_easi_x_row_close_to_independent_regression():
    """Feild 2002 (J Electrocardiol 35 Suppl, Tab. 1) hat X unabhängig bestimmt: 0.068 ES - 0.022 AS + 0.794 AI."""
    to_es_as_ai = np.array([[0, 0, 1], [1, -1, 1], [0, -1, 1.0]])  # AI, EI, SI aus ES, AS, AI
    x = (T @ W @ to_es_as_ai)[0]
    assert np.linalg.norm(x - [0.068, -0.022, 0.794]) < 0.2
