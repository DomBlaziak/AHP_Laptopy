"""
Zestaw testów weryfikujących poprawność działania silnika AHP (`ahp_engine.py`),
obsługę przypadków brzegowych oraz spójność modelu decyzyjnego w `data/laptop_ahp.json`.
"""

import json
import math
from pathlib import Path
import numpy as np
from ahp_engine import (
    build_reciprocal_matrix,
    analyze_matrix,
    compute_final_ranking,
    sensitivity_analysis,
)


def _assert_raises(exc_type, func, *args, **kwargs) -> None:
    """Pomocnicza funkcja sprawdzająca, czy wywołanie rzuca oczekiwany wyjątek."""
    try:
        func(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Oczekiwano wyjątku {exc_type.__name__}, ale funkcja zakończyła się bez błędu.")


def test_perfectly_consistent_matrix() -> None:
    """
    Testuje macierz idealnie spójną 3x3 wygenerowaną ze znanych wag [0.6, 0.3, 0.1].
    Weryfikuje, czy lambda_max == n, CR == 0 oraz czy odtworzone wagi są dokładne.
    """
    M = build_reciprocal_matrix(3, [2.0, 6.0, 3.0])
    res = analyze_matrix(M, ["A", "B", "C"])

    assert abs(res["lambda_max"] - 3.0) < 1e-9
    assert abs(res["cr"]) < 1e-9
    assert np.allclose(res["weights"], [0.6, 0.3, 0.1], atol=1e-6)
    print("[PASS] Test 1: Macierz idealnie spójna (lambda_max = 3.0000, CR = 0.0000).")


def test_inconsistent_matrix_and_worst_pair() -> None:
    """
    Testuje wykrywanie silnej niespójności (intranzytywności ocen) w macierzy 4x4
    oraz trafne wskazanie celowo zaburzonej pary porównań.
    """
    # Cykl silnie sprzeczny: A >> B (9), B >> C (7), ale C >> A (a13 = 0.2)
    M = build_reciprocal_matrix(4, [9.0, 0.2, 5.0, 7.0, 1.0 / 3.0, 9.0])
    res = analyze_matrix(M, ["A", "B", "C", "D"])
    assert not res["is_consistent"]
    assert res["cr"] >= 0.10

    # Macierz 4x4 niemal idealna (w = [0.4, 0.3, 0.2, 0.1]), poza jedną parą (A, D): 0.25 zamiast 4.0
    M_one_bad = build_reciprocal_matrix(4, [4.0 / 3.0, 2.0, 0.25, 1.5, 3.0, 2.0])
    res_one_bad = analyze_matrix(M_one_bad, ["A", "B", "C", "D"])
    assert not res_one_bad["is_consistent"]
    a, b, _, _ = res_one_bad["most_inconsistent"]
    assert (a, b) == ("A", "D"), f"Oczekiwano pary ('A', 'D'), otrzymano ({a!r}, {b!r})."
    print(f"[PASS] Test 2: Macierz niespójna i najgorsza para wykryte poprawnie (CR = {res['cr']:.4f}).")


def test_edge_cases_small_matrices() -> None:
    """
    Sprawdza poprawne zachowanie silnika dla skrajnie małych macierzy (n=1 oraz n=2).
    """
    # Macierz 1x1: brak par do porównania, waga 1.0, CR = 0.0, most_inconsistent = None
    M1 = build_reciprocal_matrix(1, [])
    res1 = analyze_matrix(M1, ["Jedyny"])
    assert res1["is_consistent"]
    assert abs(res1["cr"]) < 1e-12
    assert np.allclose(res1["weights"], [1.0])
    assert res1["most_inconsistent"] is None

    # Macierz 2x2: zawsze idealnie spójna (CR = 0.0)
    M2 = build_reciprocal_matrix(2, [3.0])
    res2 = analyze_matrix(M2, ["A", "B"])
    assert res2["is_consistent"]
    assert abs(res2["cr"]) < 1e-12
    assert np.allclose(res2["weights"], [0.75, 0.25], atol=1e-6)
    print("[PASS] Test 3: Przypadki brzegowe dla n=1 i n=2 obsłużone poprawnie.")


def test_input_validation() -> None:
    """
    Weryfikuje odrzucanie niepoprawnych danych wejściowych przez funkcje silnika AHP.
    """
    # Błędne rozmiary i długości list
    _assert_raises(ValueError, build_reciprocal_matrix, 0, [])
    _assert_raises(ValueError, build_reciprocal_matrix, 11, [1.0] * 55)
    _assert_raises(ValueError, build_reciprocal_matrix, True, [])
    _assert_raises(ValueError, build_reciprocal_matrix, 3, [1.0, 2.0])

    # Niedodatnie lub niefinitywne oceny
    _assert_raises(ValueError, build_reciprocal_matrix, 2, [0.0])
    _assert_raises(ValueError, build_reciprocal_matrix, 2, [-3.0])
    _assert_raises(ValueError, build_reciprocal_matrix, 2, [math.nan])
    _assert_raises(ValueError, build_reciprocal_matrix, 2, [math.inf])

    # Błędne macierze przekazane bezpośrednio do analyze_matrix
    _assert_raises(ValueError, analyze_matrix, np.array([[1.0, 2.0], [2.0, 1.0]]), ["A", "B"])  # brak odwrotności
    _assert_raises(ValueError, analyze_matrix, np.array([[2.0, 1.0], [1.0, 1.0]]), ["A", "B"])  # przekątna != 1
    _assert_raises(ValueError, analyze_matrix, np.eye(2), ["TylkoJednaEtykieta"])
    print("[PASS] Test 4: Walidacja niepoprawnych danych wejściowych działa prawidłowo.")


def test_sensitivity_analysis() -> None:
    """
    Sprawdza poprawność renormalizacji wag i zachowanie przy skrajnych zmianach wagi.
    """
    W_var = np.array([[0.7, 0.2], [0.3, 0.8]])
    variants = ["V1", "V2"]
    criteria = ["K1", "K2"]

    # Przypadek z wysoką wagą bazową (0.90) i zmianą +20% (1.08 -> przycięte do < 1.0)
    sens = sensitivity_analysis(
        np.array([0.90, 0.10]),
        W_var,
        criteria,
        variants,
        deltas=(-0.20, 0.0, 0.20),
    )
    assert len(sens["scenarios"]) == 3
    for sc in sens["scenarios"]:
        assert math.isclose(float(np.sum(sc["criteria_weights"])), 1.0, abs_tol=1e-9)
        assert math.isclose(sum(r["score"] for r in sc["ranking"]), 1.0, abs_tol=1e-9)
    assert sens["scenarios"][2]["clamped"] is True

    # Dla pojedynczego kryterium analiza wrażliwości musi rzucić ValueError
    _assert_raises(ValueError, sensitivity_analysis, np.array([1.0]), np.array([[0.6], [0.4]]), ["K1"], variants)
    print("[PASS] Test 5: Analiza wrażliwości poprawnie renormalizuje i obsługuje wartości graniczne.")


def test_laptop_model() -> None:
    """
    Test integracyjny pełnego modelu wyboru laptopa z pliku `data/laptop_ahp.json`.
    Sprawdza spójność macierzy kryteriów, wszystkich macierzy wariantów oraz
    poprawność normalizacji wyników końcowego rankingu (suma wag = 1.0).
    """
    base_dir = Path(__file__).resolve().parent
    with open(base_dir / "data" / "laptop_ahp.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    m_crit = build_reciprocal_matrix(len(data["criteria"]), data["criteria_upper_triangle"])
    res_crit = analyze_matrix(m_crit, data["criteria"])
    assert res_crit["is_consistent"], f"Kryteria niespójne: CR={res_crit['cr']}"

    cols = []
    for crit in data["criteria"]:
        m_v = build_reciprocal_matrix(len(data["variants"]), data["variants_upper_triangles"][crit])
        res_v = analyze_matrix(m_v, data["variants"])
        assert res_v["is_consistent"], f"Kryterium {crit} niespójne: CR={res_v['cr']}"
        cols.append(res_v["weights"])

    ranking = compute_final_ranking(res_crit["weights"], np.column_stack(cols), data["variants"])
    assert abs(sum(r["score"] for r in ranking) - 1.0) < 1e-9
    print(f"[PASS] Test 6: Model laptopów spójny; liderem jest {ranking[0]['variant']} ({ranking[0]['percent']:.2f}%).")


if __name__ == "__main__":
    test_perfectly_consistent_matrix()
    test_inconsistent_matrix_and_worst_pair()
    test_edge_cases_small_matrices()
    test_input_validation()
    test_sensitivity_analysis()
    test_laptop_model()
    print("\nWszystkie testy zakończone powodzeniem.")