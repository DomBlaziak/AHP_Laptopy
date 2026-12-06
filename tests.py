"""
Zestaw testów weryfikujących poprawność działania silnika AHP (`ahp_engine.py`)
oraz spójność modelu decyzyjnego zapisanego w pliku `data/laptop_ahp.json`.
"""

import json
from pathlib import Path
import numpy as np
from ahp_engine import build_reciprocal_matrix, analyze_matrix, compute_final_ranking


def test_perfectly_consistent_matrix() -> None:
    """
    Testuje macierz idealnie spójną 3x3 wygenerowaną ze znanych wag [0.6, 0.3, 0.1].
    Weryfikuje, czy lambda_max == n, CR == 0 oraz czy odtworzone wagi są dokładne.
    """
    # Dla w = [0.6, 0.3, 0.1]: a12 = 0.6/0.3 = 2, a13 = 0.6/0.1 = 6, a23 = 0.3/0.1 = 3
    M = build_reciprocal_matrix(3, [2.0, 6.0, 3.0])
    res = analyze_matrix(M, ["A", "B", "C"])

    # Sprawdzenie własności matematycznych macierzy idealnie spójnej
    assert abs(res["lambda_max"] - 3.0) < 1e-9
    assert abs(res["cr"]) < 1e-9
    assert np.allclose(res["weights"], [0.6, 0.3, 0.1], atol=1e-6)
    print("[PASS] Test 1: Macierz idealnie spójna (lambda_max = 3.0000, CR = 0.0000).")


def test_inconsistent_matrix() -> None:
    """
    Testuje wykrywanie silnej niespójności (intranzytywności ocen) w macierzy 4x4.
    Oczekuje oznaczenia macierzy jako niespójnej oraz wartości CR >= 0.10.
    """
    # Cykl sprzecznych ocen: A >> B (9), B >> C (7), ale C >> A (a13 = 0.2 = 1/5)
    M = build_reciprocal_matrix(4, [9.0, 0.2, 5.0, 7.0, 1.0 / 3.0, 9.0])
    res = analyze_matrix(M, ["A", "B", "C", "D"])

    # Weryfikacja wykrycia przekroczenia progu spójności Saaty'ego
    assert not res["is_consistent"]
    assert res["cr"] >= 0.10
    print(f"[PASS] Test 2: Macierz niespójna wykryta poprawnie (CR = {res['cr']:.4f} >= 0.10).")


def test_laptop_model() -> None:
    """
    Test integracyjny pełnego modelu wyboru laptopa z pliku `data/laptop_ahp.json`.
    Sprawdza spójność macierzy kryteriów, wszystkich macierzy wariantów oraz
    poprawność normalizacji wyników końcowego rankingu (suma wag = 1.0).
    """
    # Wczytanie danych wejściowych modelu względem położenia bieżącego skryptu
    base_dir = Path(__file__).resolve().parent
    with open(base_dir / "data" / "laptop_ahp.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    # Weryfikacja spójności macierzy kryteriów
    m_crit = build_reciprocal_matrix(len(data["criteria"]), data["criteria_upper_triangle"])
    res_crit = analyze_matrix(m_crit, data["criteria"])
    assert res_crit["is_consistent"], f"Kryteria niespójne: CR={res_crit['cr']}"

    # Weryfikacja spójności każdej macierzy wariantów oraz zebranie kolumn wag lokalnych
    cols = []
    for crit in data["criteria"]:
        m_v = build_reciprocal_matrix(len(data["variants"]), data["variants_upper_triangles"][crit])
        res_v = analyze_matrix(m_v, data["variants"])
        assert res_v["is_consistent"], f"Kryterium {crit} niespójne: CR={res_v['cr']}"
        cols.append(res_v["weights"])

    # Obliczenie rankingu końcowego i sprawdzenie sumowania się wyników globalnych do 1.0
    ranking = compute_final_ranking(res_crit["weights"], np.column_stack(cols), data["variants"])
    assert abs(sum(r["score"] for r in ranking) - 1.0) < 1e-9
    print(f"[PASS] Test 3: Model laptopów spójny; liderem jest {ranking[0]['variant']} ({ranking[0]['percent']:.2f}%).")


if __name__ == "__main__":
    # Sekwencyjne uruchomienie wszystkich testów weryfikacyjnych
    test_perfectly_consistent_matrix()
    test_inconsistent_matrix()
    test_laptop_model()
    print("\nWszystkie testy zakończone powodzeniem.")