import json
from pathlib import Path
import numpy as np
from ahp_engine import build_reciprocal_matrix, analyze_matrix, compute_final_ranking


def test_perfectly_consistent_matrix() -> None:
    # Macierz idealnie spójna: w = [0.6, 0.3, 0.1] -> a12=2, a13=6, a23=3
    M = build_reciprocal_matrix(3, [2.0, 6.0, 3.0])
    res = analyze_matrix(M, ["A", "B", "C"])
    assert abs(res["lambda_max"] - 3.0) < 1e-9
    assert abs(res["cr"]) < 1e-9
    assert np.allclose(res["weights"], [0.6, 0.3, 0.1], atol=1e-6)
    print("[PASS] Test 1: Macierz idealnie spójna (lambda_max = 3.0000, CR = 0.0000).")


def test_inconsistent_matrix() -> None:
    # Macierz silnie niespójna: A >> B (9), B >> C (7), ale C >> A (5 -> a13 = 1/5)
    M = build_reciprocal_matrix(4, [9.0, 0.2, 5.0, 7.0, 1.0 / 3.0, 9.0])
    res = analyze_matrix(M, ["A", "B", "C", "D"])
    assert not res["is_consistent"]
    assert res["cr"] >= 0.10
    print(f"[PASS] Test 2: Macierz niespójna wykryta poprawnie (CR = {res['cr']:.4f} >= 0.10).")


def test_laptop_model() -> None:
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
    print(f"[PASS] Test 3: Model laptopów spójny; liderem jest {ranking[0]['variant']} ({ranking[0]['percent']:.2f}%).")


if __name__ == "__main__":
    test_perfectly_consistent_matrix()
    test_inconsistent_matrix()
    test_laptop_model()
    print("\nWszystkie testy zakończone powodzeniem.")