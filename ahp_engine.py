"""
Moduł zawierający funkcje do analizy metodą AHP (Analytic Hierarchy Process).
"""

import numpy as np

# Tabela losowego indeksu spójności RI (Saaty) dla rozmiaru macierzy n = 1..10
RI_TABLE = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}


def build_reciprocal_matrix(n: int, upper_triangle: list[float]) -> np.ndarray:
    """
    Tworzy macierz porównań parami n x n z listy n*(n-1)/2 elementów
    leżących powyżej głównej przekątnej. Wymusza a_ii = 1 oraz a_ji = 1 / a_ij.
    """
    expected = n * (n - 1) // 2
    if len(upper_triangle) != expected:
        raise ValueError(
            f"Nieprawidłowa liczba porównań dla n={n}: oczekiwano {expected}, otrzymano {len(upper_triangle)}."
        )

    matrix = np.ones((n, n), dtype=float)
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            val = float(upper_triangle[idx])
            if val <= 0:
                raise ValueError("Oceny w skali Saaty'ego muszą być liczbami dodatnimi.")
            matrix[i, j] = val
            matrix[j, i] = 1.0 / val
            idx += 1
    return matrix


def find_most_inconsistent_pair(
    matrix: np.ndarray, weights: np.ndarray, labels: list[str]
) -> tuple[str, str, float, float]:
    """
    Znajduje parę (i, j) powyżej przekątnej, dla której podana ocena a_ij
    najbardziej odbiega od teoretycznego ilorazu wag w_i / w_j.
    """
    n = matrix.shape[0]
    worst_pair = (labels[0], labels[1], matrix[0, 1], weights[0] / weights[1])
    max_ratio_error = -1.0

    for i in range(n):
        for j in range(i + 1, n):
            ideal_ratio = weights[i] / weights[j]
            actual = matrix[i, j]
            ratio_error = max(actual / ideal_ratio, ideal_ratio / actual)
            if ratio_error > max_ratio_error:
                max_ratio_error = ratio_error
                worst_pair = (labels[i], labels[j], actual, ideal_ratio)

    return worst_pair


def analyze_matrix(matrix: np.ndarray, labels: list[str]) -> dict:
    """
    Oblicza dla macierzy porównań parami:
    - lambda_max oraz znormalizowany wektor własny (wagi główne),
    - wagi przybliżone metodą średnich geometrycznych wierszy (do porównania),
    - wskaźnik spójności CI oraz współczynnik spójności CR,
    - informację o przekroczeniu progu CR >= 0.10 wraz z najbardziej niespójną parą.
    """
    n = matrix.shape[0]
    if n not in RI_TABLE:
        raise ValueError(f"Brak wartości RI w tablicy dla n={n}.")

    # Metoda wektora własnego (Lab 13)
    eigvals, eigvecs = np.linalg.eig(matrix)
    max_idx = int(np.argmax(eigvals.real))
    lambda_max = float(eigvals[max_idx].real)

    raw_vec = eigvecs[:, max_idx].real
    if np.sum(raw_vec) < 0:
        raw_vec = -raw_vec
    weights_eig = np.abs(raw_vec)
    weights_eig = weights_eig / np.sum(weights_eig)

    # Metoda średnich geometrycznych wierszy (porównawcza)
    geom_means = np.prod(matrix, axis=1) ** (1.0 / n)
    weights_gm = geom_means / np.sum(geom_means)
    max_method_diff = float(np.max(np.abs(weights_eig - weights_gm)))

    # Badanie spójności (CI i CR)
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    if abs(ci) < 1e-12:
        ci = 0.0
    ri = RI_TABLE[n]
    cr = (ci / ri) if ri > 0 else 0.0
    is_consistent = cr < 0.10

    most_inconsistent = find_most_inconsistent_pair(matrix, weights_eig, labels)

    return {
        "matrix": matrix,
        "labels": labels,
        "weights": weights_eig,
        "weights_gm": weights_gm,
        "max_method_diff": max_method_diff,
        "lambda_max": lambda_max,
        "ci": ci,
        "ri": ri,
        "cr": cr,
        "is_consistent": is_consistent,
        "most_inconsistent": most_inconsistent,
    }


def compute_final_ranking(
    criteria_weights: np.ndarray,
    variant_weights_matrix: np.ndarray,
    variants: list[str],
) -> list[dict]:
    """
    Agregacja addytywna: S = W_wariantow @ w_kryteriow.
    variant_weights_matrix ma wymiar (liczba_wariantow x liczba_kryteriow).
    """
    scores = variant_weights_matrix @ criteria_weights
    order = np.argsort(scores)[::-1]
    ranking = []
    for pos, idx in enumerate(order, start=1):
        ranking.append(
            {
                "rank": pos,
                "variant": variants[idx],
                "score": float(scores[idx]),
                "percent": float(scores[idx] * 100.0),
            }
        )
    return ranking


def sensitivity_analysis(
    criteria_weights: np.ndarray,
    variant_weights_matrix: np.ndarray,
    criteria_names: list[str],
    variants: list[str],
    deltas: tuple[float, ...] = (-0.20, 0.0, 0.20),
) -> dict:
    """
    Zmienia wagę najważniejszego kryterium o zadane odchylenia (np. -20%, 0%, +20%),
    proporcjonalnie renormalizuje pozostałe wagi do sumy 1 i wyznacza nowe rankingi.
    """
    top_idx = int(np.argmax(criteria_weights))
    top_name = criteria_names[top_idx]
    base_weight = float(criteria_weights[top_idx])

    scenarios = []
    for delta in deltas:
        mod_weights = criteria_weights.copy()
        new_top_w = base_weight * (1.0 + delta)
        if not (0.0 < new_top_w < 1.0):
            raise ValueError("Zmodyfikowana waga kryterium wyszła poza przedział (0, 1).")

        other_sum = 1.0 - base_weight
        scale = (1.0 - new_top_w) / other_sum
        mod_weights *= scale
        mod_weights[top_idx] = new_top_w

        ranking = compute_final_ranking(mod_weights, variant_weights_matrix, variants)
        scenarios.append(
            {
                "delta": delta,
                "modified_weight": new_top_w,
                "criteria_weights": mod_weights,
                "ranking": ranking,
            }
        )

    return {
        "criterion_index": top_idx,
        "criterion_name": top_name,
        "base_weight": base_weight,
        "scenarios": scenarios,
    }