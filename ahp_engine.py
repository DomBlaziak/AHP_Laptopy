"""
Moduł zawierający funkcje do analizy metodą AHP (Analytic Hierarchy Process).
"""

import math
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
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"Rozmiar macierzy n musi być liczbą całkowitą >= 1 (otrzymano: {n!r}).")
    if n not in RI_TABLE:
        raise ValueError(f"Brak wartości RI w tablicy dla n={n} (obsługiwany zakres: 1..{max(RI_TABLE)}).")

    expected = n * (n - 1) // 2
    if not isinstance(upper_triangle, (list, tuple, np.ndarray)):
        raise ValueError("Parametr upper_triangle musi być sekwencją liczb.")
    if len(upper_triangle) != expected:
        raise ValueError(
            f"Nieprawidłowa liczba porównań dla n={n}: oczekiwano {expected}, otrzymano {len(upper_triangle)}."
        )

    matrix = np.ones((n, n), dtype=float)
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            raw_val = upper_triangle[idx]
            if isinstance(raw_val, bool):
                raise ValueError("Oceny w skali Saaty'ego muszą być liczbami dodatnimi, nie wartością logiczną.")
            try:
                val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Nieprawidłowa wartość oceny porównania: {raw_val!r}.") from exc

            if not math.isfinite(val) or val <= 0.0:
                raise ValueError("Oceny w skali Saaty'ego muszą być skończonymi liczbami dodatnimi.")

            matrix[i, j] = val
            matrix[j, i] = 1.0 / val
            idx += 1
    return matrix


def find_most_inconsistent_pair(
    matrix: np.ndarray, weights: np.ndarray, labels: list[str]
) -> tuple[str, str, float, float] | None:
    """
    Znajduje parę (i, j) powyżej przekątnej, dla której podana ocena a_ij
    najbardziej odbiega od teoretycznego ilorazu wag w_i / w_j.
    Dla macierzy 1x1 zwraca None (brak par poza przekątną).
    """
    n = matrix.shape[0]
    if n < 2:
        return None
    if len(labels) != n or len(weights) != n:
        raise ValueError("Rozmiary macierzy, wag i etykiet muszą być zgodne.")
    if np.any(weights <= 0.0):
        raise ValueError("Wszystkie wagi muszą być dodatnie.")

    worst_pair = (labels[0], labels[1], float(matrix[0, 1]), float(weights[0] / weights[1]))
    max_ratio_error = -1.0

    for i in range(n):
        for j in range(i + 1, n):
            ideal_ratio = float(weights[i] / weights[j])
            actual = float(matrix[i, j])
            ratio_error = max(actual / ideal_ratio, ideal_ratio / actual)
            if ratio_error > max_ratio_error:
                max_ratio_error = ratio_error
                worst_pair = (labels[i], labels[j], actual, ideal_ratio)

    return worst_pair


def analyze_matrix(matrix: np.ndarray, labels: list[str]) -> dict:
    """
    Oblicza dla macierzy porównań parami:
    - lambda_max oraz znormalizowany główny wektor własny (wagi),
    - wagi przybliżone metodą średnich geometrycznych wierszy (do porównania),
    - wskaźnik spójności CI oraz współczynnik spójności CR,
    - informację o przekroczeniu progu CR >= 0.10 wraz z najbardziej niespójną parą.
    """
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Macierz porównań musi być dwuwymiarową macierzą kwadratową.")

    n = matrix.shape[0]
    if n not in RI_TABLE:
        raise ValueError(f"Brak wartości RI w tablicy dla n={n}.")
    if len(labels) != n:
        raise ValueError(f"Liczba etykiet ({len(labels)}) musi odpowiadać rozmiarowi macierzy ({n}).")
    if not np.all(np.isfinite(matrix)) or np.any(matrix <= 0.0):
        raise ValueError("Wszystkie elementy macierzy porównań muszą być skończone i dodatnie.")
    if not np.allclose(np.diag(matrix), 1.0, atol=1e-9):
        raise ValueError("Elementy na głównej przekątnej macierzy porównań muszą wynosić 1.")
    if not np.allclose(matrix * matrix.T, 1.0, rtol=1e-6, atol=1e-9):
        raise ValueError("Macierz nie spełnia warunku odwrotnej symetrii (a_ji = 1 / a_ij).")

    # Metoda głównego wektora własnego (tw. Perrona-Frobeniusa: dominująca wartość własna jest rzeczywista)
    eigvals, eigvecs = np.linalg.eig(matrix)
    real_mask = np.isclose(eigvals.imag, 0.0, atol=1e-8)
    real_indices = np.where(real_mask)[0]
    if len(real_indices) == 0:
        raise ValueError("Nie znaleziono rzeczywistej wartości własnej dla macierzy porównań.")

    max_idx = int(real_indices[np.argmax(eigvals[real_indices].real)])
    lambda_max = float(eigvals[max_idx].real)

    raw_vec = eigvecs[:, max_idx].real
    if np.sum(raw_vec) < 0:
        raw_vec = -raw_vec
    if np.any(raw_vec <= 0.0):
        raise ValueError("Główny wektor własny zawiera niedodatnie składowe — macierz jest numerycznie niepoprawna.")
    weights_eig = raw_vec / np.sum(raw_vec)

    # Metoda średnich geometrycznych wierszy (bezpieczna numerycznie dzięki log/exp)
    geom_means = np.exp(np.mean(np.log(matrix), axis=1))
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
    c_weights = np.asarray(criteria_weights, dtype=float)
    v_matrix = np.asarray(variant_weights_matrix, dtype=float)

    if c_weights.ndim != 1 or len(c_weights) == 0:
        raise ValueError("Wektor wag kryteriów musi być niepustą tablicą 1D.")
    if len(variants) == 0:
        raise ValueError("Lista wariantów nie może być pusta.")
    if v_matrix.ndim != 2 or v_matrix.shape != (len(variants), len(c_weights)):
        raise ValueError(
            f"Nieprawidłowy wymiar macierzy wag wariantów: oczekiwano {(len(variants), len(c_weights))}, "
            f"otrzymano {v_matrix.shape}."
        )
    if not np.all(np.isfinite(c_weights)) or np.any(c_weights < 0.0):
        raise ValueError("Wagi kryteriów muszą być skończone i nieujemne.")
    if not np.all(np.isfinite(v_matrix)) or np.any(v_matrix < 0.0):
        raise ValueError("Wagi wariantów muszą być skończone i nieujemne.")
    if not math.isclose(float(np.sum(c_weights)), 1.0, rel_tol=1e-5, abs_tol=1e-6):
        raise ValueError("Wagi kryteriów muszą sumować się do 1.0.")

    scores = v_matrix @ c_weights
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
    criterion_index: int | None = None,
) -> dict:
    """
    Zmienia wagę wybranego (domyślnie najważniejszego) kryterium o zadane odchylenia
    (np. -20%, 0%, +20%), proporcjonalnie renormalizuje pozostałe wagi do sumy 1
    i wyznacza nowe rankingi. Gdy zmodyfikowana waga wykracza poza (0, 1), jest
    bezpiecznie przycinana do przedziału [1e-6, 1 - 1e-6] z oznaczeniem clamped=True.
    """
    c_weights = np.asarray(criteria_weights, dtype=float)
    if c_weights.ndim != 1 or len(c_weights) < 2:
        raise ValueError("Analiza wrażliwości wymaga co najmniej dwóch kryteriów.")
    if len(criteria_names) != len(c_weights):
        raise ValueError("Liczba nazw kryteriów musi odpowiadać długości wektora wag.")
    if not deltas:
        raise ValueError("Lista odchyleń deltas nie może być pusta.")

    top_idx = int(np.argmax(c_weights)) if criterion_index is None else int(criterion_index)
    if not (0 <= top_idx < len(c_weights)):
        raise ValueError(f"Indeks kryterium poza zakresem: {top_idx}.")

    top_name = criteria_names[top_idx]
    base_weight = float(c_weights[top_idx])
    other_sum = 1.0 - base_weight
    if other_sum <= 1e-12:
        raise ValueError("Pozostałe kryteria mają zerową sumę wag — brak możliwości renormalizacji.")

    scenarios = []
    eps = 1e-6
    for delta in deltas:
        if isinstance(delta, bool) or not math.isfinite(float(delta)):
            raise ValueError(f"Nieprawidłowa wartość delta: {delta!r}.")

        raw_new_w = base_weight * (1.0 + float(delta))
        new_top_w = min(max(raw_new_w, eps), 1.0 - eps)
        clamped = not math.isclose(raw_new_w, new_top_w, rel_tol=0.0, abs_tol=1e-12)

        mod_weights = c_weights.copy()
        scale = (1.0 - new_top_w) / other_sum
        mod_weights *= scale
        mod_weights[top_idx] = new_top_w

        ranking = compute_final_ranking(mod_weights, variant_weights_matrix, variants)
        scenarios.append(
            {
                "delta": float(delta),
                "modified_weight": float(new_top_w),
                "requested_weight": float(raw_new_w),
                "clamped": clamped,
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