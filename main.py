"""
Moduł uruchomieniowy i interfejs konsolowy systemu wspomagania decyzji AHP.
Odpowiada za wczytywanie i walidację modelu decyzyjnego z pliku JSON (lub ręczne
wprowadzanie macierzy z klawiatury), prezentację wyników analizy spójności
i rankingu w konsoli oraz generowanie wykresów wynikowych.
"""

from fractions import Fraction
import json
import math
from pathlib import Path
import numpy as np
import matplotlib

# Ustawienie backendu bezokienkowego, aby bezpiecznie zapisywać wykresy do plików PNG
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ahp_engine import (
    RI_TABLE,
    build_reciprocal_matrix,
    analyze_matrix,
    compute_final_ranking,
    sensitivity_analysis,
)


def _short_code(label: str) -> str:
    """Zwraca krótki kod etykiety (część przed dwukropkiem lub pierwsze 10 znaków)."""
    if ":" in label:
        return label.split(":", 1)[0].strip()
    return label.strip()[:10]


def _variant_display_name(label: str) -> str:
    """Bezpiecznie formatuje nazwę wariantu do legendy wykresu (działa także bez ':' i '(')."""
    if ":" in label:
        code, rest = label.split(":", 1)
        clean_rest = rest.split("(", 1)[0].strip()
        return f"{code.strip()}: {clean_rest}" if clean_rest else code.strip()
    return label.split("(", 1)[0].strip()


def _parse_saaty_value(raw_input: str) -> float:
    """
    Parsuje wartość oceny w skali Saaty'ego z tekstu (obsługuje liczby całkowite,
    dziesiętne z kropką lub przecinkiem oraz ułamki zwykłe, np. '1/3').
    """
    text = raw_input.strip().replace(",", ".")
    if not text:
        raise ValueError("Wartość nie może być pusta.")

    try:
        if "/" in text:
            val = float(Fraction(text))
        else:
            val = float(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Niepoprawny format liczby: '{raw_input}'.") from exc

    if not math.isfinite(val) or val <= 0.0:
        raise ValueError("Ocena musi być skończoną liczbą dodatnią (> 0).")
    return val


def print_matrix_report(title: str, res: dict) -> None:
    """
    Wyświetla w konsoli pełny raport z analizy pojedynczej macierzy porównań parami:
    - sformatowaną macierz odwrotnie symetryczną,
    - zestawienie wag z metody wektora własnego i średnich geometrycznych,
    - parametry spójności (lambda_max, CI, RI, CR) oraz ewentualne ostrzeżenie
      wraz ze wskazaniem najbardziej niespójnej pary.
    """
    print("=" * 78)
    print(f"MACIERZ: {title}")
    print("-" * 78)
    labels = res["labels"]
    M = res["matrix"]

    # Wyciągnięcie krótkich prefiksów etykiet do czytelnego nagłówka tabeli
    short_labels = [_short_code(lbl) for lbl in labels]
    header = " " * 10 + "".join([f"{s:>10s}" for s in short_labels])
    print(header)

    # Wyświetlenie wszystkich wierszy macierzy odwrotnie symetrycznej
    for idx, row in enumerate(M):
        row_str = "".join([f"{val:10.3f}" for val in row])
        print(f"{short_labels[idx]:<10s}{row_str}")

    # Porównanie wag głównych (wektor własny) z metodą przybliżoną (średnia geometryczna)
    print("\nWektory wag (metoda wektora własnego vs średnia geometryczna):")
    for lbl, w_eig, w_gm in zip(labels, res["weights"], res["weights_gm"]):
        print(f"  - {lbl:<55s} | w_eig = {w_eig:.4f} ({w_eig*100:5.2f}%) | w_gm = {w_gm:.4f}")

    # Wypisanie wskaźników spójności macierzy Saaty'ego
    print(
        f"\nParametry spójności: lambda_max = {res['lambda_max']:.4f}, "
        f"CI = {res['ci']:.4f}, RI = {res['ri']:.2f}, CR = {res['cr']:.4f}"
    )
    print(f"Maks. różnica |w_eig - w_gm| = {res['max_method_diff']:.6f}")

    # Weryfikacja progu akceptowalności niespójności (CR < 0.10)
    if res["is_consistent"]:
        print("STATUS SPÓJNOŚCI: OK (CR < 0.10 - macierz spójna).")
    else:
        print("OSTRZEŻENIE: CR >= 0.10 - macierz NIESPÓJNA! Należy skorygować oceny.")
        if res["most_inconsistent"] is not None:
            a, b, given, ideal = res["most_inconsistent"]
            print(
                f"Najbardziej niespójne porównanie: '{a}' vs '{b}' "
                f"(podano: {given:.3f}, wynikające z wag: {ideal:.3f})."
            )


def save_charts(ranking: list[dict], sens: dict | None, variants: list[str], out_dir: Path) -> None:
    """
    Generuje i zapisuje do katalogu wyjściowego wykresy w formacie PNG:
    1. wykres_rankingu.png — poziomy wykres słupkowy globalnego wyniku AHP [%],
    2. wykres_wrazliwosci.png — wykres liniowy zmian rankingu przy modyfikacji
       wagi najważniejszego kryterium o ±20% (jeśli przekazano wyniki analizy wrażliwości).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Wykres 1: Ranking końcowy (odwrócenie kolejności, aby lider był na górze) ---
    names = [item["variant"].split("(", 1)[0].strip() for item in ranking][::-1]
    scores = [item["percent"] for item in ranking][::-1]

    plt.figure(figsize=(9, 4.5))
    bars = plt.barh(names, scores, color="#2b6cb0")
    plt.xlabel("Wynik globalny AHP [%]")
    plt.title("Ranking końcowy wariantów (AHP)")
    plt.xlim(0, max(scores) + 6)

    # Etykiety wartości procentowych bezpośrednio przy słupkach
    for bar, val in zip(bars, scores):
        plt.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center")
    plt.tight_layout()
    plt.savefig(out_dir / "wykres_rankingu.png", dpi=200)
    plt.close()

    if sens is None:
        return

    # --- Wykres 2: Analiza wrażliwości ±20% dla najważniejszego kryterium ---
    x_labels = [f"{sc['delta']:+.0%}\n(w={sc['modified_weight']:.3f})" for sc in sens["scenarios"]]

    plt.figure(figsize=(8.5, 4.8))
    for v_full in variants:
        y_vals = []
        for sc in sens["scenarios"]:
            score_map = {item["variant"]: item["percent"] for item in sc["ranking"]}
            y_vals.append(score_map[v_full])
        plt.plot(
            x_labels,
            y_vals,
            marker="o",
            linewidth=2,
            label=_variant_display_name(v_full),
        )

    plt.ylabel("Wynik globalny [%]")
    plt.xlabel(f"Zmiana wagi kryterium: {sens['criterion_name']}")
    plt.title("Analiza wrażliwości rankingu AHP (zmiana wagi głównego kryterium o ±20%)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_dir / "wykres_wrazliwosci.png", dpi=200)
    plt.close()


def _validate_json_model(data: dict) -> None:
    """Waliduje strukturę i kompletność danych modelu AHP wczytanych z pliku JSON."""
    required_keys = {"goal", "criteria", "variants", "criteria_upper_triangle", "variants_upper_triangles"}
    missing = required_keys - set(data.keys())
    if missing:
        raise ValueError(f"Brak wymaganych pól w pliku JSON: {sorted(missing)}.")

    criteria = data["criteria"]
    variants = data["variants"]
    if not isinstance(criteria, list) or not criteria or not all(isinstance(c, str) and c.strip() for c in criteria):
        raise ValueError("Pole 'criteria' musi być niepustą listą niepustych nazw kryteriów.")
    if len(set(criteria)) != len(criteria):
        raise ValueError("Nazwy kryteriów w polu 'criteria' muszą być unikalne.")

    if not isinstance(variants, list) or not variants or not all(isinstance(v, str) and v.strip() for v in variants):
        raise ValueError("Pole 'variants' musi być niepustą listą niepustych nazw wariantów.")
    if len(set(variants)) != len(variants):
        raise ValueError("Nazwy wariantów w polu 'variants' muszą być unikalne.")

    var_triangles = data["variants_upper_triangles"]
    if not isinstance(var_triangles, dict):
        raise ValueError("Pole 'variants_upper_triangles' musi być obiektem mapującym kryteria na listy ocen.")
    missing_crits = [c for c in criteria if c not in var_triangles]
    if missing_crits:
        raise ValueError(f"Brak macierzy porównań wariantów dla kryteriów: {missing_crits}.")


def run_from_json(json_path: Path) -> None:
    """
    Przeprowadza pełny proces analizy AHP na podstawie danych z pliku JSON:
    1. Wczytanie i walidacja celu, kryteriów, wariantów oraz macierzy porównań.
    2. Wyznaczenie wag kryteriów oraz sprawdzenie spójności macierzy kryteriów.
    3. Wyznaczenie wag lokalnych wariantów względem każdego kryterium.
    4. Agregacja addytywna i wyświetlenie rankingu końcowego (z ostrzeżeniem przy niespójności).
    5. Analiza wrażliwości ±20% dla najważniejszego kryterium i zapis wykresów.
    """
    if not json_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku modelu: {json_path}")

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Błąd składni JSON w pliku {json_path}: {exc}") from exc

    _validate_json_model(data)

    goal = data["goal"]
    criteria = data["criteria"]
    variants = data["variants"]

    print("SYSTEM WSPOMAGANIA DECYZJI - METODA AHP (Analytic Hierarchy Process)")
    print(f"CEL DECYZJI: {goal}")

    inconsistent_matrices: list[str] = []

    # Krok 1: Analiza macierzy porównań kryteriów względem celu głównego
    m_crit = build_reciprocal_matrix(len(criteria), data["criteria_upper_triangle"])
    res_crit = analyze_matrix(m_crit, criteria)
    print_matrix_report("Porównanie kryteriów względem celu", res_crit)
    if not res_crit["is_consistent"]:
        inconsistent_matrices.append(f"Kryteria (CR={res_crit['cr']:.4f})")

    # Krok 2: Analiza macierzy porównań wariantów osobno dla każdego kryterium
    variant_weights_cols = []
    for crit in criteria:
        upper = data["variants_upper_triangles"][crit]
        m_var = build_reciprocal_matrix(len(variants), upper)
        res_var = analyze_matrix(m_var, variants)
        print_matrix_report(f"Porównanie wariantów względem: {crit}", res_var)
        if not res_var["is_consistent"]:
            inconsistent_matrices.append(f"{crit} (CR={res_var['cr']:.4f})")
        variant_weights_cols.append(res_var["weights"])

    # Złożenie kolumn wag lokalnych w macierz (liczba_wariantów x liczba_kryteriów)
    W_variants = np.column_stack(variant_weights_cols)
    w_criteria = res_crit["weights"]

    # Krok 3: Obliczenie i wyświetlenie rankingu końcowego (agregacja addytywna)
    ranking = compute_final_ranking(w_criteria, W_variants, variants)
    print("\n" + "=" * 78)
    print("RANKING KOŃCOWY WARIANTÓW")
    print("=" * 78)
    if inconsistent_matrices:
        print("UWAGA: Wykryto niespójność (CR >= 0.10) w macierzach:")
        for item_msg in inconsistent_matrices:
            print(f"  - {item_msg}")
        print("Ranking końcowy ma charakter wyłącznie orientacyjny do czasu korekty ocen.\n")

    for item in ranking:
        print(f"  {item['rank']}. {item['variant']:<58s} -> {item['score']:.4f} ({item['percent']:.2f}%)")

    # Krok 4: Analiza wrażliwości dla kryterium o najwyższej wadze (±20%)
    sens = None
    if len(criteria) >= 2:
        sens = sensitivity_analysis(w_criteria, W_variants, criteria, variants, deltas=(-0.20, 0.0, 0.20))
        print("\n" + "=" * 78)
        print(f"ANALIZA WRAŻLIWOŚCI (kryterium: {sens['criterion_name']}, waga bazowa = {sens['base_weight']:.4f})")
        print("=" * 78)
        for sc in sens["scenarios"]:
            order_str = " > ".join(
                [f"{_short_code(r['variant'])} ({r['percent']:.2f}%)" for r in sc["ranking"]]
            )
            clamp_note = " [przycięto do zakresu (0, 1)]" if sc["clamped"] else ""
            print(f"  Zmiana {sc['delta']:+5.0%} (w = {sc['modified_weight']:.4f}){clamp_note}: {order_str}")
    else:
        print("\nPominięto analizę wrażliwości (wymagane co najmniej 2 kryteria).")

    # Krok 5: Wygenerowanie i zapisanie wykresów do katalogu output/ w katalogu projektu
    out_dir = Path(__file__).resolve().parent / "output"
    save_charts(ranking, sens, variants, out_dir)
    print(f"\nZapisano wykresy do folderu: {out_dir.resolve()}")


def interactive_single_matrix() -> None:
    """
    Tryb interaktywny umożliwiający ręczne wprowadzenie z klawiatury górnego
    trójkąta pojedynczej macierzy n x n, a następnie wyświetlenie jej wag i spójności.
    """
    max_n = max(RI_TABLE)
    while True:
        raw_n = input(f"Podaj rozmiar macierzy n (2..{max_n}): ").strip()
        try:
            n = int(raw_n)
            if 2 <= n <= max_n:
                break
            print(f"Rozmiar musi mieścić się w zakresie 2..{max_n}.")
        except ValueError:
            print("Podaj poprawną liczbę całkowitą.")

    labels = [f"Element_{i+1}" for i in range(n)]
    upper = []

    # Wczytywanie n*(n-1)/2 ocen leżących powyżej głównej przekątnej
    print("Podaj elementy powyżej przekątnej (np. 3, 0.3333 lub 1/3):")
    for i in range(n):
        for j in range(i + 1, n):
            while True:
                raw_val = input(f"  a[{i+1},{j+1}] ({labels[i]} vs {labels[j]}): ")
                try:
                    val = _parse_saaty_value(raw_val)
                    upper.append(val)
                    break
                except ValueError as exc:
                    print(f"  Błąd: {exc} Spróbuj ponownie.")

    # Budowa macierzy odwrotnie symetrycznej i wyświetlenie pełnego raportu
    M = build_reciprocal_matrix(n, upper)
    res = analyze_matrix(M, labels)
    print_matrix_report("Macierz wprowadzona ręcznie", res)


if __name__ == "__main__":
    # Wyznaczenie domyślnej ścieżki do pliku z modelem decyzyjnym
    base_dir = Path(__file__).resolve().parent
    default_json = base_dir / "data" / "laptop_ahp.json"

    # Menu wyboru trybu pracy aplikacji z walidacją wyboru użytkownika
    print("Wybierz tryb pracy:")
    print("  1 - Pełna analiza modelu z pliku data/laptop_ahp.json")
    print("  2 - Test pojedynczej macierzy wprowadzanej ręcznie z klawiatury")
    while True:
        choice = input("Twój wybór [1/2, domyślnie 1]: ").strip()
        if choice in ("", "1", "2"):
            break
        print("Niepoprawny wybór. Wpisz 1, 2 lub naciśnij Enter.")

    try:
        if choice == "2":
            interactive_single_matrix()
        else:
            run_from_json(default_json)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nBŁĄD DANYCH: {exc}")