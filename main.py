"""
Moduł uruchomieniowy i interfejs konsolowy systemu wspomagania decyzji AHP.
Odpowiada za wczytywanie modelu decyzyjnego z pliku JSON (lub ręczne wprowadzanie
macierzy z klawiatury), prezentację wyników analizy spójności i rankingu w konsoli
oraz generowanie wykresów wynikowych.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib

# Ustawienie backendu bezokienkowego
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ahp_engine import (
    build_reciprocal_matrix,
    analyze_matrix,
    compute_final_ranking,
    sensitivity_analysis,
)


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

    # Wyciągnięcie krótkich prefiksów etykiet (np. K1, W1) do czytelnego nagłówka tabeli
    short_labels = [lbl.split(":")[0] for lbl in labels]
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
        a, b, given, ideal = res["most_inconsistent"]
        print("OSTRZEŻENIE: CR >= 0.10 - macierz NIESPÓJNA! Należy skorygować oceny.")
        print(
            f"Najbardziej niespójne porównanie: '{a}' vs '{b}' "
            f"(podano: {given:.3f}, wynikające z wag: {ideal:.3f})."
        )


def save_charts(ranking: list[dict], sens: dict, variants: list[str], out_dir: Path) -> None:
    """
    Generuje i zapisuje do katalogu wyjściowego dwa wykresy w formacie PNG:
    1. wykres_rankingu.png — poziomy wykres słupkowy globalnego wyniku AHP [%],
    2. wykres_wrazliwosci.png — wykres liniowy zmian rankingu przy modyfikacji
       wagi najważniejszego kryterium o ±20%.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Wykres 1: Ranking końcowy (odwrócenie kolejności, aby lider był na górze) ---
    names = [item["variant"].split("(")[0].strip() for item in ranking][::-1]
    scores = [item["percent"] for item in ranking][::-1]

    plt.figure(figsize=(9, 4.5))
    bars = plt.barh(names, scores, color="#2b6cb0")
    plt.xlabel("Wynik globalny AHP [%]")
    plt.title("Ranking końcowy laptopów dla studenta informatyki (AHP)")
    plt.xlim(0, max(scores) + 5)

    # Etykiety wartości procentowych bezpośrednio przy słupkach
    for bar, val in zip(bars, scores):
        plt.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center")
    plt.tight_layout()
    plt.savefig(out_dir / "wykres_rankingu.png", dpi=200)
    plt.close()

    # --- Wykres 2: Analiza wrażliwości ±20% dla najważniejszego kryterium ---
    short_variants = [v.split(":")[0] for v in variants]
    x_labels = [f"{sc['delta']:+.0%}\n(w={sc['modified_weight']:.3f})" for sc in sens["scenarios"]]

    plt.figure(figsize=(8.5, 4.8))
    for v_idx, v_full in enumerate(variants):
        # Zbieranie wyniku danego wariantu w kolejnych scenariuszach wrażliwości
        y_vals = []
        for sc in sens["scenarios"]:
            score_map = {item["variant"]: item["percent"] for item in sc["ranking"]}
            y_vals.append(score_map[v_full])
        plt.plot(
            x_labels,
            y_vals,
            marker="o",
            linewidth=2,
            label=f"{short_variants[v_idx]}: {v_full.split(':')[1].split('(')[0].strip()}",
        )

    plt.ylabel("Wynik globalny [%]")
    plt.xlabel(f"Zmiana wagi kryterium: {sens['criterion_name']}")
    plt.title("Analiza wrażliwości rankingu AHP (zmiana wagi głównego kryterium o ±20%)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="best", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_dir / "wykres_wrazliwosci.png", dpi=200)
    plt.close()


def run_from_json(json_path: Path) -> None:
    """
    Przeprowadza pełny proces analizy AHP na podstawie danych z pliku JSON:
    1. Wczytanie celu, listy kryteriów, wariantów i górnych trójkątów macierzy.
    2. Wyznaczenie wag kryteriów oraz sprawdzenie spójności macierzy kryteriów.
    3. Wyznaczenie wag lokalnych wariantów względem każdego kryterium.
    4. Agregacja addytywna i wyświetlenie rankingu końcowego.
    5. Analiza wrażliwości ±20% dla najważniejszego kryterium i zapis wykresów.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    goal = data["goal"]
    criteria = data["criteria"]
    variants = data["variants"]

    print("SYSTEM WSPOMAGANIA DECYZJI - METODA AHP (Analytic Hierarchy Process)")
    print(f"CEL DECYZJI: {goal}")

    # Krok 1: Analiza macierzy porównań kryteriów względem celu głównego
    m_crit = build_reciprocal_matrix(len(criteria), data["criteria_upper_triangle"])
    res_crit = analyze_matrix(m_crit, criteria)
    print_matrix_report("Porównanie kryteriów względem celu", res_crit)

    # Krok 2: Analiza macierzy porównań wariantów osobno dla każdego kryterium
    variant_weights_cols = []
    for crit in criteria:
        upper = data["variants_upper_triangles"][crit]
        m_var = build_reciprocal_matrix(len(variants), upper)
        res_var = analyze_matrix(m_var, variants)
        print_matrix_report(f"Porównanie wariantów względem: {crit}", res_var)
        variant_weights_cols.append(res_var["weights"])

    # Złożenie kolumn wag lokalnych w macierz (liczba_wariantów x liczba_kryteriów)
    W_variants = np.column_stack(variant_weights_cols)
    w_criteria = res_crit["weights"]

    # Krok 3: Obliczenie i wyświetlenie rankingu końcowego (agregacja addytywna)
    ranking = compute_final_ranking(w_criteria, W_variants, variants)
    print("\n" + "=" * 78)
    print("RANKING KOŃCOWY WARIANTÓW")
    print("=" * 78)
    for item in ranking:
        print(f"  {item['rank']}. {item['variant']:<58s} -> {item['score']:.4f} ({item['percent']:.2f}%)")

    # Krok 4: Analiza wrażliwości dla kryterium o najwyższej wadze (±20%)
    sens = sensitivity_analysis(w_criteria, W_variants, criteria, variants, deltas=(-0.20, 0.0, 0.20))
    print("\n" + "=" * 78)
    print(f"ANALIZA WRAŻLIWOŚCI (kryterium: {sens['criterion_name']}, waga bazowa = {sens['base_weight']:.4f})")
    print("=" * 78)
    for sc in sens["scenarios"]:
        order_str = " > ".join(
            [f"{r['variant'].split(':')[0]} ({r['percent']:.2f}%)" for r in sc["ranking"]]
        )
        print(f"  Zmiana {sc['delta']:+5.0%} (w = {sc['modified_weight']:.4f}): {order_str}")

    # Krok 5: Wygenerowanie i zapisanie wykresów do katalogu output/
    out_dir = json_path.parent.parent / "output"
    save_charts(ranking, sens, variants, out_dir)
    print(f"\nZapisano wykresy do folderu: {out_dir.resolve()}")


def interactive_single_matrix() -> None:
    """
    Tryb interaktywny umożliwiający ręczne wprowadzenie z klawiatury górnego
    trójkąta pojedynczej macierzy n x n, a następnie wyświetlenie jej wag i spójności.
    """
    n = int(input("Podaj rozmiar macierzy n (3..10): "))
    labels = [f"Element_{i+1}" for i in range(n)]
    upper = []

    # Wczytywanie n*(n-1)/2 ocen leżących powyżej głównej przekątnej
    print("Podaj elementy powyżej przekątnej (np. 3 lub 0.3333):")
    for i in range(n):
        for j in range(i + 1, n):
            val = float(input(f"  a[{i+1},{j+1}] ({labels[i]} vs {labels[j]}): "))
            upper.append(val)

    # Budowa macierzy odwrotnie symetrycznej i wyświetlenie pełnego raportu
    M = build_reciprocal_matrix(n, upper)
    res = analyze_matrix(M, labels)
    print_matrix_report("Macierz wprowadzona ręcznie", res)


if __name__ == "__main__":
    # Wyznaczenie domyślnej ścieżki do pliku z modelem decyzyjnym
    base_dir = Path(__file__).resolve().parent
    default_json = base_dir / "data" / "laptop_ahp.json"

    # Menu wyboru trybu pracy aplikacji
    print("Wybierz tryb pracy:")
    print("  1 - Pełna analiza modelu z pliku data/laptop_ahp.json")
    print("  2 - Test pojedynczej macierzy wprowadzanej ręcznie z klawiatury")
    choice = input("Twój wybór [1/2, domyślnie 1]: ").strip()

    if choice == "2":
        interactive_single_matrix()
    else:
        run_from_json(default_json)