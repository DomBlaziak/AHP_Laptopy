# Proces analizy decyzji metodą AHP w projekcie

Metoda **AHP (Analytic Hierarchy Process)** sprowadza złożony problem wyboru najlepszego wariantu do sekwencji prostych porównań parami i operacji macierzowych. Cały proces składa się z **6 kroków**.

---

## Krok 1. Zbudowanie struktury hierarchicznej problemu

- **Na kartce:**  
  Rozpisujesz problem w postaci 3-poziomowego drzewa:
  1. **Cel główny** (co chcemy wybrać),
  2. **Kryteria** ($K_1, K_2, \dots, K_m$ — na podstawie czego oceniamy),
  3. **Warianty** ($W_1, W_2, \dots, W_n$ — spośród czego wybieramy).
- **Co oznacza wynik:**  
  Masz zamkniętą listę kryteriów i wariantów oraz wiadomo, ile macierzy trzeba będzie utworzyć: **1 macierz dla kryteriów** ($m \times m$) oraz **po 1 macierzy dla wariantów** w każdym kryterium ($m$ macierzy o wymiarze $n \times n$). W tym projekcie przy 6 kryteriach i 5 laptopach daje to łącznie **7 macierzy**.
- **Realizacja w kodzie:**  
  Struktura hierarchii jest zapisana w pliku `data/laptop_ahp.json` w polach `goal`, `criteria` oraz `variants`, skąd wczytuje ją funkcja `run_from_json()` w `main.py`.

---

## Krok 2. Porównania parami i budowa macierzy odwrotnie symetrycznych

- **Na kartce:**  
  Dla każdej macierzy porównujesz elementy **parami** (wiersz $i$ względem kolumny $j$), korzystając ze skali Saaty’ego ($1$–$9$):
  - $1$ — oba elementy są równorzędne,
  - $3$ — umiarkowana przewaga,
  - $5$ — silna przewaga,
  - $7$ — bardzo silna przewaga,
  - $9$ — skrajna przewaga (wartości $2, 4, 6, 8$ są pośrednie).

  Wpisujesz tylko elementy **powyżej głównej przekątnej** ($n(n-1)/2$ porównań). Resztę macierzy uzupełniasz automatycznie:
  - na przekątnej wpisujesz $1$ ($a_{ii} = 1$, bo element porównany sam ze sobą jest równoważny),
  - poniżej przekątnej wpisujesz odwrotności ($a_{ji} = \frac{1}{a_{ij}}$, np. jeśli $A$ jest $3$ razy lepsze od $B$, to $B$ jest $1/3$ razy lepsze od $A$).
- **Co oznacza wynik:**  
  Pełna macierz porównań $A = [a_{ij}]$, która w spójny sposób koduje relatywną przewagę każdego elementu nad każdym innym.
- **Realizacja w kodzie:**  
  Górne trójkąty macierzy zapisane są w `data/laptop_ahp.json` (`criteria_upper_triangle` oraz `variants_upper_triangles`). Funkcja `build_reciprocal_matrix(n, upper_triangle)` w `ahp_engine.py` tworzy macierz jednostkową `np.ones((n, n))` i dla każdej pary $(i, j)$ uzupełnia `matrix[i, j] = val` oraz `matrix[j, i] = 1.0 / val`.

---

## Krok 3. Wyznaczenie wektorów wag (priorytetów lokalnych)

- **Na kartce:**  
  Macierz porównań $A$ trzeba zamienić na wektor wag $w = [w_1, w_2, \dots, w_n]^T$, których suma wynosi $1$ ($100\%$).
  - **Sposób dokładny (metoda wektora własnego):** rozwiązujesz równanie $A w = \lambda_{\max} w$, wyznaczając główny wektor własny dla największej wartości własnej $\lambda_{\max}$, a następnie dzielisz jego składowe przez ich sumę.
  - **Sposób przybliżony (szybki do policzenia na kartce — średnia geometryczna wierszy):**
    1. Dla każdego wiersza $i$ mnożysz wszystkie elementy i wyciągasz pierwiastek $n$-tego stopnia:
       $$g_i = \left(\prod_{j=1}^{n} a_{ij}\right)^{\frac{1}{n}}$$
    2. Normalizujesz wyniki, dzieląc każdy przez sumę wszystkich $g_i$:
       $$w_i = \frac{g_i}{\sum_{k=1}^{n} g_k}$$
- **Co oznacza wynik:**  
  - Dla **macierzy kryteriów**: wektor $w_{\text{kryteriów}}$ mówi, jak dużą część decyzji determinuje dane kryterium (np. Cena $0{,}282 = 28{,}2\%$).
  - Dla **macierzy wariantów**: wektor lokalny mówi, jak dobrze dany laptop wypada na tle pozostałych **wyłącznie w ramach tego jednego kryterium** (np. w ramach samej pamięci RAM).
- **Realizacja w kodzie:**  
  Funkcja `analyze_matrix(matrix, labels)` w `ahp_engine.py`:
  - liczy wagi dokładne za pomocą `np.linalg.eig(matrix)` (wybiera największą rzeczywistą wartość własną `lambda_max` i normalizuje odpowiadający jej wektor `weights_eig`),
  - równolegle liczy wagi przybliżone metodą średniej geometrycznej (`weights_gm`), aby w raporcie konsolowym (`print_matrix_report`) pokazać zbieżność obu metod (`max_method_diff`).

---

## Krok 4. Badanie spójności ocen ($CI$ i $CR$)

- **Na kartce:**  
  Ponieważ oceny wystawia człowiek, mogą one być sprzeczne (np. $A > B$, $B > C$, ale $C > A$, albo zaburzone proporcje). Dlatego liczy się spójność macierzy:
  1. Jeśli w Kroku 3 wyznaczyłeś wagi metodą wektora własnego, wartość $\lambda_{\max}$ **już masz** i wystarczy podstawić ją do wzoru na $CI$.  
  Jeśli liczyłeś wagi metodą przybliżoną (średnią geometryczną), najpierw szacujesz $\lambda_{\max}$: mnożysz macierz $A$ przez wektor wag $w$, dzielisz każdą składową wyniku $(Aw)_i$ przez $w_i$ i wyciągasz z tych $n$ liczb średnią arytmetyczną. *(Dla macierzy idealnie spójnej $\lambda_{\max} = n$).*
  2. Liczysz **indeks spójności ($CI$)**:
     $$CI = \frac{\lambda_{\max} - n}{n - 1}$$
  3. Odczytujesz z tablicy Saaty’ego **losowy indeks spójności ($RI$)** dla rozmiaru $n$ (np. dla $n=5$ jest to $1{,}12$, dla $n=6$ jest to $1{,}24$).
  4. Dzielisz jedno przez drugie, otrzymując **współczynnik spójności ($CR$)**:
     $$CR = \frac{CI}{RI}$$
- **Co oznacza wynik:**  
  - **$CR < 0{,}10$ (poniżej $10\%$):** macierz jest spójna — oceny są logiczne i nadają się do dalszych obliczeń.
  - **$CR \ge 0{,}10$:** oceny są zbyt niespójne i należy je poprawić, szukając pary $(i, j)$, której ocena $a_{ij}$ najbardziej odbiega od teoretycznego ilorazu wag $w_i / w_j$.
- **Realizacja w kodzie:**  
  W `analyze_matrix()` (`ahp_engine.py`) wyliczane są `ci`, `ri = RI_TABLE[n]`, `cr = ci / ri` oraz warunek `is_consistent = cr < 0.10`. Jeśli próg jest przekroczony, `find_most_inconsistent_pair()` znajduje parę o największym błędzie ilorazowym między $a_{ij}$ a $w_i / w_j$ i wypisuje ją w `print_matrix_report()`.

---

## Krok 5. Agregacja addytywna i wyznaczenie rankingu końcowego

- **Na kartce:**  
  Zestawiasz wszystkie wektory lokalne wariantów jako kolumny jednej tabeli $W_{\text{wariantów}}$ (wiersze = warianty, kolumny = kryteria). Następnie dla każdego wariantu $W_i$ mnożysz jego wagę w każdym kryterium przez wagę tego kryterium i sumujesz wyniki:
  $$S(W_i) = \sum_{k=1}^{m} w_{\text{kryt}, k} \cdot w_{W_i \mid k}$$
  W zapisie macierzowym jest to iloczyn macierzy przez wektor:
  $$S = W_{\text{wariantów}} \cdot w_{\text{kryteriów}}$$
- **Co oznacza wynik:**  
  Otrzymujesz ostateczny wynik globalny $S(W_i)$ dla każdego laptopa. Ponieważ zarówno wagi kryteriów, jak i kolumny w $W_{\text{wariantów}}$ sumują się do $1$, suma wyników wszystkich wariantów również wynosi $1$ ($100\%$). Po posortowaniu malejąco wariant na 1. miejscu jest rekomendowanym rozwiązaniem.
- **Realizacja w kodzie:**  
  W `run_from_json()` (`main.py`) kolumny wag lokalnych wariantów są składane w macierz `W_variants = np.column_stack(variant_weights_cols)`. Funkcja `compute_final_ranking()` w `ahp_engine.py` wykonuje mnożenie macierzowe `scores = v_matrix @ c_weights`, sortuje indeksy malejąco i zwraca listę rankingową z wynikiem punktowym i procentowym (`score`, `percent`), a `save_charts()` zapisuje wykres `output/wykres_rankingu.png`.

---

## Krok 6. Analiza wrażliwości rankingu

- **Na kartce:**  
  Sprawdzasz, jak stabilna jest decyzja przy zmianie priorytetów decydenta:
  1. Wybierasz najważniejsze kryterium (o największej wadze $w_{\text{top}}$).
  2. Zmieniasz jego wagę o ustaloną wartość (np. $-20\%$ oraz $+20\%$), otrzymując $w_{\text{nowe}}$.
  3. Pozostałe wagi mnożysz przez wspólny współczynnik skali, aby cały wektor znów sumował się do $1$:
     $$w_{k,\text{nowe}} = w_k \cdot \frac{1 - w_{\text{nowe}}}{1 - w_{\text{top}}}$$
  4. Powtarzasz Krok 5 dla nowego wektora wag kryteriów.
- **Co oznacza wynik:**  
  Pokazuje, czy zwycięski wariant zachowuje prowadzenie mimo wahań preferencji decydenta, czy też zmiana wagi głównego kryterium prowadzi do przetasowania na podium (*rank reversal*).
- **Realizacja w kodzie:**  
  Funkcja `sensitivity_analysis()` w `ahp_engine.py` znajduje kryterium o maksymalnej wadze (`np.argmax(c_weights)`), dla każdego odchylenia z `deltas=(-0.20, 0.0, 0.20)` renormalizuje pozostałe wagi i ponownie wywołuje `compute_final_ranking()`. Wyniki są wypisywane w konsoli oraz wizualizowane przez `save_charts()` na wykresie `output/wykres_wrazliwosci.png`.