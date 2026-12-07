# Projekt SWD — Wielokryterialny wybór laptopa metodą AHP

**Przedmiot:** Systemy wspomagania decyzji

Program realizuje własnoręczną implementację metody **Analytic Hierarchy Process (AHP)** Thomasa Saaty'ego w języku Python (bez użycia gotowych bibliotek AHP). Rozwiązuje problem wyboru optymalnego laptopa do nauki, programowania oraz uruchamiania kontenerów i maszyn wirtualnych dla studenta informatyki w budżecie do 6000 zł.

## Wymagania i instalacja

- Python 3.10 lub nowszy
- Biblioteki zewnętrzne: `numpy` (obliczenia macierzowe i wartości/wektory własne) oraz `matplotlib` (generowanie wykresów)

Instalacja wymaganych pakietów w terminalu (w katalogu `Projekt/`):

```bash
pip install -r requirements.txt
```

## Uruchomienie programu

1. **Pełna analiza modelu decyzyjnego z pliku `data/laptop_ahp.json`:**

   ```bash
   python main.py
   ```

   Po uruchomieniu wybierz `1` lub naciśnij `Enter`. Program wyświetli w konsoli wszystkie 7 macierzy odwrotnie symetrycznych, wektory wag (metoda wektora własnego oraz średnia geometryczna), wskaźniki spójności ($\lambda_{\max}$, $CI$, $CR$), ranking końcowy wariantów oraz analizę wrażliwości ($\pm 20\%$), a także zapisze dwa wykresy PNG w folderze `output/`.

2. **Tryb ręcznego wprowadzania pojedynczej macierzy (demonstracja na żywo):**
   Uruchom `python main.py` i wpisz `2`, a następnie podaj rozmiar macierzy $n$ oraz elementy powyżej głównej przekątnej ($n(n-1)/2$ wartości w skali Saaty'ego).

3. **Uruchomienie testów weryfikacyjnych:**
   ```bash
   python tests.py
   ```
   Skrypt sprawdza poprawność obliczeń dla macierzy idealnie spójnej ($CR = 0{,}0000$), wykrywanie macierzy sprzecznej ($CR \ge 0{,}10$) oraz spójność całego modelu laptopów.

## Struktura plików projektu

- `ahp_engine.py` — silnik obliczeniowy metody AHP: budowa macierzy odwrotnie symetrycznych ($a_{ii} = 1$, $a_{ji} = 1/a_{ij}$) z górnego trójkąta, wyznaczanie wag metodą głównego wektora własnego (`numpy.linalg.eig`) i średnich geometrycznych, obliczanie $CI$ i $CR$, identyfikacja najbardziej niespójnych porównań przy $CR \ge 0{,}10$, agregacja addytywna rankingu oraz analiza wrażliwości $\pm 20\%$.
- `main.py` — interfejs konsolowy (tryb z pliku JSON oraz tryb interaktywny) i generator wykresów (`output/wykres_rankingu.png`, `output/wykres_wrazliwosci.png`).
- `tests.py` — zestaw testów weryfikujących poprawność działania algorytmu.
- `data/laptop_ahp.json` — dane wejściowe modelu (cel decyzji, 6 kryteriów, 5 wariantów laptopów z parametrami źródłowymi oraz górne trójkąty wszystkich 7 macierzy porównań).
- `requirements.txt` — lista zależności projektu.

---

## Przebieg analizy decyzji metodą AHP w projekcie

Metoda **AHP (Analytic Hierarchy Process)** sprowadza złożony problem wyboru najlepszego wariantu do sekwencji porównań parami oraz operacji macierzowych. Proces analizy realizowany przez aplikację składa się z **6 etapów**.

### Krok 1. Zbudowanie struktury hierarchicznej problemu

- **Na kartce:**  
  Problem decyzyjny rozpisuje się w postaci 3-poziomowej hierarchii:
  1. **Cel główny** (określenie przedmiotu wyboru),
  2. **Kryteria** ($K_1, K_2, \dots, K_m$ — cechy stanowiące podstawę oceny),
  3. **Warianty** ($W_1, W_2, \dots, W_n$ — rozpatrywane rozwiązania).
- **Co oznacza wynik:**  
  Powstaje zamknięta lista kryteriów oraz wariantów, która wyznacza liczbę niezbędnych macierzy porównań: **1 macierz dla kryteriów** ($m \times m$) oraz **po 1 macierzy dla wariantów** w ramach każdego kryterium ($m$ macierzy o wymiarze $n \times n$). Przy 6 kryteriach i 5 laptopach daje to łącznie **7 macierzy**.
- **Realizacja w kodzie:**  
  Struktura hierarchii jest zapisana w pliku `data/laptop_ahp.json` w polach `goal`, `criteria` oraz `variants`, skąd wczytuje ją funkcja `run_from_json()` w `main.py`.

---

### Krok 2. Porównania parami i budowa macierzy odwrotnie symetrycznych

- **Na kartce:**  
  Dla każdej macierzy elementy porównuje się **parami** (wiersz $i$ względem kolumny $j$) w skali Saaty’ego ($1$–$9$):
  - $1$ — oba elementy są równorzędne,
  - $3$ — umiarkowana przewaga,
  - $5$ — silna przewaga,
  - $7$ — bardzo silna przewaga,
  - $9$ — skrajna przewaga (wartości $2, 4, 6, 8$ pełnią rolę ocen pośrednich).

  Wprowadza się wyłącznie elementy **powyżej głównej przekątnej** ($n(n-1)/2$ porównań). Pozostała część macierzy wynika wprost z własności relacji:
  - na głównej przekątnej znajduje się wartość $1$ ($a_{ii} = 1$, ponieważ element porównany sam ze sobą jest równoważny),
  - poniżej przekątnej wpisuje się odwrotności ($a_{ji} = \frac{1}{a_{ij}}$, np. jeśli element $A$ jest $3$ razy lepszy od $B$, to $B$ otrzymuje ocenę $1/3$ względem $A$).

- **Co oznacza wynik:**  
  Uzyskuje się pełną macierz porównań $A = [a_{ij}]$, która koduje relatywną przewagę każdego elementu nad każdym innym.
- **Realizacja w kodzie:**  
  Górne trójkąty macierzy przechowywane są w `data/laptop_ahp.json` (`criteria_upper_triangle` oraz `variants_upper_triangles`). Funkcja `build_reciprocal_matrix(n, upper_triangle)` w `ahp_engine.py` tworzy macierz wypełnioną jedynkami `np.ones((n, n))` i dla każdej pary $(i, j)$ ($i < j$) przypisuje `matrix[i, j] = val` oraz `matrix[j, i] = 1.0 / val`.

---

### Krok 3. Wyznaczenie wektorów wag (priorytetów lokalnych)

- **Na kartce:**  
  Macierz porównań $A$ przekształca się w znormalizowany wektor wag $w = [w_1, w_2, \dots, w_n]^T$, którego suma wynosi $1$ ($100\%$).
  - **Sposób dokładny (metoda wektora własnego):** rozwiązuje się równanie $A w = \lambda_{\max} w$, wyznaczając główny wektor własny odpowiadający największej wartości własnej $\lambda_{\max}$, a następnie normalizuje się jego składowe przez podzielenie przez ich sumę.
    - _Znaczenie wektora własnego i wartości własnej w AHP:_ mnożenie macierzy porównań $A$ przez wektor wag propaguje zarówno bezpośrednie porównania między parami, jak i wszystkie relacje pośrednie (łańcuchy dominacji). **Główny wektor własny $w$** stanowi punkt równowagi tego układu — jedyny rozkład wag, dla którego proporcje między elementami pozostają niezmienne po uwzględnieniu całej tabeli porównań. W macierzy idealnie spójnej ($a_{ij} = w_i / w_j$) poszukiwany wektor wag spełnia dokładnie $Aw = n w$. **Największa wartość własna $\lambda_{\max}$** jest czynnikiem skali w tym stanie równowagi, a zarazem wskaźnikiem zgodności ocen: dla macierzy bez sprzeczności $\lambda_{\max} = n$, natomiast każda niespójność ocen podnosi $\lambda_{\max}$ powyżej $n$.
  - **Sposób przybliżony (do obliczeń ręcznych — średnia geometryczna wierszy):**
    1. Dla każdego wiersza $i$ oblicza się iloczyn wszystkich elementów i wyciąga pierwiastek $n$-tego stopnia:
       $$g_i = \left(\prod_{j=1}^{n} a_{ij}\right)^{\frac{1}{n}}$$
    2. Uzyskane wartości normalizuje się przez podzielenie każdej z nich przez sumę wszystkich $g_i$:
       $$w_i = \frac{g_i}{\sum_{k=1}^{n} g_k}$$
- **Co oznacza wynik:**
  - Dla **macierzy kryteriów**: wektor $w_{\text{kryteriów}}$ określa udział procentowy każdego kryterium w ostatecznej decyzji (np. Cena $0{,}4408 = 44{,}08\%$).
  - Dla **macierzy wariantów**: wektor lokalny opisuje względną jakość każdego laptopa **wyłącznie w ramach jednego, rozpatrywanego kryterium** (np. w ramach samej pamięci RAM).
- **Realizacja w kodzie:**  
  Funkcja `analyze_matrix(matrix, labels)` w `ahp_engine.py`:
  - wyznacza wagi dokładne za pomocą `np.linalg.eig(matrix)` (wybierając największą rzeczywistą wartość własną `lambda_max` oraz normalizując odpowiadający jej wektor `weights_eig`),
  - równolegle wylicza wagi przybliżone metodą średniej geometrycznej (`weights_gm`), co pozwala w raporcie konsolowym (`print_matrix_report`) zweryfikować zbieżność obu metod (`max_method_diff`).

---

### Krok 4. Badanie spójności ocen ($CI$ i $CR$)

- **Na kartce:**  
  Oceny wystawiane przez człowieka mogą zawierać sprzeczności (brak przechodniości, np. $A > B$, $B > C$, lecz $C > A$, albo zaburzone proporcje). Spójność macierzy weryfikuje się w następujących krokach:
  1. Jeśli w Kroku 3 wagi wyznaczono metodą wektora własnego, wartość $\lambda_{\max}$ jest już dostępna i podlega bezpośredniemu podstawieniu do wzoru na $CI$. W przypadku zastosowania metody przybliżonej (średniej geometrycznej) $\lambda_{\max}$ szacuje się poprzez pomnożenie macierzy $A$ przez wektor wag $w$, podzielenie każdej składowej wyniku $(Aw)_i$ przez odpowiadającą jej wagę $w_i$ oraz obliczenie średniej arytmetycznej z tych $n$ ilorazów. _(Dla macierzy idealnie spójnej $\lambda_{\max} = n$).\_
  2. Oblicza się **indeks spójności ($CI$)**:
     $$CI = \frac{\lambda_{\max} - n}{n - 1}$$
  3. Z tablicy Saaty’ego odczytuje się **losowy indeks spójności ($RI$)** odpowiedni dla rozmiaru macierzy $n$ (m.in. $1{,}12$ dla $n=5$, $1{,}24$ dla $n=6$).
  4. Oblicza się **współczynnik spójności ($CR$)**:
     $$CR = \frac{CI}{RI}$$
- **Co oznacza wynik:**
  - **$CR < 0{,}10$ (poniżej $10\%$):** macierz jest spójna — oceny są logicznie zgodne i nadają się do dalszej agregacji.
  - **$CR \ge 0{,}10$:** oceny wykazują nadmierną niespójność i wymagają korekty, w szczególności dla pary $(i, j)$, której ocena $a_{ij}$ najbardziej odbiega od teoretycznego ilorazu wag $w_i / w_j$.
- **Realizacja w kodzie:**  
  W funkcji `analyze_matrix()` (`ahp_engine.py`) wyliczane są `ci`, `ri = RI_TABLE[n]`, `cr = ci / ri` oraz flaga `is_consistent = cr < 0.10`. W przypadku przekroczenia progu funkcja `find_most_inconsistent_pair()` identyfikuje parę o największym błędzie ilorazowym między $a_{ij}$ a $w_i / w_j$, a raport z ostrzeżeniem prezentowany jest przez `print_matrix_report()`.

---

### Krok 5. Agregacja addytywna i wyznaczenie rankingu końcowego

- **Na kartce:**  
  Wektory wag lokalnych wariantów zestawia się jako kolumny macierzy $W_{\text{wariantów}}$ (wiersze odpowiadają wariantom, a kolumny kryteriom). Wynik globalny każdego wariantu $W_i$ powstaje jako suma iloczynów jego oceny w danym kryterium i wagi tego kryterium:
  $$S(W_i) = \sum_{k=1}^{m} w_{\text{kryt}, k} \cdot w_{W_i \mid k}$$
  W zapisie macierzowym odpowiada to iloczynowi:
  $$S = W_{\text{wariantów}} \cdot w_{\text{kryteriów}}$$
- **Co oznacza wynik:**  
  Każdy laptop otrzymuje ostateczny priorytet globalny $S(W_i)$. Ponieważ wagi kryteriów oraz kolumny macierzy $W_{\text{wariantów}}$ sumują się do $1$, suma wyników wszystkich wariantów również wynosi $1$ ($100\%$). Posortowanie wyników malejąco wyznacza ranking końcowy wraz z rekomendowanym wariantem na pierwszym miejscu.
- **Realizacja w kodzie:**  
  W funkcji `run_from_json()` (`main.py`) kolumny wag lokalnych łączone są w macierz `W_variants = np.column_stack(variant_weights_cols)`. Funkcja `compute_final_ranking()` w `ahp_engine.py` wykonuje mnożenie macierzowe `scores = v_matrix @ c_weights`, sortuje wyniki malejąco i zwraca listę rankingową z wartościami punktowymi oraz procentowymi (`score`, `percent`), a `save_charts()` generuje wykres `output/wykres_rankingu.png`.

---

### Krok 6. Analiza wrażliwości rankingu

- **Na kartce:**  
  Stabilność uzyskanego rankingu wobec wahań preferencji decydenta bada się w następujący sposób:
  1. Wskazuje się najważniejsze kryterium (o największej wadze $w_{\text{top}}$).
  2. Modyfikuje się jego wagę o ustalone odchylenie (np. $-20\%$ oraz $+20\%$), otrzymując $w_{\text{nowe}}$.
  3. Pozostałe wagi skaluje się proporcjonalnie wspólnym współczynnikiem tak, aby cały wektor ponownie sumował się do $1$:
     $$w_{k,\text{nowe}} = w_k \cdot \frac{1 - w_{\text{nowe}}}{1 - w_{\text{top}}}$$
  4. Dla zmodyfikowanego wektora wag kryteriów powtarza się agregację z Kroku 5.
- **Co oznacza wynik:**  
  Analiza wskazuje, czy lider rankingu utrzymuje swoją pozycję mimo zmian istotności głównego kryterium, czy też dochodzi do przetasowania kolejności wariantów (_rank reversal_).
- **Realizacja w kodzie:**  
  Funkcja `sensitivity_analysis()` w `ahp_engine.py` wybiera kryterium o najwyższej wadze (`np.argmax(c_weights)`), dla każdego odchylenia z `deltas=(-0.20, 0.0, 0.20)` renormalizuje pozostałe wagi i ponownie wywołuje `compute_final_ranking()`. Wyniki prezentowane są w konsoli oraz zapisywane przez `save_charts()` w postaci wykresu `output/wykres_wrazliwosci.png`.
