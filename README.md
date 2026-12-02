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
