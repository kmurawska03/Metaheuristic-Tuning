# Metaheuristic-tuning
Temat projektu: Optymalizacja parametrów sieci neuronowej z użyciem metaheurystyk inspirowanych naturą.

Opis zadania: Zadanie polegało na opracowaniu i przebadaniu algorytmu dobierania wag sieci neuronowej MLP wybraną techniką inspirowaną naturą,
np. z listy Evolutionary Computation Bestiary (https://github.com/fcampelo/EC-Bestiary). 

## Zaimplementowane algorytmy

- **Firefly Algorithm** – Algorytm Świetlików
- **PSO** – Particle Swarm Optimization

## Wymagania

- Python **3.8** lub nowszy
- menedżer pakietów `pip`
- zainstalowane niezbędne biblioteki:
   ```bash
   pip install -r requirements.txt
   ```

## Struktura repozytorium

- `algorithms/` – implementacje FA (`firefly.py`) i PSO (`pso.py`), każda z funkcją `run`
- `data/dataset.py` – generowanie i standaryzacja przykładowego zbioru danych
- `models/mlp.py` – budowa i aktualizacja modelu MLP
- `utils/io.py` – zapisywanie metryk i podsumowań
- `utils/plots.py` – rysowanie wykresów i łączenie obrazów
- `results/` – katalog z wynikami tworzony po uruchomieniu eksperymentów
- `main.py` – punkt wejścia koordynujący eksperymenty

Przepływ danych wygląda następująco: `data/dataset.py` tworzy dane i dzieli je na zbiory, `main.py` korzysta z `models/mlp.py` do budowy modelu i wywołuje wybrany algorytm z katalogu `algorithms/`. Wyniki są zapisywane przez `utils/io.py`, a `utils/plots.py` odpowiada za generowanie wykresów.


## Instrukcja uruchomienia

1. **Upewnij się, że masz zainstalowanego Pythona 3.8+**
2. **Zainstaluj zależności (jeśli nie zostało to zrobione wcześniej):**
   ```bash
   pip install -r requirements.txt
   ```
3. **Uruchom skrypt:**
   ```bash
   python main.py
   ```
   Program wykona oba algorytmy dla różnych liczby osobników, iteracji i rozmiarów zestawu testowego. Informacje o postępie będą wypisywane w konsoli.
4. **Sprawdź wygenerowane wyniki.** Po zakończeniu działania w katalogu `results/` pojawią się następujące dane:
   - `results/<algorithm>/prediction` – wykresy porównujące wartości przewidywane z rzeczywistymi
   - `results/<algorithm>/convergence` – krzywe błędu pokazujące przebieg optymalizacji
   - `results/<algorithm>/summary.txt` – plik tekstowy z metrykami dla każdego przypadku testowego
   - `results/compare` – porównawcze wykresy między algorytmami


## Dostosowywanie eksperymentu

Parametry algorytmów zdefiniowane są na początku pliku `main.py`:

- `particle_counts` – lista z liczbami cząsteczek/świetlików
- `iteration_counts` – lista z maksymalną liczbą iteracji
- `test_sizes` – część zbioru danych używana jako testowa

Modyfikuj te listy, aby sprawdzać inne ustawienia. Ponowne uruchomienie `main.py` wygeneruje nowe pliki wynikowe.

