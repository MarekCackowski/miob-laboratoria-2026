# Lab 5 — rozpoznawanie cyfr

Lokalny prototyp rozpoznaje pojedynczą cyfrę z obrazu PNG 8×8. Dane z
oficjalnego pakietu zadania są w `data/`: trzy manifesty, 1000 obrazów oraz
`manifest.json` i opis danych. Zachowano oryginalny podział 600/200/200.
Szczegóły pochodzenia i formatu podaje [`data/README.md`](data/README.md).

## Środowisko i uruchomienie

Wymagany jest Python 3.10 lub nowszy.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.digit_recognizer train
.venv/bin/python -m src.digit_recognizer evaluate
```

`train` porównuje SVM RBF (`C` 1, 10, 100) i k-NN (`k` 3, 5) na
`train.csv`/`validation.csv`, wybiera ustawienia na walidacji, a następnie
zapisuje oba modele dopasowane na połączonych 800 wierszach treningowych i
walidacyjnych. `evaluate` wczytuje te modele i ocenia je na odłożonym
`test.csv`; test nie służy do dalszego wyboru ustawień.

Pojedynczy obraz można przewidzieć bez etykiety i bez ponownego uczenia:

```bash
.venv/bin/python -m src.digit_recognizer predict --image data/images/digit-2e78088d9c42.png
```

Domyślne `--model best` używa modelu wybranego na walidacji. Można wskazać
`--model svm_rbf` albo `--model knn`. Predykcja wymaga tylko ścieżki do PNG
8×8 i zapisanego modelu; piksele są odczytywane w skali szarości, w porządku
wierszowym i dzielone przez 255.

## Zapisane wyniki

- `models/` — dwa modele i `selection.json` wskazujący wybór z walidacji.
- `results/validation_metrics.json` — porównanie ustawień i wynik wyboru.
- `results/test_metrics.json` — końcowa ocena, macierze pomyłek i najczęstsze
  pomyłki.
- `results/predictions_*.csv` — po 200 przewidywań z ID i ścieżkami obrazów.
- `results/errors_*.csv` — błędnie rozpoznane przykłady.

Testy uruchomisz poleceniem:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Podsumowanie decyzji, dowody i ograniczenia są w
[`sprawozdanie.md`](sprawozdanie.md).
