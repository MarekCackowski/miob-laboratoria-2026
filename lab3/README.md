# Lab 3 — lokalny prototyp rozpoznawania spamu

Prototyp trenuje kaskadę klasyfikatorów na przygotowanych cechach liczbowych,
zapisuje model i ocenia predykcje na osobnym zbiorze walidacyjnym. Na potrzeby
tego uruchomienia przyjęto dane Lab 2: `data/train.csv` i
`data/validation.csv`. Wersja w repozytorium zachowuje ich ID, etykiety i
cechy, ale pomija surowy tekst wiadomości. Opis, proweniencja i ograniczenia
danych są w [`data/README.md`](data/README.md).

Model używa sześciu cech liczbowych: `free_rate`, `money_rate`, `remove_rate`,
`exclamation_rate`, `dollar_rate` i `capital_run_mean`. `message_id`, `label`
i pełny tekst wiadomości nie są cechami. To prototyp klasyfikacji
przygotowanego CSV — nie pobiera poczty, nie parsuje plików `.eml` ani nie
wylicza cech z surowego tekstu.

## Kaskada

1. Regresja logistyczna i `RandomForestClassifier` uczą się na `train.csv`.
2. Pięciokrotne stratyfikowane predykcje out-of-fold modeli bazowych dostarczają
   dwóch cech meta: prawdopodobieństwa spamu z regresji i RF.
3. `GaussianNB` uczy się na wszystkich wierszach treningowych, używając tych
   dwóch cech meta oraz sześciu cech wejściowych (`passthrough`). Dzięki OOF
   NB nie uczy się na pewności bazowych modeli wyliczonej na tych samych
   wierszach.
4. Przy predykcji RF z wynikiem co najmniej wybranego progu (szukanego w
   przedziale `[0.8, 1.0]`) bezpośrednio oznacza wiadomość jako spam. Pozostałe
   przypadki rozstrzyga GaussianNB; jego decyzję wspierają cechy wejściowe i
   prawdopodobieństwa obu modeli bazowych.

Wyniki modeli są estymatami, a nie gwarantowaną pewnością ani kalibracją.
Optuna wykonuje mały, deterministyczny search: 8 prób TPE, 3-fold CV na
treningu. Strojenie ogranicza się do `C` regresji logistycznej (`[1e-4, 10]`),
progu GaussianNB (`[0.05, 0.95]`) i progu RF (`[0.8, 1.0]`); pozostałe
parametry RF i GNB są stałe. Funkcja celu to `(FP + 2 × FN) / n`, więc
przeoczenie spamu kosztuje dwa razy tyle co fałszywy alarm. Model z najlepszym
kosztem CV jest trenowany ponownie na całym `train.csv`, a `validation.csv`
służy do jednorazowego raportu końcowego. Mały zbiór nadal oznacza dużą
niepewność tego wyboru.


## Uruchomienie

Sprawdzone środowisko w tym workspace to Python 3.12.3 na Linuxie.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.spam_detector
```

Wszystkie flagi są opcjonalne. Domyślne wartości:

| Flaga | Domyślna wartość |
|---|---|
| `--train-data` | `data/train.csv` |
| `--validation-data` | `data/validation.csv` |
| `--model-path` | `models/spam_model.joblib` |
| `--results-dir` | `results/` |
| `--trials` | `8` |

Opcje i ich wartości domyślne pokazuje
`.venv/bin/python -m src.spam_detector --help`.

Uruchomienie zapisuje `models/spam_model.joblib`,
`results/predictions.csv`, `results/metrics.json`,
`results/baseline_metrics.json`, `results/optimization.json` i `results/run.json`.
Plik optymalizacji zapisuje parametry i wyniki wszystkich prób. CSV predykcji
zawiera ID, wyniki LR/RF/NB, końcowy wynik, trasę kaskady i etykietę
przewidzianą — bez etykiety referencyjnej. Zapisany model ma metodę `predict()`
z tą samą regułą routingu i jest wczytywalny w nowym procesie.

Baseline pozostaje stały: regresja logistyczna z `C=0.01` i progiem `0.5`.
Progi kaskady i `C` regresji meta są wybierane przez Optunę w ramach opisanego
searchu.

## Testy

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Testy sprawdzają integralność danych względem manifestu, schemat i podział,
obsługę uszkodzonego manifestu, liczebność klas dla CV, brak przecieku
etykiety/ID/tekstu, trening i zapis modelu, zgodność `predict()` zapisanego
wrappera z predykcjami CSV, dołączenie cech meta, regułę routingu RF,
dopasowanie etykiet po ID i pełny przebieg end-to-end.

## Wyniki walidacji

Porównanie po 8 próbach Optuny na 60 wiadomościach walidacyjnych:

| Model | TP | TN | FP | FN | Błędy | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Regresja logistyczna (baseline) | 6 | 40 | 0 | 14 | 14 | 76,7% | 100% | 30% | 46,2% |
| Kaskada LR + RF → GaussianNB | 14 | 39 | 1 | 6 | 7 | 88,3% | 93,3% | 70% | 80,0% |

Najlepszy wynik CV funkcji kosztu wyniósł `0.1889`; wybrane parametry to
`C=0.03957`, próg NB `0.94638` i próg RF `0.85730`. Kaskada zmniejszyła liczbę
błędów walidacyjnych z 14 do 7 oraz FN z 14 do 6, kosztem jednego FP. RF
skierował 8 wiadomości bezpośrednio do spamu; wszystkie 8 miały etykietę spam
w tym podziale. To nadal mała walidacja używana do porównań, nie niezależny
test ani dowód skuteczności na nowej poczcie. Zbiór testowy jest odłożony do
Lab 4.