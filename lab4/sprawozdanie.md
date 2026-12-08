# Sprawozdanie — Lab 4: przegląd i odbiór rozwiązania

Repozytorium: [MIOB laboratoria 2026](https://github.com/MarekCackowski/miob-laboratoria-2026)

## Informacje diagnostyczne

- Aplikacja: VS Code z Copilot SDK.
- Model: `gpt-6-luna` (potwierdzony w metadanych użycia sesji).
- Poziom rozumowania: `medium` (metadane sesji).

## Cel i oceniany rezultat

Celem Lab 3 było lokalne rozpoznawanie spamu na sześciu przygotowanych cechach.
Uzgodniona kaskada używa regresji logistycznej i RF jako modeli bazowych,
GaussianNB jako weryfikatora oraz RF jako bramki dla spamu o wysokim wyniku.
Optuna stroi tylko `C` regresji i dwa progi; FN kosztuje dwa razy więcej niż FP.

Materiały: [plan Lab 2](../lab2/plan.md), [delegacja Lab 3](../lab3/delegacja.md),
[projekt i README Lab 3](../lab3/README.md).

## Ustalenia code review

- **P2 — niejednoznaczne `p_spam`.** W [model.py, linie 35–45](../lab3/src/model.py#L35-L45)
  wartość pochodzi z RF po przejściu bramki albo z NB poza nią, ale predykcja
  wynika z bramki RF lub progu NB. Potwierdzony przykład: próg NB `0.95`,
  bramka RF `0.85`, wynik RF `0.90`, NB `0.20` daje `p_spam=0.90` i
  `prediction="spam"`. Odbiorca, który progowałby `p_spam`, mógłby otrzymać
  inną etykietę. Należy zmienić nazwę/opis kolumny albo zdefiniować spójne
  prawdopodobieństwo.
- **P2 — nadpisywanie i częściowe zapisy.** [spam_detector.py, linie 334–397](../lab3/src/spam_detector.py#L334-L397)
  zapisuje model i wyniki bezpośrednio, kolejno. Powtórne uruchomienie może
  nadpisać poprzednie artefakty, a przerwanie zapisu pozostawić artefakty
  z różnych przebiegów. Zalecane: odmowa nadpisania lub osobny katalog na
  każdy przebieg.
- **P3 — luka testu OOF.** Test
  [test_stacking_uses_oof_probabilities_and_all_train_rows](../lab3/tests/test_spam_detector.py#L140-L145)
  sprawdza kształt i liczbę wierszy, ale nie potwierdza konfiguracji 5-fold CV
  ani danych meta użytych do treningu. Kod obecnie ustawia 5-fold
  `StratifiedKFold` w [spam_detector.py](../lab3/src/spam_detector.py#L153),
  lecz test nie chroni tego założenia przed regresją.

Wcześniej poprawiono: obsługę uszkodzonego JSON manifestu; niespójność decyzji
CSV i `predict()` zapisanego modelu; serializację wrappera jako `__main__`,
która blokowała wczytanie w świeżym procesie; oraz niewystarczające
sprawdzanie liczebności klas dla zagnieżdżonego CV.

## Zgodność z celem i dowody

| Wymagane zachowanie | Wynik | Co potwierdza / czego nie obejmuje |
|---|---|---|
| Oddzielny trening i walidacja | [run.json](../lab3/results/run.json): 180 wierszy treningowych, 60 walidacyjnych; [dane](../lab3/data/README.md) opisują podział i odłożony test. | Potwierdza zapisane rozmiary i podział; nie dowodzi reprezentatywności małej próbki. |
| Ograniczanie FN względem baseline | [metrics.json](../lab3/results/metrics.json): TP=14, TN=39, FP=1, FN=6; [baseline](../lab3/results/baseline_metrics.json): TP=6, TN=40, FP=0, FN=14. | Na tych samych 60 ID FN spadło z 14 do 6, kosztem jednego FP. To wspiera uzgodniony priorytet FN, ale nie potwierdza skuteczności na nowych wiadomościach. |
| Ograniczone strojenie | [optimization.json](../lab3/results/optimization.json): 8 prób, 3-fold CV, `C` i dwa progi, koszt `(FP + 2 × FN) / n`. | Potwierdza zapisany zakres strojenia, nie gwarantuje znalezienia globalnie najlepszych parametrów. |
| Testy i ponowne użycie modelu | `.venv/bin/python -m unittest discover -s tests -v`: **14 testów zaliczonych**; [testy](../lab3/tests/test_spam_detector.py) obejmują przebieg end-to-end i świeże wczytanie modelu. | Potwierdza przejście istniejących testów; nie zamyka luki OOF ani problemów P2. |
| Kopia projektu w repozytorium | Po pominięciu surowego tekstu potwierdzono identyczność wszystkich 180/60 ID, etykiet i sześciu cech; zapisany [model](../lab3/models/spam_model.joblib) odtwarza [predykcje](../lab3/results/predictions.csv) i [metryki](../lab3/results/metrics.json), a hashe manifestu zgadzają się z `run.json`. | Potwierdza, że redukcja danych nie zmieniła wejść modelu ani zapisanych wyników. Nie zastępuje niezależnego testu. |

Najważniejszy dowód to porównanie metryk z tego samego zbioru walidacyjnego:
predykcje są dopasowywane do etykiet po ID, więc zmiana FN/FP jest
bezpośrednio porównywalna. Wynik uzasadnia spełnienie priorytetu FN w tym
podziale, ale nie zastępuje oceny na niezależnym teście.

## Sesje, decyzja i ograniczenia

Eksporty sesji Lab 1, Lab 2, Lab 3, Lab 4 oraz Lab 5 są w odpowiednich
katalogach `sesje/` (`lab1/sesje`, `lab2/sesje`, `lab3/sesje`, `lab4/sesje`,
`lab5/sesje`). Do katalogu `lab3/sesje/` dodano odnaleziony oryginalny eksport
sesji z Copilota (`01_prototyp_rozpoznawania_spamu.jsonl`), który uzupełnia
wcześniejszą rekonstrukcję w `lab3/delegacja.md`. Do katalogów `lab4/sesje/`
oraz `lab5/sesje/` dodano pełne natywne eksporty sesji i konteksty.


**Przyjmuję rezultat warunkowo jako prototyp ćwiczeniowy Lab 3**: uzgodniona
kaskada działa, testy przechodzą, a walidacja ma mniej FN niż baseline.
Przed użyciem `p_spam` jako prawdopodobieństwa lub kolejnymi przebiegami na
tych samych ścieżkach należy usunąć dwie kwestie P2. Zbiór walidacyjny jest
mały, a niezależny test pozostaje odłożony; prototyp nie jest gotowy do
obsługi rzeczywistej poczty.
