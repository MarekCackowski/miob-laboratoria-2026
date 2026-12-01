# Sprawozdanie — Lab 5

- Repozytorium: [MIOB laboratoria 2026](https://github.com/MarekCackowski/miob-laboratoria-2026)
- Aplikacja agenta: VS Code z Copilot SDK
- Model językowy: `gpt-6-luna`
- Poziom rozumowania: `medium`

## Podejście i decyzje

Zachowałem dostarczone dane: 600 obrazów do uczenia, 200 do walidacji i 200
do końcowej oceny; po 20 przykładów na cyfrę w walidacji i teście. PNG-i są
8×8 w skali szarości. Nie generowałem nowego podziału ani nie wybierałem
ustawień na teście. Źródło i format opisują [`data/README.md`](data/README.md)
i [`data/manifest.json`](data/manifest.json).

Porównałem SVM RBF z k-NN. Prosta, jawna siatka walidacyjna wybrała `C=10`
(SVM; `C=10` i `C=100` zremisowały, więc wybrałem mniejsze `C`) oraz `k=3`
(k-NN). SVM był lepszy od k-NN na walidacji o 1 punkt procentowy. Nie użyłem
VGG5 ani hybrydy CNN→SVM: dla cech 8×8 byłyby bardziej złożone, a wyniki nie
wskazywały potrzeby dodatkowego ekstraktora cech.

## Współpraca z agentem i zmiana decyzji

Zleciłem agentowi `general-purpose` ograniczone, tylko do odczytu sprawdzenie
danych OptDigits znalezionych w katalogu roboczym. Rzeczywiste zlecenie:

> Read-only objective: inspect the Lab 5 OptDigits source files and verify
> whether using all `optdigits.tra` rows for model training and a deterministic,
> stratified 20-per-class subset of `optdigits.tes` is a defensible held-out
> evaluation plan for the requested 200-image test output. Report exact observed
> row/column counts, class counts, relevant source-file evidence, and any caveat
> (especially whether model selection should use the test subset). Do not edit
> files and do not implement anything. Stop after this bounded assessment.

Zakres miał niezależnie sprawdzić założenie o danych, bez zlecania agentowi
zmian kodu ani doboru modelu. Agent poprawnie policzył alternatywny zbiór
OptDigits, ale sprawdzenie oficjalnej strony zadania ujawniło dostępny ZIP
z wymaganym podziałem 600/200/200. To ustalenie zmieniło dalsze działanie:
odrzuciłem własny, losowo wybrany podział z pełnego OptDigits i wykonałem
trening oraz ocenę na dostarczonych plikach. Wynik agenta nie został użyty
jako dowód jakości modelu.

## Wyniki i dowody

Walidacja służyła do wyboru parametrów. Wyniki kandydatów i wybrane ustawienia
są w [`results/validation_metrics.json`](results/validation_metrics.json):

| Model / ustawienie | Poprawne na walidacji | Accuracy |
|---|---:|---:|
| SVM RBF, `C=1` | 192/200 | 96,0% |
| SVM RBF, `C=10` | 195/200 | 97,5% |
| SVM RBF, `C=100` | 195/200 | 97,5% |
| k-NN, `k=3` | 193/200 | 96,5% |
| k-NN, `k=5` | 192/200 | 96,0% |

Po wyborze oba modele dopasowano ponownie na 800 przykładach z treningu
i walidacji. Końcowy test, użyty tylko do oceny, dał:

| Model | Poprawne | Błędne | Accuracy | Najczęstsze pomyłki |
|---|---:|---:|---:|---|
| SVM RBF | 197/200 | 3 | 98,5% | 3→9, 7→9, 9→4 |
| k-NN, `k=3` | 197/200 | 3 | 98,5% | 1→6, 7→9, 9→4 |

W tym teście SVM **nie poprawił accuracy** względem k-NN; oba mają po trzy
błędy. To nie przeczy nieznacznej przewadze SVM na walidacji, ale nie
uzasadnia twierdzenia o stabilnej przewadze. Szczegóły, w tym macierze
pomyłek, są w [`results/test_metrics.json`](results/test_metrics.json).
Pliki [`results/predictions_svm_rbf.csv`](results/predictions_svm_rbf.csv)
i [`results/predictions_knn.csv`](results/predictions_knn.csv) zawierają po
200 odpowiedzi z identyfikatorami, ścieżkami, etykietami porównawczymi
i przewidywaniami.

Wybrane błędne obrazy z plików `results/errors_*.csv`:

| Obraz | Etykieta → SVM | Etykieta → k-NN |
|---|---:|---:|
| [digit-09e2a05d6bd2.png](data/images/digit-09e2a05d6bd2.png) | 7→9 | 7→9 |
| [digit-7043c36778f2.png](data/images/digit-7043c36778f2.png) | 9→4 | 9→4 |
| [digit-4c5c0534e4b8.png](data/images/digit-4c5c0534e4b8.png) | 3→9 | poprawnie |
| [digit-826cb4bf68f5.png](data/images/digit-826cb4bf68f5.png) | poprawnie | 1→6 |

Obrazy pokazują, że pomyłki dotyczą pojedynczych, nietypowo zapisanych
rasterów; przy 8×8 drobne różnice kresek są ograniczone. To opis przykładów,
nie dowód, że rozdzielczość jest jedyną przyczyną. Testy obejmują
[odczyt obrazu, walidację ścieżek, zapis/odczyt modelu i przebieg train/eval](tests/test_digit_recognizer.py).
`python -m unittest discover -s tests -v` zaliczył wszystkie 5 testów.
Wykonano też sprawdzenie wszystkich 1000 dostarczonych PNG: rozmiar 8×8,
unikalne ID i brak nakładania splitów.

Predykcja z zapisanego modelu bez etykiety i treningu zwróciła `1` dla
`data/images/digit-2e78088d9c42.png` zarówno dla domyślnego modelu wybranego
walidacją, jak i dla k-NN. Artefakty są w [`models/`](models/), wybór modelu
domyślnego zapisano w `models/selection.json`.

## Decyzja, ograniczenia i sesje

Przyjmuję rezultat jako prototyp w uzgodnionym zakresie: uczenie, wybór na
walidacji, zapis modelu, predykcja obrazu bez etykiety i ocena na osobnym
teście są odtwarzalne lokalnie. Brak wymaganego progu jakości oznacza, że
decyzja opiera się na działającym przepływie i jawnie przedstawionej jakości,
nie na obietnicy przewagi SVM. Prototyp nie rozpoznaje całych formularzy ani
dowolnych zdjęć z telefonu; test to mała, przygotowana próbka z określonego
zbioru.

W [`sesje/01-kontekst.md`](sesje/01-kontekst.md) znajduje się jawnie oznaczone
podsumowanie kontekstu. Dostępne narzędzia sesji nie udostępniły pełnego
eksportu rozmowy w natywnym formacie VS Code, więc wymaganie pełnych zapisów
sesji pozostaje do uzupełnienia eksportem z aplikacji przed kompletnym oddaniem.
