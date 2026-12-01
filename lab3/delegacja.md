# Delegacja implementacji — Lab 3

To krótkie odtworzenie uzgodnionego zakresu na podstawie historii pracy.
Nie zastępuje pełnego eksportu sesji aplikacji.

## Wymagania

- Pracować wyłącznie w Lab 3; nie zmieniać źródeł Lab 2.
- Użyć przygotowanych podziałów Lab 2: trenować na `train.csv`, raportować
  jakość na `validation.csv`, nie używać odłożonego zbioru testowego.
- Zachować sześć cech liczbowych; ID i etykieta służą do dopasowania i oceny,
  nie do predykcji.
- Zbudować kaskadę regresji logistycznej i Random Forest z GaussianNB jako
  weryfikatorem. RF ma bezpośrednio wykrywać tylko spam o wysokiej pewności;
  pozostałe wiadomości rozstrzyga GaussianNB, uczony na cechach wejściowych
  oraz predykcjach out-of-fold modeli bazowych.
- Ograniczyć Optunę do `C` regresji logistycznej i progów decyzji. FN ma
  kosztować dwa razy więcej niż FP; domyślnie użyć 8 prób.
- Dodać domyślne wartości CLI, `.gitignore`, testy i README z wynikami.

## Wynik

Zrealizowany projekt i zapisane rezultaty znajdują się w
[README Lab 3](README.md), katalogu [`src`](src/), [`tests`](tests/) i
[`results`](results/).
