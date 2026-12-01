# Plan eksperymentu — Lab 2

Ten plik odtwarza plan na podstawie zachowanego sprawozdania Lab 2 i instrukcji
projektu. Oryginalny `plan.md` nie znajdował się w workspace.

## Cel i zakres

Ocenić ustalony klasyfikator spamu na przygotowanym zbiorze walidacyjnym.
Wytrenować `StandardScaler + LogisticRegression` wyłącznie na `train.csv`,
z `C=0.01`, sześcioma cechami liczbowymi i progiem decyzji `0.5`. Nie stroić
hiperparametrów ani nie zmieniać danych.

## Procedura

1. Sprawdzić schemat, integralność wejściowego zbioru i rozłączność ID
   treningu oraz walidacji.
2. Trenować model tylko na `train.csv`, bez używania ID, etykiety ani tekstu
   jako cech.
3. Wygenerować predykcje dla `validation.csv` zapisanym modelem; plik predykcji
   nie zawiera etykiet referencyjnych.
4. Osobno połączyć predykcje z etykietami walidacyjnymi po `message_id`,
   policzyć TP/TN/FP/FN i zachować artefakty oraz metadane.
5. Nie używać odłożonego testu końcowego w Lab 2.

## Kryteria sprawdzenia

- artefakty odpowiadają wskazanym wejściom i zapisanej konfiguracji;
- predykcje dotyczą wyłącznie walidacyjnych ID i są oceniane względem tych
  samych ID;
- zapisany model może zostać użyty do predykcji bez ponownego treningu.

Wyniki wykonania planu opisuje [sprawozdanie Lab 2](sprawozdanie.md).
