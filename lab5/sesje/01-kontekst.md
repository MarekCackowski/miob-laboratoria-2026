# Kontekst sesji Lab 5

**Nie jest pełnym eksportem rozmowy.** To robocze podsumowanie, ponieważ
dostępne narzędzia sesji nie udostępniły eksportu VS Code w natywnym formacie.

- Data pracy: 2026-12-01
- Aplikacja agenta: VS Code z Copilot SDK
- Model językowy: `gpt-6-luna`
- Poziom rozumowania: `medium`

## Przebieg w kolejności

1. Rozważono SVM RBF, k-NN oraz powody, by nie zaczynać od VGG5 ani
   hybrydy CNN→SVM. Zlecono agentowi odczytową weryfikację alternatywnych
   plików OptDigits, które znajdowały się w katalogu Lab 5.
2. Agent potwierdził rozmiary i podział tych plików, ale odczyt oficjalnej
   strony zadania ujawnił właściwy ZIP dydaktyczny z 1000 PNG i splitami
   600/200/200. Wstępny, samodzielnie wybrany podzbiór z pełnego OptDigits
   został odrzucony; do dalszych wyników użyto wyłącznie danych z zadania.
3. Zweryfikowano manifesty, liczebności klas, rozmiary obrazów, unikalność ID
   i brak nakładania splitów. Walidacja wybrała SVM RBF `C=10` oraz k-NN
   `k=3`; oba modele dopasowano ponownie na train+validation.
4. Na odłożonym teście oba modele uzyskały 197/200 poprawnych predykcji.
   Sprawdzono także wczytanie zapisanych modeli i inferencję z PNG bez etykiety.
5. Testy automatyczne oraz zgodność wszystkich 200 rekordów predykcji z
   manifestem testowym przeszły.

Pełny zapis tej sesji trzeba dodać przez natywny eksport aplikacji przed
kompletnym oddaniem.
