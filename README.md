# Model wyceny samochodów używanych

Kod do pracy inżynierskiej „Opracowanie modelu wyceny samochodów używanych na potrzeby salonów samochodowych z wykorzystaniem uczenia maszynowego” (Politechnika Wrocławska, Wydział Zarządzania, Inżynieria zarządzania).

Model szacuje wartość rynkową (cenę ofertową) samochodu używanego na podstawie jego cech. Ma wspierać salon samochodowy przy wycenie aut przyjmowanych od klientów w rozliczeniu przy zakupie nowego samochodu. Dlatego obejmuje wyłącznie auta, jakie salony przyjmują w rozliczeniu: nieuszkodzone i nie starsze niż 10 lat (granica ustawiana stałą `MAX_AGE` w `model/mvp_model.py`).

## Struktura

| Plik | Zawartość |
|---|---|
| `model/mvp_model.py` | przygotowanie danych, uczenie i ocena modeli, wykresy, zapis modelu |
| `model/mvp_model.ipynb` | ten sam kod w postaci notatnika Jupyter, z wynikami poszczególnych kroków |
| `model/wycena_przyklad.py` | przykład wyceny pojedynczego samochodu za pomocą zapisanego modelu |
| `model/results/` | tabele miar jakości i błędu w grupach aut, analiza scenariuszowa (CSV), wykresy i model końcowy (`lightgbm_model.joblib`) |
| `model/requirements.txt` | wymagane biblioteki |
| `src/download_data.py` | pobranie zbioru danych z serwisu Kaggle |

## Dane

S. Cyperski, „Car sales offers from otomoto.pl 2023”, Kaggle, licencja CC BY-SA 4.0:
https://www.kaggle.com/datasets/szymoncyperski/car-sales-offers-from-otomotopl-2023

Plik `otomoto_offers_eng_23-04-2023.csv` (208 205 ofert, 243 kolumny) nie jest częścią repozytorium. Należy go umieścić w katalogu głównym repozytorium, np. za pomocą `python src/download_data.py`.

## Uruchomienie

```
pip install -r model/requirements.txt
python model/mvp_model.py
```

Pełne uruchomienie trwa około 10 minut. Wyniki zapisywane są w `model/results/`. Strojenie hiperparametrów (około 35 minut) jest domyślnie wyłączone, ponieważ wybrane wartości zapisano w kodzie; włącza je zmienna środowiskowa `RUN_TUNING=1`.

## Dane po przygotowaniu

96 870 ofert aut używanych, nieuszkodzonych, z lat 2013–2023 (po usunięciu wartości błędnych i 527 duplikatów ogłoszeń); podział losowy 80/20: 77 496 ofert uczących i 19 374 testowe. Szczegóły filtrowania: `model/results/data_filtering.csv`.

## Wyniki (zbiór testowy, 19 374 oferty)

| Model | R² | RMSE [PLN] | MAE [PLN] | MAPE [%] |
|---|---|---|---|---|
| Model naiwny (mediana dla marki i modelu) | 0,684 | 56 438 | 30 718 | 29,7 |
| Regresja grzbietowa (Ridge, λ dobrane walidacją krzyżową) | 0,930 | 26 562 | 11 565 | 10,2 |
| Las losowy | 0,925 | 27 524 | 11 048 | 9,7 |
| HistGradientBoosting | 0,930 | 26 516 | 10 324 | 9,0 |
| LightGBM, parametry wyjściowe | 0,943 | 23 976 | 9 612 | 8,5 |
| **LightGBM po strojeniu** | **0,945** | **23 482** | **9 178** | **8,2** |

Wycena 72,3% aut ze zbioru testowego różni się od ceny ofertowej o nie więcej niż 10%. Błąd w grupach aut (wiek, przedział wyceny, typ nadwozia, rodzaj paliwa, marka, typ sprzedawcy) zawiera `model/results/error_by_group.csv`, a wyceny przykładowych konfiguracji aut – `model/results/scenarios.csv` i `scenario_grid.csv`.

Parametr regularyzacji λ regresji grzbietowej dobierany jest 5-krotną walidacją krzyżową na zbiorze uczącym (wybrane λ = 0,32; błąd dla każdej wartości w `model/results/ridge_alpha_cv.csv`). Las losowy: 300 drzew, 1/3 cech losowana w każdym podziale, co najmniej 5 obserwacji w liściu. Hiperparametry LightGBM dobrano przeszukiwaniem losowym (30 konfiguracji, 5-krotna walidacja krzyżowa, kryterium MAPE; `model/results/tuning_results.csv`).

### Porównanie modeli

![Średni błąd bezwzględny modeli na zbiorze testowym](model/results/model_comparison_mae.png)

### Cena rzeczywista a przewidywana

Każdy punkt to jedna oferta ze zbioru testowego (skala logarytmiczna); im bliżej czerwonej przekątnej, tym dokładniejsza wycena.

![Cena rzeczywista a cena przewidywana przez model LightGBM](model/results/actual_vs_predicted.png)

### Najważniejsze cechy

Udział cech w redukcji błędu modelu LightGBM. Najważniejsze są moc silnika, rodzaj skrzyni biegów, model, wiek, generacja i przebieg.

![20 najważniejszych cech modelu LightGBM](model/results/feature_importance.png)

## Ograniczenia

- Model uczono na cenach ofertowych, a nie transakcyjnych; nie wyznacza on ceny odkupu.
- Model obejmuje wyłącznie auta nieuszkodzone, nie starsze niż 10 lat; dla rzadkich modeli aut wycena jest mniej dokładna.
- Informacje o stanie i historii pojazdu pochodzą z niezweryfikowanych deklaracji sprzedających.
- Dane pochodzą z jednego okresu (marzec–kwiecień 2023 r.); przed użyciem w praktyce model należy nauczyć ponownie na aktualnych ofertach.
