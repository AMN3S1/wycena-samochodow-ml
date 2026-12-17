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

Pełne uruchomienie trwa około 16 minut. Wyniki zapisywane są w `model/results/`. Dobór hiperparametrów wszystkich klas modeli trwa łącznie kilka godzin, dlatego jest domyślnie wyłączony, a wybrane wartości są wczytywane z `model/results/best_params.json`. Włącza go zmienna środowiskowa `RUN_TUNING=1` (wszystkie klasy) albo lista klas, np. `RUN_TUNING=ridge,rf`.

## Procedura

1. Filtrowanie według stałych reguł i usunięcie duplikatów ogłoszeń: 96 870 ofert aut używanych, nieuszkodzonych, z lat 2013–2023 (`data_filtering.csv`).
2. Wydzielenie zbioru testowego (20%, 19 374 oferty). Analiza danych obejmuje wyłącznie zbiór uczący (77 496 ofert).
3. Dobór hiperparametrów w każdej klasie modeli: 5-krotna walidacja krzyżowa na zbiorze uczącym, kryterium RMSE w złotych (`tuning_*.csv`).
4. Porównanie najlepszych modeli z poszczególnych klas na tych samych podziałach i według tego samego kryterium (`cv_comparison.csv`, `cv_folds.csv`).
5. Uczenie wybranego modelu na całym zbiorze uczącym i jednokrotna ocena na zbiorze testowym (`metrics.csv`, `error_by_group.csv`, `margin_risk.csv`).
6. Interpretacja modelu i analiza scenariuszowa (`feature_importance_top20.csv`, `what_if.csv`, `scenarios.csv`, `scenario_grid.csv`).

Uzupełnianie braków, standaryzacja i kodowanie kategorii są częścią modelu, więc w każdym podziale walidacji krzyżowej są dopasowywane od nowa, wyłącznie na jego części uczącej.

## Wyniki

Walidacja krzyżowa na zbiorze uczącym (średnia ± odchylenie standardowe z pięciu podziałów):

| Model | RMSE [PLN] | R² | MAE [PLN] | MAPE [%] |
|---|---|---|---|---|
| Regresja grzbietowa | 28 644 ± 2 254 | 0,923 ± 0,013 | 11 760 ± 244 | 10,49 ± 0,16 |
| Las losowy | 27 480 ± 2 888 | 0,928 ± 0,016 | 10 849 ± 189 | 9,74 ± 0,15 |
| HistGradientBoosting | 26 162 ± 2 021 | 0,935 ± 0,011 | 10 099 ± 160 | 8,91 ± 0,16 |
| **LightGBM** | **24 287 ± 1 984** | **0,944 ± 0,010** | **9 600 ± 169** | **8,68 ± 0,16** |

Model końcowy, LightGBM, na zbiorze testowym (19 374 oferty): **RMSE 22 378 zł, R² 0,950, MAE 9 206 zł, MAPE 8,3%**. Wycena 71,9% aut różni się od ceny ofertowej o nie więcej niż 10%.

![RMSE modeli w walidacji krzyżowej](model/results/model_comparison_rmse.png)

### Cena rzeczywista a przewidywana

Każdy punkt to jedna oferta ze zbioru testowego (skala logarytmiczna); im bliżej czerwonej przekątnej, tym dokładniejsza wycena.

![Cena rzeczywista a cena przewidywana przez model LightGBM](model/results/actual_vs_predicted.png)

### Najważniejsze cechy

Udział cech w redukcji błędu modelu LightGBM. Najważniejsze są moc silnika, rodzaj skrzyni biegów, wiek, model, generacja i przebieg.

![20 najważniejszych cech modelu LightGBM](model/results/feature_importance.png)

## Ograniczenia

- Model uczono na cenach ofertowych, a nie transakcyjnych; nie wyznacza on ceny odkupu.
- Model obejmuje wyłącznie auta nieuszkodzone, nie starsze niż 10 lat; dla rzadkich modeli aut wycena jest mniej dokładna.
- Informacje o stanie i historii pojazdu pochodzą z niezweryfikowanych deklaracji sprzedających.
- Dane pochodzą z jednego okresu (marzec–kwiecień 2023 r.); przed użyciem w praktyce model należy nauczyć ponownie na aktualnych ofertach.
