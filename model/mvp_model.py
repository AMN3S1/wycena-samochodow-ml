# %% [markdown]
# # Model wyceny samochodów używanych
#
# Praca inżynierska: „Opracowanie modelu wyceny samochodów używanych na potrzeby
# salonów samochodowych z wykorzystaniem uczenia maszynowego”.
#
# Dane: Kaggle, S. Cyperski, „Car sales offers from otomoto.pl 2023”
# (plik otomoto_offers_eng_23-04-2023.csv, 208 205 ofert, separator ';').
#
# Zakres danych: samochody, jakie salony przyjmują w rozliczeniu – nieuszkodzone i nie starsze niż
# MAX_AGE lat (domyślnie 10; granicę można zmienić w jednym miejscu poniżej).
#
# Kroki:
# 1. Wczytanie danych, filtrowanie (tylko samochody używane, ceny w PLN, usunięcie wartości skrajnych,
#    zakres pracy: auta nieuszkodzone do MAX_AGE lat) i usunięcie duplikatów ogłoszeń.
# 2. Budowa cech (wiek, przebieg, moc, pojemność, województwo, liczba elementów wyposażenia...).
#    Kroki 1–2 to stałe reguły liczone osobno dla każdej oferty – nie uczą się parametrów z danych.
# 3. Podział na zbiór uczący i testowy (80/20) – przed analizą danych.
# 4. Opis danych: wyłącznie zbiór uczący.
# 5. Modele: regresja grzbietowa, las losowy, HistGradientBoosting, LightGBM.
#    a) w każdej klasie modeli hiperparametry dobiera 5-krotna walidacja krzyżowa na zbiorze uczącym,
#    b) najlepsze modele z poszczególnych klas porównuje się na tych samych podziałach,
#    c) w obu krokach kryterium jest jedno: średni RMSE w złotych (na tych samych danych minimalizacja
#       RMSE jest równoważna maksymalizacji R²); MAE i MAPE mają charakter pomocniczy.
#    Wszystkie przekształcenia uczące się parametrów z danych (uzupełnianie braków, standaryzacja,
#    kodowanie kategorii, łączenie rzadkich kategorii) są częścią modelu, więc w każdym podziale
#    dopasowuje się je od nowa, wyłącznie na jego części uczącej.
# 6. Jednokrotna ocena modelu końcowego na zbiorze testowym: R², RMSE, MAE, MAPE; błąd w grupach aut.
# 7. Interpretacja: ważność cech, zmiana wyceny po zmianie jednej cechy.
# 8. Analiza scenariuszowa: wycena przykładowych konfiguracji aut.
#
# Uruchomienie: `python mvp_model.py` (lub komórka po komórce w VS Code / Jupyter).
# Dobór hiperparametrów jest domyślnie wyłączony (trwa kilka godzin), a wybrane wartości są wczytywane
# z results/best_params.json. Włącza go zmienna środowiskowa RUN_TUNING: "1" (wszystkie klasy modeli)
# albo lista klas, np. RUN_TUNING=ridge,rf,hgb,lgbm.
#
# Wymagane biblioteki: pandas, numpy, scikit-learn, lightgbm, matplotlib, joblib.

# %%
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Ścieżki: plik CSV leży katalog wyżej niż ten skrypt; wyniki trafiają do model/results.
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_PATH = BASE_DIR.parent / "otomoto_offers_eng_23-04-2023.csv"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)
BEST_PARAMS_PATH = RESULTS_DIR / "best_params.json"

RANDOM_STATE = 42
N_SPLITS = 5  # liczba podziałów w walidacji krzyżowej
MODEL_KEYS = ["ridge", "rf", "hgb", "lgbm"]
_tuning = os.environ.get("RUN_TUNING", "0")
TUNE = MODEL_KEYS if _tuning == "1" else [k for k in MODEL_KEYS if k in _tuning.split(",")]
TUNE_ONLY = os.environ.get("TUNE_ONLY", "0") == "1"  # zakończ po doborze hiperparametrów
N_TRIALS = 30  # liczba losowanych konfiguracji w przeszukiwaniu losowym (HistGradientBoosting, LightGBM)
N_JOBS = int(os.environ.get("N_JOBS", "-1"))  # liczba wątków (-1: wszystkie)
MAIN_METRIC = "RMSE [PLN]"  # kryterium doboru hiperparametrów i wyboru modelu końcowego
warnings.filterwarnings("ignore", message=".*eval_set.*")  # LightGBM >= 4.7: ostrzeżenie o nazwie argumentu
REFERENCE_YEAR = 2023  # rok pobrania ofert – od niego liczymy wiek auta
MAX_AGE = 10  # zakres pracy: auta nie starsze niż 10 lat

# %% [markdown]
# ## 1. Wczytanie i filtrowanie danych

# %%
df_raw = pd.read_csv(DATA_PATH, sep=";", low_memory=False)
print(f"Wczytano: {df_raw.shape[0]:,} wierszy, {df_raw.shape[1]} kolumn")


def to_number(series: pd.Series) -> pd.Series:
    """Zamienia tekst typu '304 000 km', '1 998 cm3', '6,40 l/100km' na liczbę.

    Bierzemy tylko liczbę z początku tekstu – cyfry z jednostki ('cm3', 'l/100km') nie należą do wartości.
    """
    s = series.astype("string").str.extract(r"^\s*([\d\s.,]+)", expand=False)
    s = s.str.replace(r"\s", "", regex=True).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce").astype(float)


df = df_raw.copy()
df["mileage_km"] = to_number(df["mileage"])
df["engine_cm3"] = to_number(df["engine_displacement"])
df["power_km"] = to_number(df["power"])
df["fuel_city_l100"] = to_number(df["fuel_consumption_in_city"])

# Filtry: najpierw jakość danych, potem zakres pracy – auta, jakie salon przyjmuje w rozliczeniu
# (nieuszkodzone, nie starsze niż MAX_AGE lat).
n0 = len(df)
filters = {
    "tylko samochody używane": df["state"] == "Used",
    "cena w PLN": df["currency"] == "PLN",
    "cena 2 000 – 1 500 000 PLN": df["price"].between(2_000, 1_500_000),
    "przebieg 1 – 1 000 000 km": df["mileage_km"].between(1, 1_000_000),
    "moc 30 – 1 000 KM lub brak": df["power_km"].between(30, 1_000) | df["power_km"].isna(),
    "paliwo inne niż wodór": df["fuel_type"] != "Hydrogen",
    "auta nieuszkodzone": df["damaged"] != "Tak",
    f"wiek do {MAX_AGE} lat (rok produkcji {REFERENCE_YEAR - MAX_AGE}–{REFERENCE_YEAR})":
        df["production_year"].between(REFERENCE_YEAR - MAX_AGE, REFERENCE_YEAR),
}
mask = pd.Series(True, index=df.index)
filter_log = []
for name, cond in filters.items():
    before = mask.sum()
    mask &= cond
    filter_log.append((name, int(before - mask.sum())))
df = df[mask].copy()
filter_log = pd.DataFrame(filter_log, columns=["filtr", "usunięto wierszy"])
print(filter_log.to_string(index=False))
print(f"Po filtrowaniu: {len(df):,} z {n0:,} ofert")

# Duplikaty ogłoszeń: to samo auto wystawione kilka razy (każde ogłoszenie ma własne id).
# Zostawiamy najnowsze ogłoszenie. Bez tego kroku to samo auto mogłoby trafić jednocześnie
# do zbioru uczącego i testowego, co zaniżałoby błąd na teście.
CAR_ID_COLS = [
    "vehicle_brand", "vehicle_model", "generation", "version", "production_year", "mileage",
    "engine_displacement", "power", "fuel_type", "transmission", "body_type", "color",
    "drive_type", "number_of_doors",
]
n_before = len(df)
df = df.sort_values(["offer_creation_date", "id"])
# 1) identyczny opis auta u tego samego sprzedawcy (ta sama lokalizacja)
df = df.drop_duplicates(subset=CAR_ID_COLS + ["location"], keep="last")
n_same_desc = n_before - len(df)
# 2) ten sam numer rejestracyjny (część numerów jest zamaskowana jako 'xxxxxxxxxx' – te pomijamy)
reg = df["vehicle_registration_number"].astype("string").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
has_reg = reg.notna() & (reg.str.len() >= 4) & ~reg.str.fullmatch(r"X+")
same_reg = has_reg & df.assign(reg=reg).duplicated(subset=["reg", "vehicle_brand", "production_year"], keep="last")
df = df[~same_reg].sort_index()
print(f"Duplikaty: {n_same_desc} (ten sam opis i lokalizacja) + {int(same_reg.sum())} (ten sam nr rejestracyjny); "
      f"zostało {len(df):,} ofert")
pd.concat([filter_log, pd.DataFrame([
    ("duplikaty: ten sam opis auta i lokalizacja", n_same_desc),
    ("duplikaty: ten sam numer rejestracyjny", int(same_reg.sum())),
    ("pozostało ofert", len(df)),
], columns=filter_log.columns)]).to_csv(RESULTS_DIR / "data_filtering.csv", index=False, sep=";")

# %% [markdown]
# ## 2. Budowa cech

# %%
VOIVODESHIPS = [
    "Dolnośląskie", "Kujawsko-pomorskie", "Lubelskie", "Lubuskie", "Łódzkie",
    "Małopolskie", "Mazowieckie", "Opolskie", "Podkarpackie", "Podlaskie",
    "Pomorskie", "Śląskie", "Świętokrzyskie", "Warmińsko-mazurskie",
    "Wielkopolskie", "Zachodniopomorskie",
]
voiv_regex = re.compile("|".join(VOIVODESHIPS))


def extract_voivodeship(loc: str) -> str:
    m = voiv_regex.search(str(loc))
    return m.group(0) if m else "nieznane"


df["voivodeship"] = df["location"].map(extract_voivodeship)
df["age"] = REFERENCE_YEAR - df["production_year"]
df["mileage_per_year"] = df["mileage_km"] / df["age"].clip(lower=1)

# Kolumny „Tak”/brak -> 1/0 (stan prawny i historia pojazdu). Flagi „uszkodzony” nie ma wśród cech:
# po ograniczeniu zbioru do aut nieuszkodzonych ma ona jedną wartość.
YES_FLAGS = [
    "registered_in_poland", "first_owner_from_new", "no_accident", "serviced_at_aso",
    "vat_margin", "vat", "leasing", "financing_possibility",
    "has_a_registration_number", "particulate_filter", "tuning",
]
for c in YES_FLAGS:
    df[c] = df[c].eq("Tak").astype(int)

# Wyposażenie: 181 kolumn z wartością True lub pustą. Liczymy elementy wyposażenia
# i dodatkowo zachowujemy wszystkie flagi jako cechy 0/1.
EQUIPMENT_COLS = [
    c for c in df_raw.columns
    if df_raw[c].dtype == object and set(df_raw[c].dropna().unique()) <= {True}
]
equip = df[EQUIPMENT_COLS].notna().astype(np.int8)
equip.columns = ["eq_" + c for c in EQUIPMENT_COLS]
df = pd.concat([df, equip], axis=1)
df["equipment_count"] = equip.sum(axis=1)
print(f"Kolumn wyposażenia: {len(EQUIPMENT_COLS)}")

# Zbiór cech wejściowych modelu
CAT_COLS = [
    "vehicle_brand", "vehicle_model", "generation", "fuel_type", "transmission",
    "body_type", "drive_type", "color", "color_type", "seller_type",
    "country_of_origin", "voivodeship",
]
NUM_COLS = [
    "age", "mileage_km", "mileage_per_year", "engine_cm3", "power_km",
    "fuel_city_l100", "number_of_doors", "number_of_seats", "equipment_count",
] + YES_FLAGS
EQ_COLS = list(equip.columns)
del df_raw  # dalej niepotrzebne, a zajmuje dużo pamięci

for c in CAT_COLS:
    df[c] = df[c].fillna("brak").astype(str)

X = df[CAT_COLS + NUM_COLS + EQ_COLS]
y = df["price"].astype(float)
y_log = np.log(y)  # modelujemy log(ceny) – rozkład cen jest silnie prawostronnie skośny

# %% [markdown]
# ## 3. Podział na zbiór uczący i testowy
#
# Zbiór testowy wydzielamy przed analizą danych, aby żadna decyzja (wybór cech, przekształcenie ceny,
# dobór modelu) nie opierała się na informacjach, które z niego pochodzą.

# %%
X_train, X_test, y_train_log, y_test_log = train_test_split(
    X, y_log, test_size=0.2, random_state=RANDOM_STATE
)
y_train, y_test = np.exp(y_train_log), np.exp(y_test_log)
print(f"Zbiór uczący: {len(X_train):,}, testowy: {len(X_test):,}")

# %% [markdown]
# ## 4. Opis danych (zbiór uczący): statystyki, rozkład cen, cena a wiek auta

# %%
train = df.loc[X_train.index]  # analiza obejmuje wyłącznie zbiór uczący
price = train["price"]
summary = train[["price", "age", "mileage_km", "power_km", "engine_cm3", "equipment_count"]].describe(
    percentiles=[0.25, 0.5, 0.75]).T
summary.insert(0, "braki [%]", train[summary.index].isna().mean() * 100)
print(summary.round(1).to_string())
summary.round(1).to_csv(RESULTS_DIR / "data_summary.csv", sep=";", decimal=",")

# Rozkład cen: skala liniowa (ucięta na 300 tys. PLN) i logarytmiczna
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].hist(price[price <= 300_000] / 1000, bins=60, color="#2a6fb0")
axes[0].set(xlabel="Cena [tys. PLN]", ylabel="Liczba ofert",
            title="Ceny do 300 tys. PLN (" + f"{(price <= 300_000).mean() * 100:.1f}".replace(".", ",") + "% ofert)")
axes[1].hist(np.log10(price), bins=60, color="#2a6fb0")
ticks = [t for t in [2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_500_000] if t >= price.min()]
axes[1].set_xticks(np.log10(ticks))
axes[1].set_xticklabels([f"{v // 1000}" for v in ticks])
axes[1].set(xlabel="Cena [tys. PLN], skala logarytmiczna", ylabel="Liczba ofert", title="Ceny w skali logarytmicznej")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "price_distribution.png", dpi=150)

# Wybrane charakterystyki zbioru (do opisu danych w pracy)
log_price = np.log(train["price"])
top_brands = train["vehicle_brand"].value_counts(normalize=True).head(5) * 100
description = {
    "liczba ofert": len(train),
    "liczba marek": train["vehicle_brand"].nunique(),
    "liczba modeli (marka + model)": train.groupby(["vehicle_brand", "vehicle_model"]).ngroups,
    "skośność ceny": train["price"].skew(),
    "skośność log(ceny)": log_price.skew(),
    "udział ofert do 300 tys. PLN [%]": (train["price"] <= 300_000).mean() * 100,
    "korelacja log(ceny) z wiekiem": log_price.corr(train["age"]),
    "korelacja log(ceny) z przebiegiem": log_price.corr(train["mileage_km"]),
    "korelacja log(ceny) z mocą": log_price.corr(train["power_km"]),
    **{f"marka {b} [%]": v for b, v in top_brands.items()},
    **{f"paliwo {k} [%]": v for k, v in (train["fuel_type"].value_counts(normalize=True) * 100).items()},
    **{f"skrzynia {k} [%]": v for k, v in (train["transmission"].value_counts(normalize=True) * 100).items()},
    **{f"sprzedawca {k} [%]": v for k, v in (train["seller_type"].value_counts(normalize=True) * 100).items()},
    **{f"nadwozie {k} [%]": v for k, v in (train["body_type"].value_counts(normalize=True) * 100).items()},
    **{f"braki: {c} [%]": (train[c] == "brak").mean() * 100
       for c in ["generation", "drive_type", "color_type", "country_of_origin"]},
    "braki: fuel_city_l100 [%]": train["fuel_city_l100"].isna().mean() * 100,
    **{f"mediana ceny, wiek {a} [PLN]": train.loc[train["age"] == a, "price"].median() for a in range(0, MAX_AGE + 1)},
}
description = pd.Series(description, name="wartość").round(2)
print(description.to_string())
description.rename_axis("charakterystyka").to_csv(RESULTS_DIR / "data_description.csv", sep=";", decimal=",")

# Czy logarytmowanie ceny jest uzasadnione? W grupach aut tej samej marki, modelu, generacji i wieku
# porównujemy odchylenie standardowe ceny ze średnią ceną. Jeżeli rośnie ono w przybliżeniu proporcjonalnie
# do średniej (nachylenie w skali log-log bliskie 1), logarytm stabilizuje wariancję.
MIN_CARS = 30
spread = train.assign(log_price=log_price).groupby(["vehicle_brand", "vehicle_model", "generation", "age"]).agg(
    oferty=("price", "size"), srednia=("price", "mean"), odch=("price", "std"), odch_log=("log_price", "std"))
spread = spread[spread["oferty"] >= MIN_CARS]
slope = np.polyfit(np.log(spread["srednia"]), np.log(spread["odch"]), 1)[0]
print(f"Grupy z co najmniej {MIN_CARS} ofertami: {len(spread)} ({spread['oferty'].sum():,} ofert); "
      f"nachylenie log(odchylenia) względem log(średniej): {slope:.2f}")
log_check = spread.groupby(pd.qcut(spread["srednia"], 5, labels=[f"{i}. piąta część grup" for i in range(1, 6)]), observed=True).agg(
    **{"liczba grup": ("srednia", "size"), "średnia cena – mediana [PLN]": ("srednia", "median"),
       "odch. std. ceny – mediana [PLN]": ("odch", "median"), "odch. std. log(ceny) – mediana": ("odch_log", "median")})
log_check["nachylenie log-log (wszystkie grupy)"] = slope
print(log_check.round(3).to_string())
log_check.round(3).rename_axis("grupy według średniej ceny").to_csv(RESULTS_DIR / "log_transform_check.csv", sep=";", decimal=",")

# Cena a wiek auta: mediana i rozstęp międzykwartylowy
by_age = train.groupby("age")["price"].quantile([0.25, 0.5, 0.75]).unstack() / 1000
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.fill_between(by_age.index, by_age[0.25], by_age[0.75], color="#2a6fb0", alpha=0.25, label="kwartyl 1–3")
ax.plot(by_age.index, by_age[0.5], color="#2a6fb0", marker="o", ms=3, label="mediana")
ax.set(xlabel="Wiek auta [lata]", ylabel="Cena [tys. PLN]", title="Cena ofertowa a wiek auta", ylim=(0, None))
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "price_vs_age.png", dpi=150)

# %% [markdown]
# ## 5. Modele
#
# Każdy model to jeden obiekt `fit`/`predict`, który zawiera w sobie wszystkie przekształcenia danych.
# Dzięki temu w walidacji krzyżowej parametry przekształceń (mediany, średnie i odchylenia standardowe,
# listy kategorii, kolejność kategorii) wyznacza się osobno w każdym podziale, tylko na jego części uczącej.


# %%
def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Miary jakości liczone w złotówkach (po powrocie z log-skali)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ape = np.abs((y_true - y_pred) / y_true) * 100
    return {
        "RMSE [PLN]": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "MAE [PLN]": mean_absolute_error(y_true, y_pred),
        "MAPE [%]": ape.mean(),
        "MdAPE [%]": np.median(ape),
    }


class MeanOrderEncoder(TransformerMixin, BaseEstimator):
    """Koduje kategorie liczbami w kolejności rosnącej średniej zmiennej objaśnianej.

    Przy kwadratowej funkcji straty taki porządek pozwala drzewu znaleźć najlepszy podział cechy
    kategorycznej (Hastie i in., 2009, s. 310). Kolejność wynika z cen, dlatego w każdym podziale
    walidacji krzyżowej musi być wyznaczona na nowo. Kategorie nieznane -> brak danych.
    """

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.orders_ = {c: y.groupby(X[c]).mean().rank(method="first") for c in self.columns}
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.columns:
            X[c] = X[c].map(self.orders_[c]).astype(float)
        return X


class LightGBMModel(RegressorMixin, BaseEstimator):
    """LightGBM z kategoriami ustalanymi na danych uczących i wczesnym zatrzymaniem.

    Gdy n_trees=None, liczbę drzew ustala wczesne zatrzymanie na 10% danych uczących wydzielonych
    wewnątrz `fit`. Część podziału, na której liczony jest błąd walidacji, nie bierze w tym udziału.
    """

    def __init__(self, params=None, n_trees=None):
        self.params = params
        self.n_trees = n_trees

    def _prepare(self, X):
        X = X.copy()
        for c, dtype in self.cat_dtypes_.items():
            X[c] = X[c].where(X[c].isin(dtype.categories)).astype(dtype)  # nieznana kategoria -> brak
        return X

    def fit(self, X, y):
        self.cat_dtypes_ = {c: pd.CategoricalDtype(sorted(X[c].unique())) for c in CAT_COLS}
        fixed = dict(subsample_freq=1, random_state=RANDOM_STATE, verbose=-1, n_jobs=N_JOBS)
        X = self._prepare(X)
        if self.n_trees is None:
            X_fit, X_stop, y_fit, y_stop = train_test_split(X, y, test_size=0.1, random_state=RANDOM_STATE)
            self.model_ = lgb.LGBMRegressor(n_estimators=5000, **fixed, **(self.params or {}))
            self.model_.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
            self.n_iter_ = self.model_.best_iteration_
        else:
            self.model_ = lgb.LGBMRegressor(n_estimators=self.n_trees, **fixed, **(self.params or {}))
            self.model_.fit(X, y)
            self.n_iter_ = self.n_trees
        return self

    def predict(self, X):
        return self.model_.predict(self._prepare(X))


def make_ridge(alpha):
    """Regresja grzbietowa: zmienne 0/1 dla kategorii, mediany w miejsce braków, standaryzacja."""
    return Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT_COLS),
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUM_COLS),
            ("eq", "passthrough", EQ_COLS),
        ])),
        ("model", Ridge(alpha=alpha)),
    ])


def make_rf(n_estimators=300, **params):
    """Las losowy (Breiman, 2001)."""
    return Pipeline([
        ("prep", MeanOrderEncoder(CAT_COLS)),
        ("model", RandomForestRegressor(n_estimators=n_estimators, n_jobs=N_JOBS, random_state=RANDOM_STATE, **params)),
    ])


def make_hgb(max_iter=2000, early_stopping=True, **params):
    """HistGradientBoosting; algorytm dopuszcza najwyżej 255 kategorii jednej cechy, dlatego najrzadsze łączymy.

    Wczesne zatrzymanie korzysta z 10% danych uczących wydzielonych wewnątrz `fit`.
    """
    return Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, max_categories=250), CAT_COLS),
        ], remainder="passthrough")),
        ("model", HistGradientBoostingRegressor(
            max_iter=max_iter, early_stopping=early_stopping, validation_fraction=0.1,
            n_iter_no_change=50, categorical_features=list(range(len(CAT_COLS))),
            random_state=RANDOM_STATE, **params)),
    ])


def make_lgbm(n_trees=None, **params):
    return LightGBMModel(params=params, n_trees=n_trees)


FOLDS = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X_train))


def cross_validate(model, log_target: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """5-krotna walidacja krzyżowa na zbiorze uczącym; te same podziały dla wszystkich modeli.

    Zwraca miary dla każdego podziału i prognozy dla części, na których model nie był uczony.
    Model uczy się logarytmu ceny (log_target=True) albo ceny w złotych; błąd zawsze liczymy w złotych.
    """
    target = y_train_log if log_target else y_train
    rows, oof = [], pd.Series(index=X_train.index, dtype=float)
    for i, (tr, va) in enumerate(FOLDS, start=1):
        m = clone(model)
        t0 = time.time()
        m.fit(X_train.iloc[tr], target.iloc[tr])
        seconds = time.time() - t0
        pred = m.predict(X_train.iloc[va])
        pred = np.exp(pred) if log_target else pred
        oof.iloc[va] = pred
        last = m[-1] if isinstance(m, Pipeline) else m
        rows.append({"podział": i, **evaluate(y_train.iloc[va], pred),
                     "liczba drzew": getattr(last, "n_iter_", np.nan), "czas uczenia [s]": seconds})
    table = pd.DataFrame(rows)
    table["liczba drzew"] = pd.to_numeric(table["liczba drzew"], errors="coerce")
    return table, oof


# %% [markdown]
# ### 5a. Dobór hiperparametrów w klasach modeli
#
# Regresja grzbietowa i las losowy: wszystkie kombinacje z siatki. HistGradientBoosting i LightGBM:
# przeszukiwanie losowe, po N_TRIALS konfiguracji. W przeszukiwaniu współczynnik uczenia wynosi 0,1,
# a las ma 100 drzew; w porównaniu modeli (5b) odpowiednio 0,05 i 300.

# %%
RIDGE_GRID = [{"alpha": float(a)} for a in np.logspace(-2, 3, 11)]  # 0,01 ... 1000
RF_GRID = [{"max_features": mf, "min_samples_leaf": leaf}
           for mf in (0.2, 1 / 3, 0.5, 0.7, 1.0) for leaf in (1, 2, 5, 10)]  # obejmuje wartości zalecane: 1/3 cech, 5 obserwacji
HGB_SPACE = {
    "max_leaf_nodes": [31, 63, 127, 255],
    "min_samples_leaf": [5, 10, 20, 40],
    "max_features": [0.3, 0.5, 0.8, 1.0],
    "l2_regularization": [0.0, 1.0, 5.0, 20.0],
}
LGBM_SPACE = {
    "num_leaves": [63, 127, 255, 511],
    "min_child_samples": [5, 10, 20, 40],
    "colsample_bytree": [0.3, 0.4, 0.5, 0.65, 0.8],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 20.0],
    "max_bin": [255, 511, 1023],
    "cat_smooth": [5, 10, 30],
    "cat_l2": [1.0, 10.0, 30.0],
    "min_data_per_group": [50, 100, 200],
    "objective": ["regression", "huber"],  # huber: mniejsza wrażliwość na nietypowe ceny
}


def random_configs(space: dict, n: int) -> list[dict]:
    rng = np.random.default_rng(RANDOM_STATE)
    return [{k: v[int(rng.integers(len(v)))] for k, v in space.items()} for _ in range(n)]


def lgbm_params(p: dict) -> dict:
    return {**p, "alpha": 0.3} if p.get("objective") == "huber" else p  # próg funkcji Hubera w skali log(ceny)


SEARCH = {
    "ridge": (RIDGE_GRID, lambda p: make_ridge(**p)),
    "rf": (RF_GRID, lambda p: make_rf(n_estimators=100, **p)),
    "hgb": (random_configs(HGB_SPACE, N_TRIALS), lambda p: make_hgb(learning_rate=0.1, **p)),
    "lgbm": (random_configs(LGBM_SPACE, N_TRIALS), lambda p: make_lgbm(learning_rate=0.1, **lgbm_params(p))),
}

for key in TUNE:
    configs, build = SEARCH[key]
    rows = []
    for i, params in enumerate(configs, start=1):
        cv, _ = cross_validate(build(params))
        means = cv.drop(columns="podział").mean()
        rows.append({"próba": i, **params, **means, "odch. std. RMSE [PLN]": cv[MAIN_METRIC].std()})
        print(f"{key} {i:2d}/{len(configs)}: RMSE {means[MAIN_METRIC]:.0f}  R2 {means['R2']:.4f}  "
              f"MAE {means['MAE [PLN]']:.0f}  MAPE {means['MAPE [%]']:.2f}%  "
              f"{cv['czas uczenia [s]'].sum():.0f} s  {params}", flush=True)
        table = pd.DataFrame(rows).sort_values(MAIN_METRIC)
        table.round(4).to_csv(RESULTS_DIR / f"tuning_{key}.csv", index=False, sep=";", decimal=",")
    best_i = int(table["próba"].iloc[0]) - 1
    # zapis po każdej klasie modeli – klasy można stroić w osobnych uruchomieniach
    (RESULTS_DIR / f"best_params_{key}.json").write_text(json.dumps(configs[best_i], indent=2), encoding="utf-8")
    print(f"{key}: wybrano próbę {best_i + 1}: {configs[best_i]}", flush=True)

# jeden plik z wybranymi hiperparametrami wszystkich klas
best_params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")) if BEST_PARAMS_PATH.exists() else {}
for key in MODEL_KEYS:
    part = RESULTS_DIR / f"best_params_{key}.json"
    if part.exists() and not TUNE_ONLY:
        best_params[key] = json.loads(part.read_text(encoding="utf-8"))
        part.unlink()
if TUNE_ONLY:
    sys.exit(0)
BEST_PARAMS_PATH.write_text(json.dumps(best_params, indent=2), encoding="utf-8")
print("Wybrane hiperparametry:", json.dumps(best_params, indent=2))

# %% [markdown]
# ### 5b. Porównanie najlepszych modeli z poszczególnych klas i wybór modelu końcowego

# %%
MODEL_NAMES = {"ridge": "Regresja grzbietowa", "rf": "Las losowy", "hgb": "HistGradientBoosting", "lgbm": "LightGBM"}
candidates = {
    "ridge": make_ridge(**best_params["ridge"]),
    "rf": make_rf(**best_params["rf"]),
    "hgb": make_hgb(learning_rate=0.05, max_iter=5000, **best_params["hgb"]),
    "lgbm": make_lgbm(learning_rate=0.05, **lgbm_params(best_params["lgbm"])),
}
cv_tables, oof_predictions = {}, {}
for key, model in candidates.items():
    cv_tables[key], oof_predictions[key] = cross_validate(model)
    print(MODEL_NAMES[key], cv_tables[key].round(4).to_string(index=False), sep="\n", flush=True)

comparison = pd.DataFrame([
    {"model": MODEL_NAMES[k],
     **{f"{m} – średnia": t[m].mean() for m in ["RMSE [PLN]", "R2", "MAE [PLN]", "MAPE [%]"]},
     **{f"{m} – odch. std.": t[m].std() for m in ["RMSE [PLN]", "R2", "MAE [PLN]", "MAPE [%]"]},
     "liczba drzew – średnia": t["liczba drzew"].mean(), "czas uczenia [s] – średnia": t["czas uczenia [s]"].mean()}
    for k, t in cv_tables.items()])
comparison.round(4).to_csv(RESULTS_DIR / "cv_comparison.csv", index=False, sep=";", decimal=",")
pd.concat({MODEL_NAMES[k]: t for k, t in cv_tables.items()}, names=["model", "i"]).droplevel("i").round(4).to_csv(
    RESULTS_DIR / "cv_folds.csv", sep=";", decimal=",")
print(comparison.round(4).to_string(index=False))
best = min(cv_tables, key=lambda k: cv_tables[k][MAIN_METRIC].mean())
best_name = MODEL_NAMES[best]
print(f"Model końcowy (najmniejszy średni {MAIN_METRIC} w walidacji krzyżowej): {best_name}")

# Porównanie modeli: RMSE w kolejnych podziałach walidacji krzyżowej i średnia
fig, ax = plt.subplots(figsize=(7, 3.4))
order = list(reversed(candidates))
ax.barh([MODEL_NAMES[k] for k in order], [cv_tables[k][MAIN_METRIC].mean() / 1000 for k in order],
        color="#2a6fb0", height=0.6, label="średnia")
for pos, k in enumerate(order):
    ax.scatter(cv_tables[k][MAIN_METRIC] / 1000, [pos] * N_SPLITS, s=14, color="#c0392b", zorder=3,
               label="pojedyncze podziały" if pos == 0 else None)
ax.set(xlabel="RMSE [tys. PLN] – im mniej, tym lepiej", title="Walidacja krzyżowa: porównanie modeli")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9, frameon=False)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "model_comparison_rmse.png", dpi=150)

# %% [markdown]
# ### 5c. Sprawdzenie: logarytm ceny czy cena w złotych jako zmienna objaśniana
#
# Regresja grzbietowa i LightGBM z wybranymi hiperparametrami, kwadratowa funkcja straty, te same podziały.

# %%
lgbm_l2 = {**best_params["lgbm"], "objective": "regression"}
target_rows = []
for name, model in [("Regresja grzbietowa", make_ridge(**best_params["ridge"])),
                    ("LightGBM", make_lgbm(learning_rate=0.05, **lgbm_l2))]:
    for label, log_target in [("logarytm ceny", True), ("cena", False)]:
        cv, oof = cross_validate(model, log_target)
        target_rows.append({"model": name, "zmienna objaśniana": label,
                            **cv[["RMSE [PLN]", "R2", "MAE [PLN]", "MAPE [%]"]].mean(),
                            "ujemne prognozy ceny": int((oof <= 0).sum())})
target_check = pd.DataFrame(target_rows)
print(target_check.round(4).to_string(index=False))
target_check.round(4).to_csv(RESULTS_DIR / "target_check.csv", index=False, sep=";", decimal=",")

# %% [markdown]
# ### 5d. Uczenie modelu końcowego na całym zbiorze uczącym

# %%
# Liczba drzew = średnia z walidacji krzyżowej, dlatego wczesne zatrzymanie nie jest już potrzebne
if best != "lgbm":
    raise SystemExit("Interpretacja i analiza scenariuszowa poniżej zakładają, że model końcowy to LightGBM.")
n_trees = int(round(cv_tables[best]["liczba drzew"].mean()))
final_model = make_lgbm(n_trees=n_trees, learning_rate=0.05, **lgbm_params(best_params["lgbm"]))
final_model.fit(X_train, y_train_log)
lgbm = final_model.model_
print(f"{best_name}: {n_trees} drzew, {len(X_train):,} ofert uczących")


def predict_price(frame: pd.DataFrame) -> np.ndarray:
    return np.exp(final_model.predict(frame))


# %% [markdown]
# ## 6. Ocena modelu końcowego na zbiorze testowym (jednokrotna)

# %%
pred_test = pd.Series(predict_price(X_test), index=X_test.index)
metrics = pd.DataFrame([{"model": best_name, "liczba ofert": len(X_test), **evaluate(y_test, pred_test)}])
print(metrics.round(4).to_string(index=False))
metrics.round(4).to_csv(RESULTS_DIR / "metrics.csv", index=False, sep=";", decimal=",")

# Błąd modelu końcowego w grupach aut. Przedziały cenowe wyznaczamy według wyceny modelu,
# a nie ceny rzeczywistej: przy wycenie auta salon zna tylko wycenę.
abs_err = (pred_test - y_test).abs()
ape_test = abs_err / y_test * 100


def group_metrics(m: pd.Series) -> dict:
    return {
        "liczba ofert": int(m.sum()),
        "RMSE [PLN]": np.sqrt(((pred_test[m] - y_test[m]) ** 2).mean()),
        "MAE [PLN]": abs_err[m].mean(),
        "MAPE [%]": ape_test[m].mean(),
        "MdAPE [%]": ape_test[m].median(),
        "błąd do 10% [% ofert]": (ape_test[m] <= 10).mean() * 100,
        "błąd do 20% [% ofert]": (ape_test[m] <= 20).mean() * 100,
    }


AGE_BANDS = [(0, 2, "0–2 lata"), (3, 4, "3–4 lata"), (5, 6, "5–6 lat"), (7, 8, "7–8 lat"), (9, 10, "9–10 lat")]
PRICE_LABELS = ["do 30 tys.", "30–50 tys.", "50–100 tys.", "100–200 tys.", "powyżej 200 tys."]
price_band = pd.cut(pred_test, [0, 30_000, 50_000, 100_000, 200_000, np.inf], labels=PRICE_LABELS)
BODY_PL = {"Compact": "kompakt", "Station wagon": "kombi", "Sedan": "sedan", "SUV": "SUV", "Minivan": "minivan",
           "City cars": "auto miejskie", "Small cars": "auto małe", "Coupe": "coupe", "Cabriolet": "kabriolet"}
FUEL_PL = {"Gasoline": "benzyna", "Diesel": "olej napędowy", "Hybrid": "hybryda", "Gasoline + LPG": "benzyna + LPG",
           "Electric": "elektryczny"}
SELLER_PL = {"Private person": "osoba prywatna", "Dealer": "dealer", "Authorized Dealer": "autoryzowany dealer"}
# liczba ofert danego modelu auta (marka + model) w zbiorze uczącym – rzadkie modele model zna słabiej
model_counts = X_train.groupby(["vehicle_brand", "vehicle_model"]).size()
n_model = pd.Series(pd.MultiIndex.from_frame(X_test[["vehicle_brand", "vehicle_model"]]).map(model_counts),
                    index=X_test.index).fillna(0)
top_brands_test = X_test["vehicle_brand"].value_counts().head(15).index

group_defs = [("wszystkie oferty", "wszystkie", pd.Series(True, index=X_test.index))]
group_defs += [("wiek", label, X_test["age"].between(lo, hi)) for lo, hi, label in AGE_BANDS]
group_defs += [("wycena modelu [PLN]", label, price_band == label) for label in PRICE_LABELS]
group_defs += [("typ nadwozia", pl, X_test["body_type"] == en) for en, pl in BODY_PL.items()]
group_defs += [("rodzaj paliwa", pl, X_test["fuel_type"] == en) for en, pl in FUEL_PL.items()]
group_defs += [("typ sprzedawcy", pl, X_test["seller_type"] == en) for en, pl in SELLER_PL.items()]
group_defs += [("marka", b, X_test["vehicle_brand"] == b) for b in top_brands_test]
group_defs += [("marka", "pozostałe marki", ~X_test["vehicle_brand"].isin(top_brands_test))]
group_defs += [("liczba ofert modelu auta w zbiorze uczącym", label, m) for label, m in [
    ("poniżej 50", n_model < 50), ("50–500", n_model.between(50, 500)), ("ponad 500", n_model > 500)]]
MIN_GROUP = 50  # grup mniejszych nie raportujemy – miary byłyby niestabilne
by_group = pd.DataFrame([{"kryterium": k, "grupa": g, **group_metrics(m)}
                         for k, g, m in group_defs if m.sum() >= MIN_GROUP])
by_group = by_group.round(1)
print(by_group.to_string(index=False))
by_group.to_csv(RESULTS_DIR / "error_by_group.csv", index=False, sep=";", decimal=",")

# Błąd wyceny a marża salonu. Gdyby salon odkupił auto za wycenę pomniejszoną o marżę, a potem sprzedał je
# po cenie z ogłoszenia, straciłby na autach, których cena jest niższa od wyceny o więcej niż marża.
MARGINS = [0.05, 0.10, 0.15, 0.20]
margin_groups = [
    ("wszystkie oferty", pd.Series(True, index=X_test.index)),
    ("modele aut: ponad 500 ofert w zbiorze uczącym", n_model > 500),
    ("modele aut: 50–500 ofert", n_model.between(50, 500)),
    ("modele aut: poniżej 50 ofert", n_model < 50),
    ("wycena powyżej 200 tys. zł", price_band == "powyżej 200 tys."),
]
margin_risk = pd.DataFrame([
    {"grupa": g, "liczba ofert": int(m.sum()),
     **{f"marża {k:.0%}": (y_test[m] < pred_test[m] * (1 - k)).mean() * 100 for k in MARGINS}}
    for g, m in margin_groups]).round(1)
print("Odsetek ofert, których cena była niższa od wyceny pomniejszonej o marżę:")
print(margin_risk.to_string(index=False))
margin_risk.to_csv(RESULTS_DIR / "margin_risk.csv", index=False, sep=";", decimal=",")


# %% [markdown]
# ## 7. Interpretacja modelu

# %%
# Porównania „co by było, gdyby”: o ile zmienia się wycena modelu po zmianie jednej cechy tego samego auta
# (auta ze zbioru testowego). To własność modelu, a nie oszacowanie efektu przyczynowego.
def what_if(name: str, change, rows: pd.Series) -> dict:
    X_base = X_test[rows]
    X_mod = X_base.copy()
    change(X_mod)
    X_mod["mileage_per_year"] = X_mod["mileage_km"] / X_mod["age"].clip(lower=1)
    rel = (predict_price(X_mod) / predict_price(X_base) - 1) * 100
    return {"zmiana": name, "liczba aut": len(rel), "mediana zmiany wyceny [%]": np.median(rel),
            "kwartyl 1 [%]": np.percentile(rel, 25), "kwartyl 3 [%]": np.percentile(rel, 75)}


def set_value(col, value):
    def change(frame):
        frame[col] = value
    return change


def add_value(col, delta):
    def change(frame):
        frame[col] = frame[col] + delta
    return change


all_test = pd.Series(True, index=X_test.index)
what_if_res = pd.DataFrame([
    what_if("skrzynia manualna → automatyczna", set_value("transmission", "Automatic"),
            X_test["transmission"] == "Manual"),
    what_if("przebieg +50 000 km", add_value("mileage_km", 50_000), all_test),
    what_if("wiek +1 rok", add_value("age", 1), X_test["age"] < MAX_AGE),  # bez wychodzenia poza zakres wieku
    what_if("deklaracja „bezwypadkowy”", set_value("no_accident", 1), X_test["no_accident"] == 0),
    what_if("deklaracja „serwisowany w ASO”", set_value("serviced_at_aso", 1), X_test["serviced_at_aso"] == 0),
    what_if("sprzedawca prywatny → autoryzowany dealer", set_value("seller_type", "Authorized Dealer"),
            X_test["seller_type"] == "Private person"),
]).round(1)
print(what_if_res.to_string(index=False))
what_if_res.to_csv(RESULTS_DIR / "what_if.csv", index=False, sep=";", decimal=",")

# Cena rzeczywista vs przewidywana (skala logarytmiczna)
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, pred_test, s=2, alpha=0.2, color="#2a6fb0")
lims = [min(y_test.min(), pred_test.min()) * 0.8, 1_500_000]
ax.plot(lims, lims, color="#c0392b", lw=1)
ax.set(xscale="log", yscale="log", xlim=lims, ylim=lims,
       xlabel="Cena rzeczywista [PLN]", ylabel="Cena przewidywana [PLN]",
       title="Cena rzeczywista a przewidywana (zbiór testowy)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "actual_vs_predicted.png", dpi=150)

# Ważność cech (liczba zysków informacyjnych, top 20)
imp = pd.Series(lgbm.booster_.feature_importance("gain"), index=X_train.columns)
imp = (imp / imp.sum() * 100).sort_values(ascending=False).head(20)
imp.round(2).rename("udział [%]").rename_axis("cecha").to_csv(RESULTS_DIR / "feature_importance_top20.csv", sep=";", decimal=",")
FEATURE_LABELS = {
    "age": "wiek", "mileage_km": "przebieg", "power_km": "moc silnika", "generation": "generacja",
    "vehicle_model": "model", "transmission": "skrzynia biegów", "engine_cm3": "pojemność silnika",
    "vehicle_brand": "marka", "mileage_per_year": "przebieg na rok", "color_type": "rodzaj lakieru",
    "serviced_at_aso": "serwisowany w ASO", "first_owner_from_new": "pierwszy właściciel",
    "registered_in_poland": "zarejestrowany w Polsce", "vat_margin": "faktura VAT marża",
    "number_of_doors": "liczba drzwi", "number_of_seats": "liczba miejsc",
    "has_a_registration_number": "numer rejestracyjny", "particulate_filter": "filtr cząstek stałych",
    "equipment_count": "liczba elementów wyposażenia", "body_type": "typ nadwozia", "vat": "faktura VAT",
    "country_of_origin": "kraj pochodzenia", "drive_type": "napęd", "fuel_type": "rodzaj paliwa",
    "seller_type": "typ sprzedawcy", "voivodeship": "województwo", "color": "kolor",
    "fuel_city_l100": "zużycie paliwa w mieście", "no_accident": "bezwypadkowy",
    "eq_bluetooth_interface": "wyposażenie: Bluetooth", "eq_start/stop_system": "wyposażenie: system start-stop",
    "eq_usb_socket": "wyposażenie: gniazdo USB", "eq_front_lamps_in_led_technology": "wyposażenie: reflektory LED",
    "eq_rear_parking_camera": "wyposażenie: kamera cofania",
    "eq_electrically_adjustable_passenger_seat": "wyposażenie: elektryczna regulacja fotela pasażera",
    "eq_lane_assist_lane_change_control": "wyposażenie: asystent pasa ruchu",
    "eq_acc_adaptive_cruise_control": "wyposażenie: aktywny tempomat (ACC)",
    "eq_heated_steering_wheel": "wyposażenie: podgrzewana kierownica",
    "eq_electric_tailgate": "wyposażenie: elektrycznie otwierana klapa bagażnika",
}
imp.index = [FEATURE_LABELS.get(c, c.replace("eq_", "wyposażenie: ").replace("_", " ")) for c in imp.index]
fig, ax = plt.subplots(figsize=(7, 6))
imp[::-1].plot.barh(ax=ax, color="#2a6fb0")
ax.set(xlabel="Udział w redukcji błędu [%]", title="LightGBM – 20 najważniejszych cech")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "feature_importance.png", dpi=150)

# %% [markdown]
# ## 8. Zapis modelu i analiza scenariuszowa

# %%
joblib.dump({"model": lgbm, "cat_dtypes": final_model.cat_dtypes_,
             "columns": list(X_train.columns)}, RESULTS_DIR / "lightgbm_model.joblib", compress=3)

# Analiza scenariuszowa: wycena przykładowych konfiguracji aut, które klient może zostawić w rozliczeniu.
# Podajemy kluczowe cechy auta; pozostałe (kolor, napęd, zużycie paliwa, typowe wyposażenie itd.) przyjmujemy
# jak w typowej ofercie tej samej marki, modelu, generacji i rodzaju paliwa ze zbioru uczącego:
# dominanta dla cech kategorycznych, mediana dla liczbowych, elementy obecne w co najmniej połowie ofert.
SCENARIO_COMMON = dict(  # założenia wspólne: auto z polskiego salonu, serwisowane w ASO, wyceniane w salonie
    seller_type="Authorized Dealer", voivodeship="Dolnośląskie", country_of_origin="Poland",
    registered_in_poland=1, has_a_registration_number=1, no_accident=1, serviced_at_aso=1,
)
SCENARIOS = [
    ("Skoda Octavia III 2.0 TDI 150 KM, kombi, manualna", dict(
        vehicle_brand="Skoda", vehicle_model="Octavia", generation="III (2013-)", fuel_type="Diesel",
        transmission="Manual", body_type="Station wagon", engine_cm3=1968, power_km=150, age=5, mileage_km=150_000)),
    ("Toyota Corolla E21 1.8 Hybrid 122 KM, kombi, automatyczna", dict(
        vehicle_brand="Toyota", vehicle_model="Corolla", generation="Seria E21 (2019-)", fuel_type="Hybrid",
        transmission="Automatic", body_type="Station wagon", engine_cm3=1798, power_km=122, age=3, mileage_km=60_000)),
    ("Volkswagen Golf VII 1.4 TSI 125 KM, kompakt, manualna", dict(
        vehicle_brand="Volkswagen", vehicle_model="Golf", generation="VII (2012-2020)", fuel_type="Gasoline",
        transmission="Manual", body_type="Compact", engine_cm3=1395, power_km=125, age=6, mileage_km=100_000)),
    ("Kia Sportage IV 1.6 GDI 132 KM, SUV, manualna", dict(
        vehicle_brand="Kia", vehicle_model="Sportage", generation="IV (2016-2021)", fuel_type="Gasoline",
        transmission="Manual", body_type="SUV", engine_cm3=1591, power_km=132, age=4, mileage_km=60_000)),
    ("BMW Seria 3 G20 320d 190 KM, sedan, automatyczna", dict(
        vehicle_brand="BMW", vehicle_model="Seria 3", generation="G20 (2019-)", fuel_type="Diesel",
        transmission="Automatic", body_type="Sedan", engine_cm3=1995, power_km=190, age=3, mileage_km=80_000)),
    ("Opel Astra K 1.6 CDTI 110 KM, kombi, manualna", dict(
        vehicle_brand="Opel", vehicle_model="Astra", generation="K (2015-2021)", fuel_type="Diesel",
        transmission="Manual", body_type="Station wagon", engine_cm3=1598, power_km=110, age=7, mileage_km=180_000)),
]
MARGIN, PREP_COST = 0.10, 2_000  # założenia ilustracyjne: marżę i koszty przygotowania auta ustala salon
# Przedział wyceny: 80% ofert miało cenę między wyceną·R_LO a wyceną·R_HI. Granice wyznaczamy na prognozach
# z walidacji krzyżowej (zbiór uczący), a zbiór testowy służy do sprawdzenia, ile ofert mieści się w przedziale.
R_LO, R_HI = (y_train / oof_predictions[best]).quantile([0.1, 0.9])
coverage = (y_test / pred_test).between(R_LO, R_HI).mean() * 100
print(f"Przedział 80%: od {R_LO:.3f} do {R_HI:.3f} wyceny; na zbiorze testowym mieści się w nim {coverage:.1f}% ofert")
pd.Series({"dolna granica": R_LO, "górna granica": R_HI, "udział ofert testowych w przedziale [%]": coverage},
          name="wartość").round(3).rename_axis("przedział 80%").to_csv(
    RESULTS_DIR / "interval.csv", sep=";", decimal=",")


def scenario_frame(spec: dict) -> tuple[pd.DataFrame, int]:
    """Jedno auto: cechy podane w spec + typowe wartości pozostałych cech dla podobnych ofert."""
    keys = ["vehicle_brand", "vehicle_model", "generation", "fuel_type"]
    comp = X_train[(X_train[keys] == pd.Series({k: spec[k] for k in keys})).all(axis=1)]
    row = {c: comp[c].mode().iat[0] for c in CAT_COLS}
    row.update({c: comp[c].median() for c in NUM_COLS if c not in YES_FLAGS})
    row.update({c: int(comp[c].mean() >= 0.5) for c in YES_FLAGS + EQ_COLS})
    row.update(SCENARIO_COMMON)
    row.update(spec)
    row["mileage_per_year"] = row["mileage_km"] / max(row["age"], 1)
    row["equipment_count"] = sum(row[c] for c in EQ_COLS)
    return pd.DataFrame([row])[X_train.columns], len(comp)


def value(frame: pd.DataFrame) -> float:
    return float(predict_price(frame)[0])


scen_rows = []
for name, spec in SCENARIOS:
    frame, n_comp = scenario_frame(spec)
    v = value(frame)
    v_private = value(frame.assign(seller_type="Private person"))
    scen_rows.append({
        "konfiguracja": name, "rok produkcji": REFERENCE_YEAR - spec["age"], "przebieg [km]": spec["mileage_km"],
        "podobne oferty w zbiorze uczącym": n_comp, "elementy wyposażenia": int(frame["equipment_count"].iat[0]),
        "wycena modelu [PLN]": round(v, -2),
        "przedział 80% od [PLN]": round(v * R_LO, -2), "przedział 80% do [PLN]": round(v * R_HI, -2),
        "wycena przy sprzedaży prywatnej [PLN]": round(v_private, -2),
        "przykładowa oferta dla klienta [PLN]": round(v * (1 - MARGIN) - PREP_COST, -2),
    })
scenarios = pd.DataFrame(scen_rows)
print(scenarios.to_string(index=False))
scenarios.to_csv(RESULTS_DIR / "scenarios.csv", index=False, sep=";", decimal=",")

# Ta sama konfiguracja (pierwszy scenariusz) przy różnym wieku i przebiegu
base_spec = SCENARIOS[0][1]
GRID_AGES, GRID_KM = [3, 5, 7, 9], [50_000, 100_000, 150_000, 200_000]
grid = pd.DataFrame(
    [[round(value(scenario_frame({**base_spec, "age": a, "mileage_km": km})[0]), -2) for km in GRID_KM]
     for a in GRID_AGES],
    index=pd.Index([REFERENCE_YEAR - a for a in GRID_AGES], name="rok produkcji"),
    columns=[f"przebieg {km:,} km".replace(",", " ") for km in GRID_KM],
)
print(grid.to_string())
grid.to_csv(RESULTS_DIR / "scenario_grid.csv", sep=";", decimal=",")
print(f"Wyniki zapisano w katalogu: {RESULTS_DIR.name}")
