# %% [markdown]
# # Model wyceny samochodów używanych – wersja MVP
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
# 2. Inżynieria cech (wiek, przebieg, moc, pojemność, województwo, liczba elementów wyposażenia...).
# 3. Podział na zbiór uczący i testowy (80/20).
# 4. Modele: model naiwny (mediana), regresja grzbietowa (Ridge, λ dobrane 5-krotną walidacją krzyżową),
#    las losowy, HistGradientBoosting, LightGBM
#    (LightGBM: strojenie hiperparametrów i 5-krotna walidacja krzyżowa na zbiorze uczącym).
# 5. Ocena na zbiorze testowym: R², RMSE, MAE, MAPE; błąd w grupach aut (wiek, wycena, nadwozie, marka...).
# 6. Interpretacja: ważność cech, zmiana wyceny po zmianie jednej cechy.
# 7. Analiza scenariuszowa: wycena przykładowych konfiguracji aut.
#
# Uruchomienie: `python mvp_model.py` (lub komórka po komórce w VS Code / Jupyter).
# Strojenie hiperparametrów jest domyślnie wyłączone (trwa kilkadziesiąt minut); włącza je
# zmienna środowiskowa RUN_TUNING=1 albo ustawienie RUN_TUNING = True poniżej.
# Wymagane biblioteki: pandas, numpy, scikit-learn, lightgbm, matplotlib, joblib.

# %%
import os
import re
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Ścieżki: plik CSV leży katalog wyżej niż ten skrypt; wyniki trafiają do model/results.
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_PATH = BASE_DIR.parent / "otomoto_offers_eng_23-04-2023.csv"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5  # liczba podziałów w walidacji krzyżowej
RUN_TUNING = os.environ.get("RUN_TUNING", "0") == "1"  # losowe przeszukiwanie hiperparametrów LightGBM
N_TUNING_TRIALS = 30
warnings.filterwarnings("ignore", message=".*eval_set.*")  # LightGBM >= 4.7: ostrzeżenie o nazwie argumentu
REFERENCE_YEAR = 2023  # rok pobrania ofert – od niego liczymy wiek auta
MAX_AGE = 10  # zakres pracy: auta nie starsze niż 10 lat (granica przyjmowania aut w rozliczeniu)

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
# ## 2. Inżynieria cech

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

for c in CAT_COLS:
    df[c] = df[c].fillna("brak").astype(str)

X = df[CAT_COLS + NUM_COLS + EQ_COLS]
y = df["price"].astype(float)
y_log = np.log(y)  # modelujemy log(ceny) – rozkład cen jest silnie prawostronnie skośny

# %% [markdown]
# ## 2a. Opis danych: statystyki, rozkład cen, cena a wiek auta

# %%
summary = df[["price", "age", "mileage_km", "power_km", "engine_cm3", "equipment_count"]].describe(
    percentiles=[0.25, 0.5, 0.75]).T
summary.insert(0, "braki [%]", df[summary.index].isna().mean() * 100)
print(summary.round(1).to_string())
summary.round(1).to_csv(RESULTS_DIR / "data_summary.csv", sep=";", decimal=",")

# Rozkład cen: skala liniowa (ucięta na 300 tys. PLN) i logarytmiczna
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].hist(y[y <= 300_000] / 1000, bins=60, color="#2a6fb0")
axes[0].set(xlabel="Cena [tys. PLN]", ylabel="Liczba ofert",
            title="Ceny do 300 tys. PLN (" + f"{(y <= 300_000).mean() * 100:.1f}".replace(".", ",") + "% ofert)")
axes[1].hist(np.log10(y), bins=60, color="#2a6fb0")
ticks = [t for t in [2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_500_000] if t >= y.min()]
axes[1].set_xticks(np.log10(ticks))
axes[1].set_xticklabels([f"{v // 1000}" for v in ticks])
axes[1].set(xlabel="Cena [tys. PLN], skala logarytmiczna", ylabel="Liczba ofert", title="Ceny w skali logarytmicznej")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "price_distribution.png", dpi=150)

# Wybrane charakterystyki zbioru (do opisu danych w pracy)
log_price = np.log(df["price"])
top_brands = df["vehicle_brand"].value_counts(normalize=True).head(5) * 100
description = {
    "liczba ofert": len(df),
    "liczba marek": df["vehicle_brand"].nunique(),
    "liczba modeli (marka + model)": df.groupby(["vehicle_brand", "vehicle_model"]).ngroups,
    "skośność ceny": df["price"].skew(),
    "skośność log(ceny)": log_price.skew(),
    "udział ofert do 300 tys. PLN [%]": (df["price"] <= 300_000).mean() * 100,
    "korelacja log(ceny) z wiekiem": log_price.corr(df["age"]),
    "korelacja log(ceny) z przebiegiem": log_price.corr(df["mileage_km"]),
    "korelacja log(ceny) z mocą": log_price.corr(df["power_km"]),
    **{f"marka {b} [%]": v for b, v in top_brands.items()},
    **{f"paliwo {k} [%]": v for k, v in (df["fuel_type"].value_counts(normalize=True) * 100).items()},
    **{f"skrzynia {k} [%]": v for k, v in (df["transmission"].value_counts(normalize=True) * 100).items()},
    **{f"sprzedawca {k} [%]": v for k, v in (df["seller_type"].value_counts(normalize=True) * 100).items()},
    **{f"nadwozie {k} [%]": v for k, v in (df["body_type"].value_counts(normalize=True) * 100).items()},
    **{f"braki: {c} [%]": (df[c] == "brak").mean() * 100
       for c in ["generation", "drive_type", "color_type", "country_of_origin"]},
    "braki: fuel_city_l100 [%]": df["fuel_city_l100"].isna().mean() * 100,
    **{f"mediana ceny, wiek {a} [PLN]": df.loc[df["age"] == a, "price"].median() for a in range(0, MAX_AGE + 1)},
}
description = pd.Series(description, name="wartość").round(2)
print(description.to_string())
description.rename_axis("charakterystyka").to_csv(RESULTS_DIR / "data_description.csv", sep=";", decimal=",")

# Cena a wiek auta: mediana i rozstęp międzykwartylowy
by_age = df.groupby("age")["price"].quantile([0.25, 0.5, 0.75]).unstack() / 1000
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.fill_between(by_age.index, by_age[0.25], by_age[0.75], color="#2a6fb0", alpha=0.25, label="kwartyl 1–3")
ax.plot(by_age.index, by_age[0.5], color="#2a6fb0", marker="o", ms=3, label="mediana")
ax.set(xlabel="Wiek auta [lata]", ylabel="Cena [tys. PLN]", title="Cena ofertowa a wiek auta", ylim=(0, None))
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "price_vs_age.png", dpi=150)

# %% [markdown]
# ## 3. Podział na zbiór uczący i testowy

# %%
X_train, X_test, y_train_log, y_test_log = train_test_split(
    X, y_log, test_size=0.2, random_state=RANDOM_STATE
)
y_train, y_test = np.exp(y_train_log), np.exp(y_test_log)
print(f"Zbiór uczący: {len(X_train):,}, testowy: {len(X_test):,}")

# %% [markdown]
# ## 4. Modele


# %%
def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray, seconds: float) -> dict:
    """Miary jakości liczone w złotówkach (po powrocie z log-skali); R² jako podstawowa miara regresji."""
    return {
        "model": name,
        "R2": r2_score(y_true, y_pred),
        "RMSE [PLN]": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE [PLN]": mean_absolute_error(y_true, y_pred),
        "MAPE [%]": np.mean(np.abs((y_true - y_pred) / y_true)) * 100,
        "MdAPE [%]": np.median(np.abs((y_true - y_pred) / y_true)) * 100,
        "czas uczenia [s]": seconds,
    }


results, predictions = [], {}

# 4.0 Model naiwny: mediana ceny dla pary marka + model (punkt odniesienia)
t = time.time()
train_df = X_train[["vehicle_brand", "vehicle_model"]].assign(logp=y_train_log.values)
med_bm = train_df.groupby(["vehicle_brand", "vehicle_model"])["logp"].median()
med_b = train_df.groupby("vehicle_brand")["logp"].median()
key = pd.MultiIndex.from_frame(X_test[["vehicle_brand", "vehicle_model"]])
pred = pd.Series(med_bm.reindex(key).values, index=X_test.index)
pred = pred.fillna(X_test["vehicle_brand"].map(med_b)).fillna(y_train_log.median())
predictions["Mediana (marka+model)"] = np.exp(pred.values)
results.append(evaluate("Mediana (marka+model)", y_test, predictions["Mediana (marka+model)"], time.time() - t))

# 4.1 Regresja grzbietowa (Ridge), zmienne kategoryczne -> one-hot, cechy liczbowe standaryzowane.
# Parametr regularyzacji λ (w scikit-learn: alpha) dobieramy 5-krotną walidacją krzyżową na zbiorze
# uczącym: wybieramy wartość o najmniejszym średnim błędzie średniokwadratowym log(ceny).
# Przekształcenia (one-hot, mediany, standaryzacja) są częścią potoku, więc w każdym podziale
# wyznacza się je tylko na części uczącej.
RIDGE_ALPHAS = np.logspace(-2, 3, 11)  # 0,01 ... 1000
linear = Pipeline([
    ("prep", ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT_COLS),
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUM_COLS),
        ("eq", "passthrough", EQ_COLS),
    ])),
    ("model", Ridge()),
])
ridge_search = GridSearchCV(
    linear, {"model__alpha": RIDGE_ALPHAS}, scoring="neg_mean_squared_error",
    cv=KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE), n_jobs=4,
)
ridge_search.fit(X_train, y_train_log)  # po wyborze λ model jest uczony ponownie na całym zbiorze uczącym
ridge_cv = pd.DataFrame({
    "lambda (alpha)": RIDGE_ALPHAS,
    "MSE log(ceny) w CV – średnia": -ridge_search.cv_results_["mean_test_score"],
    "MSE log(ceny) w CV – odch. std.": ridge_search.cv_results_["std_test_score"],
})
ridge_cv.to_csv(RESULTS_DIR / "ridge_alpha_cv.csv", index=False, sep=";", decimal=",", float_format="%.5f")
ridge_alpha = ridge_search.best_params_["model__alpha"]
print(ridge_cv.to_string(index=False))
print(f"Ridge: wybrane λ = {ridge_alpha:g}")
if ridge_alpha in (RIDGE_ALPHAS[0], RIDGE_ALPHAS[-1]):
    print("Uwaga: wybrane λ leży na brzegu siatki – warto ją rozszerzyć.")
linear = ridge_search.best_estimator_
predictions["Regresja grzbietowa (Ridge)"] = np.exp(linear.predict(X_test))
results.append(evaluate("Regresja grzbietowa (Ridge)", y_test, predictions["Regresja grzbietowa (Ridge)"],
                        ridge_search.refit_time_))

# 4.2 Las losowy (Breiman, 2001). Parametry zalecane dla regresji (Hastie i in., 2009, s. 592):
# w każdym podziale losowana jest 1/3 cech, a liść musi zawierać co najmniej 5 obserwacji.
# Cechy kategoryczne kodujemy liczbami w kolejności rosnącej średniej log(ceny) w zbiorze uczącym –
# przy błędzie kwadratowym taki porządek pozwala drzewu znaleźć najlepszy podział cechy
# kategorycznej (Hastie i in., 2009, s. 310). Kategorie nieznane w zbiorze uczącym -> brak danych
# (las losowy w scikit-learn obsługuje braki danych).
RF_PARAMS = dict(n_estimators=300, max_features=1 / 3, min_samples_leaf=5)
X_train_rf, X_test_rf = X_train.copy(), X_test.copy()
for c in CAT_COLS:
    order = y_train_log.groupby(X_train[c]).mean().rank(method="first")
    X_train_rf[c] = X_train[c].map(order).astype(float)
    X_test_rf[c] = X_test[c].map(order).astype(float)
rf = RandomForestRegressor(**RF_PARAMS, n_jobs=-1, random_state=RANDOM_STATE)
t = time.time()
rf.fit(X_train_rf, y_train_log)
rf_seconds = time.time() - t
predictions["Las losowy"] = np.exp(rf.predict(X_test_rf))
results.append(evaluate("Las losowy", y_test, predictions["Las losowy"], rf_seconds))
del rf  # las zajmuje dużo pamięci, a w dalszych krokach nie jest potrzebny

# 4.3 HistGradientBoosting (scikit-learn), kategorie zakodowane porządkowo
hgb = Pipeline([
    ("prep", ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), CAT_COLS),
    ], remainder="passthrough")),
    ("model", HistGradientBoostingRegressor(
        max_iter=1000, learning_rate=0.1, max_leaf_nodes=63,
        categorical_features=list(range(len(CAT_COLS))),
        early_stopping=True, random_state=RANDOM_STATE,
    )),
])
# HGB obsługuje maks. 255 kategorii na cechę – rzadkie modele/generacje łączymy w „inne”
X_train_hgb, X_test_hgb = X_train.copy(), X_test.copy()
for c in CAT_COLS:
    top = X_train[c].value_counts().index[:250]
    X_train_hgb[c] = X_train[c].where(X_train[c].isin(top), "inne")
    X_test_hgb[c] = X_test[c].where(X_test[c].isin(top), "inne")
t = time.time()
hgb.fit(X_train_hgb, y_train_log)
predictions["HistGradientBoosting"] = np.exp(hgb.predict(X_test_hgb))
results.append(evaluate("HistGradientBoosting", y_test, predictions["HistGradientBoosting"], time.time() - t))

# 4.4 LightGBM – gradient boosting z natywną obsługą wielu kategorii (np. 1 000+ modeli aut)
X_train_lgb, X_test_lgb = X_train.copy(), X_test.copy()
for c in CAT_COLS:
    cats = pd.CategoricalDtype(sorted(X_train[c].unique()))
    X_train_lgb[c] = X_train[c].astype(cats)
    X_test_lgb[c] = X_test[c].where(X_test[c].isin(cats.categories)).astype(cats)  # nieznane w teście -> NaN

# Parametry stałe oraz parametry wyjściowe (MVP sprzed strojenia – punkt odniesienia)
LGBM_FIXED = dict(n_estimators=5000, subsample_freq=1, random_state=RANDOM_STATE, verbose=-1)
LGBM_PARAMS_MVP = dict(
    learning_rate=0.05, num_leaves=127, min_child_samples=20,
    subsample=0.8, colsample_bytree=0.8, cat_smooth=10,
)
# Parametry wybrane w strojeniu: najniższy MAPE w 5-krotnej walidacji krzyżowej
# (próba 27 w results/tuning_results.csv; model końcowy używa mniejszego kroku uczenia niż strojenie)
LGBM_PARAMS = dict(
    learning_rate=0.05, num_leaves=511, min_child_samples=5,
    subsample=1.0, colsample_bytree=0.4, reg_lambda=20.0, max_bin=511,
    cat_smooth=10, cat_l2=10.0, min_data_per_group=100,
    objective="huber", alpha=0.3,  # funkcja Hubera: mniejsza wrażliwość na nietypowe ceny
)


def cv_lightgbm(params: dict, X_cv: pd.DataFrame, y_cv_log: pd.Series, n_splits: int = N_SPLITS) -> pd.DataFrame:
    """Walidacja krzyżowa LightGBM na zbiorze uczącym (zbiór testowy nie bierze w niej udziału).

    W każdym podziale model uczy się na k-1 częściach, a część odłożona służy do wczesnego
    zatrzymania i do policzenia miar błędu w złotówkach.
    """
    rows = []
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    for fold, (tr, va) in enumerate(folds.split(X_cv), start=1):
        model = lgb.LGBMRegressor(**LGBM_FIXED, **params)
        t0 = time.time()
        model.fit(X_cv.iloc[tr], y_cv_log.iloc[tr],
                  eval_set=[(X_cv.iloc[va], y_cv_log.iloc[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        pred_va = np.exp(model.predict(X_cv.iloc[va]))
        row = evaluate(f"{fold}", np.exp(y_cv_log.iloc[va].values), pred_va, time.time() - t0)
        row["liczba drzew"] = model.best_iteration_
        rows.append(row)
    return pd.DataFrame(rows).rename(columns={"model": "podział"})


# 4.4a Strojenie hiperparametrów: losowe przeszukiwanie, każda konfiguracja oceniana w 5-krotnej CV.
# Dla szybkości przeszukiwanie używa learning_rate=0.1; model końcowy uczony jest z mniejszym krokiem.
TUNING_SPACE = {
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
if RUN_TUNING:
    rng = np.random.default_rng(RANDOM_STATE)
    trials = [dict(LGBM_PARAMS_MVP)]  # próba 0 = parametry MVP
    for _ in range(N_TUNING_TRIALS):
        trials.append({k: v[int(rng.integers(len(v)))] for k, v in TUNING_SPACE.items()})
    tuning_rows = []
    for i, params in enumerate(trials):
        params = {**params, "learning_rate": 0.1}
        if params.get("objective") == "huber":
            params["alpha"] = 0.3  # próg funkcji Hubera w skali log(ceny)
        cv = cv_lightgbm(params, X_train_lgb, y_train_log)
        row = {"próba": i, **{k: params.get(k) for k in TUNING_SPACE},
               "R2": round(cv["R2"].mean(), 4),
               **cv[["RMSE [PLN]", "MAE [PLN]", "MAPE [%]", "MdAPE [%]", "liczba drzew"]].mean().round(2).to_dict(),
               "czas [s]": round(cv["czas uczenia [s]"].sum())}
        tuning_rows.append(row)
        print(f"strojenie {i:2d}/{N_TUNING_TRIALS}: MAPE {row['MAPE [%]']:.2f}%  MAE {row['MAE [PLN]']:.0f}  {row['czas [s]']} s", flush=True)
        pd.DataFrame(tuning_rows).sort_values("MAPE [%]").to_csv(
            RESULTS_DIR / "tuning_results.csv", index=False, sep=";", decimal=",")
    print(pd.DataFrame(tuning_rows).sort_values("MAPE [%]").head(10).to_string(index=False))

# 4.4b Walidacja krzyżowa i model końcowy
cv_tables = {}


def cv_and_fit(name: str, params: dict, X_fit: pd.DataFrame, y_fit_log: pd.Series) -> lgb.LGBMRegressor:
    """5-krotna CV, a potem model uczony na całym podanym zbiorze (liczba drzew = średnia z CV)."""
    cv = cv_lightgbm(params, X_fit, y_fit_log)
    summary = cv.drop(columns="podział").agg(["mean", "std"]).rename(index={"mean": "średnia", "std": "odch. std."})
    table = pd.concat([cv.set_index("podział"), summary])
    cv_tables[name] = table.round(2).assign(R2=table["R2"].round(4))
    print(f"{name}, {N_SPLITS}-krotna walidacja krzyżowa ({len(X_fit):,} ofert):")
    print(cv_tables[name].to_string())
    n_trees = int(round(cv["liczba drzew"].mean()))
    model = lgb.LGBMRegressor(**{**LGBM_FIXED, "n_estimators": n_trees}, **params)
    t0 = time.time()
    model.fit(X_fit, y_fit_log)
    model.fit_seconds_ = time.time() - t0
    return model


# Model z parametrami wyjściowymi (przed strojeniem) i model po strojeniu
lgbm_mvp = cv_and_fit("LightGBM (parametry wyjściowe)", LGBM_PARAMS_MVP, X_train_lgb, y_train_log)
lgbm = cv_and_fit("LightGBM (po strojeniu)", LGBM_PARAMS, X_train_lgb, y_train_log)
for name, model in [("LightGBM (parametry wyjściowe)", lgbm_mvp), ("LightGBM (po strojeniu)", lgbm)]:
    predictions[name] = np.exp(model.predict(X_test_lgb))
    results.append(evaluate(name, y_test, predictions[name], model.fit_seconds_))

# %% [markdown]
# ## 5. Wyniki na zbiorze testowym

# %%
res = pd.DataFrame(results).round(2)
res["R2"] = pd.DataFrame(results)["R2"].round(4)
print(res.to_string(index=False))
res.to_csv(RESULTS_DIR / "metrics.csv", index=False, sep=";", decimal=",")
pd.concat(cv_tables, names=["wariant", "podział"]).to_csv(RESULTS_DIR / "cv_lightgbm.csv", sep=";", decimal=",")

# Błąd najlepszego modelu w grupach aut. Przedziały cenowe wyznaczamy według wyceny modelu,
# a nie ceny rzeczywistej: przy wycenie auta salon zna tylko wycenę.
best = "LightGBM (po strojeniu)"
pred_test = pd.Series(predictions[best], index=X_test.index)
abs_err = (pred_test - y_test).abs()
ape_test = abs_err / y_test * 100


def group_metrics(m: pd.Series) -> dict:
    return {
        "liczba ofert": int(m.sum()),
        "R2": r2_score(y_test[m], pred_test[m]),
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
by_group = by_group.round(1).assign(R2=by_group["R2"].round(3))
print(by_group.to_string(index=False))
by_group.to_csv(RESULTS_DIR / "error_by_group.csv", index=False, sep=";", decimal=",")


# Porównania „co by było, gdyby”: o ile zmienia się wycena modelu po zmianie jednej cechy tego samego auta
# (auta ze zbioru testowego). To własność modelu, a nie oszacowanie efektu przyczynowego.
def what_if(name: str, change, rows: pd.Series) -> dict:
    X_base = X_test_lgb[rows]
    X_mod = X_base.copy()
    change(X_mod)
    X_mod["mileage_per_year"] = X_mod["mileage_km"] / X_mod["age"].clip(lower=1)
    rel = (np.exp(lgbm.predict(X_mod)) / np.exp(lgbm.predict(X_base)) - 1) * 100
    return {"zmiana": name, "liczba aut": len(rel), "mediana zmiany wyceny [%]": np.median(rel),
            "kwartyl 1 [%]": np.percentile(rel, 25), "kwartyl 3 [%]": np.percentile(rel, 75)}


def set_value(col, value):
    def change(frame):
        frame[col] = value if not isinstance(frame[col].dtype, pd.CategoricalDtype) else pd.Categorical(
            [value] * len(frame), dtype=frame[col].dtype)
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

# %% [markdown]
# ## 6. Wykresy

# %%
# Cena rzeczywista vs przewidywana (skala logarytmiczna)
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, predictions[best], s=2, alpha=0.2, color="#2a6fb0")
lims = [min(y_test.min(), predictions[best].min()) * 0.8, 1_500_000]
ax.plot(lims, lims, color="#c0392b", lw=1)
ax.set(xscale="log", yscale="log", xlim=lims, ylim=lims,
       xlabel="Cena rzeczywista [PLN]", ylabel="Cena przewidywana [PLN]",
       title="Cena rzeczywista a przewidywana (zbiór testowy)")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "actual_vs_predicted.png", dpi=150)

# Ważność cech (liczba zysków informacyjnych, top 20)
imp = pd.Series(lgbm.booster_.feature_importance("gain"), index=X_train_lgb.columns)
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

# Porównanie modeli (MAE)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(res["model"][::-1], res["MAE [PLN]"][::-1], color="#2a6fb0")
ax.set(xlabel="MAE [PLN] – im mniej, tym lepiej", title="Porównanie modeli na zbiorze testowym")
fig.tight_layout()
fig.savefig(RESULTS_DIR / "model_comparison_mae.png", dpi=150)

# %% [markdown]
# ## 7. Zapis modelu i analiza scenariuszowa

# %%
joblib.dump({"model": lgbm, "cat_dtypes": {c: X_train_lgb[c].dtype for c in CAT_COLS},
             "columns": list(X_train_lgb.columns)}, RESULTS_DIR / "lightgbm_model.joblib", compress=3)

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
# Przedział wyceny: 80% ofert ze zbioru testowego miało cenę między wyceną·R_LO a wyceną·R_HI
R_LO, R_HI = (y_test / pred_test).quantile([0.1, 0.9])
print(f"Przedział 80%: od {R_LO:.3f} do {R_HI:.3f} wyceny")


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
    frame = pd.DataFrame([row])[X_train.columns]
    for c in CAT_COLS:  # te same typy kategorii co w zbiorze uczącym LightGBM
        frame[c] = frame[c].where(frame[c].isin(X_train_lgb[c].cat.categories)).astype(X_train_lgb[c].dtype)
    return frame, len(comp)


def value(frame: pd.DataFrame) -> float:
    return float(np.exp(lgbm.predict(frame))[0])


scen_rows = []
for name, spec in SCENARIOS:
    frame, n_comp = scenario_frame(spec)
    v = value(frame)
    v_private = value(frame.assign(seller_type=pd.Categorical(["Private person"], dtype=frame["seller_type"].dtype)))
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
print(f"Wyniki zapisano w: {RESULTS_DIR}")
