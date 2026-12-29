# -*- coding: utf-8 -*-
"""
ML-Based Groundwater Forecasting & Decline-Risk Assessment  (Spyder-ready)
Data: CGWB manual quarterly groundwater level, Tamil Nadu, 2021-2025
Higher depth value = water table is FALLING.
"""

# %% 1. IMPORTS & CONFIG
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

CSV_PATH = "gwl_manual_quarterly_cgwb_tn_2021_2025.csv"  # same folder as this script
MIN_OBS = 5
TEST_FRACTION = 0.20
UNSEEN_FRACTION = 0.20
RISK_MIN_RISE = 0.5
SEED = 42
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)


# %% 2. LOAD DATA
def load_data(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}

    def pick(*opts):
        for o in opts:
            if o.lower() in low:
                return low[o.lower()]
        for c in df.columns:
            if any(o.lower() in c.lower() for o in opts):
                return c
        raise KeyError(f"None of {opts} found in {list(df.columns)}")

    c_lvl = pick("Groundwater Level Quarterly Manual (meter)", "currentlevel",
                 "depth_to_water_level", "level")
    c_dt = pick("Data Acquisition Time", "date")
    c_lat, c_lon = pick("Latitude"), pick("Longitude")
    c_st = pick("Station", "station_name")
    c_dist = pick("District", "district_name")

    out = pd.DataFrame({
        "date": pd.to_datetime(df[c_dt], dayfirst=True, errors="coerce"),
        "level": pd.to_numeric(df[c_lvl], errors="coerce"),
        "latitude": pd.to_numeric(df[c_lat], errors="coerce"),
        "longitude": pd.to_numeric(df[c_lon], errors="coerce"),
        "district": df[c_dist].astype(str),
    })
    out["station"] = (df[c_st].astype(str) + "_" + out["latitude"].round(4).astype(str)
                      + "_" + out["longitude"].round(4).astype(str))
    return out


raw = load_data(CSV_PATH)
print("Raw rows:", len(raw), "| stations:", raw["station"].nunique())
print("Missing level values:", raw["level"].isna().sum())
print("Date range:", raw["date"].min().date(), "->", raw["date"].max().date())


# %% 3. CLEAN & SEASONALISE
df = raw.dropna(subset=["date", "level", "latitude", "longitude"])
df = df[(df["level"] > -5) & (df["level"] < 150)]

month = df["date"].dt.month
# 0 = Jan, 1 = Mar-May, 2 = Jun-Sep (monsoon), 3 = Oct-Dec
df["season"] = np.select([month <= 2, month <= 5, month <= 9], [0, 1, 2], 3)
df["year"] = df["date"].dt.year

df = (df.groupby(["station", "year", "season"], as_index=False)
        .agg(level=("level", "mean"), date=("date", "min"),
             latitude=("latitude", "first"), longitude=("longitude", "first"),
             district=("district", "first")))

cnt = df.groupby("station")["date"].count()
df = df[df["station"].isin(cnt[cnt >= MIN_OBS].index)].copy()
print("After cleaning:", len(df), "rows |", df["station"].nunique(), "stations")


# %% 4. FEATURE ENGINEERING
df = df.sort_values(["station", "date"]).reset_index(drop=True)
g = df.groupby("station")
df["level_t"] = df["level"]
for k in (1, 2, 3):
    df[f"lag{k}"] = g["level"].shift(k)
block = df[["level_t", "lag1", "lag2", "lag3"]]
df["roll_mean"] = block.mean(axis=1, skipna=False)
df["roll_std"] = block.std(axis=1, skipna=False)
df["diff1"] = df["level_t"] - df["lag1"]
df["diff2"] = df["lag1"] - df["lag2"]
df["diff3"] = df["lag2"] - df["lag3"]
nxt = (df["season"] + 1) % 4
df["s_sin"], df["s_cos"] = np.sin(2 * np.pi * nxt / 4), np.cos(2 * np.pi * nxt / 4)

df["target"] = g["level"].shift(-1)
df["date_next"] = g["date"].shift(-1)
df["gap"] = (df["date_next"] - df["date"]).dt.days
df["change"] = df["target"] - df["level_t"]

FEATURES = ["level_t", "lag1", "lag2", "lag3", "roll_mean", "roll_std",
            "diff1", "diff2", "diff3", "s_sin", "s_cos", "latitude", "longitude"]

latest = df.groupby("station").tail(1).dropna(subset=FEATURES)
latest = latest[latest["date"] >= df["date"].max() - pd.Timedelta(days=200)]

data = df.dropna(subset=FEATURES + ["target"])
data = data[(data["gap"] >= 30) & (data["gap"] <= 250)]
print("Modelling rows:", len(data), "| stations:", data["station"].nunique())


# %% 5. SPLITS (chronological + unseen stations)
cutoff = data["date"].quantile(1 - TEST_FRACTION)
train_t = data[data["date_next"] <= cutoff]
test_t = data[data["date"] > cutoff]

stations = data["station"].unique()
held = set(rng.choice(stations, int(len(stations) * UNSEEN_FRACTION), replace=False))
is_held = data["station"].isin(held)
train_s, test_s = data[~is_held], data[is_held]
print(f"Chronological : train={len(train_t)}, test={len(test_t)}  (cutoff {cutoff.date()})")
print(f"Unseen station: train={len(train_s)}, test={len(test_s)}")


# %% 6. MODELS & EVALUATION
class Persistence:
    """Naive baseline: next level = current level."""
    def fit(self, X, y): return self
    def predict(self, X): return X["level_t"].to_numpy()


class DeltaModel:
    """Learns the change in depth (next - current), then adds it to the current level."""
    def __init__(self, base): self.base = base
    def fit(self, X, y):
        self.base.fit(X, y - X["level_t"]); return self
    def predict(self, X): return X["level_t"].to_numpy() + self.base.predict(X)
    def __getattr__(self, a): return getattr(self.__dict__["base"], a)


def make_models():
    return {
        "Persistence (naive)": Persistence(),
        "Linear Regression": DeltaModel(LinearRegression()),
        "Random Forest": DeltaModel(RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_leaf=5, n_jobs=-1,
            random_state=SEED)),
        "Gradient Boosting": DeltaModel(GradientBoostingRegressor(
            n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
            loss="huber", random_state=SEED)),
    }


rmse = lambda y, p: float(np.sqrt(mean_squared_error(y, p)))


def run_experiment(train, test, label):
    res, preds, fitted = [], {}, {}
    for name, model in make_models().items():
        model.fit(train[FEATURES], train["target"])
        p = model.predict(test[FEATURES])
        preds[name], fitted[name] = p, model
        res.append({"Experiment": label, "Model": name,
                    "MAE": mean_absolute_error(test["target"], p),
                    "RMSE": rmse(test["target"], p)})
    return pd.DataFrame(res), preds, fitted


res_t, preds_t, models_t = run_experiment(train_t, test_t, "Chronological")
res_s, preds_s, models_s = run_experiment(train_s, test_s, "Unseen stations")
results = pd.concat([res_t, res_s], ignore_index=True).round(3)
print(results.to_string(index=False))
results.to_csv(f"{OUT}/model_comparison.csv", index=False)

ml_only = res_t[res_t["Model"] != "Persistence (naive)"]
best_name = ml_only.sort_values("RMSE").iloc[0]["Model"]
best_model = models_t[best_name]
print("\nBest ML model (chronological RMSE):", best_name)


# %% 7. DECLINE-RISK ASSESSMENT
thr = max(RISK_MIN_RISE, float(np.percentile(train_t["change"], 90)))
print(f"Risk threshold: depth rise > {thr:.2f} m")


def risk_metrics(test, pred):
    true_r = test["change"].to_numpy() > thr
    pred_r = (pred - test["level_t"].to_numpy()) > thr
    tp = int((true_r & pred_r).sum()); fp = int((~true_r & pred_r).sum())
    fn = int((true_r & ~pred_r).sum()); tn = int((~true_r & ~pred_r).sum())
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Precision": tp / (tp + fp) if tp + fp else 0.0,
            "Recall": tp / (tp + fn) if tp + fn else 0.0,
            "False-warning rate": fp / (fp + tn) if fp + tn else 0.0}


risk_df = pd.DataFrame([{"Model": n, **risk_metrics(test_t, p)}
                        for n, p in preds_t.items()]).round(3)
print(risk_df.to_string(index=False))
print("Actual risk events in test set:", int((test_t["change"] > thr).sum()),
      "of", len(test_t))
risk_df.to_csv(f"{OUT}/risk_metrics.csv", index=False)


# %% 8. NEXT-ROUND FORECAST FOR EVERY STATION
fc = latest.copy()
fc["pred_next"] = best_model.predict(fc[FEATURES])
fc["pred_change"] = fc["pred_next"] - fc["level_t"]
fc["rapid_decline"] = fc["pred_change"] > thr
fc["persistent_decline"] = ((fc["diff1"] > 0) & (fc["diff2"] > 0) & (fc["diff3"] > 0)
                            & (fc["pred_change"] > 0))
fc["priority"] = fc["rapid_decline"] | fc["persistent_decline"]
cols = ["station", "district", "latitude", "longitude", "level_t", "pred_next",
        "pred_change", "rapid_decline", "persistent_decline", "priority"]
fc[cols].sort_values("pred_change", ascending=False).to_csv(
    f"{OUT}/station_forecast_and_risk.csv", index=False)
print(f"Stations flagged for early investigation: {int(fc['priority'].sum())} of {len(fc)}")
print(fc.groupby("district")["priority"].sum().sort_values(ascending=False).head(8))


# %% 9. DASHBOARD
fig, ax = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle(f"Groundwater Forecasting & Decline-Risk Dashboard - Tamil Nadu "
             f"(best ML model: {best_name})", fontsize=14)

bp = preds_t[best_name]
ax[0, 0].scatter(test_t["target"], bp, s=6, alpha=0.4)
lim = [test_t["target"].min(), test_t["target"].quantile(0.99)]
ax[0, 0].plot(lim, lim, "r--"); ax[0, 0].set_xlim(lim); ax[0, 0].set_ylim(lim)
ax[0, 0].set(title="Actual vs predicted (chronological test)",
             xlabel="Actual depth (m)", ylabel="Predicted depth (m)")

results.pivot(index="Model", columns="Experiment", values="RMSE").plot(
    kind="bar", ax=ax[0, 1], rot=20, title="RMSE by model")
ax[0, 1].set_ylabel("RMSE (m)")

rf = models_t["Random Forest"]
pd.Series(rf.feature_importances_, index=FEATURES).sort_values().plot(
    kind="barh", ax=ax[0, 2], title="Random Forest feature importance")

ex = test_t["station"].value_counts().index[0]
m = (test_t["station"] == ex).to_numpy()
ax[1, 0].plot(test_t.loc[m, "date_next"], test_t.loc[m, "target"], "o-", label="Actual")
ax[1, 0].plot(test_t.loc[m, "date_next"], bp[m], "s--", label="Predicted")
ax[1, 0].set(title=f"Example station: {ex.split('_')[0][:22]}", ylabel="Depth (m)")
ax[1, 0].legend(); ax[1, 0].tick_params(axis="x", rotation=30)

sc = ax[1, 1].scatter(fc["longitude"], fc["latitude"], c=fc["pred_change"],
                      cmap="RdYlBu_r", s=14, vmin=-thr, vmax=thr)
fl = fc[fc["priority"]]
ax[1, 1].scatter(fl["longitude"], fl["latitude"], facecolors="none",
                 edgecolors="k", s=40, label="Priority station")
plt.colorbar(sc, ax=ax[1, 1], label="Predicted change in depth (m)")
ax[1, 1].set(title="Decline-risk map", xlabel="Longitude", ylabel="Latitude")
ax[1, 1].legend()

risk_df.set_index("Model")[["Precision", "Recall", "False-warning rate"]].plot(
    kind="bar", ax=ax[1, 2], rot=20, title="Early-warning metrics")

plt.tight_layout()
plt.savefig(f"{OUT}/dashboard.png", dpi=150)
plt.show()
print(f"Saved results in ./{OUT}/")