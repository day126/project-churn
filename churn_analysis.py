from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

# ---------- 1. AMBIL DATA ----------
URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
file = Path("telco.csv")
if not file.exists():
    pd.read_csv(URL).to_csv(file, index=False)
d = pd.read_csv(file)
Path("hasil").mkdir(exist_ok=True)

# ---------- 2. PERSIAPAN DATA ----------
d["TotalCharges"] = pd.to_numeric(d["TotalCharges"], errors="coerce")
print("Ukuran data:", d.shape)
print("TotalCharges kosong:", d["TotalCharges"].isna().sum())
print("Baris duplikat:", d.duplicated().sum())
d["TotalCharges"] = d["TotalCharges"].fillna(0)
for c in ["tenure", "MonthlyCharges", "TotalCharges"]:
    q1, q3 = d[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    print("Outlier", c, ((d[c] < q1 - 1.5 * iqr) | (d[c] > q3 + 1.5 * iqr)).sum())

services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
d["num_services"] = (d[services] == "Yes").sum(axis=1) + (d["InternetService"] != "No")
y = (d["Churn"] == "Yes").astype(int)
print(f"Tingkat churn: {y.mean():.1%}")

# ---------- 3. EKSPLORASI + GRAFIK ----------
def grafik(series, judul, nama):
    plt.figure(figsize=(8, 4))
    ax = series.plot.barh(color="#3b6fb6")
    ax.invert_yaxis()
    ax.bar_label(ax.containers[0], fmt="%.3g", padding=3)
    ax.margins(x=0.1)
    plt.title(judul)
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(f"hasil/{nama}.png", dpi=200)
    plt.close()

kontrak = y.groupby(d["Contract"]).mean() * 100
grafik(kontrak, "Churn (%) menurut jenis kontrak", "1_kontrak")
lama = pd.cut(d["tenure"], [-1, 12, 24, 48, 72],
              labels=["0-12 bulan", "13-24 bulan", "25-48 bulan", "49-72 bulan"])
grafik(y.groupby(lama, observed=True).mean() * 100,
       "Churn (%) menurut lama berlangganan", "2_tenure")
for c in ["InternetService", "PaymentMethod", "TechSupport"]:
    print((y.groupby(d[c]).mean() * 100).round(1))

# ---------- 4. PEMODELAN ----------
X = d.drop(columns=["customerID", "Churn"])
num = ["tenure", "MonthlyCharges", "TotalCharges", "num_services", "SeniorCitizen"]
cat = [c for c in X.columns if c not in num]
pre = ColumnTransformer([
    ("n", StandardScaler(), num),
    ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

models = {
    "Regresi Logistik": (
        LogisticRegression(max_iter=3000, class_weight="balanced"),
        {"m__C": [0.1, 1, 10]}),
    "Random Forest": (
        RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42),
        {"m__max_depth": [6, 10, None], "m__min_samples_leaf": [1, 5, 15]}),
    "XGBoost": (
        XGBClassifier(scale_pos_weight=(ytr == 0).sum() / ytr.sum(), random_state=42),
        {"m__max_depth": [2, 3, 5], "m__n_estimators": [100, 300],
         "m__learning_rate": [0.03, 0.1]}),
}

# ---------- 5. EVALUASI ----------
hasil, fitted = [], {}
for nama, (model, grid) in models.items():
    s = GridSearchCV(Pipeline([("p", pre), ("m", model)]), grid,
                     scoring="roc_auc", cv=cv, n_jobs=-1).fit(Xtr, ytr)
    p = s.predict_proba(Xte)[:, 1]
    h = p >= 0.5
    fitted[nama] = s
    hasil.append({"Model": nama, "Akurasi": accuracy_score(yte, h),
                  "Precision": precision_score(yte, h), "Recall": recall_score(yte, h),
                  "F1": f1_score(yte, h), "AUC uji": roc_auc_score(yte, p),
                  "AUC CV": s.best_score_})
    print(nama, s.best_params_, confusion_matrix(yte, h).tolist())
tabel = pd.DataFrame(hasil).round(3)
print(tabel.to_string(index=False))
tabel.to_csv("hasil/evaluasi_model.csv", index=False)

best = fitted["XGBoost"]
imp = permutation_importance(best, Xte, yte, scoring="roc_auc",
                             n_repeats=10, random_state=42, n_jobs=-1)
top = pd.Series(imp.importances_mean, index=X.columns).nlargest(7)
grafik(top, "Permutation importance (penurunan AUC)", "3_fitur")

# ---------- 6. SKOR RISIKO ----------
p = best.predict_proba(Xte)[:, 1]
n = int(len(p) * 0.2)
atas = np.argsort(-p)[:n]
print(f"20% teratas menjangkau {yte.values[atas].sum() / yte.sum():.1%} churn, "
      f"precision {yte.values[atas].mean():.1%}")
skor = pd.DataFrame({"customerID": d.loc[Xte.index, "customerID"], "skor_risiko": p})
skor.sort_values("skor_risiko", ascending=False).to_csv("hasil/skor_risiko.csv", index=False)
print("Selesai. Lihat folder 'hasil'.")