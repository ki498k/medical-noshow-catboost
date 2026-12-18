import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "processed_datasets"
MODELS = ROOT / "program" / "models"
OUTPUTS = ROOT / "program" / "outputs"
PLOTS = OUTPUTS / "plots"
PREDICTIONS = OUTPUTS / "predictions"

rasio = sys.argv[1] if len(sys.argv) > 1 else "80"
if rasio not in ("75", "80", "90"):
    print("Rasio harus 75, 80, atau 90")
    sys.exit(1)

# data test dibaca apa adanya, kolom tidak diubah
df_test = pd.read_csv(DATA / f"data_test_{rasio}.csv")
X_test = df_test.drop(columns=["No-show"])
y_test = df_test["No-show"]

model = CatBoostClassifier()
model.load_model(str(MODELS / f"catboost_noshow_{rasio}.cbm"))

y_pred = model.predict(X_test).astype(int).ravel()

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print(f"=== FASE TESTING - RASIO {rasio} ===")
print(f"Data uji   : data_test_{rasio}.csv ({len(df_test)} baris)")
print(f"Model      : catboost_noshow_{rasio}.cbm")

print("\nContoh 20 prediksi kelas data testing:")
print(y_pred[:20].tolist())

print(f"\nSkor data testing (rasio {rasio}):")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\nConfusion Matrix (baris = aktual, kolom = prediksi):")
print(pd.DataFrame(cm, index=["Aktual 0 (Hadir)", "Aktual 1 (Tidak Hadir)"],
                   columns=["Prediksi 0", "Prediksi 1"]))

# cek gap akurasi kalau file skor training sudah ada
skor_train_path = OUTPUTS / f"skor_train_{rasio}.csv"
if skor_train_path.exists():
    acc_train = pd.read_csv(skor_train_path).set_index("metrik").loc["Accuracy", "nilai"]
    gap = abs(acc_train - acc) * 100
    status = "OK (di bawah 3%)" if gap < 3 else "TERLALU BESAR (di atas 3%)"
    print(f"\nAkurasi Train  : {acc_train:.4f}")
    print(f"Gap Train-Test : {gap:.2f}% -> {status}")

# heatmap confusion matrix 300 DPI
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Prediksi 0", "Prediksi 1"],
            yticklabels=["Aktual 0", "Aktual 1"])
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.title(f"Confusion Matrix - Rasio {rasio}")
plot_path = PLOTS / f"confusion_matrix_{rasio}.png"
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nGrafik Confusion Matrix tersimpan: {plot_path}")

# grafik feature importance 300 DPI
importance = model.get_feature_importance()
features = model.feature_names_ or list(X_test.columns)
imp_df = pd.DataFrame({"fitur": features, "importance": importance})
imp_df = imp_df.sort_values("importance")

plt.figure(figsize=(8, 6))
plt.barh(imp_df["fitur"], imp_df["importance"])
plt.xlabel("Importance")
plt.title(f"Feature Importance - Rasio {rasio}")
plt.tight_layout()
fi_path = PLOTS / f"feature_importance_{rasio}.png"
plt.savefig(fi_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nGrafik Feature Importance tersimpan: {fi_path}")

# ekspor hasil prediksi: fitur asli + label aktual + prediksi kelas
df_hasil = df_test.copy()
df_hasil["Prediksi"] = y_pred
predictions_path = PREDICTIONS / f"hasil_prediksi_test_{rasio}.csv"
df_hasil.to_csv(predictions_path, index=False)
print(f"Hasil prediksi tersimpan: {predictions_path}")