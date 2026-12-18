import sys
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "processed_datasets"
MODELS = ROOT / "program" / "models"
OUTPUTS = ROOT / "program" / "outputs"

CAT_FEATURES = [
    "Gender", "Neighbourhood", "Scholarship", "Hipertension", "Diabetes",
    "Alcoholism", "Handcap", "SMS_received", "AppointmentDayOfWeek",
]

# parameter hasil tuning manual (iterations, depth, learning_rate, l2_leaf_reg)
# dipilih supaya F1 naik tapi gap akurasi train-test tetap di bawah 3%
PARAMS = {
    "iterations": 300,
    "depth": 6,
    "learning_rate": 0.1,
    "l2_leaf_reg": 3,
}

rasio = sys.argv[1] if len(sys.argv) > 1 else "80"
if rasio not in ("75", "80", "90"):
    print("Rasio harus 75, 80, atau 90")
    sys.exit(1)

# data dibaca apa adanya, kolom tidak diubah
df_train = pd.read_csv(DATA / f"data_train_{rasio}.csv")
X_train = df_train.drop(columns=["No-show"])
y_train = df_train["No-show"]

print(f"=== FASE TRAINING - RASIO {rasio} ===")
print(f"Data latih : data_train_{rasio}.csv ({len(df_train)} baris)")
print(f"Fitur      : {X_train.shape[1]} fitur + 1 target")

model = CatBoostClassifier(
    auto_class_weights="Balanced",
    eval_metric="F1",
    random_seed=42,
    verbose=0,
    **PARAMS,
)
model.fit(X_train, y_train, cat_features=CAT_FEATURES)

y_pred = model.predict(X_train).astype(int).ravel()

acc = accuracy_score(y_train, y_pred)
prec = precision_score(y_train, y_pred, pos_label=1, zero_division=0)
rec = recall_score(y_train, y_pred, pos_label=1, zero_division=0)
f1 = f1_score(y_train, y_pred, pos_label=1, zero_division=0)

print("\nContoh 20 prediksi kelas data training:")
print(y_pred[:20].tolist())
print(f"Total prediksi 0 : {(y_pred == 0).sum()}")
print(f"Total prediksi 1 : {(y_pred == 1).sum()}")

print(f"\nSkor data training (rasio {rasio}):")
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-Score  : {f1:.4f}")

model_path = MODELS / f"catboost_noshow_{rasio}.cbm"
model.save_model(str(model_path))
print(f"\nModel tersimpan: {model_path}")

# simpan skor train supaya fase testing bisa cek gap akurasi
skor = pd.DataFrame({
    "metrik": ["Accuracy", "Precision", "Recall", "F1-Score"],
    "nilai": [acc, prec, rec, f1],
})
skor.to_csv(OUTPUTS / f"skor_train_{rasio}.csv", index=False)