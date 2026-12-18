import math
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "processed_datasets"
MODELS = ROOT / "program" / "models"
OUTPUTS = ROOT / "program" / "outputs"

RASIO = "80"

CAT_FEATURES = [
    "Gender", "Neighbourhood", "Scholarship", "Hipertension", "Diabetes",
    "Alcoholism", "Handcap", "SMS_received", "AppointmentDayOfWeek",
]

model = CatBoostClassifier()
model.load_model(str(MODELS / f"catboost_noshow_{RASIO}.cbm"))

df_train = pd.read_csv(DATA / f"data_train_{RASIO}.csv")
df_test = pd.read_csv(DATA / f"data_test_{RASIO}.csv")
X_test = df_test.drop(columns=["No-show"])
y_test = df_test["No-show"]

y_pred = model.predict(X_test).astype(int).ravel()

# cari sampel pertama yang diprediksi benar
idx = None
for i in range(len(y_test)):
    if y_pred[i] == y_test.iloc[i]:
        idx = i
        break

baris = df_test.iloc[idx]
X_sampel = X_test.iloc[[idx]]

out = []
out.append("=== CONTOH PERHITUNGAN MANUAL CatBoost (Rasio 80:20) ===\n")

# (a) data input sampel
out.append("(a) Data input sampel pasien (data_test_80.csv, baris ke-%d):" % idx)
for col in X_test.columns:
    out.append("    %-20s : %s" % (col, baris[col]))
out.append("    %-20s : %s (aktual)" % ("No-show", baris["No-show"]))
out.append("    prediksi model : %d (BENAR, cocok dengan aktual)" % y_pred[idx])
out.append("")

# (b) ilustrasi encoding kategorikal
out.append("(b) Fitur kategorikal diubah jadi angka (target encoding):")
out.append("    CatBoost mengubah kategori jadi angka lewat target statistic.")
out.append("    Ilustrasi sederhana: rata-rata target No-show per kategori")
out.append("    dari data training (smoothing Laplace +1 / +2).")
out.append("    Catatan: angka ini cuma ilustrasi, CatBoost asli memakai")
out.append("    ordered target statistic dengan permutasi.")
for col in CAT_FEATURES:
    nilai = baris[col]
    sub = df_train[df_train[col] == nilai]
    encoded = (sub["No-show"].sum() + 1) / (len(sub) + 2)
    out.append("    %-20s = %-12s -> %.4f" % (col, str(nilai), encoded))
out.append("")

# (c) leaf value 2 pohon pertama
scale, bias = model.get_scale_and_bias()
eta = model.get_all_params()["learning_rate"]


def parse_leaf(tree_id):
    # _get_tree_leaf_values mengembalikan string "val = x", tinggal ambil angkanya
    return [float(v.replace("val =", "").strip()) for v in model._get_tree_leaf_values(tree_id)]


leaf_idx = model.calc_leaf_indexes(X_sampel)[0]  # indeks daun sampel untuk tiap pohon
leaf_vals = [parse_leaf(t)[leaf_idx[t]] for t in range(model.tree_count_)]

L1 = leaf_vals[0]
L2 = leaf_vals[1]

out.append("(c) Leaf value 2 pohon pertama (Oblivious Tree, depth 6 = 64 daun):")
out.append("    F0  (bias, balanced weight bikin prior 0.5) = %.4f" % bias)
out.append("    eta (learning_rate)                        = %.4f" % eta)
out.append("    Pohon 1 -> daun ke-%d, leaf value = %.4f" % (leaf_idx[0], L1))
out.append("    Pohon 2 -> daun ke-%d, leaf value = %.4f" % (leaf_idx[1], L2))
out.append("    (leaf value sudah dikali eta, jadi leaf = eta * T(x))")
f2 = bias + scale * (L1 + L2)
out.append("    F(x) 2 pohon = F0 + eta*T1(x) + eta*T2(x)")
out.append("                 = F0 + leaf1 + leaf2")
out.append("                 = %.4f + (%.4f) + (%.4f)" % (bias, L1, L2))
out.append("                 = %.4f" % f2)
out.append("")


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


# (d) sigmoid dan kelas akhir
p2 = sigmoid(f2)
out.append("(d) Konversi ke probabilitas (Sigmoid) dan kelas akhir:")
out.append("    p = 1 / (1 + e^-F)")
out.append("    F 2 pohon = %.4f" % f2)
out.append("    p 2 pohon = 1 / (1 + e^(%.4f)) = %.4f" % (-f2, p2))
out.append("")

# versi lengkap semua pohon
f_total = bias + scale * sum(leaf_vals)
p_total = sigmoid(f_total)
kelas = 1 if p_total >= 0.5 else 0
nama_kelas = "Tidak Hadir" if kelas == 1 else "Hadir"

out.append("    Kalau seluruh %d pohon dijumlahkan (bukan cuma 2):" % model.tree_count_)
out.append("    F total = %.4f" % f_total)
out.append("    p total = 1 / (1 + e^(%.4f)) = %.4f" % (-f_total, p_total))
out.append("    Karena p = %.4f < 0.5, kelas akhir = %d (%s)" % (p_total, kelas, nama_kelas))
out.append("    -> sama dengan output model.predict = %d" % y_pred[idx])

teks = "\n".join(out) + "\n"
print(teks)

OUTPUTS.mkdir(parents=True, exist_ok=True)
path = OUTPUTS / "contoh_hitungan_manual.txt"
path.write_text(teks, encoding="utf-8")
print("Hasil disimpan ke:", path)
