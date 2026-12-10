"""
train_model.py - Cleaning, split, training, evaluasi, dan simpan model.

    python train_model.py                 (otomatis memilih arsitektur terbaik)
    python train_model.py --arch cascade  (paksa 2 tahap: kamera lalu IR)
    python train_model.py --arch fused    (paksa 1 model gabungan)

Output:
    model/model.joblib            -> model + metadata (dipakai bridge.py & dashboard.py)
    model/metrics.json            -> accuracy, precision, recall, F1
    model/confusion_matrix.png    -> untuk laporan
    model/feature_importance.png  -> untuk laporan
"""
import argparse
import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pipeline import CAM_FEATURES, IR_FEATURES, CascadeModel, tree_to_c
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = "data/dataset.csv"
FEATURES = ["ir_ratio", "ir_changes", "ir_longest", "ir_since_change", "cam_occ", "cam_motion", "cam_motion_max"]
CLASSES = ["Kosong", "Manuver", "Terisi"]  # urutan = indeks yang dikirim ke ESP32
RANDOM_STATE = 42

ap = argparse.ArgumentParser()
ap.add_argument("--arch", choices=["auto", "cascade", "fused"], default="auto")
args = ap.parse_args()

os.makedirs("model", exist_ok=True)

# ---------------- 1. Load ----------------
df = pd.read_csv(DATA_PATH)
print(f"Data mentah: {len(df)} baris")

# ---------------- 2. Clean ----------------
df = df.dropna(subset=FEATURES + ["label"])
df["label"] = df["label"].astype(str).str.strip()
df = df[df["label"].isin(CLASSES)]
df = df.drop_duplicates(subset=["timestamp"] + FEATURES, keep="first") if "timestamp" in df.columns else df

# Buang nilai di luar rentang fisik yang mungkin (pembacaan rusak)
valid = (
    df["ir_ratio"].between(0, 1)
    & (df["ir_changes"] >= 0)
    & df["ir_longest"].between(0, 1)
    & df["ir_since_change"].between(0, 1)
    & df["cam_occ"].between(0, 1)
    & df["cam_motion"].between(0, 1)
    & df["cam_motion_max"].between(0, 1)
)
removed = int((~valid).sum())
df = df[valid].reset_index(drop=True)
print(f"Dibuang karena di luar rentang: {removed} baris")
print(f"Setelah cleaning: {len(df)} baris")
print(df["label"].value_counts().to_string(), "\n")

if len(df) < 150:
    print("PERINGATAN: data kurang dari 150 baris (syarat minimal).")
if df["label"].nunique() < 3:
    raise SystemExit("Kelas kurang dari 3. Ambil data untuk semua kelas dulu.")
if df["label"].value_counts().min() < 40:
    print("PERINGATAN: ada kelas dengan kurang dari 40 baris. Tambah data kelas itu.")

# ---------------- 3. Split ----------------
X = df[FEATURES]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"Train: {len(X_train)}  Test: {len(X_test)}\n")

# ---------------- 4. Bandingkan arsitektur dengan cross-validation (F1 macro) ----------------
candidates = {
    "Gabungan-RandomForest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "Gabungan-DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
    "Berlapis-RandomForest (kamera lalu IR)": CascadeModel(random_state=RANDOM_STATE),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def cv_f1(m):
    scores = []
    for tr, va in cv.split(X_train, y_train):
        mm = type(m)(**m.get_params()).fit(X_train.iloc[tr], y_train.iloc[tr])
        scores.append(f1_score(y_train.iloc[va], mm.predict(X_train.iloc[va]), average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


cv_scores = {}
for name, m in candidates.items():
    mean, std = cv_f1(m)
    cv_scores[name] = mean
    print(f"{name}: CV F1 macro = {mean:.4f} (+/- {std:.4f})")

# ---------------- 5. Latih semua kandidat, uji ketahanan, pilih arsitektur ----------------
fitted = {name: type(m)(**m.get_params()).fit(X_train, y_train) for name, m in candidates.items()}

# Uji ketahanan dari data Anda sendiri (tanpa ambil data baru): bagaimana jika kamera gagal (gelap, macet, putus)
# sementara IR masih bekerja? Hanya informasi untuk laporan, tidak dipakai memilih model.
# Kasus 'tangan di depan kamera' diuji dengan mengambil data nyata (kelas Kosong + tangan), bukan dengan data buatan.
stress = {}
test_df = X_test.copy()
test_df["label"] = y_test.values
ada = test_df[test_df["label"] != "Kosong"]
empty_cam = df[df["label"] == "Kosong"]
if len(ada) and len(empty_cam):
    t = ada[FEATURES].copy()
    pick = empty_cam.sample(len(t), replace=True, random_state=RANDOM_STATE)
    t[CAM_FEATURES] = pick[CAM_FEATURES].values  # kamera buta (gelap/macet), IR masih bekerja
    stress["Kamera buta, IR masih bekerja (kendaraan sebenarnya ada)"] = (t, list(ada["label"]))
stress_report = {}
for sname, (tX, ty) in stress.items():
    stress_report[sname] = {
        name: float(np.mean(np.array(fm.predict(tX)) == np.array(ty))) for name, fm in fitted.items()
    }


TIE_MARGIN = 0.02  # selisih F1 CV di bawah ini dianggap sama


if args.arch == "cascade":
    best_name = "Berlapis-RandomForest (kamera lalu IR)"
elif args.arch == "fused":
    best_name = "Gabungan-RandomForest"
else:
    # Pilih F1 CV tertinggi. Jika selisihnya kecil, pilih model gabungan RandomForest karena tetap memakai
    # IR saat kamera gagal, sedangkan model berlapis berhenti di gerbang kamera.
    top = max(cv_scores.values())
    near = [k for k, v in cv_scores.items() if top - v <= TIE_MARGIN]
    best_name = "Gabungan-RandomForest" if "Gabungan-RandomForest" in near else max(near, key=cv_scores.get)
model = fitted[best_name]

if stress_report:
    print("\n--- Uji ketahanan (akurasi tiap arsitektur) ---")
    for sname, row in stress_report.items():
        print(sname)
        for k, v in row.items():
            print(f"   {k:42s} {v * 100:5.1f}%{'   <- terpilih' if k == best_name else ''}")
print(f"\nModel terpilih: {best_name}\n")

# ---------------- 6. Evaluasi model terpilih di data uji ----------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f} (macro)")
print(f"Recall   : {rec:.4f} (macro)")
print(f"F1-score : {f1:.4f} (macro)\n")
print(classification_report(y_test, y_pred, labels=CLASSES, zero_division=0))

cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
print("Confusion matrix (baris = aktual, kolom = prediksi):")
print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_string(), "\n")

fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig("model/confusion_matrix.png", dpi=150)
plt.close()

imp_model = model.judge_ if isinstance(model, CascadeModel) else model
if hasattr(imp_model, "feature_importances_"):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(FEATURES, imp_model.feature_importances_, color="#1d6fb8")
    ax.set_title("Feature Importance")
    plt.tight_layout()
    plt.savefig("model/feature_importance.png", dpi=150)
    plt.close()

# ---------------- 7. Model edge: berjalan langsung di ESP32 (tanpa PC) ----------------
# DecisionTree kecil memakai 4 fitur IR (yang sudah dihitung ESP32) dan diubah jadi kode C.
edge = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE).fit(X_train[IR_FEATURES], y_train)
e_pred = edge.predict(X_test[IR_FEATURES])
edge_metrics = {
    "accuracy": float(accuracy_score(y_test, e_pred)),
    "precision_macro": float(precision_score(y_test, e_pred, average="macro", zero_division=0)),
    "recall_macro": float(recall_score(y_test, e_pred, average="macro", zero_division=0)),
    "f1_macro": float(f1_score(y_test, e_pred, average="macro", zero_division=0)),
    "confusion_matrix": confusion_matrix(y_test, e_pred, labels=CLASSES).tolist(),
    "n_nodes": int(edge.tree_.node_count),
    "features": IR_FEATURES,
}
print("Model edge (jalan di ESP32, fitur IR saja):")
print(f"   Accuracy {edge_metrics['accuracy']:.4f}  F1 {edge_metrics['f1_macro']:.4f}  node {edge_metrics['n_nodes']}")
print(f"   Model PC terpilih untuk perbandingan: Accuracy {acc:.4f}  F1 {f1:.4f}\n")
os.makedirs("parkir_pintar", exist_ok=True)
with open("parkir_pintar/edge_model.h", "w") as fh:
    fh.write(tree_to_c(edge, IR_FEATURES, CLASSES))
print("Kode edge tersimpan: parkir_pintar/edge_model.h (upload ulang sketch ke ESP32)\n")

# ---------------- 8. Simpan ----------------
joblib.dump(
    {"model": model, "features": FEATURES, "classes": CLASSES, "arch": "cascade" if isinstance(model, CascadeModel) else "fused",
     "edge_model": edge, "edge_features": IR_FEATURES},
    "model/model.joblib",
)
with open("model/metrics.json", "w") as f:
    json.dump(
        {
            "model": best_name,
            "features": FEATURES,
            "n_samples": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "cv_f1_macro": cv_scores,
            "stress_test": stress_report,
            "edge": edge_metrics,
            "accuracy": acc,
            "precision_macro": prec,
            "recall_macro": rec,
            "f1_macro": f1,
            "confusion_matrix": cm.tolist(),
            "labels": CLASSES,
        },
        f,
        indent=2,
    )
print("Model & metrik tersimpan di folder model/")
