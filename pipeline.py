"""
pipeline.py - Arsitektur model untuk Slot Parkir Pintar. Dipakai oleh train_model.py, bridge.py, dashboard.py.

Dua arsitektur:
  fused   : 1 model RandomForest membaca 7 fitur (IR + kamera) sekaligus.
  cascade : 2 tahap berurutan.
            Tahap 1 "Gerbang kamera"  : hanya fitur kamera, menjawab "ada objek di slot?".
                                        Ambangnya dibuat longgar (utamakan tidak melewatkan mobil).
            Tahap 2 "Penentu status"  : fitur IR + kamera, memutuskan Kosong / Manuver / Terisi,
                                        hanya dijalankan jika gerbang meloloskan.
            Jadi IR bisa membatalkan alarm palsu kamera (tangan, bayangan).
            Jika gerbang menutup, hasilnya Kosong tanpa memeriksa IR.
Keduanya adalah model ML hasil training (bukan if-else dari sensor). Satu-satunya ambang tulisan tangan
di sini adalah GATE_THRESHOLD, yaitu seberapa yakin gerbang harus sebelum meloloskan data ke tahap 2.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

IR_FEATURES = ["ir_ratio", "ir_changes", "ir_longest", "ir_since_change"]
CAM_FEATURES = ["cam_occ", "cam_motion", "cam_motion_max"]
FEATURES = IR_FEATURES + CAM_FEATURES
CLASSES = ["Kosong", "Manuver", "Terisi"]
GATE_THRESHOLD = 0.30
STAGE_NAMES = {"fused": "Model gabungan", "gate": "Gerbang kamera", "judge": "Penentu status (IR + kamera)"}


class CascadeModel(BaseEstimator, ClassifierMixin):
    def __init__(self, threshold=GATE_THRESHOLD, random_state=42, n_gate=100, n_judge=200, judge_depth=None):
        self.threshold = threshold
        self.random_state = random_state
        self.n_gate = n_gate
        self.n_judge = n_judge
        self.judge_depth = judge_depth

    def fit(self, X, y):
        X = pd.DataFrame(X)[FEATURES].reset_index(drop=True)
        y = pd.Series(list(y))
        ada = (y != "Kosong").astype(int)
        self.gate_ = RandomForestClassifier(
            n_estimators=self.n_gate, max_depth=5, class_weight="balanced", random_state=self.random_state
        )
        # Probabilitas gerbang untuk melatih tahap 2 diambil out-of-fold, supaya contoh "alarm palsu kamera"
        # (kamera melihat sesuatu padahal Kosong) ikut terlihat oleh tahap 2.
        n_splits = int(max(2, min(5, ada.value_counts().min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        p_oof = cross_val_predict(self.gate_, X[CAM_FEATURES], ada, cv=cv, method="predict_proba")[:, 1]
        self.gate_.fit(X[CAM_FEATURES], ada)
        passed = p_oof >= self.threshold
        self.judge_ = RandomForestClassifier(
            n_estimators=self.n_judge, max_depth=self.judge_depth, random_state=self.random_state
        )
        self.judge_.fit(X[passed], y[passed])
        self.classes_ = np.array(sorted(set(y)))
        return self

    def _gate_p(self, X):
        return self.gate_.predict_proba(X[CAM_FEATURES])[:, 1]

    def predict(self, X):
        X = pd.DataFrame(X)[FEATURES].reset_index(drop=True)
        passed = self._gate_p(X) >= self.threshold
        out = np.array(["Kosong"] * len(X), dtype=object)
        if passed.any():
            out[passed] = self.judge_.predict(X[passed])
        return out

    def predict_detail(self, X):
        """Untuk 1 baris: (label, confidence, stage, gate_p)."""
        X = pd.DataFrame(X)[FEATURES].reset_index(drop=True)
        p = float(self._gate_p(X)[0])
        if p < self.threshold:
            return "Kosong", 1.0 - p, "gate", p
        proba = self.judge_.predict_proba(X)[0]
        i = int(np.argmax(proba))
        return str(self.judge_.classes_[i]), float(proba[i]), "judge", p


def predict_one(bundle, values):
    """values: dict nama_fitur -> nilai. Return dict(label, index, confidence, stage, stage_name)."""
    model = bundle["model"]
    classes = bundle["classes"]
    X = pd.DataFrame([[values[f] for f in bundle["features"]]], columns=bundle["features"])
    if isinstance(model, CascadeModel):
        label, conf, stage, gate_p = model.predict_detail(X)
    else:
        proba = model.predict_proba(X)[0]
        i = int(np.argmax(proba))
        label, conf, stage, gate_p = str(model.classes_[i]), float(proba[i]), "fused", None
    return {
        "label": label,
        "index": classes.index(label),
        "confidence": float(conf),
        "stage": stage,
        "stage_name": STAGE_NAMES[stage],
        "gate_p": gate_p,
    }


def tree_to_c(clf, feature_names, class_names, func="edge_predict"):
    """Ubah DecisionTreeClassifier hasil training jadi fungsi C untuk ESP32 (tanpa library tambahan).
    Isinya hasil training (ambang dan struktur pohon dipelajari dari data), bukan aturan tulisan tangan."""
    if list(clf.classes_) != list(class_names):
        raise ValueError("urutan kelas model tidak sama dengan CLASSES")
    t = clf.tree_
    out = [
        "// File ini DIBUAT OTOMATIS oleh train_model.py. Jangan diedit. Latih ulang untuk memperbarui.",
        "// Model: DecisionTree dari data Anda, dijalankan langsung di ESP32 (edge inference).",
        f"// Fitur x[]: {', '.join(f'x[{i}]={n}' for i, n in enumerate(feature_names))}",
        f"// Kelas: {', '.join(f'{i}={n}' for i, n in enumerate(class_names))}",
        "#pragma once",
        "#define EDGE_MODEL_READY 1",
        f"static inline int {func}(const float* x) {{",
    ]

    def walk(n, d):
        ind = "  " * (d + 1)
        if t.children_left[n] == -1:
            k = int(np.argmax(t.value[n][0]))
            out.append(f"{ind}return {k};  // {class_names[k]}")
            return
        f = int(t.feature[n])
        out.append(f"{ind}if (x[{f}] <= {float(t.threshold[n]):.8g}f) {{  // {feature_names[f]}")
        walk(int(t.children_left[n]), d + 1)
        out.append(f"{ind}}} else {{")
        walk(int(t.children_right[n]), d + 1)
        out.append(f"{ind}}}")

    walk(0, 0)
    out.append("}")
    return "\n".join(out) + "\n"
