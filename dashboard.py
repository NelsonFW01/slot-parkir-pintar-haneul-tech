"""
dashboard.py - Dashboard Streamlit Slot Parkir Pintar (IR + ESP32-CAM + ML).

    streamlit run dashboard.py

Mode:
  - Live (dari bridge.py): membaca data/live_log.csv dan foto terbaru data/latest.jpg (data nyata)
  - Simulasi: tanpa hardware. Skenario otomatis (mobil datang, parkir, pergi), sampel acak/per kelas,
    atau slider manual. Prediksi dilakukan di dashboard memakai model yang sama.

Analitik parkir (dari riwayat prediksi): durasi status saat ini, total waktu terisi,
jumlah kendaraan masuk, dan persentase okupansi.
"""
import json
import os
import random

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pipeline import predict_one

LOG_PATH = "data/live_log.csv"
DATASET_PATH = "data/dataset.csv"
MODEL_PATH = "model/model.joblib"
LATEST_JPG = "data/latest.jpg"
GAP_LIMIT_S = 10  # jeda lebih dari ini dianggap data terputus (bridge dimatikan / restart)
STALE_WARN_S = 10

st.set_page_config(page_title="Slot Parkir Pintar", page_icon="🅿️", layout="wide")

CSS = """
<style>
.block-container{padding-top:3.2rem;max-width:1250px}
h1,h2,h3{letter-spacing:-.01em}
.topbar{display:flex;align-items:center;gap:.8rem;margin-bottom:.8rem}
.plate{background:#f5c518;color:#111;font-weight:800;border-radius:8px;padding:.15rem .7rem;font-size:1.5rem}
.topbar .t{font-size:1.6rem;font-weight:700}
.topbar .s{color:#8fa1ad;font-size:.9rem}
.bay{display:flex;gap:1.4rem;align-items:center;border-radius:18px;padding:1.2rem 1.6rem;border:1px solid #26323b;background:#121a20;flex-wrap:wrap}
.bay.Kosong{box-shadow:inset 6px 0 0 #2fbf71}
.bay.Manuver{box-shadow:inset 6px 0 0 #f2a93b}
.bay.Terisi{box-shadow:inset 6px 0 0 #e5534b}
.bay svg{flex:0 0 auto;height:190px}
.bay .info{flex:1 1 200px;min-width:0}
.pill{display:inline-block;font-weight:800;letter-spacing:.08em;font-size:.78rem;padding:.25rem .7rem;border-radius:999px}
.pill.Kosong{background:#12382a;color:#2fbf71}
.pill.Manuver{background:#3b2c10;color:#f2a93b}
.pill.Terisi{background:#40191a;color:#ff7b73}
.bay .big{font-size:2.6rem;font-weight:800;line-height:1.05;margin:.5rem 0 .2rem}
.bay .msg{color:#b8c6cf;font-size:1.02rem}
.bay .conf{margin-top:.9rem;display:flex;gap:1.6rem;flex-wrap:wrap;color:#8fa1ad;font-size:.88rem}
.bay .conf b{color:#e9eef1;font-size:1.15rem;display:block}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.8rem;margin:1rem 0}
.tile{background:#121a20;border:1px solid #26323b;border-radius:14px;padding:.8rem 1rem}
.tile span{display:block;color:#8fa1ad;font-size:.72rem;letter-spacing:.1em;text-transform:uppercase}
.tile b{font-size:1.7rem;font-variant-numeric:tabular-nums}
.sensors{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:.6rem;margin:.2rem 0 1rem}
.sensor{background:#0f161b;border:1px dashed #2b3a45;border-radius:12px;padding:.6rem .9rem}
.sensor span{display:block;color:#8fa1ad;font-size:.7rem;letter-spacing:.08em;text-transform:uppercase}
.sensor b{font-size:1.15rem;font-variant-numeric:tabular-nums}
.stale{background:#3b2c10;color:#f2a93b;border-radius:10px;padding:.5rem .9rem;margin-bottom:.8rem;font-size:.9rem}
.camcap{color:#8fa1ad;font-size:.8rem;margin-top:.3rem}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="topbar"><span class="plate">P</span><div><div class="t">Slot Parkir Pintar</div>'
    '<div class="s">ESP32 + IR obstacle + ESP32-CAM · klasifikasi Machine Learning</div></div></div>',
    unsafe_allow_html=True,
)

# ---------------- Model ----------------
if not os.path.exists(MODEL_PATH):
    st.error("model/model.joblib belum ada. Jalankan train_model.py dulu.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


BUNDLE = load_model()
FEATURES, CLASSES = BUNDLE["features"], BUNDLE["classes"]
EDGE = BUNDLE.get("edge_model")          # model yang dijalankan di ESP32 (edge), fitur IR saja
EDGE_FEATURES = BUNDLE.get("edge_features")
CODE = {"Kosong": 0, "Manuver": 1, "Terisi": 2}
MESSAGES = {
    "Kosong": "Slot kosong dan siap digunakan. Semua relay mati.",
    "Manuver": "Kendaraan sedang bermanuver. Lampu peringatan (relay 2) menyala.",
    "Terisi": "Slot terisi. Penanda terisi (relay 1) menyala.",
}
COLORS = {"Kosong": "#2fbf71", "Manuver": "#f2a93b", "Terisi": "#e5534b"}


def predict(values):
    return predict_one(BUNDLE, values)


def edge_label(values):
    """Prediksi model edge dari fitur IR (sama dengan kode C di ESP32). Dipakai di mode simulasi."""
    if EDGE is None:
        return ""
    X = pd.DataFrame([[values[f] for f in EDGE_FEATURES]], columns=EDGE_FEATURES)
    return str(EDGE.predict(X)[0])


# ---------------- Sidebar ----------------
st.sidebar.header("Pengaturan")
mode = st.sidebar.radio("Mode data", ["Live (dari bridge.py)", "Simulasi"], index=0 if os.path.exists(LOG_PATH) else 1)
refresh = st.sidebar.slider("Refresh (detik)", 1, 5, 1)
max_points = st.sidebar.slider("Jumlah data untuk grafik dan analitik", 30, 500, 150)

sim_source = None
manual = {}
if mode == "Simulasi":
    sim_source = st.sidebar.selectbox(
        "Sumber simulasi", ["Skenario otomatis (mobil datang dan pergi)", "Acak"] + CLASSES + ["Manual (slider)"]
    )
    if sim_source == "Manual (slider)":
        manual["ir_ratio"] = st.sidebar.slider("ir_ratio (porsi IR mendeteksi benda)", 0.0, 1.0, 0.0, 0.05)
        manual["ir_changes"] = float(st.sidebar.slider("ir_changes (perubahan status IR)", 0, 10, 0))
        manual["ir_longest"] = st.sidebar.slider("ir_longest (deretan benda terlama)", 0.0, 1.0, 0.0, 0.05)
        manual["ir_since_change"] = st.sidebar.slider("ir_since_change (lama sejak berubah)", 0.0, 1.0, 0.99, 0.01)
        manual["cam_occ"] = st.sidebar.slider("cam_occ (porsi gambar beda dari slot kosong)", 0.0, 1.0, 0.0, 0.01)
        manual["cam_motion"] = st.sidebar.slider("cam_motion (gerakan rata-rata)", 0.0, 1.0, 0.0, 0.01)
        manual["cam_motion_max"] = st.sidebar.slider("cam_motion_max (gerakan terbesar)", 0.0, 1.0, 0.0, 0.01)
    if st.sidebar.button("Reset riwayat simulasi"):
        st.session_state.pop("sim_hist", None)
        st.session_state.pop("sim_tick", None)

if os.path.exists("model/metrics.json"):
    with open("model/metrics.json") as f:
        mt = json.load(f)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Performa model")
    st.sidebar.write(f"Model: **{mt['model']}**")
    if mt.get("stress_test"):
        st.sidebar.caption("Uji ketahanan tersimpan di model/metrics.json")
    st.sidebar.write(f"Accuracy: **{mt['accuracy']:.3f}**")
    st.sidebar.write(f"Precision: **{mt['precision_macro']:.3f}**")
    st.sidebar.write(f"Recall: **{mt['recall_macro']:.3f}**")
    st.sidebar.write(f"F1: **{mt['f1_macro']:.3f}**")

# ---------------- Sumber data ----------------
SCENARIO = [("Kosong", 6), ("Manuver", 5), ("Terisi", 18), ("Manuver", 5)]  # (kelas, jumlah tick), diulang


def synthetic(cls):
    if cls == "Kosong":
        return {"ir_ratio": 0.0, "ir_changes": 0.0, "ir_longest": 0.0, "ir_since_change": 0.99,
                "cam_occ": abs(random.gauss(0.01, 0.005)), "cam_motion": abs(random.gauss(0.005, 0.003)), "cam_motion_max": random.uniform(0.0, 0.03)}
    if cls == "Manuver":
        return {"ir_ratio": random.uniform(0.2, 0.8), "ir_changes": float(random.randint(1, 6)),
                "ir_longest": random.uniform(0.1, 0.6), "ir_since_change": random.uniform(0.0, 0.3),
                "cam_occ": random.uniform(0.05, 0.35), "cam_motion": random.uniform(0.05, 0.3), "cam_motion_max": random.uniform(0.1, 0.5)}
    return {"ir_ratio": random.uniform(0.95, 1.0), "ir_changes": 0.0, "ir_longest": random.uniform(0.95, 1.0),
            "ir_since_change": random.uniform(0.9, 0.99), "cam_occ": random.uniform(0.15, 0.45),
            "cam_motion": abs(random.gauss(0.01, 0.005)), "cam_motion_max": random.uniform(0.0, 0.05)}


def sample_from_dataset(cls):
    if os.path.exists(DATASET_PATH):
        ds = pd.read_csv(DATASET_PATH)
        if all(f in ds.columns for f in FEATURES):
            ds = ds[ds["label"] == cls]
            if not ds.empty:
                r = ds.sample(1).iloc[0]
                return {f: float(r[f]) for f in FEATURES}
    return synthetic(cls)


def simulate_sample():
    if sim_source == "Manual (slider)":
        return dict(manual)
    if sim_source == "Acak":
        return sample_from_dataset(random.choice(CLASSES))
    if sim_source in CLASSES:
        return sample_from_dataset(sim_source)
    tick = st.session_state.get("sim_tick", 0)
    st.session_state["sim_tick"] = tick + 1
    total = sum(n for _, n in SCENARIO)
    t = tick % total
    for cls, n in SCENARIO:
        if t < n:
            return sample_from_dataset(cls)
        t -= n
    return sample_from_dataset("Kosong")


def get_history():
    if mode == "Simulasi":
        hist = st.session_state.setdefault("sim_hist", [])
        vals = simulate_sample()
        res = predict(vals)
        hist.append({"timestamp": pd.Timestamp.now(), **vals, "label": res["label"], "confidence": res["confidence"], "stage": res["stage_name"], "edge": edge_label(vals)})
        del hist[:-1000]
        return pd.DataFrame(hist)
    if not os.path.exists(LOG_PATH):
        return pd.DataFrame()
    try:
        df = pd.read_csv(LOG_PATH)
    except pd.errors.EmptyDataError:  # file sudah dibuat bridge.py tapi belum ada isinya
        return pd.DataFrame()
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


# ---------------- Analitik parkir ----------------
def fmt_dur(sec):
    sec = int(max(0, sec))
    return f"{sec // 60}:{sec % 60:02d}"


def analytics(d):
    d = d.reset_index(drop=True)
    labels = d["label"].tolist()
    times = d["timestamp"].tolist()
    n = len(d)

    start = times[-1]
    for i in range(n - 2, -1, -1):
        gap = (times[i + 1] - times[i]).total_seconds()
        if labels[i] != labels[-1] or gap > GAP_LIMIT_S:
            break
        start = times[i]
    current = (times[-1] - start).total_seconds()

    dt = d["timestamp"].diff().dt.total_seconds().shift(-1).fillna(0).clip(lower=0, upper=GAP_LIMIT_S)
    by_label = dt.groupby(d["label"]).sum().reindex(CLASSES).fillna(0)

    run_list = []
    for i in range(n):
        same_run = (
            i > 0
            and labels[i] == labels[i - 1]
            and (times[i] - times[i - 1]).total_seconds() <= GAP_LIMIT_S
        )
        if same_run:
            run_list[-1][1] += 1
        else:
            run_list.append([labels[i], 1])
    runs = sum(1 for lab, length in run_list if lab == "Terisi" and length >= 3)

    total = by_label.sum()
    occupancy = (by_label["Terisi"] / total * 100) if total > 0 else 0.0
    return current, by_label, runs, occupancy


# ---------------- Ilustrasi slot ----------------
def bay_svg(label):
    c = COLORS.get(label, "#8fa1ad")
    lines = (
        '<rect width="240" height="300" rx="16" fill="#1a232a"/>'
        '<line x1="38" y1="22" x2="38" y2="282" stroke="#e9eef1" stroke-width="5" opacity=".8"/>'
        '<line x1="202" y1="22" x2="202" y2="282" stroke="#e9eef1" stroke-width="5" opacity=".8"/>'
        '<line x1="38" y1="282" x2="202" y2="282" stroke="#e9eef1" stroke-width="5" opacity=".8"/>'
    )
    car = (
        f'<rect x="76" y="62" width="88" height="176" rx="24" fill="{c}"/>'
        '<rect x="88" y="92" width="64" height="34" rx="9" fill="#0e1317" opacity=".75"/>'
        '<rect x="88" y="178" width="64" height="30" rx="9" fill="#0e1317" opacity=".6"/>'
        '<rect x="68" y="84" width="9" height="30" rx="4" fill="#0e1317"/><rect x="163" y="84" width="9" height="30" rx="4" fill="#0e1317"/>'
        '<rect x="68" y="186" width="9" height="30" rx="4" fill="#0e1317"/><rect x="163" y="186" width="9" height="30" rx="4" fill="#0e1317"/>'
    )
    if label == "Terisi":
        body = f"<g>{car}</g>"
    elif label == "Manuver":
        body = (
            f'<g transform="translate(26,-6) rotate(-14 120 150)" opacity=".95">{car}</g>'
            f'<path d="M30 250 q-14 -40 0 -80" stroke="{c}" stroke-width="5" fill="none" stroke-dasharray="8 8"/>'
            f'<polygon points="22,176 30,160 38,176" fill="{c}"/>'
        )
    else:
        body = (
            f'<text x="120" y="190" text-anchor="middle" font-size="130" font-weight="800" fill="{c}" opacity=".5" '
            'font-family="Arial,Helvetica,sans-serif">P</text>'
        )
    return f'<svg viewBox="0 0 240 300" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Slot {label}">{lines}{body}</svg>'


# ---------------- Tampilan (auto-refresh) ----------------
@st.fragment(run_every=refresh)
def live_view():
    df = get_history()
    if df.empty:
        st.info("Belum ada data. Jalankan `python bridge.py --port COMx --cam http://IP_KAMERA` (atau pilih mode Simulasi).")
        return

    tail = df.tail(max_points).reset_index(drop=True)
    last = tail.iloc[-1]
    label = str(last["label"])
    current, by_label, vehicles, occupancy = analytics(tail)

    if mode != "Simulasi":
        age = (pd.Timestamp.now() - last["timestamp"]).total_seconds()
        if age > STALE_WARN_S:
            st.markdown(f'<div class="stale">Data terakhir masuk {int(age)} detik lalu. Cek apakah bridge.py masih berjalan.</div>', unsafe_allow_html=True)

    edge_raw = last.get("edge", "")
    edge_txt = str(edge_raw) if pd.notna(edge_raw) and str(edge_raw) else "-"
    if edge_txt != "-":
        edge_txt += " (sama)" if edge_txt == label else " (beda)"

    left, right = st.columns([1.45, 1])
    with left:
        st.markdown(
            f'<div class="bay {label}">{bay_svg(label)}<div class="info">'
            f'<span class="pill {label}">STATUS SLOT</span>'
            f'<div class="big">{label.upper()}</div><div class="msg">{MESSAGES.get(label, "")}</div>'
            f'<div class="conf"><div>Keyakinan model<b>{last["confidence"] * 100:.0f}%</b></div>'
            f'<div>Sudah begini selama<b>{fmt_dur(current)}</b></div>'
            f'<div>Model edge (ESP32)<b style="font-size:.95rem">{edge_txt}</b></div>'
            f'<div>Diputuskan oleh<b style="font-size:.95rem">{last.get("stage", "-") if pd.notna(last.get("stage", None)) else "-"}</b></div></div></div></div>',
            unsafe_allow_html=True,
        )
    with right:
        if mode != "Simulasi" and os.path.exists(LATEST_JPG):
            with open(LATEST_JPG, "rb") as fh:
                st.image(fh.read(), width="stretch")
            st.markdown('<div class="camcap">Foto terbaru dari ESP32-CAM</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="sensor" style="min-height:210px;display:flex;align-items:center;justify-content:center;text-align:center">'
                '<span>Foto ESP32-CAM tampil di mode Live<br>setelah bridge.py berjalan</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="tiles">'
        f'<div class="tile"><span>Okupansi</span><b>{occupancy:.0f}%</b></div>'
        f'<div class="tile"><span>Kendaraan masuk</span><b>{vehicles}</b></div>'
        f'<div class="tile"><span>Total waktu terisi</span><b>{fmt_dur(by_label["Terisi"])}</b></div>'
        f'<div class="tile"><span>Total waktu kosong</span><b>{fmt_dur(by_label["Kosong"])}</b></div>'
        f'<div class="tile"><span>Total waktu manuver</span><b>{fmt_dur(by_label["Manuver"])}</b></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sensors">'
        f'<div class="sensor"><span>IR benda dekat</span><b>{last["ir_ratio"] * 100:.0f}%</b></div>'
        f'<div class="sensor"><span>Perubahan IR (5 dtk)</span><b>{int(last["ir_changes"])}x</b></div>'
        f'<div class="sensor"><span>Kamera: beda dari kosong</span><b>{last["cam_occ"] * 100:.0f}%</b></div>'
        f'<div class="sensor"><span>Kamera: gerakan</span><b>{last["cam_motion"] * 100:.0f}%</b></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    plot = tail.copy()
    plot["status_kode"] = plot["label"].map(CODE)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Riwayat status (0 Kosong, 1 Manuver, 2 Terisi)")
        st.line_chart(plot.set_index("timestamp")["status_kode"], color="#f5c518")
    with c2:
        st.subheader("Sensor: IR dan kamera")
        st.line_chart(
            plot.set_index("timestamp")[["ir_ratio", "cam_occ", "cam_motion"]],
            color=["#5ec4e0", "#e5534b", "#f2a93b"],
        )

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Total waktu per status (detik)")
        st.bar_chart(by_label, color="#f5c518")
    with c4:
        st.subheader("Perubahan status IR per 5 detik")
        st.line_chart(plot.set_index("timestamp")["ir_changes"], color="#5ec4e0")

    with st.expander("10 data terakhir"):
        st.dataframe(df.tail(10).iloc[::-1], width="stretch", hide_index=True)


live_view()
