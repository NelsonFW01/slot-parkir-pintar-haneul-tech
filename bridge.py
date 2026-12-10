"""
bridge.py - Jembatan antara ESP32 dan model ML.

    Sensor (ESP32) --Serial--> bridge.py --model.predict()--> LABEL:<idx> --Serial--> ESP32 (output)
                                   |
                                   +--> data/live_log.csv --> dashboard.py (Streamlit)

Jalankan:
    python bridge.py --port COM5 --cam http://192.168.1.50
    python bridge.py --simulate        # tanpa hardware: ambil sampel dari data/dataset.csv

Tutup Serial Monitor Arduino IDE dulu. Biarkan script ini terus berjalan saat demo.
Saat port dibuka, ESP32 reset dan butuh sekitar 5 detik mengisi jendela data, jadi prediksi baru muncul setelahnya.
"""
import argparse
import csv
import os
import random
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

import camera
from pipeline import predict_one

LOG_PATH = "data/live_log.csv"
MODEL_PATH = "model/model.joblib"


def load_model():
    return joblib.load(MODEL_PATH)


IR_COUNT = 4  # 4 fitur pertama dari ESP32 (Serial), sisanya dari kamera


def parse_line(line, n_features):
    parts = line.split(",")[1:]
    vals = [float(x) for x in parts]
    if len(vals) != n_features:
        raise ValueError("jumlah fitur tidak sesuai")
    return vals


def simulate_values(sim_df, features):
    row = sim_df.sample(1).iloc[0]
    vals = {f: float(row[f]) for f in features}
    return [vals[f] for f in features]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--cam", help="alamat ESP32-CAM, mis. http://192.168.1.50")
    ap.add_argument("--simulate", action="store_true")
    args = ap.parse_args()

    bundle = load_model()
    features = bundle["features"]
    print(f"Model: {bundle.get('arch', 'fused')}")
    os.makedirs("data", exist_ok=True)
    new_file = not os.path.exists(LOG_PATH) or os.path.getsize(LOG_PATH) == 0

    ser = None
    sim_df = None
    cam = None
    if args.simulate:
        sim_df = pd.read_csv("data/dataset.csv")
        print("Mode SIMULASI: sampel diambil dari data/dataset.csv")
    else:
        if not args.port:
            raise SystemExit("Isi --port (mis. COM5) atau pakai --simulate")
        if not args.cam:
            raise SystemExit("Isi --cam http://IP_KAMERA (alamat ESP32-CAM)")
        cam = camera.CameraFeatures(args.cam).start()
        import serial

        ser = serial.serial_for_url(args.port, baudrate=args.baud, timeout=2)
        time.sleep(2)
        ser.reset_input_buffer()
        print(f"Terhubung ke {args.port}. Menunggu data (sekitar 5 detik)...")

    edge_label = None  # label dari model edge di ESP32 (baris "EDGE,n")
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp"] + features + ["label", "confidence", "stage", "edge"])
            f.flush()  # header langsung tersimpan, tidak menunggu data pertama
        print("Berjalan... (Ctrl+C untuk berhenti)")
        try:
            while True:
                if args.simulate:
                    values = simulate_values(sim_df, features)
                    time.sleep(1)
                else:
                    line = ser.readline().decode(errors="ignore").strip()
                    if line.startswith("#"):
                        print(line)
                        continue
                    if line.startswith("EDGE,"):
                        try:
                            edge_label = int(line.split(",")[1])
                        except (ValueError, IndexError):
                            edge_label = None
                        continue
                    if not line.startswith("DATA,"):
                        continue
                    try:
                        values = parse_line(line, IR_COUNT)
                    except ValueError:
                        continue
                    cf = cam.features()
                    if cf is None:
                        print("Kamera belum siap/putus:", cam.last_error or "mengumpulkan foto...", "(tidak ada label, output ESP32 mati sendiri)")
                        continue
                    values = values + cf

                res = predict_one(bundle, dict(zip(features, values)))
                label, idx, conf = res["label"], res["index"], res["confidence"]
                if ser:
                    ser.write(f"LABEL:{idx}\n".encode())
                w.writerow(
                    [datetime.now().isoformat(timespec="seconds")] + values + [label, round(conf, 4), res["stage_name"], bundle["classes"][edge_label] if edge_label in (0, 1, 2) else ""]
                )
                f.flush()
                print(
                    f"ir={values[0]:.2f} ganti={int(values[1])} "
                    f"kamera occ={values[4]:.2f} gerak={values[5]:.2f} -> {label} ({conf*100:.0f}%) [{res['stage_name']}]" + (f" | edge ESP32: {bundle['classes'][edge_label]}" if edge_label in (0, 1, 2) else "")
                )
        except KeyboardInterrupt:
            print("\nBerhenti.")
    if cam:
        cam.stop()
    if ser:
        ser.close()


if __name__ == "__main__":
    main()
