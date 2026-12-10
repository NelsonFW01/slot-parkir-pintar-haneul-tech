"""
collect_data.py - Ambil dataset REAL dari sensor via Serial dan simpan ke CSV berlabel.

Jalankan sekali per kelas (tutup Serial Monitor Arduino IDE dulu):
    python collect_data.py --port COM5 --cam http://192.168.1.50 --label Kosong --n 60
    python collect_data.py --port COM5 --cam http://192.168.1.50 --label Manuver --n 60
    python collect_data.py --port COM5 --cam http://192.168.1.50 --label Terisi --n 60

Sebelumnya jalankan sekali: python calibrate.py --cam http://192.168.1.50 (slot kosong).

Linux/Mac: --port /dev/ttyUSB0

Catatan:
- Tiap kali port dibuka, ESP32 reset dan butuh sekitar 5 detik untuk mengisi jendela data pertama.
  Mulai lakukan skenario SEGERA setelah script dijalankan. Script membuang 3 baris pertama
  (--skip 3), karena jendelanya masih bercampur dengan saat kamu belum mulai.
- Firmware mengirim 1 baris per detik (jendela 5 detik yang bergeser). Script ini hanya menyimpan
  tiap baris ke-5 (--step 5), supaya jendela yang disimpan tidak saling tumpang tindih.
  --n 60 berarti 60 jendela, sekitar 5 menit per kelas.
"""
import argparse
import csv
import os
from datetime import datetime
import time

import serial

import camera

FEATURES = ["ir_ratio", "ir_changes", "ir_longest", "ir_since_change", "cam_occ", "cam_motion", "cam_motion_max"]
IR_COUNT = 4  # 4 fitur pertama datang dari ESP32 lewat Serial, 3 sisanya dari kamera
CLASSES = ["Kosong", "Manuver", "Terisi"]

HINTS = {
    "Kosong": [
        "Slot parkir KOSONG: tidak ada mobil/benda di slot.",
        "Jangan ada benda, tangan, atau bayangan di depan sensor IR dan di area pandang kamera.",
        "Tangan dan badan jangan berada di dekat sensor IR.",
    ],
    "Manuver": [
        "Geser mobil mainan/benda MASUK dan KELUAR slot terus-menerus dengan tangan (maju-mundur pelan).",
        "Lewatkan mobil di depan sensor IR dan kamera berulang kali (masuk, keluar, geser), tanpa berhenti lama.",
        "Variasikan kecepatan dan arah (lurus, sedikit miring).",
    ],
    "Terisi": [
        "Parkirkan mobil mainan/benda DIAM di slot, dekat sensor IR (sekitar 3-8 cm) sampai IR mendeteksi terus. Setelah parkir, jauhkan tangan dari area kamera.",
        "Setelah parkir, singkirkan tangan dari area slot supaya tidak ada gerakan.",
        "Variasikan posisi parkir sedikit (lurus, agak miring) atau ganti benda tiap beberapa menit.",
    ],
}


def parse_features(line):
    parts = line.split(",")[1:]
    vals = [float(x) for x in parts]
    if len(vals) != IR_COUNT:
        raise ValueError("jumlah fitur tidak sesuai")
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--cam", required=True, help="alamat ESP32-CAM, mis. http://192.168.1.50")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--label", required=True, choices=CLASSES)
    ap.add_argument("--n", type=int, default=60, help="jumlah jendela (baris) yang disimpan")
    ap.add_argument("--step", type=int, default=5, help="simpan tiap baris ke-N (5 = tanpa tumpang tindih)")
    ap.add_argument("--skip", type=int, default=3, help="buang N baris pertama (jendela awal masih bercampur)")
    ap.add_argument("--out", default="data/dataset.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)

    print(f"=== Skenario kelas '{args.label}' ===")
    for h in HINTS[args.label]:
        print("  -", h)
    print()

    cam = camera.CameraFeatures(args.cam, save_latest=False).start()
    ser = serial.serial_for_url(args.port, baudrate=args.baud, timeout=2)
    time.sleep(2)  # ESP32 reset saat port dibuka
    ser.reset_input_buffer()
    print("Menunggu ESP32 (sekitar 5 detik untuk mengisi jendela data)... Ctrl+C untuk berhenti.")

    seen = 0
    collected = 0
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp"] + FEATURES + ["label"])
        try:
            while collected < args.n:
                raw = ser.readline().decode(errors="ignore").strip()
                if not raw:
                    continue
                if raw.startswith("#"):
                    print(raw)
                    continue
                if not raw.startswith("DATA,"):
                    continue
                try:
                    vals = parse_features(raw)
                except ValueError:
                    continue
                cf = cam.features()
                if cf is None:
                    print("Kamera belum siap/putus:", cam.last_error or "mengumpulkan foto...")
                    continue
                vals = vals + cf
                seen += 1
                if seen <= args.skip:
                    continue
                if (seen - args.skip - 1) % args.step != 0:
                    continue
                w.writerow([datetime.now().isoformat(timespec="seconds")] + vals + [args.label])
                f.flush()
                collected += 1
                print(
                    f"[{collected}/{args.n}] ir={vals[0]:.2f} ganti={int(vals[1])} "
                    f"terlama={vals[2]:.2f} sejak_ganti={vals[3]:.2f} | kamera: occ={vals[4]:.2f} gerak={vals[5]:.2f}"
                )
        except KeyboardInterrupt:
            print("\nDihentikan manual.")
    ser.close()
    cam.stop()
    print(f"Selesai. Tersimpan di {args.out}")


if __name__ == "__main__":
    main()
