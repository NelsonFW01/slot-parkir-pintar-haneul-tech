"""
camera.py - Ambil foto dari ESP32-CAM lewat WiFi dan ubah jadi 3 fitur untuk model.

Fitur kamera (dihitung dari 10 foto terakhir, sekitar 5 detik, 2 foto per detik):
  cam_occ         = rata-rata porsi piksel yang BERBEDA dari foto slot kosong (referensi)  -> ada kendaraan?
  cam_motion      = rata-rata porsi piksel yang berubah dibanding foto sebelumnya           -> ada gerakan?
  cam_motion_max  = gerakan terbesar dalam jendela tersebut

Cara kerja singkat: foto dikecilkan ke 64x48 abu-abu, kecerahannya diratakan (median) supaya
perubahan cahaya ruangan yang pelan tidak dianggap kendaraan, lalu dibandingkan piksel demi piksel.

Referensi (foto slot kosong) dibuat dengan calibrate.py dan disimpan di data/reference.npy.
"""
import collections
import io
import os
import threading
import time
import urllib.request

import numpy as np
from PIL import Image

REF_PATH = "data/reference.npy"
LATEST_PATH = "data/latest.jpg"
SIZE = (64, 48)
WINDOW = 10          # jumlah foto dalam satu jendela
OCC_THRESHOLD = 0.12   # selisih kecerahan (0..1) yang dianggap "piksel berbeda dari slot kosong"
MOTION_THRESHOLD = 0.08  # selisih antar foto yang dianggap "piksel bergerak"
STALE_AFTER_S = 6.0  # jika foto terakhir lebih tua dari ini, kamera dianggap putus

CAM_FEATURES = ["cam_occ", "cam_motion", "cam_motion_max"]


def fetch_jpeg(base_url, timeout=5.0):
    url = base_url.rstrip("/") + "/capture"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        data = r.read()
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("respons bukan JPEG")
    return data


def to_array(jpeg_bytes):
    """JPEG -> array 48x64 float (0..1) dengan kecerahan diratakan ke median."""
    img = Image.open(io.BytesIO(jpeg_bytes)).convert("L").resize(SIZE, Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    return a - np.median(a)


def save_reference(frames, path=REF_PATH):
    ref = np.median(np.stack(frames), axis=0)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.save(path, ref)
    return ref


def load_reference(path=REF_PATH):
    if not os.path.exists(path):
        raise SystemExit(
            f"{path} belum ada. Kosongkan slot, lalu jalankan: python calibrate.py --cam http://IP_KAMERA"
        )
    return np.load(path)


class CameraFeatures:
    """Thread latar belakang yang mengambil foto tiap `period` detik dan menjaga 10 foto terakhir."""

    def __init__(self, base_url, ref_path=REF_PATH, period=0.5, save_latest=True):
        self.url = base_url
        self.ref = load_reference(ref_path)
        self.period = period
        self.save_latest = save_latest
        self.buf = collections.deque(maxlen=WINDOW)   # isi: (occ, motion)
        self.prev = None
        self.last_ok = 0.0
        self.last_error = ""
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.time()
            try:
                jpg = fetch_jpeg(self.url)
                a = to_array(jpg)
                occ = float((np.abs(a - self.ref) > OCC_THRESHOLD).mean())
                motion = 0.0 if self.prev is None else float((np.abs(a - self.prev) > MOTION_THRESHOLD).mean())
                self.prev = a
                self.buf.append((occ, motion))
                self.last_ok = time.time()
                self.last_error = ""
                if self.save_latest:
                    os.makedirs(os.path.dirname(LATEST_PATH) or ".", exist_ok=True)
                    tmp = LATEST_PATH + ".tmp"
                    with open(tmp, "wb") as f:
                        f.write(jpg)
                    os.replace(tmp, LATEST_PATH)
            except Exception as e:  # jaringan putus, kamera reset, dll
                self.last_error = str(e)
            self._stop.wait(max(0.0, self.period - (time.time() - t0)))

    def features(self):
        """Return [cam_occ, cam_motion, cam_motion_max] atau None jika kamera belum siap/putus."""
        if len(self.buf) < WINDOW or (time.time() - self.last_ok) > STALE_AFTER_S:
            return None
        occ = [o for o, _ in self.buf]
        mot = [m for _, m in self.buf]
        return [float(np.mean(occ)), float(np.mean(mot)), float(np.max(mot))]
