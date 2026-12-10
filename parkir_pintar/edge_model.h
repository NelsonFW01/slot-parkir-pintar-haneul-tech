// File ini DIBUAT OTOMATIS oleh train_model.py. Jangan diedit. Latih ulang untuk memperbarui.
// Model: DecisionTree dari data Anda, dijalankan langsung di ESP32 (edge inference).
// Fitur x[]: x[0]=ir_ratio, x[1]=ir_changes, x[2]=ir_longest, x[3]=ir_since_change
// Kelas: 0=Kosong, 1=Manuver, 2=Terisi
#pragma once
#define EDGE_MODEL_READY 1
static inline int edge_predict(const float* x) {
  if (x[0] <= 0.039999999f) {  // ir_ratio
    return 0;  // Kosong
  } else {
    if (x[0] <= 0.92500001f) {  // ir_ratio
      return 1;  // Manuver
    } else {
      return 2;  // Terisi
    }
  }
}
