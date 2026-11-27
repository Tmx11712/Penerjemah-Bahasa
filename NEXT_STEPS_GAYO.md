# Panduan Langkah Selanjutnya — Migrasi ke Bahasa Gayo (Aceh Gayo)

Dokumen ini berisi daftar langkah terurut yang dilakukan setelah korpus paralel **Bahasa Indonesia – Bahasa Gayo** tersedia, menggunakan fondasi prototipe `mT5-small` + Flask yang sudah berjalan di repositori ini.

---

## 1. Format & Kualitas Dataset yang Disiapkan
Simpan korpus paralel dalam satu file CSV (UTF-8) di `gayo/parallel_id_gayo.csv` dengan 2 kolom:

```csv
source_id,target_gay
Selamat pagi, apa kabar?,Selamat soboh, kune keber?
Makanan ini enak sekali.,Pemanganan ni sedep pedi.
```

**Checklist data sebelum training:**
- Target minimal yang layak untuk `mT5-small`: **1.500–3.000 pasang kalimat** (minimal ~60–70% berupa kalimat utuh, bukan hanya daftar kata kamus).
- Sumber yang disarankan: ekstraksi contoh kalimat dari *Kamus Bahasa Gayo–Indonesia* (Balai Bahasa Provinsi Aceh / Kemendikdasmen) + kurasi kalimat percakapan harian yang divalidasi penutur asli Bahasa Gayo.
- Pastikan tidak ada baris kosong, karakter rusak, atau duplikasi pasangan identik.

---

## 2. Sesuaikan Pipeline Data (`prepare_data.py`)
1. Ubah input `prepare_data.py` agar membaca `gayo/parallel_id_gayo.csv` (`source_id`, `target_gay`) menggantikan loader `javanese/`.
2. Ganti prompt prefix:
   - **1 arah (Indonesia → Gayo):** `translate id to gay: `
   - **2 arah (opsional, lebih kuat untuk sidang):** tambahkan juga kebalikannya dengan prefix `translate gay to id: `.
3. Jalankan ulang untuk menghasilkan split `80:10:10` (`data/train.csv`, `data/val.csv`, `data/test.csv`):
   ```powershell
   .venv\Scripts\python.exe prepare_data.py
   ```

---

## 3. Fine-Tuning & Evaluasi Model (`train.py`)
1. Ubah `--output-dir` ke `model/gayonmt-mt5-small` dan sesuaikan kolom target (`target_gay`).
2. Pertimbangkan menaikkan `--max-length 96` (atau `128`) jika rata-rata kalimat Gayo melebihi 64 token.
3. Latih ulang di GPU RTX 4050:
   ```powershell
   .venv\Scripts\python.exe train.py --base-model .hf_cache/mt5-small --output-dir model/gayonmt-mt5-small --epochs 20 --batch-size 8 --grad-accum 2
   ```
4. Simpan hasil di `model/metrics.json` dan tambahkan perbandingan skor **SacreBLEU (Beam Search vs Greedy Search)** sebagai bahan tabel evaluasi Bab 4 skripsi.

---

## 4. Upgrade Fitur Speech-to-Text (`app.py` & `templates/index.html`)
Prototipe saat ini sudah memakai **Web Speech API (`id-ID`)** pada ikon mikrofon. Untuk versi final skripsi yang **offline & bisa diukur akurasinya (WER)**:
1. Pasang `faster-whisper` di `.venv`:
   ```powershell
   uv pip install --python .venv\Scripts\python.exe faster-whisper
   ```
2. Tambah endpoint `POST /api/transcribe` di `app.py` yang menerima rekaman audio (`.webm`/`.wav`) dari browser (`MediaRecorder API`) dan mengembalikan transkrip Bahasa Indonesia.
3. Hubungkan tombol mikrofon di `templates/index.html` ke `/api/transcribe` → otomatis mengisi kotak input → memanggil `/api/translate`.
4. Tambahkan *preload* model `mT5-small` saat `app.py` startup agar inferensi pertama tidak menunggu pemuatan bobot.

> Catatan VRAM (RTX 4050 6 GB): gunakan `faster-whisper` ukuran `small` atau `base` dengan `compute_type="int8"` (atau jalankan di CPU) agar tidak bentrok VRAM dengan `mT5-small`.

---

## 5. Penyesuaian Antarmuka Web & Pengujian
1. **Branding (`templates/index.html`):**
   - Ganti label **JawaNMT → GayoNMT**, arah bahasa **Bahasa Indonesia → Bahasa Gayo**, dan ganti 3 preset sampel uji dengan kalimat Bahasa Indonesia yang relevan dengan domain Gayo.
   - Pastikan `PROMPT_PREFIX` di `app.py` dan `MODEL_DIR` mengarah ke `translate id to gay: ` dan `model/gayonmt-mt5-small`.
2. **Pengujian otomatis (`test_app.py`):**
   - Perbarui assertion prefix & direction (`id -> gay`) dan jalankan `.venv\Scripts\python.exe test_app.py`.
3. **Bahan Dokumentasi Bab 4 Skripsi:**
   - Kurva konvergensi Train vs Validation Loss (sudah otomatis tergambar dari `model/metrics.json`).
   - Tabel perbandingan SacreBLEU & latensi (`ms`) antara **Beam Search (`num_beams=3`)** dan **Greedy Search (`num_beams=1`)**.
   - Pengujian akurasi Speech-to-Text (**Word Error Rate / WER**) pada sampel suara Bahasa Indonesia.
   - Uji fungsional (*black-box testing*) seluruh tombol web dan validasi error API (`/api/translate`, `/api/transcribe`, `/api/metrics`).
