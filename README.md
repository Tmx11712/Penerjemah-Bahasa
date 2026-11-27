# JawaNMT (Prototipe)

Prototipe penerjemah Neural Machine Translation (NMT) **Bahasa Indonesia → Bahasa Jawa** menggunakan `google/mt5-small`, `Adafactor`, decoding **Beam Search**, evaluasi **SacreBLEU**, serta antarmuka web **Flask 3.0 + Tailwind CSS** dengan pratinjau input suara (Speech-to-Text).

## Struktur Proyek
- `javanese/` — dataset NusaX Bahasa Jawa (`train.csv`, `valid.csv`, `test.csv`).
- `prepare_data.py` — menggabungkan `javanese/` dengan pasangan Bahasa Indonesia berdasarkan `id` NusaX, membersihkan data, menambahkan prefix `translate id to jv: `, dan membagi `80:10:10` ke `data/`.
- `train.py` — fine-tuning `google/mt5-small` (SentencePiece, `max_length=64`, Adafactor LR `1e-3`, gradient clipping `1.0`) + evaluasi SacreBLEU dengan Beam Search (`num_beams=3`, `repetition_penalty=1.3`, `no_repeat_ngram_size=2`).
- `app.py` & `templates/index.html` — Web Studio & REST API (`POST /api/translate`, `GET /api/metrics`).
- `test_app.py` — self-check data pipeline dan validasi API.

## Cara Menjalankan
```powershell
uv venv .venv --python 3.10
.venv\Scripts\activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt

python prepare_data.py
python train.py --epochs 20
python app.py
```
Buka `http://127.0.0.1:5000` di browser.
