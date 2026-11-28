# Roadmap Persiapan Solo Technical Carry: BDC SATRIA DATA 2027 & GEMASTIK Penambangan Data 2027

**Periode:** Desember 2026 – Juli 2027 (32 Minggu / 8 Bulan)  
**Alokasi Waktu:** 10–20 jam/minggu (30% teori & dokumentasi, 50% implementasi dari nol, 20% *error analysis* & dokumentasi eksperimen)  
**Peran Target:** *End-to-End Technical Lead* (EDA, *preprocessing*, *feature engineering*, *modeling*, validasi, *ensembling*). Bagian ideasi kebijakan/bisnis, penulisan makalah, dan presentasi didelegasikan ke rekan tim pelengkap.  
**Stack Utama:** Python, `numpy`, `pandas`/`polars`, `scikit-learn`, LightGBM/XGBoost/CatBoost, PyTorch, `timm`, `albumentations`, `transformers`, Optuna  

**Target Utama:**
1. Memahami mekanisme internal ML/DL (manipulasi tensor, *backpropagation*, anti-*leakage*) dan membangun *muscle memory* agar mampu *ngoding* mandiri tanpa AI.
2. Siap tempur sebelum pendaftaran Mei 2027 dan mampu menembus Babak Penyisihan **BDC SATRIA DATA 2027** berbasis validasi lokal (CV) yang solid.
3. Menyelesaikan eksperimen teknis **GEMASTIK Penambangan Data 2027** beserta paket data/grafik (*handoff*) yang siap diolah rekan tim menjadi *technical report* dan *pitch deck*.

---

## Aturan Latihan & Manajemen Compute

### Protokol Belajar (Anti-*Spoonfeeding* & *Muscle Memory*)
- [x] Nonaktifkan **Suggestions in Editor** & **Tab to Jump** di Antigravity IDE selama sesi latihan Fase 1–2.
- [x] Pasang *workspace rule* mentor di `.agents/rules/mentor.md` dengan `trigger: always_on`.
- [x] Setel **Permission Preset** proyek ke **Request Review** dan batasi akses `write_file` agen di **Settings → Projects**.
- [ ] **Aturan 15 Menit:** Baca *traceback* dan dokumentasi resmi minimal 15 menit sebelum bertanya ke mentor AI beserta hipotesis sendiri.
- [ ] **Aturan *Blank-File Rewrite* (Fase 1–2):** Di 4 proyek pertama (Tabular, CIFAR-10, BDC 2026, dan NLP), dilarang menyalin file `train.py` buatan sendiri dari folder sebelumnya—tulis ulang inti `Dataset`, `train_one_epoch()`, dan `evaluate()` dari file kosong.
- [ ] **Ujian Offline Tanpa AI:** Tutup total semua *chatbot* dan panel agen Antigravity selama 90 menit di akhir Minggu 8 dan Minggu 16 (hanya boleh membuka editor dan dokumentasi resmi).
- [ ] Wajib lakukan *code review* bersama mentor AI setelah setiap modul selesai berjalan untuk mengecek *data leakage*, *tensor shape*, dan efisiensi *pipeline*.

### Strategi Google Colab Pro (100 CU/Bulan)
- **Debugging & kode ringan:** Gunakan mesin lokal atau **Kaggle Notebooks** (kuota gratis 30 jam/minggu GPU).
- **Latihan & eksperimen rutin:** Gunakan **Colab L4 (24 GB VRAM)** (~1,71–1,94 CU/jam).
- **Final *5-fold training* / model besar:** Simpan **Colab A100** (~5,4–15 CU/jam) khusus untuk eksekusi akhir.
- **Wajib I/O lokal:** Selalu salin dan ekstrak dataset citra ke `/content/` sebelum *training* (jangan baca ribuan file langsung dari Google Drive).
- **Wajib matikan *runtime*:** Segera *disconnect and delete runtime* setelah *training* selesai agar kuota CU tidak terpotong saat *idle*.

---

## Struktur Repositori Latihan

```text
.
├── .agents/
│   └── rules/
│       └── mentor.md
├── ROADMAP.md
├── LEARNING_LOG.md
├── 01-tabular-eda-cv/
├── 02-numpy-backprop/
├── 03-pytorch-loop/
├── 04-cv-bdc2026/
├── 05-nlp-multimodal/
├── 06-kaggle-solo/
├── 07-ensemble-team/
├── 08-starter-kit/
└── 09-competition-exec/
```

---

## Ringkasan Fase (Diselaraskan dengan Pola Jadwal 2026)

| Fase | Periode | Fokus Utama | Output & Tonggak Utama |
| :--- | :--- | :--- | :--- |
| **Fase 1** | Des 2026 – Jan 2027 | EDA, Tabular Anti-*Leakage*, Backprop NumPy, & PyTorch Loop | `01-tabular-eda-cv`, `02-numpy-backprop`, `03-pytorch-loop` + **Lulus Ujian Offline #1** |
| **Fase 2** | Feb – Mar 2027 | *Computer Vision*, NLP, & Multimodal (*Blank-File Rewrite*) | Replikasi BDC 2026 (tolok ukur OOF 5-Fold Macro F1: `0.9901`), proyek multimodal + **Lulus Ujian Offline #2** |
| **Fase 3** | Apr – Mei 2027 | Simulasi Kaggle Solo, *Error Analysis*, *Ensembling*, & Kunci Tim | 2 Kaggle solo selesai, *ensemble* tervalidasi, tim 3 orang terkunci untuk **pendaftaran Mei 2027** |
| **Fase 4** | Jun – Jul 2027 | *Starter Kit*, 2× Simulasi 5 Jam (Jun), & Eksekusi BDC/GEMASTIK (Jul) | *Starter kit* siap sebelum 1 Juli, eksekusi penyisihan BDC, & *handoff* eksperimen makalah GEMASTIK |

---

## Fase 1: Fondasi Data, Mekanisme Internal, & PyTorch dari Nol (Minggu 1–8)

### Minggu 1–3: EDA Mandiri, Data Tabular, & Validasi Anti-*Leakage* (`01-tabular-eda-cv/`)
- [ ] Bangun skrip EDA cepat mandiri: cek *missing values*, distribusi kelas (*imbalance*), duplikat, *outlier*, dan korelasi fitur.
- [ ] Pelajari dan implementasikan `scikit-learn` `Pipeline` dan `ColumnTransformer`.
- [ ] Implementasikan pembagian *Stratified K-Fold* dan *Group K-Fold* dari nol.
- [ ] Pastikan seluruh *preprocessing* (*imputation*, *scaling*, *encoding*) hanya di-`fit` pada *train fold* dan di-`transform` ke *validation fold*.
- [ ] Bangun *baseline* dan bandingkan performa **LightGBM**, **XGBoost**, dan **CatBoost** dengan metrik validasi OOF (*Out-of-Fold*).
- [ ] Implementasikan *hyperparameter tuning* berbasis CV menggunakan **Optuna**.
- [ ] Lakukan *code review* anti-*leakage* pada seluruh *pipeline* bersama mentor AI.

### Akhir Minggu 3 – Awal Minggu 4 (3–5 Hari): Buka Kotak Hitam (`02-numpy-backprop/`)
- [ ] Latih manipulasi dimensi *array* dan *tensor* (`numpy` & `torch.Tensor`): *broadcasting*, `reshape`, `view`, `permute`, *slicing*, dan *advanced indexing*.
- [ ] Bangun **MLP 2-layer** dari nol hanya memakai **NumPy** (*forward pass*, fungsi aktivasi, perhitungan *loss*, *backpropagation* gradien manual, dan *update* bobot *gradient descent*).
- [ ] Uji MLP NumPy pada dataset kecil (XOR atau MNIST mini) hingga *loss* turun konsisten dan akurasi konvergen.

### Minggu 4–8: Menulis *Training Loop* PyTorch Sendiri (`03-pytorch-loop/`)
- [ ] Buat kelas `Dataset` kustom (`__len__`, `__getitem__`) dan konfigurasi `DataLoader` (`batch_size`, `shuffle`, `num_workers`, `pin_memory`).
- [ ] Tulis fungsi `train_one_epoch()` dari file kosong tanpa AI (`model.train()`, `optimizer.zero_grad()`, *forward pass*, perhitungan *loss*, `loss.backward()`, `optimizer.step()`).
- [ ] Tulis fungsi `evaluate()` dari file kosong (`model.eval()`, `torch.no_grad()`, akumulasi prediksi & perhitungan metrik).
- [ ] Uji *training loop* buatan sendiri pada dataset klasifikasi citra dasar (misalnya CIFAR-10) hingga berjalan stabil tanpa *error*.
- [ ] Tambahkan *Automatic Mixed Precision* (`torch.amp.autocast` dan `GradScaler`).
- [ ] Tambahkan *learning rate scheduler* (`CosineAnnealingLR`), *gradient clipping*, dan *early stopping*.
- [ ] Implementasikan *checkpointing* untuk menyimpan bobot model terbaik berdasarkan skor metrik validasi (bukan semata *validation loss*).
- [ ] **Ujian Offline Tanpa AI #1 (Akhir Minggu 8):** Matikan seluruh AI selama **90 menit**, lalu tulis satu skrip klasifikasi lengkap (muat data → *CV split* → *training/eval loop* → skor metrik) hanya dengan editor dan dokumentasi resmi. Catat bagian yang macet di `LEARNING_LOG.md` untuk diperbaiki.

---

## Fase 2: Penguasaan Domain Utama BDC (Minggu 9–16)

### Minggu 9–12: *Computer Vision* Modern & Replikasi BDC 2026 (`04-cv-bdc2026/`)
- [ ] **Blank-File Rewrite:** Tulis ulang `Dataset`, `train_one_epoch()`, dan `evaluate()` dari file kosong tanpa menyalin dari `03-pytorch-loop/`.
- [ ] Pelajari *fine-tuning* arsitektur modern lewat `timm` (ConvNeXt, Swin Transformer, EVA-02, DINOv2/v3).
- [ ] Bangun *pipeline* augmentasi citra dengan `albumentations`.
- [ ] Eksperimen perbandingan *frozen backbone* vs *full fine-tuning* dengan *differential learning rate*.
- [ ] Implementasikan *weighted cross-entropy*, *label smoothing*, MixUp/CutMix, dan *Test-Time Augmentation* (TTA).
- [ ] Unduh dataset penyisihan **BDC 2026** (26.527 citra latih, 1.458 citra uji; kelas `0_Recyclable`, `1_Electronic`, `2_Organic`) dan susun skema *Stratified 5-Fold CV*.
- [ ] Latih model dengan metrik **Macro F1** (patuhi aturan: hanya menggunakan piksel citra resmi tanpa metadata/label eksternal) dan evaluasi skor OOF terhadap tolok ukur referensi publik (`0.9901`).

### Minggu 13–16: NLP & Multimodal (`05-nlp-multimodal/`)
- [ ] **Blank-File Rewrite:** Tulis ulang inti *training loop* PyTorch dari file kosong khusus untuk input teks (`input_ids`, `attention_mask`) tanpa `Trainer` bawaan di awal.
- [ ] Latih *fine-tuning* model bahasa (`DeBERTa-v3` atau `IndoBERT`) menggunakan `transformers`.
- [ ] Bangun 1 proyek mini **multimodal** yang menggabungkan *embedding* gambar + teks atau tabular dalam satu arsitektur *late fusion* / *concatenation head*.
- [ ] **Ujian Offline Tanpa AI #2 (Akhir Minggu 16):** Matikan seluruh AI selama **90 menit**, lalu bangun *pipeline fine-tuning* + *CV split* + evaluasi metrik dari file kosong hanya dengan dokumentasi resmi.

---

## Fase 3: Taktik Solo *Leaderboard*, *Ensembling*, & Kunci Tim (Minggu 17–24)

### Minggu 17–20: Simulasi Kaggle Solo & *Error Analysis* (`06-kaggle-solo/`)
- [ ] Ikuti dan selesaikan 1 kompetisi Kaggle aktif bertema **tabular** secara mandiri (fokus *feature engineering* iteratif dan validasi ketat).
- [ ] Ikuti dan selesaikan 1 kompetisi Kaggle aktif bertema **CV atau NLP** secara mandiri.
- [ ] Lakukan ***error analysis*** sistematis dari prediksi OOF: inspeksi 20–50 sampel dengan *loss* tertinggi, buat *confusion matrix*, dan catat pola kesalahan yang diperbaiki secara teknis.
- [ ] Mulai rekrutmen 2 rekan tim pelengkap (akhir April) yang kuat di **riset ide, penulisan makalah ilmiah, visualisasi, dan presentasi** dengan menunjukkan portofolio latihan Fase 1–2.

### Minggu 21–24: *Ensembling*, *Post-Processing*, & Pendaftaran Mei (`07-ensemble-team/`)
- [ ] Implementasikan *post-processing* (seperti *threshold tuning* atau optimasi bobot probabilitas untuk memaksimalkan Macro F1).
- [ ] Implementasikan ***ensembling*** (*weighted blending* dan *stacking*) dari model lintas keluarga arsitektur (misalnya CNN + ViT, atau LightGBM + CatBoost + Neural Net) dan verifikasi kenaikan skor OOF.
- [ ] Latih penyusunan tabel ***ablation study***: catat dampak numerik tiap perubahan (*baseline* → +augmentasi → +*feature engineering* → +*ensemble*) dalam format siap pakai untuk makalah.
- [ ] **Kunci tim beranggotakan 3 orang** dan selesaikan pendaftaran **SATRIA DATA 2027** (mengacu pola pembukaan pendaftaran bulan Mei).
- [ ] Kunci topik riset dan kumpulkan dataset awal untuk penyisihan **GEMASTIK Penambangan Data 2027** bersama rekan penulis makalah.

---

## Fase 4: *Starter Kit*, Simulasi 5 Jam, & Eksekusi Penyisihan (Minggu 25–32)

### Minggu 25–28 (Juni 2027): *Starter Kit* Modular & Simulasi 5 Jam Solo (`08-starter-kit/`)
- [ ] Refactor skrip terbaik Fase 1–3 menjadi *starter kit* modular pribadi (`config.yaml`, `eda.py`, `dataset.py`, `model.py`, `train.py`, `infer.py`) *(aturan Blank-File Rewrite dicabut di fase ini)*.
- [ ] Integrasikan *experiment tracking* otomatis (**Weights & Biases** atau **MLflow**) plus skrip ekspor otomatis grafik evaluasi (*learning curve*, *confusion matrix*, *feature importance*).
- [ ] Jalankan **Simulasi Solo #1 (5 jam penuh)** pada dataset baru: EDA → *baseline* CV → 2–3 iterasi perbaikan → *submission* (latihan langsung untuk babak final GEMASTIK).
- [ ] Evaluasi langkah paling lambat, perbaiki *starter kit*, lalu jalankan **Simulasi Solo #2 (5 jam penuh)** hingga mampu menghasilkan *baseline* tervalidasi dalam waktu singkat.
- [ ] Siapkan kuota Colab Pro dan pastikan seluruh *starter kit* teruji sebelum awal Juli.

### Minggu 29–32 (Juli 2027): Eksekusi Penyisihan BDC & *Handoff* GEMASTIK (`09-competition-exec/`)
- [ ] Eksekusi Babak Penyisihan **BDC SATRIA DATA 2027** (mengacu pola pengerjaan soal 1–30 Juli pada edisi 2026) secara disiplin berbasis skor OOF CV.
- [ ] Selesaikan eksperimen teknis **GEMASTIK Penambangan Data 2027** dan serahkan paket *handoff* lengkap (tabel perbandingan *baseline* vs metode usulan, tabel *ablation study*, grafik EDA, dan ringkasan metrik) ke rekan tim agar *technical report* dan *slide* tuntas sebelum tenggat unggah penyisihan.