---

## Daftar Bacaan: Dokumentasi Resmi & Paper Kunci

### Cara Memakai Daftar Bacaan Ini
- **Dokumentasi resmi = dibaca sebelum dan saat *ngoding*** (pengganti kode instan AI saat mentok di API atau *error*).
- **Paper = dibaca setelah kamu pernah menjalankan *baseline*-nya.** Fokus dulu pada bagian *Abstract*, *Introduction*, *Method/Architecture*, dan *Ablation Study*—tidak perlu memaksa membaca semua bukti matematis di bacaan pertama.
- **Bonus untuk GEMASTIK:** *Paper* di bawah ini juga bisa langsung kamu jadikan bahan pustaka dan rujukan desain *ablation study* untuk *technical report*.

---

### Fase 1 (Minggu 1–3): EDA, Tabular, & Validasi Anti-*Leakage*
**Dokumentasi Wajib:**
- [Scikit-learn: Common Pitfalls & Data Leakage](https://scikit-learn.org/stable/common_pitfalls.html) — wajib dibaca penuh sebelum menyentuh *preprocessing*.
- [Scikit-learn: Cross-Validation & Grouped Splits](https://scikit-learn.org/stable/modules/cross_validation.html) — perbedaan `StratifiedKFold`, `GroupKFold`, dan `StratifiedGroupKFold`.
- [LightGBM Documentation](https://lightgbm.readthedocs.io/) | [XGBoost Documentation](https://xgboost.readthedocs.io/) | [Optuna Documentation](https://optuna.readthedocs.io/en/stable/)

**Paper Kunci:**
- **Validasi & Seleksi Model:** Sebastian Raschka (2018), [*Model Evaluation, Model Selection, and Algorithm Selection in Machine Learning*](https://arxiv.org/abs/1811.12808) — rujukan paling jelas soal bias-variance CV dan alasan validasi lokal bisa menipu.
- **Kenapa GBDT Unggul di Tabular:** Grinsztajn, Oyallon, & Varoquaux (2022), [*Why do tree-based models still outperform deep learning on tabular data?*](https://arxiv.org/abs/2207.08815)
- **Trio GBDT:**
  - Chen & Guestrin (2016), [*XGBoost: A Scalable Tree Boosting System*](https://arxiv.org/abs/1603.02754)
  - Ke et al. (2017), [*LightGBM: A Highly Efficient Gradient Boosting Decision Tree*](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)
  - Prokhorenkova et al. (2017), [*CatBoost: unbiased boosting with categorical features*](https://arxiv.org/abs/1706.09516) — penting untuk memahami *target leakage* pada fitur kategorikal.

---

### Fase 1 (Akhir Minggu 3 – Minggu 8): NumPy Backprop & PyTorch Loop
**Dokumentasi & Panduan Wajib:**
- [NumPy: Broadcasting Rules](https://numpy.org/doc/stable/user/basics.broadcasting.html) — kunci menghindari *bug* dimensi *array/tensor*.
- [PyTorch Tutorials: Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [PyTorch Tutorials: Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html)
- [PyTorch Docs: Autograd Mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html) — pahami beda `model.eval()` vs `torch.no_grad()` dan kenapa gradien terakumulasi tanpa `zero_grad()`.
- [PyTorch Docs: Automatic Mixed Precision (`torch.amp`)](https://docs.pytorch.org/docs/stable/amp.html)

**Bacaan Fondasi Praktis:**
- Andrej Karpathy (2019), [*A Recipe for Training Neural Networks*](http://karpathy.github.io/2019/04/25/recipe/) — bacaan wajib sebelum menulis *training loop*; membahas disiplin *debugging* seperti *overfit one batch* dan memverifikasi *loss* awal.

---

### Fase 2 (Minggu 9–12): *Computer Vision* Modern & BDC 2026
**Dokumentasi Wajib:**
- [`timm` (PyTorch Image Models) Documentation](https://huggingface.co/docs/timm/index)
- [Albumentations Documentation](https://albumentations.ai/docs/)

**Paper Kunci:**
- **Resep Training CV:** He et al. (2019), [*Bag of Tricks for Image Classification with Convolutional Neural Networks*](https://arxiv.org/abs/1812.01187) — menjelaskan dampak praktis *warmup*, *cosine decay*, *label smoothing*, dan augmentasi.
- **Arsitektur Backbone Kompetisi:**
  - Liu et al. (2022), [*A ConvNet for the 2020s* (ConvNeXt)](https://arxiv.org/abs/2201.03545) — contoh struktur *ablation study* yang sangat rapi untuk ditiru di GEMASTIK.
  - Liu et al. (2021), [*Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*](https://arxiv.org/abs/2103.14030)
  - Fang et al. (2023), [*EVA-02: A Visual Representation for Neon Genesis*](https://arxiv.org/abs/2303.11331)
  - Oquab et al. (2023), [*DINOv2: Learning Robust Visual Features without Supervision*](https://arxiv.org/abs/2304.07193) & Siméoni et al. (2025), [*DINOv3*](https://arxiv.org/abs/2508.10104) — memahami mengapa fitur *self-supervised* sangat kuat untuk *transfer learning* dan *linear probing*.
- **Regularisasi & Augmentasi:**
  - Zhang et al. (2017), [*mixup: Beyond Empirical Risk Minimization*](https://arxiv.org/abs/1710.09412)
  - Yun et al. (2019), [*CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features*](https://arxiv.org/abs/1905.04899)

---

### Fase 2 (Minggu 13–16): NLP & Multimodal
**Dokumentasi Wajib:**
- [Hugging Face Transformers: Fine-tuning Guide](https://huggingface.co/docs/transformers/training) — fokus pada bagian *Train in native PyTorch* agar tetap melatih *training loop* buatan sendiri.

**Paper Kunci:**
- Vaswani et al. (2017), [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) — cukup kuasai bagian 3 (*Scaled Dot-Product Attention* dan *Multi-Head Attention*) terlebih dulu.
- He, Gao, & Chen (2021), [*DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing*](https://arxiv.org/abs/2111.09543)
- Wilie et al. (2020), [*IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding* (IndoBERT)](https://arxiv.org/abs/2009.05387)
- Baltrušaitis, Ahuja, & Morency (2017), [*Multimodal Machine Learning: A Survey and Taxonomy*](https://arxiv.org/abs/1705.09406) — peta lengkap konsep *early fusion*, *late fusion*, dan representasi gabungan.

---

### Fase 3–4 (Minggu 17–32): Optimasi Metrik, *Ensembling*, & *Experiment Tracking*
**Dokumentasi Wajib:**
- [MLflow Documentation](https://mlflow.org/docs/latest/) — untuk pencatatan metrik, parameter, dan artefak eksperimen secara otomatis di `08-starter-kit/`.

**Paper Kunci:**
- Lipton, Elkan, & Naryanaswamy (2014), [*Optimal Thresholding of Classifiers to Maximize F1 Measure*](https://pubmed.ncbi.nlm.nih.gov/26023687/) — landasan matematis kenapa *threshold* standar `0.5` sering suboptimal untuk metrik F1 / Macro F1.