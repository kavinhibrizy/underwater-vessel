# Ringkasan Hasil Machine Learning & Rencana Improvement

Dokumen ini merangkum seluruh hasil eksperimen, arsitektur model, validasi, dan daftar perbaikan lanjutan dari [underwater_vessel_solution.ipynb](file:///c:/Users/KAVIN/Downloads/Underwater%20Zindi/underwater_vessel_solution.ipynb).

---

## 1. Artefak Utama di Workspace

| File | Peran | Status |
|---|---|---|
| [underwater_vessel_solution.ipynb](file:///c:/Users/KAVIN/Downloads/Underwater%20Zindi/underwater_vessel_solution.ipynb) | Notebook utama end-to-end (26 cell, 16 code cell) | Selesai dijalankan, 0 error |
| [submission_candidate.csv](file:///c:/Users/KAVIN/Downloads/Underwater%20Zindi/submission_candidate.csv) | Output prediksi ensemble (1.500 baris, finite `[0, 1]`) | Siap di-submit |
| [submission.csv](file:///c:/Users/KAVIN/Downloads/Underwater%20Zindi/submission.csv) | Output starter konstan (`0.1 / 0.5`) | Tidak disentuh |
| [vtuad_1min_bands.npz](file:///c:/Users/KAVIN/Downloads/Underwater%20Zindi/vtuad_1min_bands.npz) & [vtuad_1min_meta.csv](file:///c:/Users/KAVIN/Downloads/Underwater%20Zindi/vtuad_1min_meta.csv) | Cache 26 klip VTUAD (`CC BY 4.0`) hasil konversi `minute_band_power` | Tersimpan rapi |

---

## 2. Audit Data & Keputusan Teknis Utama

### A. Data Real South Africa (`South_African_Real_Acoustics`)
- Total data yang diaudit dari 10 file Parquet: **1.715.779 baris** (sesuai `README.md`).
- Anomali yang ditemukan dan ditangani di `clean_sa_dataframe`:
  - `01_Richards_Bay.parquet`: `8.684` baris `file_kind == "MinRes_ERROR"` (termasuk `654` baris sentinel negatif `-156.5 dB` flat), timestamp tidak terurut (`mono_sorted=False`), `27.415` baris `dur != 60`.
  - `04_Bird_Island.parquet`: `27` baris spike ekstrem `> 160 dB` (hingga `174.2 dB`).
  - `05_St_Croix_Island.parquet`: timestamp tidak terurut.
  - `03_Cape_Recife.parquet` & `06_Riy_Banks.parquet`: duty-cycled (`13` menit aktif per jam).
  - Perbedaan baseline antar-recorder mencapai **~30 dB** (`Sea Point` median 100 Hz = `64.4 dB` vs `St Croix` = `95.4 dB`), sehingga model wajib **calibration-invariant**.
- Hasil ekstraksi bersih: **17.885 window 15-menit** dari 10 stasiun & 12 recorder (`26.8 MB` RAM).

### B. Data Uji (`Test.csv`)
- Ukuran: **1.500 window × 376 kolom** (`15 menit × 25 band`, kuantisasi `0.1 dB`, rentang `[29.3, 152.9] dB`).
- Missing values (`18.350` sel / `3.26%`): seluruhnya terjadi per menit penuh (`734` menit hilang, paling banyak di `m01=624` dan `m15=100`).
- Karakteristik temporal: median rentang broadband `12.5 dB`, rentang band tengah/tinggi (`316–7943 Hz`) `17.7 dB`, `diff1_rms = 3.84 dB/menit`, `smoothness = 0.84`.

### C. Sumber Data Eksternal
- **HearMyShip (`hearmyship.fer.hr`):** Tidak dipakai karena footer berstatus `All rights reserved` dan datanya hanya berupa source level 20 detik (`@ 1m`), tidak kompatibel dengan lintasan multi-menit hidrofon.
- **VTUAD v1.3.2 (`zenodo.org/record/23037895`, `CC BY 4.0`):** Dipakai `26` klip lintas `11` kelas kapal (`25` `hull_id` unik, `32 kHz`), dengan pemangkasan ekor `wrap_around` menggunakan `span_sec`.

---

## 3. Desain Validasi & Campuran Sintetis (Anti-Leakage)

- **5-Fold Disjoint `(site, recorder) × VTUAD hull_id`:** Tidak ada stasiun, hardware recorder, periode waktu, maupun kapal (`hull_id`) yang bocor antara train dan validation:
  - **Fold 0:** `1 Richards Bay`
  - **Fold 1:** `4 Bird Island`, `5 St Croix Island`
  - **Fold 2:** `7 St_Francis`
  - **Fold 3:** `2 Durban`, `3 Cape_Recife`, `6 Riy_Banks`
  - **Fold 4:** `9 Fish Hoek`, `10 Sea Point`, `13 Saldhana Bay`
- **Dataset Sintetis (`X_SYNTH`):** `10.000` window (`2.000` per fold), `88.0%` positif (`share ∈ (0.01, 0.995]`), `12.0%` negatif murni (`share = 0.0`).
- **4 Rezim Lintasan Kapal (`build_vessel_trajectory`):**
  1. Blok episodik 1–2 segmen (`35%`)
  2. CPA dengan modulasi stokastik menit-ke-menit (`33%`)
  3. CPA klasik halus (`17%`)
  4. Lintasan lambat/menetap 15 menit (`15%`)
  + Variasi tilt kanal akustik `[-6, +5]` dB/dekade + missingness menyerupai test (`apply_realistic_missingness`).

---

## 4. Hasil Eksperimen & Training

### A. Ablation Fitur & Calibration-Shift Stress Test (`+12 dB`) dengan LightGBM

| Eksperimen | Unshifted RMSE | +12 dB Shifted RMSE | Degradasi Shift | Score (`1 - RMSE`) | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Constant Starter (`0.1 / 0.5`) | `0.47948` | — | — | `0.52052` | `0.50000` |
| Constant OOF Mean | `0.31863` | — | — | `0.68137` | `0.50000` |
| Label-Free Physics (`phys_pb_excess_p14`) | `0.40777` | — | — | `0.59223` | `0.74478` |
| `F1`: Physics + SVD + Lorenz (58 fitur) | `0.19566` | `0.19566` | `0.00000` | `0.80434` | `0.96145` |
| `F1-F4`: All Calibration-Invariant (133 fitur) | `0.17683` | `0.17683` | `0.00000` | `0.82317` | `0.96180` |
| `F1-F4 + Model C` (142 fitur, **Dipilih**) | `0.17872` | `0.17872` | **`0.00000`** | `0.82128` | `0.96189` |
| `F1-F4 + Model C + Raw Abs dB` (150 fitur) | `0.16999` | `0.18423` | `+0.01424` | `0.83001` | `0.97062` |
| Strategy: `SA-Self Only` → VTUAD Val | `0.36530` | — | — | `0.63470` | — |
| Strategy: `Combined (VTUAD + SA-Self)` → VTUAD Val | `0.20909` | — | — | `0.79091` | — |

**Keputusan:** Memakai `142` fitur calibration-invariant + Model C (PCA, IsolationForest, `SimpleKMeans`, PyTorch Autoencoder) karena kebal terhadap perbedaan kalibrasi stasiun (`0.00000` degradasi saat digeser `+12 dB`).

### B. Performa 7 Model & Ensemble (5-Fold Disjoint OOF)

| Model | OOF RMSE | Score (`1 - RMSE`) | MAE | Bias | R² | ROC AUC | Bobot Ensemble |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Nested Simplex Ensemble** | **`0.13212`** | **`0.86788`** | `0.08882` | `-0.01353` | **`0.82805`** | **`0.98102`** | — |
| `Nested Ridge Stacker` | `0.13732` | `0.86268` | `0.09559` | `+0.00104` | `0.81424` | `0.98102` | — |
| `Equal Average (7 models)` | `0.15610` | `0.84390` | `0.10698` | `+0.00013` | `0.75996` | `0.97509` | — |
| **Model E2: `SpecBiGRU`** | **`0.13685`** | **`0.86315`** | **`0.08817`** | `-0.02025` | `0.81552` | `0.97663` | `0.6462` |
| **Model E1: `SpecPhysCNN`** | `0.15659` | `0.84341` | `0.10351` | `-0.01072` | `0.75844` | `0.97656` | `0.1863` |
| **Model A2: `XGBoost`** | `0.17489` | `0.82511` | `0.11964` | `+0.00650` | `0.69870` | `0.96451` | `0.1104` |
| **Model A1: `LightGBM`** | `0.17762` | `0.82238` | `0.11972` | `-0.00059` | `0.68923` | `0.96121` | `0.0346` |
| **Model A3: `HistGBR`** | `0.17854` | `0.82146` | `0.12087` | `-0.00071` | `0.68598` | `0.96002` | `0.0155` |
| **Model B1: `ExtraTrees`** | `0.18536` | `0.81464` | `0.12817` | `+0.01148` | `0.66155` | `0.95324` | `0.0058` |
| **Model B2: `RandomForest`** | `0.18562` | `0.81438` | `0.12893` | `+0.01520` | `0.66059` | `0.95526` | `0.0011` |

### C. Breakdown Performa Ensemble per Fold & Rentang Target

| Fold / Rentang | RMSE | Score (`1 - RMSE`) | MAE | Bias | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Fold 0 (`1 Richards Bay`) | `0.09168` | `0.90832` | `0.06210` | `+0.02038` | `0.99309` |
| Fold 1 (`4 Bird Island`, `5 St Croix Island`) | `0.15973` | `0.84027` | `0.10806` | `-0.07930` | `0.98995` |
| Fold 2 (`7 St_Francis`) | `0.16789` | `0.83211` | `0.12723` | `+0.00592` | `0.93866` |
| Fold 3 (`2 Durban`, `3 Cape_Recife`, `6 Riy_Banks`) | `0.09449` | `0.90551` | `0.06472` | `-0.01554` | `0.99900` |
| Fold 4 (`10 Sea Point`, `13 Saldhana Bay`, `9 Fish Hoek`) | `0.12743` | `0.87257` | `0.08198` | `+0.00091` | `0.98811` |
| Target `0.0 (Negative)` (1.197) | `0.10072` | `0.89928` | `0.05516` | `+0.05516` | — |
| Target `(0.0, 0.25]` (2.068) | `0.11091` | `0.88909` | `0.07433` | `+0.04239` | — |
| Target `(0.25, 0.60]` (2.916) | `0.12990` | `0.87010` | `0.09707` | `-0.00161` | — |
| Target `(0.60, 1.0]` (3.819) | `0.15160` | `0.84840` | `0.10091` | `-0.07443` | — |

### D. Ringkasan Prediksi pada `Test.csv`
- `share_added_vessel` kuantil `[0%, 5%, 10%, 25%, 50%, 75%, 90%, 95%, 100%]`:
  `[0.0045, 0.0355, 0.0537, 0.1161, 0.2883, 0.5287, 0.6765, 0.7328, 0.8806]`
- `score_added_vessel` kuantil:
  `[0.0541, 0.4986, 0.7072, 0.9316, 0.9915, 0.9967, 0.9973, 0.9974, 0.9975]`
- Korelasi prediksi test `share_added_vessel` dengan estimasi fisika `phys_pb_excess_p14`: **`0.6257`** (naik dari `0.3457` sebelum perbaikan smoothness lintasan sintetis).

### E. Perbandingan Local CV vs Public Leaderboard (Zindi)

| Evaluasi | Score (`1 - RMSE`) | RMSE | Keterangan |
|---|---:|---:|---|
| **Local 5-Fold Disjoint OOF CV (`Nested Simplex Ensemble`)** | **`0.86788`** | **`0.13212`** | Dievaluasi pada 10.000 campuran sintetis `SA + VTUAD` (disjoint stasiun & hull) |
| **Public Leaderboard Zindi (`submission_candidate.csv`)** | **`0.720654024`** | **`0.279345976`** | Skor resmi pada subset Public Test Zindi |
| **Gap (Local CV − Public LB)** | **`+0.14723`** | **`-0.14723`** | Mengindikasikan *domain/prior shift* signifikan antara simulator lokal & data uji resmi |

**Analisis Singkat Gap `0.147`:**
1. **Mismatch Generator Sintetis vs Generator Panitia:** Simulator lokal baru memakai `26` klip VTUAD (`25` hull) dan 4 pola amplop buatan (`build_vessel_trajectory`). Data uji resmi menggunakan korpus VTUAD yang jauh lebih besar (525 klip) serta kemungkinan variasi kanal, propagasi, atau lintasan yang berbeda.
2. **Mismatch Stasiun Background (Withheld Stations):** `README.md` menyebut data uji dapat memakai *withheld research stations / protected background periods* yang karakteristik spektralnya berbeda dari 10 stasiun yang dirilis.
3. **Prior Distribusi Target (`share_added_vessel`):** Simulator lokal memakai `mean(share) = 0.458` (`88%` positif). Jika distribusi `share` asli di Public Test jauh lebih condong ke rendah (mis. mirip baseline starter `0.1`) atau justru jauh lebih tinggi, perbedaan prior saja dapat menyumbang bias RMSE yang besar.

---

## 5. Plan to Improve (Out-of-the-Box & Research-Backed)

Berikut rencana perbaikan tingkat lanjut yang berlandaskan literatur *underwater acoustics*, *blind source separation*, dan *domain adaptation*:

### 1. Diagnostic Adversarial Validation (`X_SYNTH` vs `Test.csv` — Tanpa Label)
- **Ide Out-of-the-Box:** Latih binary classifier (LightGBM) untuk membedakan fitur `X_SYNTH` (label `0`) vs `Test.csv` (label `1`) menggunakan fitur *calibration-invariant* saja.
- **Tujuan:** Fitur dengan *feature importance* tertinggi di classifier ini langsung mengungkap **letak persis perbedaan fisika** antara generator sintetis kita dan `Test.csv` resmi (misalnya: durasi aktif kapal, lebar pita frekuensi, kemiringan kanal, atau fluktuasi menit-ke-menit), sehingga kita bisa memperbaiki simulator sintetis secara terarah tanpa *data leakage*.

### 2. Semi-Supervised / Dictionary-Informed NMF (Blind Source Separation)
- **Referensi Riset:** Literatur *Non-negative Matrix Factorization (NMF)* pada pemisahan suara kapal bawah air (*ShipsEar / DeepShip* UATR; Smaragdis et al. untuk *supervised/semi-supervised NMF*).
- **Ide Out-of-the-Box:** Daripada hanya mengandalkan regresi *end-to-end* yang rentan terhadap *domain shift* simulator, pelajari **kamus basis spektral background ($W_{\text{bg}} \in \mathbb{R}_+^{25 \times K_b}$)** langsung dari jutaan menit `South_African_Real_Acoustics` dan **kamus basis kapal ($W_{\text{ves}} \in \mathbb{R}_+^{25 \times K_v}$)** dari `VTUAD`.
- Pada setiap window uji $E \in \mathbb{R}_+^{15 \times 25}$, selesaikan optimasi NMF terpandu:
  $$E \approx H_{\text{bg}} W_{\text{bg}}^T + H_{\text{ves}} W_{\text{ves}}^T \quad (H \ge 0)$$
  lalu hitung estimasi fisika langsung $\hat{s}_{\text{NMF}} = \frac{\sum H_{\text{ves}} W_{\text{ves}}^T}{\sum E}$ sebagai fitur inti sekaligus prediktor independen yang berbasis hukum kekekalan energi, bukan hafalan pola simulator.

### 3. Minimum Statistics & MCRA Noise-Floor Tracking
- **Referensi Riset:** Rainer Martin (2001), *"Noise power spectral density estimation based on optimal smoothing and minimum statistics"*, *IEEE Trans. Speech Audio Process.* 9(5); serta Israel Cohen (2002/2003), *Minima Controlled Recursive Averaging (MCRA)*.
- **Ide Out-of-the-Box:** Pengurangan kuantil statis (`phys_pb_excess_p14`) bias saat background tidak stasioner atau saat kapal mengisi seluruh 15 menit. Terapkan estimasi *Minimum Statistics* dengan koreksi bias statistik minimum dan *optimal smoothing* antar-menit dan antar-band untuk memisahkan komponen ambient lambat dari energi transien kapal.

### 4. Domain Adaptation: DANN & CORAL (Lintas Lingkungan Laut)
- **Referensi Riset:** Ganin et al. (2016), *Domain-Adversarial Training of Neural Networks (DANN)*; Sun & Saenko (2016), *Deep CORAL* — metode standar pada literatur *cross-domain* **DeepShip ↔ ShipsEar** ketika model dihadapkan pada batimetri, salinitas, dan hidrofon baru.
- **Ide Out-of-the-Box:**
  - Tambahkan **Gradient Reversal Layer (Domain Discriminator)** pada `SpecBiGRU` / `SpecPhysCNN` agar representasi laten hanya mempertahankan sinyal kapal dan **invariant terhadap identitas stasiun/domain** (stasiun SA maupun domain sintetis vs background tersembunyi).
  - Terapkan **CORAL loss** untuk menyelaraskan matriks kovariansi *embedding* antara fold latih dan stasiun/domain yang di-hold out.

### 5. Self-Supervised Pretraining pada 1,7 Juta Baris South Africa + Ekspansi Korpus Kapal
- **Referensi Riset:** *Contrastive / Masked Acoustic Representation Learning* pada UATR (*DeepShip* & *ShipsEar*).
- **Ide Out-of-the-Box:**
  - Gunakan seluruh `1,715,779` menit data South Africa untuk **Masked Acoustic Modeling** (memprediksi band/menit yang di-mask pada `SpecBiGRU` / *1D-Transformer*) agar backbone memahami struktur spektral-temporal laut South Africa sebelum *fine-tuning*.
  - Ekspansi data kapal eksternal dari `26` klip menjadi **keseluruhan `525` klip VTUAD (`178` hull)** ditambah dataset terbuka berlisensi kompatibel seperti **DeepShip** (~47 jam) dan **ShipsEar** (~8 jam) yang dikonversi ke 25 band via `minute_band_power`.

### 6. Kalibrasi Target Prior, Target Loss & Post-Processing
- **Ide Out-of-the-Box:**
  - Lakukan **Prior Sensitivity Analysis** di CV lokal: uji performa model terhadap pergeseran prior `share_added_vessel` (mis. `mean = 0.15`, `0.30`, `0.50`, `0.70`) untuk melihat model mana yang paling stabil jika prior test berbeda jauh.
  - Perbaiki bias negatif di target tinggi (`Bias = -0.07443` pada `(0.60, 1.0]`) dan bias positif di negatif (`+0.05516` pada `0.0`) menggunakan **Isotonic / Spline OOF Calibration** atau pelatihan *two-stage*: $P(\text{vessel}) \times \mathbb{E}[\text{share} \mid \text{vessel}]$.
  - Tambahkan **CatBoost** + **multi-seed averaging** (3–5 seed per fold) untuk menurunkan varians prediksi akhir.
