# WELDING PHOTO INSPECTION

Sistem inspeksi kualitas hasil pengelasan berbasis web untuk mendeteksi dan mengklasifikasikan enam kategori kondisi pengelasan (**Good Weld**, **Burn Through**, **Contamination**, **Lack of Fusion**, **Misalignment**, dan **Lack of Penetration**) menggunakan **Convolutional Neural Network (CNN)** arsitektur transfer learning **MobileNetV2** yang dijalankan langsung di browser melalui **TensorFlow.js**.

Project ini merupakan implementasi Pengolahan Citra Digital (PCD) dengan judul:
> *"Deteksi dan Klasifikasi Cacat Pengelasan Berbasis Pengolahan Citra Digital Menggunakan Convolutional Neural Network (CNN)."*

---

## Teknologi yang Digunakan

**AI, Computer Vision, dan Machine Learning:**
- Python 3.13
- TensorFlow (`2.22.1`) & `tf_keras` (`2.22.0`)
- MobileNetV2 (Pretrained ImageNet, input `224 × 224 × 3`)
- NumPy, Pandas, OpenCV (`opencv-python`), Pillow
- Matplotlib, Seaborn, Scikit-learn
- KaggleHub (`kagglehub`) untuk pengunduhan dataset otomatis
- TensorFlow.js Converter (`tensorflowjs`)

**Notebook & Website:**
- Jupyter Notebook (`.ipynb`)
- HTML5, CSS3, JavaScript (Vanilla ES6+)
- TensorFlow.js (`@tensorflow/tfjs@4.22.0` di browser)

---

## Dataset Utama

- **Nama Dataset:** TIG Aluminium 5083 (`danielbacioiu/tig-aluminium-5083`)
- **Sumber:** KaggleHub API (`kagglehub.dataset_download("danielbacioiu/tig-aluminium-5083")`)
- **Jumlah Aktual Terverifikasi:** **33.254 gambar** PNG grayscale (`800 × 974` piksel)
  - Data latih asal (`al5083/train`): 26.666 gambar (46 sesi pengelasan) → dibagi pada level sesi (*run-level group split*, bebas *data leakage*) menjadi **24.257 Training** (36 sesi) dan **2.409 Validation** (10 sesi).
  - Data uji resmi (`al5083/test`): **6.588 gambar** (14 sesi pengelasan independen).

---

## Struktur Folder Project

```text
welding-photo-inspection/
│
├── notebooks/
│   └── welding_cnn.ipynb                    # Satu notebook utama terpadu (Tahap 1–22: KaggleHub, Validator, ROI CNN, Grad-CAM, Audit OD, Ekspor TF.js)
│
├── model/
│   ├── welding_model.keras                  # Model baseline full-image (21,3 MB)
│   ├── welding_roi_model.keras              # Model ter-fine-tune pada Feathered Soft-Masked Weld Bead ROI (bg=0,22)
│   ├── validation_model.keras               # Model validasi biner WELDING IMAGE vs NON-WELDING IMAGE
│   ├── class_labels.json                    # Pemetaan indeks 0–5 ke enam kategori kelas
│   ├── preprocessing_config.json            # Parameter resize, soft-mask (0,22) & normalisasi [-1, 1] MobileNetV2
│   ├── validator_metrics.json               # Metrik evaluasi model validator pada data uji terpisah
│   ├── object_detection/                    # Model & konfigurasi YOLOv8n 3 kelas (WDOD v2)
│   │   ├── best_yolo.pt                     # Bobot terbaik PyTorch YOLOv8n 3 kelas (Bad Weld, Good Weld, Defect)
│   │   ├── yolo_3class.onnx                 # Model YOLOv8n terkonversi ONNX Runtime Web untuk browser
│   │   └── data.yaml                        # Konfigurasi dataset YOLO 3 kelas (WDOD v2)
│   ├── tensorflowjs/                        # Model baseline TensorFlow.js
│   ├── gradcam_backbone_tfjs/               # Backbone Grad-CAM baseline
│   ├── gradcam_head_tfjs/                   # Head Grad-CAM baseline
│   ├── roi_tfjs/                            # Model klasifikasi ROI Weld Seam TensorFlow.js
│   ├── roi_gradcam_backbone_tfjs/           # Backbone Grad-CAM khusus ROI Weld Seam
│   ├── roi_gradcam_head_tfjs/               # Head Grad-CAM khusus ROI Weld Seam
│   └── validator_tfjs/                      # Model validator TensorFlow.js (`WELDING IMAGE` vs `NON-WELDING IMAGE`)
│
├── assets/
│   ├── css/
│   │   └── style.css                # Stylesheet Modern Industrial Dashboard
│   ├── js/
│   │   ├── app.js                   # Navigasi responsif & cek status ketersediaan model TF.js
│   │   └── predict.js               # Upload/validasi citra, inferensi TF.js, Grad-CAM, Severity & Summary
│   └── images/
│       ├── logo.png                 # Logo header sidebar
│       ├── class_samples.png        # Sampel visual enam kategori (halaman Defect Categories)
│       ├── yolo_test_comparison.png # Contoh hasil deteksi YOLO 3 kelas (halaman Defect Categories)
│       └── samples/                 # 6 contoh citra uji untuk uji cepat di website
│
├── index.html                       # Menu Dashboard
├── deteksi.html                     # Menu Photo Inspection (Klasifikasi & Grad-CAM Fokus Jalur Las)
├── kategori.html                    # Menu Defect Categories
├── requirements.txt                 # Daftar dependensi Python
├── .gitignore
└── README.md
```

---

## Cara Menjalankan Notebook & Melatih Ulang Model

1. **Siapkan Lingkungan Python & Dependensi**
   ```powershell
   pip install -r requirements.txt
   ```
   *(Catatan untuk Windows + Python 3.13: apabila `tensorflowjs` mengalami kendala dependensi opsional seperti `tensorflow-decision-forests`/`jax`, gunakan `pip install tf-keras tensorflow-hub "setuptools<81"` lalu `pip install --no-deps tensorflowjs==4.22.0` seperti yang sudah ditangani pada Tahap K notebook).*

2. **Buka dan Jalankan Notebook**
   ```powershell
   jupyter notebook notebooks/welding_cnn.ipynb
   ```
   Atau jalankan seluruh sel secara otomatis dari terminal:
   ```powershell
   python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/welding_cnn.ipynb
   ```

3. **Alur Pelatihan & Ekspor Otomatis**
   - Tahap **B** otomatis mengunduh (atau memakai cache lokal) dataset TIG Aluminium 5083 via `kagglehub`.
   - Tahap **E–G** melakukan *group split* bebas *data leakage*, normalisasi MobileNetV2, training Fase 1 (*Feature Extraction*) + Fase 2 (*Fine-Tuning*).
   - Tahap **I–L** mengevaluasi penuh pada 6.588 gambar test, menyimpan `welding_model.keras`, mengonversi ke `model/tensorflowjs/`, serta mengekspor JSON dan grafik ke `assets/images/`.

---

## Cara Menjalankan Website

Karena browser memblokir pemuatan berkas lokal (`fetch` ke `model.json` dan `evaluation_metrics.json`) melalui protokol `file://`, jalankan server statis HTTP lokal dari direktori `welding-photo-inspection/`:

```powershell
cd welding-photo-inspection
python -m http.server 8000
```

Kemudian buka browser dan akses:
- `http://localhost:8000/index.html`

Website bekerja **100% di sisi klien (browser)** tanpa memerlukan backend Python untuk inferensi CNN. Anda dapat mengunggah foto pengelasan (JPG, JPEG, PNG) atau menggunakan tombol sampel cepat pada halaman **Photo Inspection**.

---

## Cara Mengganti Model

1. Latih model baru melalui `notebooks/welding_cnn.ipynb` (atau skrip Keras/TensorFlow Anda) dengan input `(224, 224, 3)` dan output 6 kelas Softmax.
2. Ganti isi folder `model/tensorflowjs/` dengan `model.json` dan berkas `.bin` terbaru hasil `tensorflowjs.converters.save_keras_model`.
3. Perbarui `model/class_labels.json`, `model/preprocessing_config.json`, serta `model/evaluation_metrics.json` dan grafik di `assets/images/` jika urutan kelas atau metrik berubah.

---

## Penjelasan Setiap Modul

| Modul / File | Fungsi Utama |
| :--- | :--- |
| `notebooks/welding_cnn.ipynb` | Satu-satunya notebook terpadu berisi 22 tahapan: akuisisi KaggleHub, eksplorasi 33.254 citra, preprocessing, validator las vs non-las, fokus ROI jalur las, CNN MobileNetV2, Confusion Matrix, Grad-CAM, audit OD YOLO, serta ekspor & pengujian TensorFlow.js. |
| `index.html` | Halaman **Dashboard** berisi ringkasan sistem, spesifikasi arsitektur MobileNetV2, informasi dataset, status model, dan enam kategori las. |
| `deteksi.html` & `assets/js/predict.js` | Halaman **Photo Inspection** untuk validasi wajib gambar las/non-las (`IMAGE NOT RECOGNIZED`), segmentasi *weld bead* + *quality gate* (`WELD BEAD REGION NOT DETECTED`), visualisasi **A. Original Image**, **B. Weld Bead Mask**, **C. AI Analysis Result** (Grad-CAM terfokus + opasitas + Perbesar), **D. YOLO Detection Result**, tabel *Detection Results*, dan *Inspection Summary*. |
| `kategori.html` | Halaman **Defect Categories** menampilkan sampel gambar aktual dan karakteristik visual masing-masing dari 6 kelas. |
| `assets/js/app.js` | Navigasi responsif sidebar dan pemeriksaan ketersediaan model TensorFlow.js. |
| `assets/css/style.css` | Tata letak responsif desktop/mobile dengan palet industri (`#FFFFFF`, `#343A40`, `#212529`, `#F1F3F5`, `#DEE2E6`). |
