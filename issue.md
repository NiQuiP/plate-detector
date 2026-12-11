# Issue: Sistem Deteksi Plat Nomor Kendaraan (Image Processing, Python)

## 1. Tujuan
Buat program Python yang menerima foto kendaraan, menemukan semua plat nomor, meluruskannya, lalu membaca teksnya.

Kebutuhan:
- Plat dari berbagai negara.
- Plat berlatar putih maupun hitam (warna lain seperti kuning atau merah tidak boleh membuat program gagal).
- Foto dari berbagai sudut: depan, belakang, samping miring, dari atas, miring, bahkan foto terbalik atau diputar 90°.

Batasan yang jujur (tulis juga di README):
- Plat harus terlihat. Sudut ekstrem (sekitar >60–70° dari depan), blur berat, atau plat sangat kecil bisa gagal.
- Deteksi lokasi plat lebih mudah digeneralisasi daripada OCR. OCR ditargetkan untuk karakter Latin dan angka; aksara lain (Arab, Thai, Mandarin, dll.) di luar cakupan versi 1.

## 2. Tech Stack
- Python 3.10+
- `fast-alpr[onnx]` sebagai baseline (detektor `yolo-v9-t-384-license-plate-end2end`, OCR `cct-xs-v2-global-model`)
- `opencv-python`, `numpy`
- `streamlit` untuk UI
- `pytest` untuk test
- `ultralytics` hanya untuk Fase 5 (fine-tuning)

Cek API pada versi library yang benar-benar ter-install sebelum menulis kode. Jangan menebak nama fungsi atau atribut. Kunci versi di `requirements.txt`.

## 3. Struktur Proyek
```
plate-detector/
├── app.py              # UI Streamlit
├── main.py             # CLI
├── src/
│   ├── detector.py     # wrapper detektor + OCR
│   ├── rotation.py     # coba berbagai rotasi
│   ├── rectify.py      # koreksi perspektif
│   ├── color.py        # klasifikasi warna plat
│   ├── pipeline.py     # gabungan semua tahap
│   └── visualize.py    # gambar box dan label
├── tests/
├── data/samples/       # foto uji + labels.csv
├── scripts/evaluate.py
├── outputs/
├── requirements.txt
└── README.md
```

## 4. Alur Pipeline
1. Load gambar dan terapkan orientasi EXIF.
2. Deteksi plat pada gambar asli.
3. Jika tidak ada hasil atau confidence rendah, ulangi pada rotasi 90°, 180°, 270°, ±15°, ±30°. Petakan box kembali ke koordinat gambar asli, lalu gabungkan duplikat dengan NMS.
4. Crop tiap plat dengan margin 10–15%.
5. Rectify: cari 4 sudut plat (adaptive threshold + Canny + contour + `approxPolyDP`), lalu `getPerspectiveTransform` dan `warpPerspective`. Jika 4 sudut tidak ditemukan atau hasilnya tidak masuk akal, pakai crop asli.
6. Preprocessing: upscale crop kecil, CLAHE. Untuk plat gelap, coba juga versi inverted.
7. OCR semua varian (asli, rectified, enhanced, inverted), ambil hasil dengan confidence tertinggi. Jangan memaksakan format plat negara tertentu.
8. Klasifikasi warna: `white`, `black`, atau `other`, memakai HSV pada bagian tengah crop (median saturation dan value, bukan satu piksel).
9. Simpan gambar beranotasi dan JSON.

## 5. Format Output
```json
{
  "file": "mobil1.jpg",
  "plates": [
    {
      "bbox": [120, 340, 310, 400],
      "text": "B1234XYZ",
      "detection_confidence": 0.93,
      "ocr_confidence": 0.88,
      "color": "black",
      "rotation_used": 0
    }
  ],
  "processing_ms": 85
}
```
Nilai di atas hanya contoh format.

## 6. Fase Pengerjaan
Kerjakan satu fase, jalankan, tunjukkan hasilnya, baru lanjut.

### Fase 1: Baseline
- [ ] Setup proyek dan `requirements.txt`
- [ ] `python main.py --input foto.jpg` menghasilkan gambar beranotasi dan JSON
- [ ] `--input` juga menerima folder

### Fase 2: Tahan terhadap sudut
- [ ] `rotation.py` dengan pemetaan koordinat dan NMS
- [ ] `rectify.py` dengan fallback
- [ ] Opsi `--debug` menyimpan gambar tiap tahap ke `outputs/debug/`

### Fase 3: Warna dan OCR
- [ ] `color.py`
- [ ] Preprocessing multi-varian dan pemilihan hasil OCR terbaik

### Fase 4: UI dan evaluasi
- [ ] Streamlit: upload foto, tampilkan box, crop, crop yang diluruskan, teks, warna, confidence, tombol unduh JSON
- [ ] `scripts/evaluate.py` membaca `data/samples/labels.csv` (`file,x1,y1,x2,y2,text,color,angle,country`), satu baris per plat
- [ ] Laporkan precision dan recall deteksi (IoU ≥ 0.5), akurasi OCR (exact match dan per karakter), dipecah per warna, sudut, dan negara

### Fase 5: Fine-tuning (hanya jika target belum tercapai)
- [ ] Latih YOLO pose dengan 4 keypoint (sudut plat) untuk menggantikan pencarian contour
- [ ] Butuh dataset berlabel 4 sudut dari beberapa negara; cek lisensi tiap dataset
- [ ] Augmentasi: rotasi 0–360°, perspective, blur, noise, brightness, hujan/malam
- [ ] Bandingkan dengan baseline pada test set yang sama dan tidak dipakai saat training

## 7. Test Set
Minimal 50 foto: plat putih dan hitam, minimal 5 negara, sudut depan/kiri/kanan/atas/diputar, siang dan malam, serta beberapa foto tanpa plat (cek false positive).

## 8. Target (pada test set sendiri)
- Recall deteksi ≥ 90% untuk sudut sampai sekitar 45°
- Precision deteksi ≥ 90%
- OCR exact match ≥ 80% untuk plat Latin yang terbaca jelas
- Waktu proses < 1 detik per foto di CPU untuk kasus tanpa percobaan rotasi

Jika target tidak tercapai, laporkan angka apa adanya beserta contoh kegagalan.

## 9. Aturan untuk AI Coding Agent
- Dilarang hardcode hasil atau membuat data palsu agar terlihat berhasil.
- Fungsi kecil, ada type hints dan docstring singkat.
- Tangani error: file tidak ada, format salah, gambar tanpa plat.
- Test minimal untuk pemetaan koordinat rotasi, NMS, klasifikasi warna, dan fallback rectify.
- README berisi cara install, cara menjalankan, contoh hasil, dan keterbatasan.