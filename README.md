# Deteksi Plat Nomor Kendaraan

Program Python untuk menemukan plat pada foto kendaraan, mencoba meluruskan tiap plat, dan membaca teksnya. CLI menyimpan gambar beranotasi dan JSON. FastAPI menyajikan antarmuka web dengan hasil deteksi, crop plat, dan riwayat.

## Instalasi

Gunakan Python 3.10 atau lebih baru dengan wheel ONNX Runtime yang sesuai untuk platform Anda. Proyek diuji dengan Python 3.12 pada Windows x64.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Pada Linux atau macOS, aktifkan virtual environment dengan `source .venv/bin/activate`. Saat dijalankan pertama kali, FastALPR mengunduh model deteksi `yolo-v9-t-384-license-plate-end2end` dan OCR `cct-xs-v2-global-model`. Inferensi menggunakan CPU. [Dokumentasi FastALPR](https://ankandrew.github.io/fast-alpr/latest/reference/)

## CLI dan FastAPI

```powershell
python main.py --input data/samples/fast-alpr-demo.png --debug
python main.py --input data/samples/negative --output outputs/negative
python -m uvicorn deployment.index:app --host 127.0.0.1 --port 8502
python -m pytest -q
```

Buka http://127.0.0.1:8502 setelah menjalankan Uvicorn, atau gunakan `run.bat` di Windows. Riwayat mencakup 30 hasil terbaru, termasuk foto beranotasi dan crop yang tersedia. Cari berdasarkan nomor plat atau nama foto, buka detail, atau hapus hasil dari menu Riwayat. Riwayat tersimpan di browser untuk alamat aplikasi yang digunakan dan dapat hilang jika data situs dihapus.

Untuk gambar bernama `foto.jpg`, CLI menyimpan `outputs/foto.jpg.annotated.jpg` dan `outputs/foto.jpg.json`. Dengan `--debug`, setiap percobaan disimpan di `outputs/debug/foto.jpg/run-*/`, termasuk rotasi yang dicoba, crop, dan varian preprocessing yang digunakan. Folder input diproses satu tingkat. Gambar yang berhasil dibaca tanpa deteksi menghasilkan `"plates": []`.

Koordinat `bbox` mengikuti gambar setelah koreksi orientasi EXIF, dengan batas kanan dan bawah eksklusif. `rotation_used` menyatakan rotasi percobaan deteksi dalam derajat berlawanan arah jarum jam. `processing_ms` mengukur pipeline deteksi hingga OCR, di luar pemuatan model, decoding foto dan penulisan output.

Berikut hasil aktual dari foto demo.

```json
{
  "file": "fast-alpr-demo.png",
  "plates": [
    {
      "bbox": [307, 187, 387, 210],
      "text": "5AU5341",
      "detection_confidence": 0.8428492546081543,
      "ocr_confidence": 0.9998019593102592,
      "color": "white",
      "rotation_used": 0
    }
  ],
  "processing_ms": 265.79
}
```

## Deployment Vercel

Vercel menjalankan aplikasi FastAPI yang sama dengan versi lokal. Ukuran upload maksimal 4 MB. Pipeline Python yang dipakai sama dengan CLI.

```powershell
python scripts/stage_vercel.py
Set-Location outputs/vercel
npx.cmd --yes vercel@latest deploy --prod
```

Script staging menyalin kode runtime dan UI dari `web/index.html` ke `outputs/vercel`. Foto pribadi, sampel evaluasi, dan environment lokal berada di luar paket.

## Evaluasi

```powershell
python scripts/fetch_samples.py
python -m scripts.evaluate --output outputs/evaluation.json
```

Manifest `data/samples/labels.csv` memakai kolom `file,x1,y1,x2,y2,text,color,angle,country`. Tulis satu baris per plat, dengan jalur foto relatif terhadap folder CSV. Untuk foto tanpa plat, sisakan koordinat dan teks kosong. Untuk plat yang terlihat tetapi teksnya tidak terbaca, isi koordinat dan kosongkan teks. Gunakan `--labels` dan `--images` untuk menguji set sendiri.

Evaluator memasangkan kotak secara satu-ke-satu berdasarkan IoU tertinggi dengan ambang 0,5. OCR mengabaikan spasi, tanda hubung, dan kapitalisasi saat membandingkan registrasi Latin atau angka. Akurasi OCR dihitung pada deteksi yang cocok dan berlabel teks. Akurasi per karakter menggunakan jarak edit Levenshtein, sedangkan exact match end-to-end juga menghitung plat terbaca yang gagal terdeteksi. Rincian per warna, sudut, dan negara tersedia dalam JSON. Evaluator menjalankan satu inferensi pendahuluan di luar pengukuran waktu. Deteksi palsu dikelompokkan berdasarkan warna prediksi dan metadata foto yang tersedia.

Set evaluasi berisi 62 gambar dari lima negara asal plat, termasuk foto siang dan malam, plat putih dan hitam, foto dari depan, belakang, kiri, kanan, serta atas, satu salinan demo yang diputar 90°, dan tiga gambar tanpa plat. Kotak dianotasi manual dan ditinjau pada sejumlah kasus yang sulit. Sebagian plat latar belakang sangat kecil sehingga kelengkapan anotasinya terbatas. Sudut kamera diberi kategori visual sehingga recall khusus hingga 45° belum terukur secara langsung.

| Metrik pada 62 gambar | Kontur | YOLO Pose |
| --- | ---: | ---: |
| Precision deteksi | 80,3% | 80,3% |
| Recall deteksi keseluruhan | 91,9% | 91,9% |
| OCR exact match pada deteksi yang cocok | 94,5% | 96,4% |
| Akurasi OCR per karakter | 98,9% | 99,5% |
| Exact match end-to-end | 88,1% | 89,8% |
| Median waktu CPU tanpa percobaan rotasi | 76,06 ms | 117,00 ms |
| Maksimum waktu CPU tanpa percobaan rotasi | 121,32 ms | 275,37 ms |
| Deteksi yang berhasil diluruskan | 27 dari 71 | 3 dari 71 |

Precision masih di bawah target 90%. Contoh kegagalan mencakup plat rusak di Bahrain yang terlewat, tanda LONG VEHICLE dan papan kalibrasi yang dideteksi sebagai plat, serta pembacaan `BR28529` untuk `BR28539`. Laporan lengkap tersedia di `outputs/evaluation.json` dan `outputs/evaluation-pose.json`.

Kontur menjadi mode bawaan. Eksperimen pose menghasilkan satu tambahan OCR exact match, meluruskan tiga crop, dan menambah latensi median sekitar 41 ms. Selisih OCR juga mencakup efek pemakaian crop saat pelurusan gagal, sehingga belum menunjukkan bahwa prediksi empat sudut memperbaiki pelurusan.

## Eksperimen YOLO Pose

Mode opsional `--pose-weights` mengganti pencarian kontur dengan prediksi empat sudut pada crop hasil detektor FastALPR. Jika titik tidak cukup yakin atau bentuknya tidak layak, pipeline kembali ke crop. Mode ini mempertahankan detektor dan OCR yang sama, sehingga eksperimen mengukur pengaruh pelurusan terhadap pembacaan teks.

```powershell
python -m pip install -r requirements-pose.txt
python scripts/fetch_pose_data.py
python scripts/train_pose.py --source outputs/pose-sources --weights outputs/pose-sources/yolo26n-pose.pt --output outputs/pose-experiment
python -m scripts.evaluate --pose-weights outputs/pose-experiment/run/weights/best.pt --output outputs/evaluation-pose.json
```

Pelatihan memakai foto dari Iran dan Tiongkok. Pemisahan train dan validasi dilakukan berdasarkan foto asli sebelum augmentasi. Data evaluasi 62 gambar tetap terpisah dari keduanya. Augmentasi mencakup rotasi dalam rentang 0–360°, perspektif, blur, noise, perubahan pencahayaan, dan simulasi hujan.

## Keterbatasan

Plat harus terlihat. Sudut sekitar 60–70° atau lebih dari arah tegak lurus plat, blur berat, pantulan, dan plat kecil bisa menyebabkan deteksi atau OCR gagal. Koreksi perspektif hanya diterapkan jika empat sudut membentuk area yang masuk akal. Bila deteksi awal sudah kuat, pipeline melewati rotasi tambahan sehingga plat lain dengan orientasi berbeda dalam foto yang sama bisa terlewat. Klasifikasi HSV dapat tertukar pada latar gelap, cahaya berwarna, atau glare. Deteksi lokasi lebih mudah digeneralisasi daripada OCR. OCR versi ini menargetkan karakter Latin dan angka, dengan aksara Arab, Thai, Mandarin, dan lainnya di luar cakupan.

## Sumber gambar

- Foto demo berasal dari aset [FastALPR](https://github.com/ankandrew/fast-alpr/blob/master/assets/test_image.png). Salinan dalam folder `rotated` diputar 90°. Lihat [lisensi upstream](data/samples/FAST-ALPR-LICENSE.txt).
- Foto Bahrain, Irlandia, Norwegia, dan AS berasal dari sampel publik [UniqueData License Plates](https://huggingface.co/datasets/UniqueData/license_plates/tree/5c1678c). Foto asli diunduh lokal untuk evaluasi nonkomersial sesuai [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
- Foto Prius dari samping oleh Kowloonese disertakan tanpa perubahan. [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Prius2004PSide.JPG) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
- Foto buah dan papan kalibrasi berasal dari sampel [OpenCV 4.12.0](https://github.com/opencv/opencv/tree/4.12.0/samples/data). [Lisensi OpenCV](https://github.com/opencv/opencv/blob/4.12.0/LICENSE)
- Data latihan pose memakai [IR-LPR-corners](https://github.com/mahdilotfi167/IR-LPR-corners) (GPL-3.0) dan [CCPD](https://github.com/detectRecog/CCPD) (MIT) dari [arsip subset CCPD](https://github.com/1gubigu/ccpd/tree/7a61f4ea777da73c96e125ddd72d063b77219b1a).
