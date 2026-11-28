# Klasifikasi Mutu Susu Segar dengan Multi-Layer Perceptron

Proyek Workshop Kecerdasan Komputasional. MLP dibuat dari nol dengan NumPy, dan didemonstrasikan lewat dashboard Streamlit.

## Hasil singkat (seed 42)

| Evaluasi | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---:|---:|---:|---:|
| Split stratified 80/20 (847 / 212) | 96,70% | 97,15% | 95,69% | 96,24% |
| Kombinasi belum pernah dilihat (Group CV 5×5) | 68,57% | 69,34% | 70,41% | 68,25% |

Model: 7 - 7 - 3, learning rate 0,5, 1000 epoch, batch 32.

**Baca ini dulu.** Dataset punya 1.059 baris tetapi hanya 83 kombinasi unik. 97,2% baris uji pada split biasa identik dengan baris di data latih. Sebutkan kedua angka di atas saat presentasi.

## Isi folder

| Berkas | Fungsi |
|---|---|
| `notebook/milk_quality_mlp.ipynb` | Notebook lengkap BAB 1–8 |
| `app.py`, `mlp_core.py` | Dashboard dan forward propagation |
| `requirements.txt` | Daftar library |
| `models/` | `mlp_model.pkl`, `scaler.pkl`, `label_encoder.pkl` (pemetaan kelas) |
| `results/` | Tabel eksperimen, grafik, `metrics.json`, `sample_predictions.csv` |
| `data/milknew.csv` | Dataset |
| `Milk_Quality_Grading_Presentation.pptx` | Slide presentasi |
| `docs/PANDUAN_PRESENTASI.md` | Materi belajar dan tanya jawab dosen |

## Status pengujian (penting)

- Seluruh sel kode notebook sudah dieksekusi berurutan dan hasilnya tersimpan di notebook. Eksekusi memakai skrip pengganti, **bukan** Jupyter/Colab (tidak tersedia di lingkungan pembuatan).
- Logika `app.py` diuji dengan modul Streamlit tiruan: kelima halaman berjalan tanpa error, dan probabilitas 20 sampel sama dengan notebook (selisih sekitar 2e-16).
- Dashboard **belum** pernah dijalankan di Streamlit asli, tampilannya belum diperiksa, dan **belum** di-deploy.

## Menjalankan notebook

**Google Colab:** buka colab.research.google.com → *File → Upload notebook* → pilih notebook → *Runtime → Run all* → saat diminta, unggah `milknew.csv`. Waktu eksekusi kira-kira 5 menit atau lebih.

**Di laptop:** setelah virtual environment aktif (lihat di bawah):

```bash
pip install notebook
jupyter notebook notebook/milk_quality_mlp.ipynb
```

Anda **tidak perlu** menjalankan notebook untuk memakai dashboard, karena model sudah tersedia.

---

# Tutorial Streamlit dari nol (Windows)

### 1. Apa itu Streamlit
Streamlit adalah library Python untuk membuat aplikasi web tanpa menulis HTML. Anda menjalankan `app.py`, komputer Anda menjadi server kecil, lalu browser menampilkan halamannya. Setiap kali Anda mengklik atau mengubah input, skrip dijalankan ulang dari atas.

### 2. Software yang diperlukan
Python 3.12 (disarankan; minimal 3.11), Visual Studio Code, dan browser.

### 3. Instal Python
Unduh dari https://www.python.org/downloads/ (pilih versi 3.12). Pada installer, **centang "Add python.exe to PATH"**, lalu *Install Now*.

### 4. Periksa instalasi
Buka Command Prompt:
```bash
python --version
```
```bash
pip --version
```
Perintah pertama menampilkan versi Python, yang kedua versi pip (pengelola library).

### 5. Siapkan folder proyek
Ekstrak ZIP, misalnya ke `D:\milk-quality-mlp`. Pastikan `app.py` langsung ada di dalam folder itu.

### 6. Buka di VS Code
*File → Open Folder* → pilih `milk-quality-mlp`. Buka terminal: *Terminal → New Terminal*. Pilih tipe **Command Prompt** pada tanda panah di samping tombol `+`.

### 7. Buat virtual environment
```bash
python -m venv venv
```
Membuat "kamar terpisah" untuk library proyek ini.

### 8. Aktifkan
```bash
venv\Scripts\activate
```
Berhasil bila muncul `(venv)` di awal baris. (Mac/Linux: `source venv/bin/activate`.)

### 9. Instal library
```bash
pip install -r requirements.txt
```
Memasang semua library yang tercantum. Perlu internet.

### 10. Cara model disimpan
Notebook sudah menyimpannya dengan `pickle` ke `models/`: bobot MLP, scaler hasil fit data training, dan pemetaan kelas. Jika Anda melatih ulang di Colab, unduh folder `models` dan `results`, lalu timpa yang lama:
```python
!zip -r artefak.zip models results
from google.colab import files; files.download("artefak.zip")
```
Notebook mencetak versi scikit-learn di sel pertama. Bila berbeda dari `requirements.txt`, samakan angka `scikit-learn==...` supaya `scaler.pkl` terbaca dengan benar. Setelah melatih ulang, angka di slide dan README juga perlu dicek ulang.

### 11. Hubungan model dengan app.py
`app.py` memanggil `load_artifacts()` dari `mlp_core.py`, yang membaca ketiga berkas `.pkl`. Urutan input: pH, Temperature, Taste, Odor, Fat, Turbidity, Colour, sama dengan saat training. Dashboard hanya memakai `scaler.transform`, tidak melatih ulang.

> Hanya buka berkas `.pkl` yang Anda percayai, karena berkas pickle bisa menjalankan kode.

### 12. Jalankan
```bash
streamlit run app.py
```
Pada pertama kali, Streamlit bisa meminta email; tekan Enter untuk melewati.

### 13. Buka di browser
Biasanya terbuka otomatis. Jika tidak, buka http://localhost:8501

### 14. Uji prediksi
Buka halaman **Prediksi Mutu Susu**. Ambil satu baris dari `results/sample_predictions.csv`, masukkan tujuh nilainya, klik **Prediksi Mutu Susu**. Kelas dan probabilitas harus sama dengan kolom `prediksi`, `p_low`, `p_medium`, `p_high`. Klik **Reset input** untuk kembali ke nilai awal.

### 15. Error umum

| Pesan / gejala | Solusi |
|---|---|
| `python is not recognized` | Instal ulang dan centang Add to PATH, atau coba `py --version` |
| `running scripts is disabled` (PowerShell) | Pakai Command Prompt, atau jalankan `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `streamlit is not recognized` / `ModuleNotFoundError` | Aktifkan venv, ulangi langkah 9. Alternatif: `python -m streamlit run app.py` |
| Gagal memasang scikit-learn | Cek `python --version`; gunakan 3.12 |
| `Berkas tidak ditemukan` | Pastikan terminal berada di folder proyek dan `models/`, `results/` lengkap |
| Peringatan versi saat memuat scaler | Samakan versi scikit-learn dengan yang dipakai saat training |
| Port 8501 dipakai | `streamlit run app.py --server.port 8502` |

### 16. Menghentikan
Klik terminal, tekan `Ctrl + C`.

### 17. Menjalankan lagi di lain hari
Buka folder di VS Code, buka terminal, lalu:
```bash
venv\Scripts\activate
```
```bash
streamlit run app.py
```
Tidak perlu membuat venv atau menginstal ulang.

---

# Lokal atau online?

| | Lokal | Deploy |
|---|---|---|
| Alamat | `http://localhost:8501` | `https://nama-anda.streamlit.app` |
| Siapa bisa membuka | Komputer Anda | Siapa pun yang punya tautan (sesuai pengaturan) |
| Laptop mati | Aplikasi mati | Tetap tersedia |

Proyek ini **belum online**. URL baru ada setelah Anda melakukan langkah berikut.

## Deploy ke Streamlit Community Cloud

1. Buat akun di https://github.com.
2. Buat repository baru, misalnya `milk-quality-mlp` (*New → Create repository*).
3. Pilih *uploading an existing file*, lalu seret isi folder proyek: `app.py`, `mlp_core.py`, `requirements.txt`, `README.md`, folder `models`, `results`, `data`, `notebook`. **Jangan unggah `venv`.** Klik *Commit changes*. Sebelum membuat repository publik, cek lisensi dataset di halaman Kaggle.
4. Buka https://share.streamlit.io, masuk dengan GitHub.
5. Klik **Create app**, pilih bahwa Anda sudah punya aplikasi.
6. Isi repository, branch (`main`), dan file utama `app.py`. Bisa juga memilih nama subdomain.
7. Buka **Advanced settings**, pilih Python **3.12**.
8. Mulai deploy, tunggu instalasi selesai, lalu salin URL publiknya.
9. Uji URL itu dari ponsel atau jendela incognito.

**Memperbarui:** ubah berkas di GitHub (atau `git push`); aplikasi memperbarui diri. Perubahan `requirements.txt` memicu instalasi ulang yang lebih lama.

**Kendala yang mungkin muncul**
- Aplikasi tidur setelah 12 jam tanpa pengunjung. Buka sebelum presentasi dan klik tombol untuk membangunkannya.
- Sumber daya terbatas dan batasnya bisa berubah. Proyek ini kecil, jadi seharusnya cukup.
- Ukuran model sangat kecil. GitHub membatasi unggahan lewat browser per berkas (25 MB).
- Versi library tidak cocok: lihat log di halaman *Manage app*.

Sumber: [Deploy](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [Manage app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app). Tampilan tombol dapat berubah.

**Alternatif bila tidak bisa deploy**
- Demo lokal dari laptop (paling aman saat presentasi).
- Satu jaringan Wi-Fi: `streamlit run app.py --server.address 0.0.0.0`, teman membuka `http://IP-laptop-Anda:8501`. Pakai hanya di jaringan tepercaya.
- Hosting lain seperti Hugging Face Spaces atau Render; periksa dulu syarat paket gratisnya.

## Skenario demo (sekitar 3 menit)
1. Beranda: masalah, arsitektur, dua angka akurasi.
2. Dataset: distribusi kelas dan jumlah duplikat.
3. Evaluasi: confusion matrix, tab kombinasi belum pernah dilihat, tabel eksperimen.
4. Prediksi: satu contoh dari `sample_predictions.csv` per kelas bila ada, lalu satu input baru.
5. Tentang: batasan dan disclaimer.

Rekam layar sebagai cadangan, dan tempel screenshot asli ke slide 14.

## Asumsi teknis
- Pemilihan hyperparameter: macro F1 rata-rata Group CV 5-fold pada data training.
- Duplikat dipertahankan karena tidak ada ID sampel.
- Fitur biner dipakai apa adanya; definisi 0/1 perlu dicek di halaman dataset Kaggle.
- Ketidakseimbangan kelas ringan: ditangani dengan stratified split dan metrik macro, tanpa resampling.

> Hasil model berdasarkan dataset penelitian. Bukan sertifikasi keamanan pangan dan bukan pengganti uji laboratorium.
