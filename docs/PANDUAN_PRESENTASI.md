# Panduan Memahami dan Menjelaskan Proyek

## Ringkasan yang wajib dihafal
- Input 7 parameter, output Low / Medium / High.
- Arsitektur 7 - 7 - 3 (80 parameter), Sigmoid + Softmax, learning rate 0,5, 1000 epoch.
- Akurasi 96,7% pada split biasa; 68,6% pada kombinasi yang belum pernah dilihat.
- Penyebab selisih: 1.059 baris hanya berisi 83 kombinasi unik.
- Alat bantu akademik, bukan sertifikasi keamanan pangan.

## Bagian A — 20 pertanyaan dasar

**1. Masalah apa yang diselesaikan?** Menentukan kategori mutu susu dari tujuh hasil pengukuran secara cepat dan konsisten.

**2. Bagaimana input menjadi output?** Tujuh angka diskalakan ke [0,1] → masuk hidden layer (dikali bobot, ditambah bias, Sigmoid) → output layer (dikali bobot, ditambah bias, Softmax) → tiga probabilitas → ambil yang terbesar.

**3. Mengapa dataset ini?** Sesuai studi kasus QC, tabular, tiga kelas, tanpa missing value, mudah diakses. Kelemahannya (banyak duplikat) kami temukan dan kami laporkan.

**4. Mengapa MLP?** Data tabular dengan jumlah fitur tetap, dan hubungan fitur dengan kelas tidak harus linear.

**5. Single Perceptron vs MLP?** Single Perceptron tidak punya hidden layer sehingga hanya membuat batas linear (bisa AND, tidak bisa XOR). MLP punya hidden layer sehingga bisa membentuk batas non-linear. Di proyek ini F1 validasi: 66,3% (tanpa hidden) vs 80,4%.

**6. Fungsi hidden layer?** Mengubah input menjadi fitur gabungan baru yang membuat kelas lebih mudah dipisahkan.

**7. Mengapa normalisasi?** Colour bernilai 240–255, Taste hanya 0/1. Tanpa penskalaan, fitur berangka besar mendominasi dan Sigmoid mudah jenuh. Rumus: x' = (x − min) / (max − min). Min dan max diambil dari data training saja.

**8. Forward propagation?** Perhitungan maju: z1 = xW1 + b1, h = σ(z1), z2 = hW2 + b2, p = softmax(z2).

**9. Backpropagation?** Menghitung seberapa besar tiap bobot menyumbang error, dari output mundur ke input, memakai aturan rantai.

**10. Gradient descent?** w_baru = w − μ × gradien. Bobot digeser ke arah yang menurunkan loss. Di materi kuliah ditulis w = w + μ·input·delta karena delta = (Target − C)·C(1−C) sudah bertanda berlawanan dengan gradien.

**11. Mengapa Sigmoid?** Non-linear, bisa diturunkan, turunannya sederhana y(1−y), dan sesuai materi.

**12. Mengapa Softmax di output?** Kelasnya saling eksklusif; Softmax menghasilkan probabilitas berjumlah 1. Tiga Sigmoid menghasilkan skor terpisah. Keduanya kami coba: F1 validasi 80,4% (Softmax) dan 70,1% (Sigmoid + MSE, dengan grid tuning lebih kecil sehingga perbandingannya tidak sepenuhnya setara).

**13. Learning rate?** Ukuran langkah update. 0,01 terlalu lambat di sini. 0,5 terbaik tetapi kurva loss tampak berosilasi.

**14. Epoch?** Satu kali seluruh data training dipakai. Dengan batch 32 dan 847 data, satu epoch = 27 kali update.

**15. Jumlah hidden neuron?** Heuristik (n+k)/2 = 5, 2/3(n+k) ≈ 7, batas 2n = 14 sebagai kandidat, lalu dipilih lewat eksperimen. Terpilih 7.

**16. Membaca confusion matrix?** Baris = kelas asli, kolom = prediksi, diagonal = benar. Split 80/20:

| Asli \ Prediksi | Low | Medium | High |
|---|---:|---:|---:|
| Low | 85 | 1 | 0 |
| Medium | 0 | 75 | 0 |
| High | 0 | 6 | 45 |

**17. Beda metrik?** Accuracy = benar / semua. Precision = dari yang ditebak kelas X, berapa yang benar. Recall = dari yang aslinya X, berapa yang ditemukan. F1 = rata-rata harmonik keduanya. Contoh High: precision 45/45 = 100%, recall 45/51 = 88,2%.

**18. Menentukan model terbaik?** Macro F1 rata-rata tertinggi pada Group CV di data training. Aturan ditetapkan sebelum melihat hasil; data uji tidak dipakai memilih.

**19. Bagaimana dashboard memakai model?** Memuat bobot, scaler, dan pemetaan kelas dari `models/`, lalu hanya melakukan forward propagation.

**20. Keterbatasan?** Hanya 83 kombinasi unik, sumber label tidak terdokumentasi di data, fitur sensorik biner, generalisasi lemah, simpangan antar-fold besar, tidak menguji mikroba atau pemalsuan.

## Bagian B — Kemungkinan pertanyaan dosen

**1. Akurasi 96,7% kenapa tidak langsung dipercaya?** Karena 206 dari 212 baris uji identik dengan baris latih. 1-NN yang hanya menghafal pun mencapai 98,6%.

**2. Apakah itu data leakage?** Scaler tidak bocor (di-fit pada training). Tetapi duplikat membuat informasi sampel uji ada di training, jadi evaluasi split biasa terkontaminasi. Karena itu kami tambahkan Group CV.

**3. Mengapa duplikat tidak dihapus?** Tidak ada ID sampel, jadi tidak pasti apakah salinan atau pengukuran berbeda yang nilainya sama. Kami menangani dampaknya pada evaluasi dengan pengelompokan. Menghapus duplikat dan hanya memakai 83 baris adalah eksperimen lanjutan yang layak.

**4. Mengapa 68,6% jauh lebih rendah?** Model harus menebak kombinasi yang tidak pernah dilihat, sementara contoh unik untuk belajar sangat sedikit.

**5. Apakah 68,6% berguna?** Lebih baik daripada menebak kelas mayoritas (40,5%), tetapi belum cukup untuk keputusan nyata.

**6. Apakah 68,6% sepenuhnya bebas bias?** Tidak. Konfigurasi dipilih dari data training yang mencakup banyak kombinasi, sehingga bisa sedikit optimistis. Nested cross-validation akan lebih ketat.

**7. Mengapa Cross-Entropy, bukan MSE?** Cocok dengan Softmax; gradien output menjadi P − Y dan tidak mengecil akibat turunan Sigmoid di output.

**8. Bagaimana tahu backpropagation Anda benar?** Gradient check: gradien analitik dibandingkan gradien numerik, selisih relatif sekitar 10⁻⁹.

**9. Mengapa bobot tidak diinisialisasi nol?** Semua neuron hidden akan menerima update sama. Pada eksperimen, F1 validasi hanya 46,5%.

**10. Inisialisasi apa yang dipakai?** Xavier uniform: batas ±√(6/(n_in+n_out)). Bias nol.

**11. Berapa jumlah parameter?** 7×7 + 7 + 7×3 + 3 = 80.

**12. Mengapa mini-batch?** Lebih cepat daripada per data dan lebih sering update daripada full batch.

**13. Mengapa hasil Scikit-learn berbeda?** Inisialisasi, pengacakan, dan detail optimasinya berbeda. Pada split biasa 96,2% (kami 96,7%); F1 validasi 72,9% (kami 80,4%). Perbedaan ini tidak membuktikan implementasi kami selalu lebih baik.

**14. Apakah ada overfitting?** F1/akurasi training tinggi (akurasi 98,6%) sementara validasi sekitar 80%, jadi ada indikasi kuat. Perbaikan: data lebih beragam, regularisasi, early stopping.

**15. Mengapa learning rate dan epoch terbaik ada di ujung rentang?** Artinya rentang uji mungkin belum cukup lebar. Ini pengembangan berikutnya.

**16. Apa arti probabilitas 99%?** Keluaran Softmax, bukan jaminan benar 99%. Belum dikalibrasi; pada input baru model bisa sangat yakin tetapi salah.

**17. Apakah seed memengaruhi hasil?** Ya. Seed 42 dipakai agar bisa direproduksi. Evaluasi kombinasi baru diulang 5 pembagian, tetapi variasi seed bobot belum diuji.

**18. Mengapa pakai macro average?** Setiap kelas diberi bobot sama walaupun jumlahnya berbeda.

**19. Kelas mana paling sulit?** Split biasa: High (recall 88,2%). Kombinasi baru: Low (F1 63,5%).

**20. Bisa dipakai di pabrik?** Belum. Perlu data lapangan, definisi pengukuran baku, uji laboratorium, dan validasi sesuai standar yang berlaku.

## Bagian C — Urutan bicara per slide
Catatan pemateri ada di bagian *Notes* tiap slide PowerPoint. Alur besarnya: masalah (slide 1–3) → data (4–5) → metode (6–10) → hasil jujur (11–13) → demo (14) → kesimpulan (15–16).
