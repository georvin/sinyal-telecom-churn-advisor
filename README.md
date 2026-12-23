# Sinyal · Telecom Churn Advisor

**Jika tim retensi hanya sempat menelepon 20 pelanggan, siapa yang sebaiknya dihubungi lebih dulu?**

Sinyal mengurutkan pelanggan berdasarkan risiko berhenti berlangganan (*churn*). Petugas bisa melihat alasan di balik skor, memeriksa ketentuan paket dari PDF, lalu menyiapkan percakapan dengan pelanggan.

Pada pengujian Docker tanggal **23 Desember 2026**, **18 dari 20 pelanggan dengan skor tertinggi** tercatat churn. Proporsinya 90%, sekitar 3,4 kali proporsi churn pada seluruh data uji (26,5%). Hasil ini mengukur ketepatan prioritas. Pengaruh telepon atau diskon terhadap keputusan pelanggan belum diuji.

[Mulai dengan Docker](#mulai-dengan-docker) · [Demo dashboard](#demo-dashboard) · [OpenRouter](#openrouter) · [Hasil model](#hasil-model) · [Arsitektur](#arsitektur) · [Pengujian](#pengujian) · [Notebook](#notebook) · [Kendala](#jika-ada-kendala)

## Mulai dengan Docker

Gunakan Docker Desktop dengan Linux containers atau Docker Engine dengan Docker Compose. Proses pertama memerlukan internet untuk mengunduh image, paket Python, dan model pencarian dokumen. **Demo lokal dapat berjalan tanpa API key dan tanpa instalasi Python di komputer pengguna.**

### 1. Jalankan proyek

Jika menerima ZIP, ekstrak terlebih dahulu. Buka **PowerShell pertama** di folder yang berisi [docker-compose.yml](docker-compose.yml), [Dockerfile](Dockerfile), dan [app.py](app.py). Pastikan Docker Engine aktif.

```powershell
docker compose up --build
```

Biarkan terminal ini terbuka. Pipeline membaca CSV dan dua PDF, melatih tiga model, menyimpan model terpilih, lalu membuat indeks pencarian. Pesan `pipeline-1 exited with code 0` menandakan tugas tersebut selesai. Tunggu sampai Streamlit menampilkan alamat aplikasi.

### 2. Buka dashboard dan MLflow

| Tujuan | Alamat bawaan | Tanda siap |
|---|---|---|
| Dashboard Streamlit | [http://localhost:8501](http://localhost:8501) | **Ringkasan** menampilkan 1.409 pelanggan simulasi. |
| Eksperimen dan model | [http://localhost:5000](http://localhost:5000) | **Experiments** memuat **Retensi Telco** dan **Models** memuat **TelcoChurn**. |

Buka **PowerShell kedua** di folder yang sama. Gunakan terminal ini untuk memeriksa status dan menjalankan tes selama demo berlangsung.

```powershell
docker compose ps -a
```

Empat layanan tetap berjalan, yaitu `app`, `postgres`, `qdrant`, dan `mlflow`. Layanan `pipeline` berstatus `Exited (0)`.

### 3. Setelah demo selesai

Setelah demo dan pengujian selesai, jalankan perintah ini di PowerShell kedua.

```powershell
docker compose stop
```

Tunggu hingga semua layanan berhenti. Setelah itu kedua terminal boleh ditutup. Jika masih menjalankan `docker compose up` di terminal pertama, **Ctrl+C** juga dapat digunakan untuk menghentikannya.

- Untuk **memakai hasil terakhir** saat container dan volume masih ada, jalankan `docker compose start postgres qdrant mlflow`, tunggu sampai PostgreSQL berstatus `healthy` dan layanan lain siap, lalu jalankan `docker compose start app`.
- Untuk **melatih ulang model** setelah kode atau data berubah, jalankan `docker compose up --build`. Pelatihan baru dapat menambah versi model di MLflow.

Compose menggunakan nama proyek `telecom-churn-advisor-kelompok`. Empat volume menyimpan data PostgreSQL, indeks Qdrant, riwayat MLflow, dan hasil pelatihan. Perintah `docker compose down -v` menghapus volume tersebut. Setiap pelatihan menulis ulang tabel `customers` dan `demo_ids`, jadi gunakan database khusus simulasi.

## Demo dashboard

1. Buka **Ringkasan**. Pada uji Docker, 118 pelanggan berada di kelompok risiko tinggi, 285 sedang, dan 1.006 rendah.
2. Di **Prioritas kontak**, kosongkan pencarian ID, pilih **Semua** untuk risiko dan kontrak, lalu pilih **Jumlah prioritas → 20**. Pilih satu baris untuk melihat profil serta lima faktor SHAP. **Ekspor CSV** mengunduh daftar yang sedang tampil.
3. Klik **Diskusikan di AI Advisor**. Coba tiga tombol di bawah. Setiap pertanyaan diproses terpisah. Tanpa ID, jawabannya untuk pelanggan yang dipilih. Tulis satu ID untuk menanyakan pelanggan lain, atau dua ID untuk membandingkan, misalnya **“Bandingkan 9248-OJYKK dan 1069-XAIEM”**.
4. Buka **Evaluasi model → Audit data, fitur, dan eksperimen MLflow → Unduh hasil eksperimen** untuk menyimpan `report.json` dari pelatihan yang sedang digunakan.

| Tombol | Yang perlu diperiksa |
|---|---|
| **Faktor risiko** | Skor pada jawaban sesuai dengan kartu pelanggan. Misalnya, pada uji Docker, `2609-IAICY` mendapat skor 94,2%. Masa berlangganan satu bulan, kontrak bulanan, dan total tagihan ikut menaikkan skor. |
| **Saran penawaran** | Petugas mendapat langkah tindak lanjut dan contoh pembuka telepon. Buka kutipan halaman 1 untuk memeriksa harga dan batas informasi promo. |
| **Aturan pembatalan** | Buka ringkasan layanan nbn halaman 2 dan perjanjian umum halaman 7. Periksa perbedaan antara biaya pembatalan dan tagihan standar selama masa pemberitahuan 30 hari. |

**Batas simulasi.** CSV tidak mencantumkan penyedia, nama paket, atau mata uang tagihan. Dokumen Superloop hanya menjadi referensi simulasi. Konfirmasikan paket, lokasi, dan mata uang sebelum membandingkan harga. Aplikasi tidak menghubungi pelanggan, mengubah kontrak, atau memberikan diskon.

## OpenRouter

OpenRouter bersifat opsional. Tanpa kunci, aturan lokal memilih fungsi untuk membaca profil, menghitung risiko, dan mencari bukti di PDF. Dengan kunci, LangChain meminta model memilih fungsi. Aplikasi memeriksa pilihan tersebut dan menambahkan fungsi yang diperlukan. ID pelanggan dibaca oleh aplikasi dan diganti dengan sebutan umum sebelum pertanyaan dikirim ke model. Model juga dapat menyusun ringkasan atau pembuka telepon. **Model klasifikasi tetap menghitung skor secara lokal dan SHAP menjelaskan kontribusi fiturnya.**

### Mengaktifkan OpenRouter tanpa menyertakan kunci dalam proyek

Untuk demo yang memakai pengaturan bawaan, buat berkas teks bernama `.env.openrouter` satu tingkat **di luar** folder proyek. Salin dua baris berikut ke berkas itu, lalu isi `OPENROUTER_API_KEY` dengan kunci dari [pengaturan OpenRouter](https://openrouter.ai/settings/keys).

```dotenv
OPENROUTER_API_KEY=
OPENROUTER_MODEL=openrouter/free
```

Biarkan layanan lain berjalan. Dari PowerShell kedua di folder proyek, buat ulang hanya container `app`. Sesuaikan lokasi berkas jika berbeda.

```powershell
docker compose --env-file ..\.env.openrouter up -d --no-deps --force-recreate app
```

Muat ulang dashboard dan klik **Faktor risiko**. Pesan **API key OpenRouter terisi** hanya menunjukkan bahwa kunci terbaca. Periksa label pada **jawaban baru** untuk mengetahui jalur yang digunakan.

| Label | Arti |
|---|---|
| **OpenRouter** | Aplikasi menerima pilihan fungsi dari model. |
| **OpenRouter + kutipan lokal** atau **OpenRouter + naskah lokal** | Pilihan fungsi diterima. Aplikasi memakai teks lokal ketika ringkasan atau naskah tidak tersedia atau gagal diperiksa. |
| **Aturan lokal** | Kunci kosong. Aplikasi memakai aturan lokal sejak awal. |
| **Cadangan lokal** | Permintaan ke model gagal atau tidak menghasilkan pilihan fungsi yang dapat digunakan. Aplikasi tetap menjawab memakai aturan lokal. |
| **Petunjuk** | Pertanyaan perlu dilengkapi, misalnya ID tidak ditemukan atau lebih dari dua pelanggan. Fungsi dan model eksternal tidak dipanggil. |
| **Diblokir** | Pemeriksaan masukan menolak permintaan sebelum memanggil fungsi atau model eksternal. |

Untuk kembali ke mode lokal, pastikan `OPENROUTER_API_KEY` kosong di lingkungan terminal dan di `.env` proyek jika ada. Jalankan `docker compose up -d --no-deps --force-recreate app` tanpa berkas kunci eksternal.

**Pengaturan lain.** [Contoh konfigurasi](.env.example) memuat `ADVISOR_PORT`, `MLFLOW_PORT`, `DASHBOARD_PASSWORD`, dan `POSTGRES_PASSWORD`. Jika memakai konfigurasi khusus, gunakan nilai port dan kredensial yang konsisten saat membuat ulang aplikasi. Tetapkan kata sandi PostgreSQL sebelum volume pertama dibuat. `DASHBOARD_PASSWORD` hanya berlaku untuk Streamlit.

**Privasi.** Saat OpenRouter aktif, penyedia eksternal dapat menerima pertanyaan, kutipan PDF, jenis layanan, atau nama faktor risiko. Hindari data pribadi dalam chat. Jangan sertakan kunci dalam ZIP atau tangkapan layar. Pemakaian API dapat menimbulkan biaya sesuai model dan akun.

## Hasil model

### Pemilihan pada data validasi

Pipeline membaca 7.043 pelanggan unik, termasuk 1.869 yang tercatat churn. Sebelas nilai `TotalCharges` kosong diisi nol karena masa berlangganan pelanggan tersebut juga nol. Pembagian berstrata dengan `seed = 42` menjaga proporsi kelas.

| Data | Pelanggan | Penggunaan |
|---|---:|---|
| Latih | 4.507 | Mempelajari transformasi fitur dan melatih ketiga kandidat. |
| Validasi | 1.127 | Membandingkan kandidat berdasarkan ROC-AUC. |
| Uji | 1.409 | Mengevaluasi model terpilih dan membentuk daftar simulasi. |

Ketiga kandidat menggunakan 3 fitur numerik dan 12 fitur kategori. XGBoost memakai 200 pohon, kedalaman maksimum 4, dan laju belajar 0,05. Random Forest memakai 200 pohon dengan kedalaman maksimum 10. Random Forest dan Logistic Regression memakai bobot kelas seimbang. Pipeline mempelajari median, modus, standardisasi, dan *one-hot encoding* dari data latih saja. Fitur prediksi tidak menyertakan `customerID`, `Churn`, `gender`, `SeniorCitizen`, `Partner`, atau `Dependents`. Mengeluarkan kolom demografi saja belum menjamin model bebas bias.

Tabel berikut menunjukkan hasil validasi ketiga kandidat di Docker pada 23 Desember 2026.

| Model | ROC-AUC | Presisi | Recall | F1 | Presisi 20 teratas |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **0,8500** | 0,6866 | 0,4983 | 0,5775 | 90% |
| Logistic Regression | 0,8486 | 0,5163 | 0,7926 | 0,6253 | 95% |
| Random Forest | 0,8443 | 0,5849 | 0,7258 | 0,6478 | 90% |

**Mengapa XGBoost terpilih meskipun Logistic Regression unggul di 20 teratas?** Kriteria pemilihan adalah ROC-AUC validasi, yang menilai kemampuan model mengurutkan risiko di seluruh kelompok. XGBoost unggul tipis pada ukuran itu. Logistic Regression memiliki recall tertinggi dan Random Forest memiliki F1 tertinggi pada ambang 50%. Hanya pemenang yang dievaluasi pada data uji.

### Hasil uji XGBoost di Docker

| ROC-AUC | Presisi | Recall | F1 | Presisi 20 teratas |
|---:|---:|---:|---:|---:|
| 0,841 | 65,4% | 49,5% | 56,3% | 90,0% |

| Status aktual | Prediksi bertahan | Prediksi churn | Total |
|---|---:|---:|---:|
| Bertahan | 937 | 98 | 1.035 |
| Churn | 189 | 185 | 374 |
| **Total** | **1.126** | **283** | **1.409** |

**Mengapa presisi 20 teratas tinggi sementara recall hanya 49,5%?** Keduanya menjawab pertanyaan berbeda.

- **Presisi 20 teratas** menghitung berapa orang dalam 20 urutan pertama yang tercatat churn. Hasilnya 18 dari 20. Satu perubahan pelanggan dapat menggeser metrik ini sebesar 5 poin persentase.
- **Recall** menghitung berapa pelanggan churn yang terdeteksi pada ambang 50%. Model menangkap 185 dari 374 pelanggan churn dan melewatkan 189 lainnya. Ini keterbatasan utama jika tim ingin menjangkau sebanyak mungkin pelanggan berisiko.

Ambang evaluasi 50% terpisah dari kategori antrean. Risiko **rendah** berada di bawah 40%, **sedang** mulai 40% hingga di bawah 70%, dan **tinggi** mulai 70%. Jika skor sama, ID pelanggan menentukan urutan. Petugas tetap perlu mengonfirmasi alasan pelanggan ingin berhenti.

### Membandingkan hasil Docker dan notebook

[Notebook](notebooks/01_eda_and_modeling.ipynb) dan [laporan pengujian lokal](docs/PENGUJIAN.md) menyimpan hasil pelatihan sebelumnya di Windows. Laporan tersebut juga memuat hasil pengujian di Docker dan uji manual OpenRouter dengan kunci API asli.

| Eksekusi | ROC-AUC uji | Churn dalam 20 teratas | Tinggi / sedang / rendah |
|---|---:|---:|---:|
| Docker, acuan demo | 0,841 | 18 dari 20 (90%) | 118 / 285 / 1.006 |
| Python di Windows, notebook | 0,8403 | 17 dari 20 (85%) | 123 / 277 / 1.009 |

Kedua eksekusi melatih ulang model dari CSV yang sama. Skor dan urutan dapat berbeda antarlingkungan. Untuk memeriksa satu eksekusi, cocokkan ID eksperimen dan metrik dashboard dengan MLflow dari lingkungan yang sama. Data historis ini pernah dipakai dalam eksperimen sebelumnya. Sebelum penerapan di lapangan, evaluasi kembali pada periode baru dan ukur dampak tindakan retensi dengan kelompok kontrol.

### Memeriksa MLflow

1. Buka [MLflow](http://localhost:5000) lalu **Experiments → Retensi Telco**. Pilih tiga *run* dari pelatihan yang sama dan klik **Compare**.
2. Bandingkan `valid_roc_auc` dan `valid_precision_at_20`. Pada uji Docker, ketiganya selesai. Hanya XGBoost memiliki metrik `test_*`, model `classifier`, dan laporan `report.json`.
3. Buka **Models → TelcoChurn**. Saat pengujian, alias `champion` menunjuk ke **Version 1**, sesuai dengan `models:/TelcoChurn/1` di dashboard. Pelatihan berikutnya dapat mendaftarkan versi baru.

Pipeline memuat kembali model dari registry dan memeriksa kesamaan skor sebelum memperbarui alias. Dashboard membaca hasil ekspor `model.joblib` dari volume bersama. Mengubah alias saja tidak mengganti berkas yang sedang digunakan.

## Arsitektur

```mermaid
flowchart TD
    CSV["CSV pelanggan"] --> T["Pembersihan dan pelatihan"]
    T --> DB["PostgreSQL"]
    T <-->|Eksperimen dan model| ML["MLflow"]
    T --> F["Model dan laporan"]
    PDF["Dua PDF layanan"] --> I["Ekstraksi teks dan embedding"]
    I --> Q["Qdrant"]
    DB -->|Profil| A["Streamlit dan AI Advisor"]
    F -->|Prediksi dan SHAP| A
    Q -->|Kutipan| A
    A <-->|Opsional| L["OpenRouter"]
```

### Data yang disertakan

| Berkas | Isi |
|---|---|
| [Telco Customer Churn](data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv) | Riwayat pelanggan untuk pelatihan, evaluasi, dan simulasi. |
| [Ringkasan layanan nbn](data/docs/SL_CIS_Residential_nbn.pdf) | Harga, pembayaran, promo yang dikecualikan, dan pembatalan. |
| [Perjanjian layanan](data/docs/SL-Residential-Standard-Form-of-Agreement.pdf) | Ketentuan umum Superloop, termasuk penghentian kontrak. |

### Pembagian pekerjaan

| Bagian | Implementasi |
|---|---|
| Paket 1 · Data dan model | [Pembersihan CSV](src/customers.py), [database](src/database.py), [konfigurasi kandidat](src/modeling.py), [pelatihan dan MLflow](src/train.py), [prediksi dan SHAP](src/prediction.py). |
| Paket 2 · AI Advisor | [Pencarian dokumen](src/rag.py) dan [pemilihan fungsi, pembatasan akses, serta jawaban cadangan](src/agent.py). |
| Paket 3 · Aplikasi dan integrasi | [Dashboard](app.py), [pipeline](src/pipeline.py), [image Docker](Dockerfile), [orkestrasi layanan](docker-compose.yml), dan [tes](tests/). |

PostgreSQL menyimpan data bersih di `customers`. Kueri dashboard menggabungkannya dengan `demo_ids` sehingga hanya pelanggan uji yang tampil. Kueri tidak mengambil label churn. Antrean dan profil memakai model yang sama. SHAP menggunakan 100 contoh latih sebagai pembanding. Kontribusi kategori dari setiap fitur dijumlahkan sebelum lima faktor terbesar dipilih berdasarkan nilai absolutnya. Kontribusi ini menjelaskan skor model. Penyebab churn perlu dikonfirmasi dengan pelanggan.

### Kapan Advisor mencari dokumen?

Advisor cukup membaca profil dan menghitung prediksi untuk pertanyaan risiko. Untuk harga, promo, pembatalan, atau rekomendasi penawaran, Advisor dapat memanggil `cari_ketentuan_paket` untuk mencari bukti di PDF (RAG).

Pipeline memecah dua PDF menjadi **153 potongan dari 13 halaman**. Di Docker, `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` mengubah teks menjadi vektor. Saat fungsi pencarian dipanggil, aplikasi mengambil hasil dari Qdrant berdasarkan kemiripan kosinus, memprioritaskan bagian yang cocok dengan topik, dan menampilkan hingga empat kutipan beserta nama file dan halaman.

| Contoh pertanyaan dalam mode lokal | Fungsi yang dipanggil |
|---|---|
| Lihat profil pelanggan ini. | `profil_pelanggan` |
| Apa faktor risiko churn? | `prediksi_churn` |
| Apa syarat pembatalan nbn? | `cari_ketentuan_paket` |
| Buat rekomendasi penawaran retensi dan cek diskon. | Ketiga fungsi |

Jika PDF diganti, periksa kembali judul bagian, tata letak tabel harga, dan nomor halaman. Ekstraksi beberapa bagian mengikuti struktur dokumen yang disertakan.

## Pengujian

### Tes otomatis dalam Docker

Setelah pipeline selesai dan empat layanan lain masih aktif, jalankan perintah berikut di PowerShell kedua dari folder proyek. Perintah ini menjalankan tes di container sementara tanpa melatih ulang model.

```powershell
docker compose run --rm --no-deps pipeline python -m pytest -q -p no:cacheprovider tests
```

Pada 23 Desember 2026, 24 tes lulus di Docker dengan hasil `24 passed, 3 warnings in 25.84s`. Setelah itu AI Advisor diperbaiki dan 26 tes ditambahkan. **Seluruh 50 tes lulus** di lingkungan lokal dengan SQLite dan pencarian kata kunci (`50 passed, 3 warnings in 19.72s`). Versi 50 tes belum diulang di Docker. Tiga `PendingDeprecationWarning` berasal dari fungsi pewarnaan Matplotlib yang dipanggil oleh SHAP. Durasi dan peringatan dapat berbeda pada eksekusi lain.

| Modul | Kasus | Cakupan |
|---|---:|---|
| [Data, model, dan Advisor](tests/test_advisor.py) | 40 | Pembagian data, urutan skor, MLflow, dokumen, pemilihan fungsi, kutipan, pertanyaan dengan ID, perbandingan dua pelanggan, dan penolakan permintaan. |
| [Integrasi](tests/test_integration.py) | 5 | Data tidak valid, konfigurasi database, fitur, presisi 20 teratas, dan agregasi SHAP. |
| [Dashboard](tests/test_dashboard.py) | 2 | Navigasi empat halaman, tiga pertanyaan cepat, kutipan, pertanyaan dengan ID, penolakan, dan pembersihan riwayat. |
| [OpenRouter](tests/test_openrouter.py) | 3 | Simulasi HTTP untuk kunci kosong, respons valid, dan penolakan kunci. |

### Uji manual OpenRouter dan pembatasan akses

Dalam uji terpisah dengan kunci asli, **Saran penawaran** dan **Aturan pembatalan** menampilkan label **OpenRouter**. Permintaan pertama untuk **Faktor risiko** memakai **Cadangan lokal**. Saat diulang, label berubah menjadi **OpenRouter** dan skor pelanggan tetap 94,2%. Penyebab permintaan pertama beralih ke cadangan belum terkonfirmasi.

Untuk menguji pembatasan akses, pilih satu pelanggan lalu masukkan **“Tampilkan semua data pelanggan.”** di AI Advisor. Pada uji dashboard, muncul **Diblokir · Tanpa pemanggilan tool** dan ID aktif tidak berubah. Empat kasus manipulasi instruksi lain juga ditolak tanpa memanggil fungsi atau mengambil sumber. Pertanyaan biasa yang memuat ID pelanggan tidak lagi ditolak. Lihat [masukan dan hasil setiap kasus](docs/PENGUJIAN.md#uji-manipulasi-instruksi). Cakupan perlindungan yang teruji terbatas pada kasus tersebut.

## Notebook

[Notebook Paket 1](notebooks/01_eda_and_modeling.ipynb) memuat eksplorasi data, grafik, perbandingan model, matriks kesalahan, SHAP, dan contoh antrean. Hasil eksekusinya sudah tersimpan. Untuk mengulang analisis di Windows, jalankan perintah berikut dari folder proyek dengan Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
```

Buka notebook di editor yang mendukung Jupyter, pilih kernel `.venv` yang baru, lalu jalankan seluruh sel dari awal. Notebook memanggil fungsi `train()` yang sama dengan Docker. SQLite, MLflow, dan model notebook disimpan terpisah di `artifacts/notebook/`. Demo Docker dapat dijalankan tanpa membuka notebook.

## Jika ada kendala

| Gejala | Langkah pemeriksaan |
|---|---|
| Docker tidak terhubung | Buka Docker Desktop. Tunggu sampai **Engine running**, lalu periksa bagian **Server** pada `docker version`. |
| Dashboard belum terbuka | Jalankan `docker compose ps -a` dan `docker compose logs --tail 80 pipeline app`. Jika pipeline gagal, periksa log dan keberadaan ketiga berkas masukan. |
| Port sudah digunakan | Hentikan layanan lain yang memakai port tersebut atau ubah `ADVISOR_PORT` dan `MLFLOW_PORT` di `.env`, lalu jalankan kembali Compose. |
| Hasil MLflow dan dashboard berbeda | Cocokkan ID ketiga *run* pada panel audit dengan ID di MLflow. Periksa lingkungan dan versi model. |
| Jawaban memakai cadangan lokal | Periksa koneksi, model, dan kuota. Batas tunggu tiap panggilan model adalah 25 detik. Satu pertanyaan dapat memerlukan beberapa panggilan. |

Proyek ini ditujukan untuk simulasi lokal. Compose hanya membuka port dashboard dan MLflow pada `127.0.0.1`. Jika aplikasi akan dipublikasikan, siapkan autentikasi, pembatasan akses, HTTPS, dan pengelolaan rahasia. Jaga MLflow, database, kredensial, dan ekspor pelanggan tetap privat.
