# CineMatch

Prototype aplikasi web rekomendasi film berbasis percakapan. Project ini mengimplementasikan **konsep NBCRS** (*Neighborhood-Based Collaborative Filtering for Conversational Recommendation*; Xie dkk., RecSys '24), yaitu komponen neighborhood-based (NB) tanpa training.

> **Penting:** ini *prototype implementasi konsep*, **bukan replikasi penuh eksperimen paper**. Dataset olahan, pembentukan konteks dan item, protokol evaluasi, serta jumlah dialog berbeda dari paper. Komponen model-based (MB) dan kombinasi NB+M tidak diimplementasikan. Angka hasil di sini tidak boleh dibaca sebagai angka paper.

## Cara kerja

1. Pengguna menulis preferensi film dalam **bahasa Inggris**.
2. Query diubah menjadi sentence embedding (`all-MiniLM-L6-v2`, CPU).
3. Cosine similarity dihitung terhadap konteks 9.566 percakapan ReDial (train).
4. Diambil **top-k percakapan tetangga** (bawaan k = 90).
5. **Voting:** skor film = jumlah tetangga yang menyarankan film itu (bobot 1 per kemunculan). Seri diurutkan dari jumlah similarity tetangga pendukung, lalu `movie_id`.
6. Ditampilkan **Top-N film** (bawaan N = 10) beserta panel percakapan tetangga dan penjelasan berbasis suara.

Embedding hanya dipakai untuk mencari percakapan yang mirip. Peringkat film berasal dari voting atas film yang disarankan di percakapan tetangga.

Dua tambahan di atas NB dasar (keduanya aktif di aplikasi, lihat bagian "Preferensi negatif"):

- **K29**: suara dari film yang ditolak pencarinya (`liked = 0`) di percakapan tetangga tidak dihitung.
- **K30**: film yang ditolak pengguna (lewat teks atau tombol **Don't Like**) disembunyikan selama sesi itu.

## Data

- **ReDial** (Li dkk., NeurIPS 2018), lisensi **CC BY 4.0**: <https://redialdata.github.io/website/>
- Data mentah: 10.006 dialog train dan 1.342 dialog test (`data/raw/`, tidak diubah).
- Preprocessing (`scripts/preprocess_redial.py`), keputusan prototype:
  - **Item** = film dengan `suggested = 1` pada `initiatorQuestions` **dan** `respondentQuestions` (kedua peserta sepakat), berjudul valid.
  - **Konteks** = pesan *seeker* sebelum pesan pertama yang menyebut film saran, dengan token `@ID` diganti judul film.
  - Dialog tanpa item saran valid atau berkonteks kosong dibuang.
  - Hasil: **9.566** dialog train (dari 10.006) dan **1.229** dialog test (dari 1.342); 33.246 dan 4.001 pasangan (dialog, item).
- Rincian pembuangan: `docs/preprocess_report.txt`.
- `data/` tidak di-upload ke GitHub. Semua berkas di dalamnya dibuat ulang dengan langkah "Menjalankan dari nol".

## Hasil evaluasi

Protokol lengkap: `docs/evaluation_protocol.md`. Ringkas: query = konteks satu dialog test; item relevan = semua item dialog itu; Recall@K dirata-rata per dialog (macro); k dipilih pada validasi (20% dari train, seed 42) lalu test dievaluasi satu kali (datastore = seluruh train).

Hasil pada **1.229 dialog test**, persen, rata-rata ± standard error, k = 90:

| Metode | Recall@1 | Recall@5 | Recall@20 | Hit@20 |
|---|---|---|---|---|
| NB zero-shot (k = 90) | 2,40 ± 0,28 | 8,64 ± 0,52 | 19,35 ± 0,77 | 42,72 ± 1,41 |
| Popularitas (baseline) | 1,35 ± 0,21 | 3,93 ± 0,35 | 9,23 ± 0,54 | 24,33 ± 1,22 |
| Plafon (batas atas rata-rata) | 36,64 | 99,10 | 100,00 | - |

Catatan membaca hasil:

- **Plafon** menunjukkan Recall tertinggi yang mungkin per dialog (rata-rata ada sekitar 3,3 film relevan per dialog), sehingga Recall@1 rendah sebagian karena struktur data. Plafon realistis (hanya film yang ada di train yang bisa ditebak): 35,74 / 90,37 / 91,00 untuk Recall@1 / 5 / 20.
- **k = 90** dipilih dari validasi (Recall@20 validasi 26,28%). Untuk k antara 60 dan 150 selisihnya kecil dibanding standard error, jadi k = 90 bukan puncak yang tegas.
- Recall pada validasi lebih tinggi daripada test (26,28 vs 19,35 untuk Recall@20). Dugaan penyebabnya belum diuji; angka test adalah hasil resmi.
- **Tidak sebanding langsung dengan paper** (definisi item dan konteks, jumlah dialog, dan protokol berbeda). Jangan menyimpulkan hasil ini lebih baik atau lebih buruk dari paper.
- Detail lengkap (semua nilai k, Hit@1/5, diagnostik): `docs/evaluation_report.txt` dan `docs/evaluation_results.csv`.
- Waktu respons API diukur di satu komputer (CPU saja): median 24 ms untuk satu query yang diulang 20 kali, termasuk HTTP lokal, **tanpa** analisis sentimen (`docs/smoke_test_report.txt`). Analisis sentimen K30 menambah waktu (lihat di bawah). Bukan klaim umum.

## Preferensi negatif (K29 dan K30)

**Tidak satu pun dari fitur ini diklaim meningkatkan Recall atau akurasi.** Recall@20 tetap sekitar 26,28 (validasi) dan 19,35 (test). Manfaatnya pada perilaku sistem: film yang jelas ditolak pengguna tidak ditampilkan.

### K30: sentimen pada query (per sesi)

CineMatch menyembunyikan film yang Anda tolak, baik lewat teks maupun tombol. Contoh: "I hated Get Out, give me something scary". Efeknya hanya pada sesi Anda; pengguna lain tidak terpengaruh.

Perilaku dalam satu sesi:

| Tindakan pengguna | Yang terjadi |
|---|---|
| Menolak film di teks, atau klik **Don't Like** | Film disembunyikan dan diingat pada query berikutnya; muncul pemberitahuan |
| Memuji film tersembunyi di teks, atau menyebutnya secara netral | Muncul tawaran **"Tampilkan lagi?"**; film tidak dibuka tanpa jawaban |
| Klik **Ya, tampilkan**, **Like**, atau **Reset** | Film tidak disembunyikan lagi |
| Menolak di teks film yang sebelumnya di-**Like** | Penolakan terbaru yang berlaku |
| Klik **Mulai sesi baru** | Semua preferensi dikosongkan |

Film yang dibuka lagi tidak otomatis masuk Top-N; peringkatnya tetap ditentukan suara tetangga.

**Similar Conversations:** percakapan yang *menyarankan* film tersembunyi, atau yang teksnya *menyebut* film itu, dibuang sebelum voting dan diganti percakapan berikutnya yang paling mirip. Judul tanpa tahun yang sangat pendek atau umum tidak dicocokkan pada teks percakapan.

**Like:** percakapan yang menyarankan film ber-Like didahulukan, paling banyak setengah dari k (pilihan desain, tidak dituning), agar query tetap berpengaruh. Evaluasi resmi tidak memakai Like.

Cara kerja:

1. Judul film pada query dicocokkan dengan daftar judul di datastore. Judul ≥ 5 huruf dikenali tanpa peduli huruf besar-kecil; judul 3–4 huruf harus persis; judul ≤ 2 huruf dan judul angka tidak dikenali.
2. **Aturan judul umum:** 58 judul yang hampir selalu muncul **tanpa tahun** di data train (contoh: "They", "Romance", "Sad Movie") dilewati bila ditulis tanpa tahun; dengan tahun, mis. "They (2002)", tetap dikenali. Daftar ada di `backend/app/generic_titles.txt` (dibuat oleh `scripts/export_generic_titles.py`). Akibatnya "I hated They" tanpa tahun tidak menyembunyikan film itu.
3. Query dipecah menjadi klausa. Untuk setiap pasangan (klausa, judul), model **ABSA** (`yangheng/deberta-v3-base-absa-v1.1`) menilai sentimen terhadap judul itu. Tahun `(YYYY)` dibuang dari klausa dan target; maksimal 10 pasangan per permintaan.
4. Hanya label persis `NEGATIVE` yang menyebabkan film disembunyikan.
5. **Cadangan:** bila ABSA gagal dimuat atau dijalankan, dipakai model Cardiff RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`, ambang netral 0,70) per klausa. Bila itu juga gagal, rekomendasi tetap diberikan tanpa pengecualian dari query.

Hasil terukur (validasi, bukan klaim akurasi sistem):

- Deteksi film tidak disukai pada proksi gold validasi (label `liked` ReDial, **26 negatif dari 1.373 sebutan**, bukan anotasi manusia), bentuk tanpa tahun yang dipakai aplikasi: F1 0,586 (ABSA) vs 0,346 (Cardiff). Interval ketidakpastian lebar.
- Pada ranking validasi (1.913 query), film ditolak masih muncul di Top-20 pada 3 kasus dengan ABSA, 5 dengan Cardiff, dan 8 tanpa pengecualian; Recall@20 tidak berubah.
- Mengganti embedding (`all-mpnet-base-v2`, `bge-base-en-v1.5`) tidak memberi peningkatan Recall yang bermakna di validasi.

Waktu dan memori: permintaan pertama yang memuat judul film menunggu model dimuat (sekitar 21 detik pada satu laptop; pemanasan otomatis berjalan di latar saat server mulai, matikan dengan variabel lingkungan `CINEMATCH_WARMUP_ABSA=0`). ABSA sekitar 153 ms per pasangan (CPU, satu laptop); bobotnya sekitar 738 MB. Penggunaan memori belum diukur.

### K29: saring suara film yang tidak disukai (datastore)

Sistem asli menghitung suara dari semua film saran di percakapan tetangga. K29 tidak menghitung film yang ditolak (`liked = 0`) oleh pencarinya pada percakapan itu (1.947 dari 33.246 suara train). Aktif di aplikasi bila `data/processed/pairs_liked.csv` ada; bila tidak, muncul peringatan dan sistem memakai NB asli. Efek pada Recall tidak terukur (selisih di dalam kesalahan baku). Rincian: `docs/decisions.md` (K29) dan `docs/evaluation_report_liked.txt`.

## Persyaratan

Diuji di **Windows** dengan Python 3.14.6 dan Node.js v24.19.0. Versi library Python terkunci di `requirements.txt` (termasuk `sentencepiece` dan `protobuf` untuk ABSA). Tidak membutuhkan GPU. Vite membutuhkan Node.js 20.19+ atau 22.12+. Beberapa paket Python memakai versi yang berhasil dimuat pada Windows dengan Smart App Control aktif; ini tidak menjamin semua komputer menerima binary yang sama.

Ruang disk: model diunduh otomatis saat pertama kali dipakai (embedding MiniLM, Cardiff sekitar 500 MB, ABSA sekitar 738 MB).

## Menjalankan dari nol

Semua perintah di PowerShell, dari folder proyek (`cinematch`).

**1. Lingkungan Python**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` sudah memuat `--extra-index-url https://download.pytorch.org/whl/cpu` dan `torch==2.14.1+cpu`. Bila instalasi torch gagal, pasang dulu secara terpisah:

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1+cpu"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Unduh data ReDial** (CC BY 4.0)

```powershell
New-Item -ItemType Directory -Force -Path data\raw\redial
Invoke-WebRequest -Uri "https://github.com/ReDialData/website/raw/data/redial_dataset.zip" -OutFile data\raw\redial_dataset.zip
Expand-Archive -Path data\raw\redial_dataset.zip -DestinationPath data\raw\redial -Force
```

**3. Preprocessing, embedding, dan label `liked`**

```powershell
.\.venv\Scripts\python.exe scripts\preprocess_redial.py
.\.venv\Scripts\python.exe scripts\build_embeddings.py
.\.venv\Scripts\python.exe scripts\add_liked.py
```

`add_liked.py` membuat `data/processed/pairs_liked.csv` yang dibutuhkan K29. Model embedding diunduh otomatis saat pertama kali dipakai.

**4. Tes**

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -q
```

Jalankan dari folder proyek (bukan dari `frontend`), karena pengaturan ada di `pytest.ini`. Pada 23 Desember 2026 tercatat **228 passed**, sebelum tes penyaringan teks percakapan dan batas Like ditambahkan. Tes tidak memuat model ABSA/Cardiff asli (memakai pengganti palsu).

**5. Evaluasi (opsional, butuh beberapa menit)**

```powershell
.\.venv\Scripts\python.exe scripts\run_evaluation.py
.\.venv\Scripts\python.exe scripts\run_evaluation_liked.py
```

Hasil baru: `docs/evaluation_report_ranking.txt`, `docs/evaluation_results_ranking.csv` (termasuk NDCG/MRR sebagai metrik tambahan kelompok), dan `docs/evaluation_report_liked.txt` untuk K29. Arsip lama `docs/evaluation_report.txt` dan `docs/evaluation_results.csv` tidak ditimpa.

**6. Menjalankan aplikasi** (dua jendela PowerShell)

Jendela 1, backend (folder proyek):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000
```

Tunggu pesan `Application startup complete.`. Cek di <http://127.0.0.1:8000/health> atau dokumentasi API di <http://127.0.0.1:8000/docs>. Bila log memuat peringatan "ABSA gagal", K30 memakai Cardiff sebagai cadangan.

Jendela 2, frontend:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Buka <http://localhost:5173> (harus persis alamat ini; backend hanya mengizinkan origin `localhost` dan `127.0.0.1` pada port 5173 dan 3000). Alamat backend dapat diganti dengan variabel lingkungan `VITE_API_URL`.

**7. Smoke test end-to-end (opsional; backend harus menyala)**

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test_api.py
```

## Penggunaan API

`POST /recommend` dengan body JSON:

| Field | Bawaan | Batas |
|---|---|---|
| `query` | (wajib) | maksimal 1.000 karakter |
| `k` | 90 | 1 sampai 200 |
| `n` | 10 | 1 sampai 50 |
| `show_neighbors` | 10 | 0 sampai 50 |
| `excluded_movie_ids` | `[]` | maksimal 200 ID (tombol Don't Like) |
| `liked_movie_ids` | `[]` | maksimal 200 ID (tombol Like) |
| `automatic_preferences` | `[]` | maksimal 200 entri (penolakan dari teks) |

Query kosong menghasilkan HTTP 200 dengan `status: "empty_query"`. Masukan di luar batas ditolak dengan HTTP 422.

Respons memuat:

- `excluded_movies`: semua film yang disembunyikan pada permintaan ini.
- `detected_disliked_movies` dan `detected_liked_movies`: film yang dinilai negatif atau positif pada query ini.
- `automatic_preferences`: penolakan dari teks yang harus dikirim lagi pada permintaan berikutnya.

Backend **tidak menyimpan state**. Frontend menyimpan preferensi di `sessionStorage` (kunci `cinematch.preferences.v1`), sehingga bertahan saat halaman di-refresh dalam tab yang sama dan hilang saat tab ditutup atau sesi baru dimulai. Konfirmasi "Tampilkan lagi?" ditangani di frontend: pada API, penilaian positif langsung menghapus penolakan dari `automatic_preferences`.

`POST /sentiment` (`{"text": "..."}`) mengembalikan label sentimen keseluruhan (model Cardiff). Hanya untuk badge tampilan; tidak memengaruhi ranking.

## Struktur folder

```text
cinematch/
├── backend/
│   ├── app/
│   │   ├── main.py                  # API FastAPI
│   │   ├── schemas.py               # bentuk permintaan/balasan
│   │   ├── generic_titles.txt       # daftar judul umum (K30)
│   │   └── services/
│   │       ├── nb.py                # retrieval + voting (inti NB)
│   │       ├── recommender.py       # pembungkus query teks, K29 aktif di sini
│   │       ├── evaluation.py        # Recall@K, baseline, pembagian validasi
│   │       ├── liked_filter.py      # K29: saring suara liked=0
│   │       ├── dislike_metric.py    # metrik film ditolak muncul di hasil
│   │       ├── sentiment.py         # Cardiff (badge dan cadangan K30)
│   │       ├── absa.py              # ABSA DeBERTa (jalur utama K30)
│   │       ├── preferences.py       # preferensi otomatis per sesi
│   │       ├── context_filter.py    # saring teks percakapan yang menyebut film ditolak
│   │       └── query_sentiment.py   # K30: cocokkan judul, klausa, pengecualian
│   └── tests/                       # test_nb, test_recommender, test_evaluation, test_api,
│                                    # test_api_excluded, test_absa, test_query_sentiment*, dll.
├── data/
│   ├── raw/redial/                  # data mentah (tidak diubah)
│   ├── processed/                   # pairs.csv, pairs_liked.csv, conversations.csv
│   └── embeddings/                  # train_emb.npy, test_emb.npy
├── docs/                            # decisions.md, evaluation_protocol.md, laporan-laporan
├── frontend/                        # React + Vite
├── scripts/                         # preprocessing, embedding, evaluasi, analisis K30, demo, smoke test
├── pytest.ini
├── requirements.txt
└── README.md
```

## Keterbatasan

- **Hanya bahasa Inggris** (data dan model berbahasa Inggris). Pada uji manual, query bahasa Indonesia menghasilkan rekomendasi yang tidak masuk akal.
- Sistem hanya mencocokkan **kemiripan teks lalu menghitung suara**, sehingga tidak memahami syarat seperti negasi ("tanpa banyak kekerasan").
- **K30 tidak sempurna:** opini lawan bicara, kalimat umum, sarkasme atau slang bernada pujian, dan penolakan di giliran lain bisa terlewat atau keliru; hanya film yang ada di data yang dikenali; judul sangat pendek (mis. "It") tidak dikenali; ketidaksukaan genre ("I hate horror") tidak ditangani. Aturan judul umum bisa melewatkan penolakan yang sah bila judul ditulis tanpa tahun. Evaluasinya memakai proksi gold dengan hanya 26 negatif dan bukan anotasi manusia, serta **tidak diklaim meningkatkan akurasi**.
- ABSA butuh sekitar 738 MB bobot dan menambah waktu respons; memori belum diukur.
- **`top_similarity` bukan ukuran keyakinan.** Query "hi" mendapat 1,000 karena ada konteks train berisi sapaan saja. Belum ada ambang keyakinan di MVP.
- Pada query yang tidak bermakna, film yang sama (misalnya Black Panther atau It) sering muncul teratas. Ini pengamatan pada sebelas query, dugaan penyebabnya belum diuji.
- Evaluasi hanya memakai **1.229 dari 1.342** dialog test, satu pembagian validasi dengan satu seed, dan datastore tuning (80%) lebih kecil daripada datastore akhir.
- Judul sama dengan ID berbeda **tidak digabung**, sehingga Top-N bisa memuat dua entri untuk film yang sama dan Recall bisa sedikit terpotong.
- Hanya satu dataset (ReDial). Tidak ada login, personalisasi lintas sesi, ataupun deployment produksi.

## Dokumentasi lain

- `docs/decisions.md`: seluruh keputusan (K1 sampai K30), hasil tiap tahap, dan pengamatan.
- `docs/evaluation_protocol.md`: protokol evaluasi.
- `docs/*_report.txt` dan `docs/*_output.txt`: keluaran skrip.

## Atribusi dan referensi

- Zhouhang Xie, Junda Wu, Hyunsik Jeon, Zhankui He, Harald Steck, Rahul Jha, Dawen Liang, Nathan Kallus, Julian McAuley. 2024. *Neighborhood-Based Collaborative Filtering for Conversational Recommendation.* RecSys '24. <https://doi.org/10.1145/3640457.3688191>
- Raymond Li, Samira Ebrahimi Kahou, Hannes Schulz, Vincent Michalski, Laurent Charlin, Chris Pal. 2018. *Towards Deep Conversational Recommendations.* NeurIPS 31. Dataset ReDial, lisensi CC BY 4.0.
- Model embedding: `sentence-transformers/all-MiniLM-L6-v2`.
- Model sentimen: `cardiffnlp/twitter-roberta-base-sentiment-latest` (Cardiff NLP) dan `yangheng/deberta-v3-base-absa-v1.1` (ABSA).
