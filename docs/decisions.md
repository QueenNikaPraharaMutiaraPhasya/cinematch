# Catatan Keputusan CineMatch

Project ini adalah prototype implementasi konsep NBCRS, bukan replikasi penuh paper.

## Lingkungan
- OS: Windows
- Python: Python 3.14.5
- Hardware: CPU saja (GPU terintegrasi, tidak dipakai)

## Keputusan
- Bahasa query: Inggris
- Embedding: all-MiniLM-L6-v2 (juga encoder default paper, tercantum di catatan kaki paper)
- Metode: NB tanpa training (bobot w_i = 1, seperti implementasi paper)
- Backend: FastAPI | Frontend: React
- Dataset: ReDial (CC BY 4.0), file mentah di data/raw/redial/: train_data.jsonl (10006 dialog), test_data.jsonl (1342 dialog), plus file movies_*
- Format item: lihat "Keputusan data v1" di bawah.
- Nilai k: belum diputuskan (paper menguji {1, 5, 30, 60, 90, 120, 150})

## Selesai
- [x] Tugas 0.1: environment dan model embedding berjalan
- [x] Tugas 0.2: struktur folder dan requirements.txt
- [x] Tugas 1.1: ReDial terunduh dan terperiksa.
- [x] Tugas 1.1: ReDial terunduh dan terperiksa
- [x] Tugas 1.2: struktur data dieksplorasi
- [x] Tugas 1.3: keputusan item dan konteks (v1)
- [x] Fase 1 (dataset dan keputusan data)
- [x] Tugas 2.1: preprocessing
- [x] Tugas 3.1: embedding konteks
- [x] Tugas 4.1: modul NB
- [x] Tugas 4.2: query teks bebas
- [x] Fase 5: tes otomatis (24 lulus)
- [x] Fase 6: evaluasi (protokol, fungsi, hasil)
- [x] Tugas 7.1: backend FastAPI
- [x] Tugas 7.1 dan 7.2: backend dan tes API
- [x] Tugas 8.1: kerangka React
- [x] Tugas 8.2: tampilan CineMatch
- [x] Fase 9: tes end-to-end (pytest, smoke test 211 pemeriksaan, uji manual UI)

## Berikutnya
-  Fase 9: tes end-to-end (9.1), lalu 9.2 sinyal keyakinan (opsional)

## Temuan data ReDial (Tugas 1.2)
- Train 10006 dialog, test 1342 dialog; movieMentions berupa dict ID -> judul.
- Anomali train: dialog 1973 (movieMentions list kosong); movie_id 50 berjudul null (dialog 1382, 4186); token @115908 di dialog 1382 tidak ada di movieMentions.
- Judul kembar (ID berbeda): 559 dialog train, 99 dialog test (belum diperiksa).
- 414 dari 2007 ID film test tidak pernah muncul di train.
- Arti label (datasheet ReDial): suggested 0 = disebut seeker, 1 = saran recommender.
- Usulan (belum final): item = suggested==1; konteks = pesan seeker sebelum rekomendasi pertama.


## Keputusan data v1 (keputusan prototype, bukan konfigurasi paper)
- K1: film dihitung sebagai saran jika suggested=1 di initiatorQuestions DAN respondentQuestions. Alasan: himpunan saran berbeda di ~24% dialog (2371/10006 train, 329/1342 test); sebab perbedaan belum diketahui. Varian pembanding: initiator saja.
- K2: item per dialog = film hasil K1, ID unik, judul valid. Dialog tanpa item dibuang. (Aturan sementara "initiator saja": 142 train, 32 test tanpa item; angka final di Fase 2.)
- K3: konteks = pesan seeker sebelum pesan pertama yang menyebut film dari K1, @ID diganti judul, spasi dirapikan. Dialog berkonteks kosong dibuang. (Sementara: 210 train, 58 test; final di Fase 2.)
- K4: dialog 1973 dan film ID 50 (judul null) dibuang lewat aturan K2. Judul tidak dikarang.
- K5: judul kembar tidak digabung di MVP (578 "tahun berbeda", 97 "salah satu tanpa tahun", 4 "tahun sama"). Kandidat perbaikan: alias berbasis bukti dalam dialog.
- K6: data olahan satu baris per (conversation_id, movie_id): split, conversation_id, context, movie_id, movie_title.
- K7: train = datastore tetangga; test hanya evaluasi; nilai k ditentukan di Fase 6.
- Batas atas teoretis (aturan sementara): 4100 dari 4518 pasangan test (90,7%) bisa tercapai; hanya batas atas.
- Keterbatasan: Top-N bisa memuat dua entri untuk film yang sama; Recall bisa terpotong oleh ID ganda.


## Hasil preprocessing (Tugas 2.1, scripts/preprocess_redial.py)
- Train: 10006 dialog mentah -> 9566 dipakai (dibuang 440: 272 tanpa item saran valid, 167 konteks kosong, 1 movieMentions tidak valid). 33246 pasangan, 5272 film unik.
- Test: 1342 -> 1229 dipakai (dibuang 113: 61 tanpa item saran valid, 52 konteks kosong). 4001 pasangan, 1482 film unik.
- Validasi: 0 pasangan duplikat, 0 konteks kosong, 0 judul kosong, 0 conversation_id yang sama di train dan test.
- Batas atas teoretis: 3636/4001 (90,9%) pasangan test punya film yang juga item di train (menggantikan angka sementara 4100/4518). Bukan hasil model.
- Judul item sama dengan judul film di konteks (ID beda): 41 pasangan train, 8 pasangan test; belum tentu duplikat (bisa remake). K5 dipertahankan, tanpa alias di MVP.
- Bug lama (conversationId bertipe str, bukan angka) sudah diperbaiki di skrip preprocessing.
- Keterbatasan: evaluasi hanya pada 1229 dari 1342 dialog test (91,6%); konteks pendek (min 1 kata) dapat melemahkan retrieval.
- K8: embedding all-MiniLM-L6-v2 (CPU), ternormalisasi (norma 1), float32, satu embedding per percakapan.


## Hasil embedding (Tugas 3.1)
- 9566 konteks train dan 1229 konteks test dienkode: train (9566, 384), test (1229, 384), float32, norma 1, tanpa NaN/Inf; kesejajaran baris terverifikasi (enkode ulang cocok).
- Model max_seq_length = 256 token; konteks terpanjang 114 kata. Belum diverifikasi apakah ada konteks yang terpotong (tindak lanjut).
- Uji kasar (1 contoh, bukan evaluasi): tetangga #1 mirip (sim 0,869), #2 dan #3 kurang relevan topiknya.
- K9 (keputusan prototype): skor item = jumlah suara (w_i = 1, seperti paper); seri diurutkan dari jumlah similarity tetangga pendukung, lalu movie_id. Paper tidak menyebut aturan seri.
- Modul NB: backend/app/services/nb.py. k=10 untuk demo; nilai final di Fase 6.


## Hasil demo NB (Tugas 4.1)
- Mekanisme terverifikasi: sanity lolos; aritmetika voting dicek manual pada 4 contoh, cocok.
- Observasi 3 contoh (bukan evaluasi): item sebenarnya tidak ada di Top-5; suara tertinggi 2/10.
- Pembanding (paper, protokol berbeda, bukan target): NBCRS Zero-Shot di Redial Recall@1/5/20 = 1,46 / 6,64 / 16,34 (%).
- Hipotesis untuk diuji di Fase 6: (1) tahun dalam judul memengaruhi kemiripan, uji konteks tanpa tahun; (2) kalimat pembuka seragam mendominasi embedding; (3) konteks dipotong sebelum rekomendasi pertama, tetapi target mencakup semua saran, sehingga item belakangan sulit diprediksi (dugaan, belum diverifikasi).
- K10: query hanya dirapikan spasinya. K11: query kosong -> status empty_query; top_similarity selalu dikembalikan; ambang similarity rendah dan fallback ke popularitas diputuskan di Fase 6 dari distribusi data.
- Batas bahasa: hanya query Inggris.


## Hasil demo query teks (Tugas 4.2)
- Panjang token: maks 163 (train) dan 147 (test), batas model 256; 0 konteks terpotong.
- Query kosong tertangani (status empty_query, tanpa error).
- top_similarity: query bermakna 0,727-0,818; "asdfgh qwerty" 0,315; "hi" 1,000 (ada konteks train berisi sapaan saja). Jadi top_similarity SAJA bukan sinyal keyakinan yang andal.
- K11 (revisi): tidak ada ambang similarity di MVP. Kandidat sinyal yang diuji di Fase 6: suara tertinggi / k, panjang konteks, top_similarity. Jumlah konteks train yang sangat pendek belum diukur.
- Rekomendasi untuk "hi" dan teks acak praktis arbitrer (suara tertinggi 2-3 dari 10); UI harus menampilkan similarity dan suara, bukan klaim keyakinan.
- Keterbatasan (sifat rancangan): NB tidak memahami syarat/negasi seperti "tanpa banyak kekerasan"; hanya mencocokkan kemiripan teks lalu menghitung suara.

## Tes otomatis (Tugas 5.1)
- python -m pytest -v: 24 passed (15,34 s), tanpa skipped/failed; termasuk 4 tes data ReDial asli. Python 3.14.5, pytest 9.2.0.

## Protokol evaluasi (Tugas 6.1)
- Rancangan lengkap: docs/evaluation_protocol.md (K12-K18), disetujui pengguna pada 2026-11-06.
- Ringkas: query = konteks dialog; relevan = semua item K1; Recall@{1,5,20} macro + Hit@K + plafon; baseline popularitas; tuning k pada validasi 80/20 (seed 42); evaluasi akhir pada 1229 dialog test dengan datastore train penuh.


## Fungsi evaluasi (Tugas 6.2)
- K12-K18 disetujui; protokol terkunci.
- K19: standard error = simpangan baku sampel (ddof=1) / akar n.
- Modul: backend/app/services/evaluation.py (memakai nb.recommend yang sama dengan aplikasi).
- Konstanta protokol: KS = (1, 5, 20), N_LIST = 20, GRID_K = (1, 5, 10, 30, 60, 90, 120, 150), VAL_FRAC = 0.2, SEED = 42.

- python -m pytest -v: 46 passed (Tugas 6.2: 24 tes lama + 22 tes evaluasi).


## Tes fungsi evaluasi (Tugas 6.2)
- python -m pytest -v: 46 passed (12,86 s): 24 tes lama + 22 tes evaluasi.
- Tugas 6.3 (evaluasi sungguhan) menyusul; k belum dipilih.


## Hasil evaluasi (Tugas 6.3; scripts/run_evaluation.py; docs/evaluation_report.txt)
- Protokol K12-K19 dijalankan tanpa perubahan. Validasi: datastore sementara 7653, query 1913 (seed 42). Test: 1229 query, datastore 9566.
- k terpilih = 90 (Recall@20 validasi 26,28%). k=60..150 selisihnya kecil dibanding standard error (~0,67).
- Test, NB zero-shot k=90 (persen, rata-rata +- SE): Recall@1/5/20 = 2,40 +- 0,28 / 8,64 +- 0,52 / 19,35 +- 0,77; Hit@1/5/20 = 7,40 / 22,86 / 42,72.
- Test, Popularitas: Recall@1/5/20 = 1,35 +- 0,21 / 3,93 +- 0,35 / 9,23 +- 0,54; Hit@1/5/20 = 4,15 / 11,55 / 24,33.
- Plafon: Recall@1/5/20 = 36,64 / 99,10 / 100,00; plafon realistis (film harus ada di train): 35,74 / 90,37 / 91,00.
- Konsistensi: 3636 dari 4001 pasangan test punya item di train (cocok dengan preprocessing).
- Ilustrasi kebocoran: validasi tanpa mengeluarkan query: Recall@20 41,99 vs bersih 26,28 (tidak valid; hanya ilustrasi).
- Observasi: validasi > test (Recall@20 26,28 vs 19,35); popularitas juga turun (10,49 -> 9,23). Dugaan penyebab (belum diuji): pekerja validasi sama dengan datastore; test dari pekerja berbeda dan dikumpulkan belakangan (datasheet ReDial).
- k kecil: daftar peringkat pendek (rata-rata 3,5 film untuk k=1; 16,4 untuk k=5; 20 untuk k>=10), sehingga Recall@20 kecil (tanpa padding, K15).
- Pembanding paper (protokol berbeda, BUKAN target; tidak boleh disimpulkan lebih baik/buruk): Redial NBCRS Zero-Shot 1,46/6,64/16,34; PopRec 0,0/1,35/6,01.
- K20: k bawaan aplikasi = 90 (dipilih dari validasi, bukan dari test).
- Ditunda (opsional, eksploratif, hanya di validasi): konteks tanpa tahun; pengecekan tumpang tindih pekerja.


## Backend FastAPI (Tugas 7.1)
- Berkas: backend/app/main.py, backend/app/schemas.py. Jalankan dari folder cinematch: python -m uvicorn backend.app.main:app --port 8000
- Endpoint: GET /health; POST /recommend (query, k=90, n=10, show_neighbors=10).
- Batas masukan: k 1-200, n 1-50, show_neighbors 0-50, query maks 1000 karakter. Diamati: k=0 ditolak validasi (detail greater_than_equal, ge=1).
- Query kosong -> HTTP 200 dengan status "empty_query" (K11). Model dan datastore dimuat sekali saat server menyala (lifespan).
- Penjelasan rekomendasi hanya berasal dari data: jumlah suara dari k percakapan dan total similarity. Maks 5 pendukung per rekomendasi.
- CORS: localhost dan 127.0.0.1 pada port 5173 dan 3000.


## Tes API (Tugas 7.2)
- python -m pytest -v: 69 passed (diharapkan 69: 46 tes lama + 23 tes API). Tes API memakai model palsu dan data ilustrasi; 3 tes memakai server sungguhan.

## Frontend (Fase 8)
- Node.js v24.16.0 (Vite membutuhkan 20.19+ atau 22.12+ menurut panduan resmi).
- K21: React + Vite, template JavaScript (react), CSS biasa, tanpa pustaka tambahan sampai dibutuhkan. Folder: frontend/.
- Alamat dev server: http://localhost:5173 (CORS backend mengizinkan port 5173 dan 3000).


## Kerangka frontend (Tugas 8.1)
- create-vite v9.3.4, template react (JavaScript), linter Oxlint; npm 11.13.0; 24 paket terpasang, 0 vulnerabilities. Halaman bawaan terbuka di localhost:5173.
- Berkas src bawaan: assets, App.css, App.jsx, index.css, main.jsx.

## Tampilan CineMatch (Tugas 8.2)
- K22: UI memanggil http://127.0.0.1:8000 (dapat diganti lewat VITE_API_URL); bawaan k=90, N=10, 10 tetangga ditampilkan.
- K23: top_similarity ditampilkan sebagai kemiripan teks tetangga terdekat, bukan keyakinan (contoh "hi" = 1,000 di Tugas 4.2).
- K24: halaman memuat keterbatasan (hanya Inggris, tidak memahami negasi, prototype bukan replikasi paper) dan atribusi ReDial (CC BY 4.0).
- Status UI: idle, loading, empty_query (pesan dari backend), error (koneksi gagal / ditolak server), hasil kosong.


## Hasil tampilan CineMatch (Tugas 8.2)
- Enam skenario UI lolos: contoh Top-10 dengan panel tetangga; query kosong (pesan dari backend); backend mati (kotak merah); k=5/N=3 (Top-3, 5 tetangga); percakapan pendukung; N=1.
- npm run build: sukses (Vite v8.3.8, 17 modul, JS 225,77 kB / gzip 70,94 kB, 303 ms).
- Observasi manual (bukan evaluasi): query "I want a psychological thriller with a plot twist" -> kemiripan tetangga terdekat 0,859; Get Out (2017) 13/90 suara, Seven (1995) 11/90. Dengan k=5: Shutter Island 3/5, Seven 2/5.
- K25: latensi diukur dan dilaporkan apa adanya (komputer ini, CPU saja); tidak dibandingkan dengan angka paper.
- K26: aplikasi membutuhkan dua jendela: backend (uvicorn, port 8000) dan frontend (npm run dev, port 5173).


## Tes end-to-end (Tugas 9.1)
- Smoke test terhadap server sungguhan (scripts/smoke_test_api.py, docs/smoke_test_report.txt): 211 pemeriksaan, 0 gagal. Mencakup struktur hasil (11 query termasuk kasus tepi), query kosong, batas parameter, batas panjang 1000/1001, masukan tidak valid (422), JSON rusak, GET /recommend (405), rute tidak ada (404), hasil identik untuk query sama.
- Latensi (komputer ini, CPU saja; satu query diulang 20 kali): median 17 ms, min 15, maks 20; 11 query pertama 17-32 ms. Termasuk HTTP lokal dan pengkodean query; bukan klaim umum (K25).
- Pengamatan (bukan evaluasi): "Black Panther (2018)" teratas untuk query tak bermakna/asing ("hi" 11/90, "asdfgh qwerty" 14/90, bahasa Indonesia 6/90, teks dengan baris baru 10/90); "It (2017)" teratas untuk "???" (18/90) dan teks <script> (29/90). Dugaan (belum diuji): tetangga untuk query tak bermakna adalah konteks pendek/generik yang saran filmnya condong ke film populer.
- top_similarity: bermakna 0,73-0,86; tak bermakna 0,23-0,32; "hi" 1,0; Indonesia 0,544; Inggris samar + emoji 0,571; teks SQL 0,467. Satu ambang top_similarity tidak memisahkan query bermakna dan tidak bermakna (hanya 11 query; bukan uji sistematis). K11 tetap terbuka.
- Manual: klik cepat dua contoh (berjalan); query Indonesia (hasil tidak masuk akal, keterbatasan bahasa terkonfirmasi); tampilan mobile satu kolom tanpa scroll horizontal; batas 1000 karakter; Enter membuat baris baru (tidak mengirim); navigasi Tab berfungsi.
- pytest: 69 passed. 

## Dokumentasi (Fase 10)
- K27: README hanya memuat angka dari laporan tertulis (evaluation_report.txt, preprocess_report.txt, smoke_test_report.txt).
- Tugas 10.1: README.md dibuat. Berikutnya: dokumen metode dan arsitektur (10.2), panduan demo (10.3).
- Opsional, eksploratif: Tugas 9.2 (sinyal keyakinan pada data validasi).


## Dokumen arsitektur (Tugas 10.2)
- docs/architecture.md dibuat: membedakan fakta paper, keputusan prototype (K1-K27), dan hasil terukur (dengan berkas sumber).
- Berikutnya: Tugas 10.3 (skenario demo dan bahan presentasi). Opsional: Tugas 9.2.


## Verifikasi dokumentasi (Tugas 10.2)
- pytest: 69 passed (16,68 s). Daftar berkas scripts, backend/tests, dan docs sesuai README.
- Lokasi README.md: (isi: dipindahkan dari docs/ ke folder proyek / sudah di folder proyek).

## Panduan demo (Tugas 10.3)
- docs/demo_guide.md dibuat: skenario demo, query contoh (kekuatan dan keterbatasan), Q&A jujur, kerangka slide, daftar periksa.
- Perilaku backend tanpa internet belum diverifikasi; diuji saat gladi bersih (isi hasilnya).


## Publikasi ke GitHub
- K28: data (data/raw, data/processed, data/embeddings), .venv, node_modules, dan cache tidak diunggah; semuanya dapat dibuat ulang lewat langkah di README. Tes yang butuh data asli otomatis dilewati jika data tidak ada.
- Repositori: https://github.com/(isi nama pengguna)/cinematch

## 1. Untuk docs/decisions.md

### K29. Varian "NB + saring liked=0": suara dari film yang tidak disukai pencarinya tidak dihitung

**Tanggal:** 11 Desember 2026. **Jenis:** keputusan prototipe (bukan bagian paper NBCRS). **Status:** varian opsional; belum diaktifkan di aplikasi (`recommender.py` tidak diubah).

**Latar belakang.** Masukan dosen: percakapan di datastore memuat sentimen pencari film (misalnya film yang ditolak), tetapi voting NB menghitung semua film saran. Akibatnya film yang ditolak pencarinya tetap bisa mendapat suara dan direkomendasikan.

**Keputusan.**
1. Pada varian ini, pasangan (percakapan, film) dengan `liked = 0` pada `initiatorQuestions` (jawaban seeker) tidak dihitung dalam voting.
2. Pasangan `liked = 1` dan `liked = 2` tetap dihitung.
3. Percakapan tetap menjadi kandidat tetangga walaupun semua filmnya dibuang (52 percakapan pada train penuh).
4. K1 (definisi item saran) tidak berubah. Target/item relevan pada evaluasi tidak diubah, sehingga perbandingan dengan hasil resmi adil.
5. Varian dilaporkan terpisah dari hasil resmi; `docs/evaluation_report.txt` tidak diubah.

**Data.** Label `liked` bernilai 0, 1, 2 (arti kode: 0 = tidak suka, 1 = suka, 2 = tidak disebut, menurut dokumentasi ReDial; belum diverifikasi sendiri). Pada pasangan yang dipakai: train 33.246 pasangan (liked=0: 1.947 atau 5,9%; liked=1: 25.853 atau 77,8%; liked=2: 5.446 atau 16,4%); test 4.001 pasangan (liked=0: 249 atau 6,2%; liked=1: 3.033 atau 75,8%; liked=2: 719 atau 18,0%). Semua pasangan punya label. Sumber: `docs/liked_pairs_report.txt`.

**Implementasi.** `backend/app/services/liked_filter.py` (membuat salinan `NBData` dengan item tersaring; `nb.py` tidak diubah), `scripts/add_liked.py` (membuat `data/processed/pairs_liked.csv`; `pairs.csv` tidak diubah), `scripts/demo_liked_filter.py`, `scripts/run_evaluation_liked.py`, tes `backend/tests/test_liked_filter.py` (7 tes lulus).

**Hasil evaluasi** (`docs/evaluation_report_liked.txt`; protokol K12-K19; k dipilih pada validasi; test sekali; evaluasi pasca-hoc karena hasil test NB asli sudah diketahui lebih dulu).
- Validasi (1.913 query), Recall@20, NB asli vs varian: k=90 26,28 vs 25,75; k=120 26,20 vs 26,06. Selisih di dalam 1 SE (sekitar 0,67). k terpilih untuk varian: 120.
- Test (1.229 query), Recall@1/5/20: NB asli k=90 (resmi) 2,40 / 8,64 / 19,35; NB asli k=120 2,39 / 8,53 / 18,78; varian k=120 2,33 / 8,47 / 18,87.
- Selisih berpasangan Recall@20: varian k=120 vs asli k=120 = +0,09 +- 0,25; vs asli resmi k=90 = -0,48 +- 0,33. Keduanya tidak melebihi 2 SE.

**Kesimpulan.** Penyaringan ini **tidak mengubah Recall secara terukur** dan tidak boleh diklaim meningkatkan akurasi. Dugaan penyebab (belum diuji): hanya sekitar 6% suara yang dibuang, dan Recall menghargai menebak film yang *disarankan* di dialog test, termasuk sekitar 6% yang tidak disukai pencarinya. Manfaat varian ini bersifat perilaku: sistem tidak menghitung saran yang ditolak pencarinya.

**Keterbatasan.** Satu split validasi dan satu seed; `liked = 2` tetap dihitung; hanya label dataset yang dipakai (model sentimen `sentiment.py` tidak dipakai untuk varian ini); film yang disebut pengguna di query sendiri tetap dapat muncul sebagai rekomendasi.

---
### K30. Sentimen pada query: film yang ditolak pengguna disembunyikan per sesi

**Keputusan (disetujui 11 Des 2026).** Jika pengguna menulis di query bahwa ia tidak menyukai sebuah film (misalnya "I hated Get Out but I loved The Sixth Sense"), film itu tidak ditampilkan lagi pada hasil rekomendasi **di sesi percakapan itu**. Tidak ada efek ke pengguna lain.

**Alasan per sesi, bukan global.** Sistem tidak punya penyimpanan umpan balik; selera pengguna beragam (film populer disukai sebagian dan ditolak sebagian); dan efek global tidak bisa dievaluasi dengan data ReDial. Versi global dicatat sebagai pengembangan lanjutan.

**Aturan (K30-1 sampai K30-3).**
1. Pengenalan judul: judul diambil dari datastore (setelah K29), tahun di judul dibuang. Judul >= 5 huruf dikenali tanpa peduli huruf besar-kecil; judul 3-4 huruf hanya bila ditulis persis seperti judulnya; judul <= 2 huruf dan judul yang seluruhnya angka tidak dikenali. Pencocokan terpanjang didahulukan.
2. Kalimat campuran: query dipecah menjadi klausa (tanda baca, termasuk koma, dan kata "but/however/although/though/while/yet"; judul film tidak dipotong). Model `cardiffnlp/twitter-roberta-base-sentiment-latest` dijalankan pada klausa yang memuat judul. Hanya klausa berlabel **NEGATIVE** (ambang netral 0,70 di `sentiment.py`) yang menyebabkan pengecualian.
3. Tampilan: frontend menampilkan daftar "film disembunyikan" dengan tombol hapus per film (pengaman bila deteksi salah).

**Implementasi.** `nb.py` tidak diubah. Modul baru `backend/app/services/query_sentiment.py`; `recommender.py` meminta `n + jumlah_dikecualikan` hasil lalu membuang film yang dikecualikan dan memotong ke `n`; `main.py` memanggil deteksi di `/recommend`. Evaluasi resmi tidak terpengaruh (nilai bawaan kosong). Bila analisis sentimen gagal, `/recommend` tetap berhasil dan pengecualian dari query dilewati.

**Kontrak API.** Request `POST /recommend`: field opsional `excluded_movie_ids: string[]` (maksimal 200). Response: `excluded_movies: [{title, movie_ids}]`. Frontend menyimpan semua `movie_ids` di state sesi dan mengirimnya lagi; menghapus film dari daftar = tidak mengirim lagi `movie_ids` miliknya.

**Evaluasi: hanya kualitatif.** Data uji ReDial tidak berisi query bergaya ini, jadi Recall tidak bisa mengukurnya. Demo: 13 query ilustrasi buatan sendiri dengan penilaian ideal yang ditulis sebelum hasil dilihat (`scripts/demo_query_sentiment.py`, `docs/query_sentiment_demo.txt`).
- 10 dari 13 sesuai ideal; 3 berbeda, dan ketiganya batasan yang sudah diketahui (daftar berkoma, sarkasme, judul 2 huruf). Jadi 10/13 bukan tingkat keberhasilan.
- Pengecualian terdeteksi pada 7 query; Top-10 berubah pada 4 query (film yang dibenci keluar dan diganti film lain yang sejenis). Pada 3 query film yang dikecualikan memang tidak ada di Top-10 sejak awal.
- Film yang dibenci muncul di Top-10 sebelum K30 pada 4 query, sejalan dengan keterbatasan retrieval berbasis kemiripan teks (tidak membedakan "loved X" dan "hated X"). Ini contoh, bukan angka.
- **Tidak ada klaim kenaikan akurasi.** Sampel kecil dan dipilih sendiri.

**Keterbatasan.**
- Model sentimen dilatih dari tweet, bukan ulasan film; negasi, sarkasme, dan kalimat campuran bisa salah (contoh: "Oh great, another Wonder Woman" berlabel NETRAL; "I don't hate Get Out" lolos hanya karena label NETRAL 0,54).
- Daftar berkoma ("I hated A, B and C"): hanya film pertama yang dijamin dikecualikan (sengaja aman gagal: lebih baik terlewat daripada menyembunyikan film yang disukai).
- Judul pendek dan umum ("It", "Up", "Her") tidak dikenali atau rawan salah cocok. Dalam demo, "I hated It" tidak mengecualikan apa pun dan It (2017) tetap di peringkat 1.
- Ketidaksukaan **genre** ("I hate horror movies") tidak ditangani; hasil tetap penuh film horor.
- Film yang disebut positif di query tidak dikecualikan dan tidak dipakai sebagai acuan tambahan.
- Hanya film yang ada di datastore yang dikenali; hanya bahasa Inggris.
- Model RoBERTa dimuat saat query pertama yang memuat judul dikenali, jadi respons pertama itu lambat (sekitar 1,6 detik pada demo).
- Panel tetangga di UI tetap menampilkan film yang dikecualikan (hanya hasil Top-N yang disaring).
- Belum diverifikasi: frasa umum yang kebetulan juga judul film (misalnya "superhero movie") mungkin ikut cocok.

---
### K30. Sentimen pada query: film yang ditolak pengguna disembunyikan per sesi

**Keputusan (disetujui 11 Des 2026).** Jika pengguna menulis di query bahwa ia tidak menyukai sebuah film (misalnya "I hated Get Out but I loved The Sixth Sense"), film itu tidak ditampilkan lagi pada hasil rekomendasi **di sesi percakapan itu**. Tidak ada efek ke pengguna lain.

**Alasan per sesi, bukan global.** Sistem tidak punya penyimpanan umpan balik; selera pengguna beragam (film populer disukai sebagian dan ditolak sebagian); dan efek global tidak bisa dievaluasi dengan data ReDial. Versi global dicatat sebagai pengembangan lanjutan.

**Aturan (K30-1 sampai K30-3).**
1. Pengenalan judul: judul diambil dari datastore (setelah K29), tahun di judul dibuang. Judul >= 5 huruf dikenali tanpa peduli huruf besar-kecil; judul 3-4 huruf hanya bila ditulis persis seperti judulnya; judul <= 2 huruf dan judul yang seluruhnya angka tidak dikenali. Pencocokan terpanjang didahulukan.
2. Kalimat campuran: query dipecah menjadi klausa (tanda baca, termasuk koma, dan kata "but/however/although/though/while/yet"; judul film tidak dipotong). Model `cardiffnlp/twitter-roberta-base-sentiment-latest` dijalankan pada klausa yang memuat judul. Hanya klausa berlabel **NEGATIVE** (ambang netral 0,70 di `sentiment.py`) yang menyebabkan pengecualian.
3. Tampilan: frontend menampilkan daftar "film disembunyikan" dengan tombol hapus per film (pengaman bila deteksi salah).

**Implementasi.** `nb.py` tidak diubah. Modul baru `backend/app/services/query_sentiment.py`; `recommender.py` meminta `n + jumlah_dikecualikan` hasil lalu membuang film yang dikecualikan dan memotong ke `n`; `main.py` memanggil deteksi di `/recommend`. Evaluasi resmi tidak terpengaruh (nilai bawaan kosong). Bila analisis sentimen gagal, `/recommend` tetap berhasil dan pengecualian dari query dilewati.

**Kontrak API.** Request `POST /recommend`: field opsional `excluded_movie_ids: string[]` (maksimal 200). Response: `excluded_movies: [{title, movie_ids}]`. Frontend menyimpan semua `movie_ids` di state sesi dan mengirimnya lagi; menghapus film dari daftar = tidak mengirim lagi `movie_ids` miliknya.

**Evaluasi: hanya kualitatif.** Data uji ReDial tidak berisi query bergaya ini, jadi Recall tidak bisa mengukurnya. Demo: 13 query ilustrasi buatan sendiri dengan penilaian ideal yang ditulis sebelum hasil dilihat (`scripts/demo_query_sentiment.py`, `docs/query_sentiment_demo.txt`).
- 10 dari 13 sesuai ideal; 3 berbeda, dan ketiganya batasan yang sudah diketahui (daftar berkoma, sarkasme, judul 2 huruf). Jadi 10/13 bukan tingkat keberhasilan.
- Pengecualian terdeteksi pada 7 query; Top-10 berubah pada 4 query (film yang dibenci keluar dan diganti film lain yang sejenis). Pada 3 query film yang dikecualikan memang tidak ada di Top-10 sejak awal.
- Film yang dibenci muncul di Top-10 sebelum K30 pada 4 query, sejalan dengan keterbatasan retrieval berbasis kemiripan teks (tidak membedakan "loved X" dan "hated X"). Ini contoh, bukan angka.
- **Tidak ada klaim kenaikan akurasi.** Sampel kecil dan dipilih sendiri.

**Keterbatasan.**
- Model sentimen dilatih dari tweet, bukan ulasan film; negasi, sarkasme, dan kalimat campuran bisa salah (contoh: "Oh great, another Wonder Woman" berlabel NETRAL; "I don't hate Get Out" lolos hanya karena label NETRAL 0,54).
- Daftar berkoma ("I hated A, B and C"): hanya film pertama yang dijamin dikecualikan (sengaja aman gagal: lebih baik terlewat daripada menyembunyikan film yang disukai).
- Judul pendek dan umum ("It", "Up", "Her") tidak dikenali atau rawan salah cocok. Dalam demo, "I hated It" tidak mengecualikan apa pun dan It (2017) tetap di peringkat 1.
- Ketidaksukaan **genre** ("I hate horror movies") tidak ditangani; hasil tetap penuh film horor.
- Film yang disebut positif di query tidak dikecualikan dan tidak dipakai sebagai acuan tambahan.
- Hanya film yang ada di datastore yang dikenali; hanya bahasa Inggris.
- Model RoBERTa dimuat saat query pertama yang memuat judul dikenali, jadi respons pertama itu lambat (sekitar 1,6 detik pada demo).
- Panel tetangga di UI tetap menampilkan film yang dikecualikan (hanya hasil Top-N yang disaring).
- Frasa umum yang kebetulan juga judul film bisa salah cocok (terkonfirmasi: "superhero movie" dan "scary movie" cocok dengan film bernama sama). Jika klausa semacam "I don't want a scary movie" berlabel NEGATIF, film itu ikut disembunyikan; pengguna bisa menghapusnya dari daftar "film disembunyikan". Seberapa luas masalah ini belum diukur.

---