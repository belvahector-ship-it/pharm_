# Audit data dan notasi SMILES (BBBP, BACE, ClinTox)

Skrip: `scripts/21_data_audit.py` (deterministik; dua kali jalan menghasilkan berkas keluaran yang identik byte-per-byte).
Skrip hanya membaca; tidak ada berkas lama di repo yang diubah, tidak ada evaluasi yang dijalankan ulang,
dan tidak ada klaim di README utama yang diubah. Dataset mentah tidak disalin ke repo: keluaran hanya
berisi angka dan indeks baris (tanpa string SMILES).

## Sumber dan lingkungan

- Dataset diunduh ulang dari URL yang sama dengan `src/data_loader.py` (`RAW_CSV_URLS`, bucket
  `deepchemdata.s3-us-west-1.amazonaws.com`), lalu dibaca dengan logika `_load_raw_dataframe` yang sama.
  SHA-256 unduhan: `BBBP.csv` d07a38487aeac5cee5508413e468043ef3097451d2a112701c2d60be9ec6b662;
  `bace.csv` f3fb9ce90bada3e2bd6148b0df13f8f8145a357bf87df0dd5b391ede974fc737;
  `clintox.csv.gz` 7324a84a180ad9068d3847677c85d58e8432e82b3ae6ac95cf0e98b3a58d9697 (diunduh 2026-12-18 waktu mesin).
- RDKit **2026.03.3**, sama dengan `outputs/results/environment.txt` eksperimen. Bentuk "kanonik" bergantung versi
  RDKit, jadi kesamaan versi penting untuk butir 1. numpy 2.5.5 / pandas 3.1.2 di lingkungan audit
  (eksperimen: 2.0.2 / 2.2.2, lihat `environment.txt`); versi ini tidak memengaruhi operasi yang dipakai di sini.
- Split dibuat dengan `data_loader._drop_invalid_smiles`, `scaffold_split_indices`, dan `build_split`
  (`force=True, save=False`) tanpa modifikasi; hasil ketiganya diperiksa saling identik.

Label asal angka: **[U]** = dihitung dari berkas unduhan saja; **[U+R]** = berkas unduhan + RDKit;
**[P]** = dibandingkan dengan berkas di `outputs/predictions/`.

## Ringkasan per dataset

| | BBBP | BACE | ClinTox |
|---|---|---|---|
| Baris di berkas mentah [U] | 2050 | 1513 | 1484 |
| Gagal diparse RDKit, dibuang pipeline [U+R] | 11 (0,54%) | 0 | 4 (0,27%) |
| Molekul di pipeline (train/val/test) [U+R] | 2039 (1631/204/204) | 1513 (1210/151/152) | 1480 (1184/148/148) |
| **Butir 1.** String sama dengan SMILES kanonik RDKit [U+R] | 125 (6,1%) | 0 (0,0%) | 51 (3,4%) |
| ... di fold uji | 12/204 | 0/152 | 0/148 |
| **Butir 2.** Duplikat string identik [U] | 0 grup | 0 | 0 |
| Duplikat kanonik isomerik: grup / baris berlebih [U+R] | 60 / 64 | 0 / 0 | 19 / 19 |
| ... grup dengan label berbeda [U+R] | 10 | 0 | 19 (semua) |
| **Butir 3.** Molekul dengan stereokimia tertulis [U+R] | 717 (35,2%) | 400 (26,4%) | 702 (47,4%) |
| Grup yang berbeda hanya stereokimia: grup (baris) [U+R] | 21 (45) | 28 (58) | 26 (53) |
| ... dengan label berbeda antar-varian [U+R] | 4 | 16 | 2 |
| Grup duplikat setelah stereo dihapus (gabungan): grup / berlebih / konflik [U+R] | 79 / 86 / 13 | 28 / 30 / 16 | 45 / 46 / 21 |
| **Butir 4.** Duplikat lintas fold (string, kanonik, tanpa stereo) [U+R] | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Tanimoto maks test->train: median [U+R] | 0,387 | 0,584 | 0,315 |
| persentil 5 / 95 | 0,211 / 0,712 | 0,267 / 0,833 | 0,184 / 0,642 |
| maksimum | 0,863 | 0,923 | 0,765 |
| jumlah uji dengan kemiripan >= 0,8 (dari 204/152/148) | 4 | 13 | 0 |
| jumlah uji dengan kemiripan = 1,0 | 0 | 0 | 0 |
| **Butir 5.** Ukuran fold & jumlah kelas cocok [P] | ya | ya | ya |
| Vektor label val/test identik urut dengan `labels_*.npy` [P] | ya | ya | ya |

Rincian lengkap: `audit_summary.csv` (kolom `dataset, butir, metrik, nilai, dihitung_dari`),
`split_fidelity.csv`, `duplicate_groups_<dataset>.csv` (indeks baris, fold, status konflik),
`similarity_test_to_train_<dataset>.csv` (kemiripan terdekat per molekul uji, tanpa SMILES).
Indeks `pipeline_idx` = nomor baris setelah baris tak-terparse dibuang, urutan berkas mentah.

## Temuan

1. **Notasi tidak kanonik menurut RDKit pada hampir semua molekul.** Hanya 6,1% (BBBP), 0% (BACE), dan 3,4%
   (ClinTox) string yang sama dengan `MolToSmiles(MolFromSmiles(s))`. Di fold uji: BBBP 12/204, BACE 0/152,
   ClinTox 0/148. Karena `chemberta_model.py` memakai string apa adanya, input model tunggal dalam eksperimen
   adalah SMILES notasi dataset, bukan kanonik RDKit. Ini menggantikan asumsi lama pada catatan
   sebelumnya; penjelasan sah: string asli MoleculeNet berasal dari sumber yang menulis SMILES dengan urutan
   atom sendiri. Dampaknya pada akurasi tidak diuji di sini.
2. **Tidak ada duplikat string identik, tetapi ada duplikat setelah kanonikalisasi** pada BBBP (60 grup) dan
   ClinTox (19 grup). Pada ClinTox seluruh 19 pasangan memiliki label berlawanan (satu baris
   FDA_APPROVED=1, CT_TOX=0; pasangannya FDA_APPROVED=0, CT_TOX=1). Pada BBBP 10 dari 60 grup berlabel berbeda.
   Penjelasan yang mungkin: struktur yang sama muncul di dua entri dengan sumber label berbeda (ClinTox
   menggabungkan obat yang disetujui FDA dan senyawa yang gagal uji klinis karena toksisitas) atau
   anotasi BBBP yang saling bertentangan di literatur asal. Sebabnya tidak diperiksa.
3. **Varian stereokimia:** ada grup molekul yang sama setelah stereokimia dihapus namun berbeda secara
   isomerik: BBBP 21, BACE 28, ClinTox 26 grup. Label berbeda antar-varian ditemukan pada 4, 16, dan 2 grup.
   Pada BACE, 16 dari 28 grup stereo berlabel berbeda; ini mungkin mencerminkan perbedaan aktivitas
   antar-stereoisomer yang nyata, bukan galat (tidak dinilai).
4. **Semua baris dalam grup duplikat (jenis apa pun) berada di fold train**; 0 baris val dan 0 baris uji
   ada dalam grup duplikat, konflik, atau varian stereo (`audit_summary.csv`, `baris_<fold>_dalam_grup*`).
   Tidak ada duplikat lintas train/val/test untuk string, canonical isomerik, maupun canonical tanpa stereo.
   Konsekuensinya: duplikat dan konflik label yang ditemukan memengaruhi data latih (derau label, bobot
   ganda), bukan label atau komposisi molekul uji.
5. **Kemiripan test->train tidak nol untuk sebagian molekul uji.** Tidak ada uji dengan kemiripan 1,0.
   Dengan ambang 0,8: BBBP 4 molekul (3 berlabel sama dengan tetangga terdekat), BACE 13 (11 sama),
   ClinTox 0. BACE punya kemiripan terdekat paling tinggi (median 0,58, persentil 95 0,83) dibanding
   BBBP dan ClinTox. Ini deskriptif; tidak diuji pengaruhnya terhadap AUC.
6. **Split reproduksi cocok dengan artefak.** Ukuran val/test (BBBP 204/204, BACE 151/152, ClinTox 148/148),
   jumlah kelas (BBBP uji 107 positif/97 negatif; BACE uji 92/60; ClinTox uji FDA_APPROVED 139/9 dan
   CT_TOX 10/138) dan seluruh vektor label berurutan identik dengan `labels_*_{val,test}.npy`. Panjang semua
   berkas prediksi per dataset (BBBP 150 val + 210 uji; BACE 150 + 210; ClinTox 300 + 420) sama dengan
   ukuran fold reproduksi. Tidak ada ketidakcocokan yang ditemukan.

## Yang tidak dapat diperiksa

- Identitas molekul uji: `outputs/predictions/` hanya menyimpan label dan skor tanpa SMILES atau indeks.
  Kecocokan urutan label dan ukuran adalah bukti kuat, bukan bukti identitas molekul per molekul. Berkas
  unduhan hari ini dapat berbeda dari berkas saat eksperimen; vektor label val/test yang identik membatasi
  perbedaan itu, tetapi string SMILES eksperimen tidak tersimpan sehingga tidak dapat dibandingkan.
- Fold train: tidak ada label train di `outputs/`, sehingga ukuran train (1631/1210/1184) hanya hasil reproduksi.
- Nilai-nilai skor tidak dikaitkan ke molekul; efek temuan 2, 3, dan 5 pada metrik tidak dihitung.
- Split replikasi B2 (`scaffold_balanced`) dan berkas B1/B2 di luar repo tidak diaudit.
- Hanya kemiripan test->train yang dihitung (bukan val->train); fingerprint tanpa kiralitas, sehingga
  stereoisomer tampak identik di kemiripan 1,0 seandainya ada (tidak ada kasus).
- Validitas kimia label, fragmen/garam, dan efek enumerasi SMILES (TTA) pada notasi tidak diperiksa.

## Menjalankan ulang

```
python -I scripts/21_data_audit.py --data-dir <folder: bbbp/BBBP.csv, bace/bace.csv, clintox/clintox.csv.gz> \
       --out-dir outputs/results/data_audit
```
Memerlukan `rdkit==2026.3.3` (versi eksperimen), numpy, pandas.
