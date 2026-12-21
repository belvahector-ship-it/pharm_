# Analisis mekanisme keruntuhan TTA (tanpa pelatihan baru)

Skrip: `scripts/20_mechanism_analysis.py` (deterministik, tanpa RNG; dijalankan dua kali, keluaran identik byte demi byte).
Status semua klaim di bawah: **eksploratif, belum diverifikasi dengan metode kedua, deskriptif saja** (tidak ada klaim sebab-akibat).
Sumber data: `outputs/predictions/` (`chemberta_{ds}_{seed}_{task}.npy`, `chemberta_tta_*`, `chemberta_tta_std_*`, `chemberta_tta_median_*`, `chemberta_tta_trimmed_*`, `labels_{ds}_test.npy`), 10 seed, satu split uji.

## Yang tidak bisa dikerjakan

- **Prediksi per-varian tidak ada.** Berkas `chemberta_tta_raw_*.npz` (skrip 14, `--save_raw`) tidak ada di repo, dan checkpoint (`outputs/checkpoints/`) juga tidak ada. Yang tersimpan hanya agregat antar-varian: rata-rata, median, trimmed mean, dan `chemberta_tta_std` (std populasi atas <= 20 varian). Karena itu tidak bisa dihitung: porsi varian yang bergeser searah, distribusi probabilitas per varian, atau bentuk sebaran (bimodal atau tidak).
- **SMILES tidak tersedia.** `data/raw/` dan `data/splits/` hanya berisi `.gitkeep`; tabel per-molekul memakai indeks uji saja (posisi baris di `labels_clintox_test.npy`, yaitu urutan uji dari scaffold split). Memetakan indeks ke SMILES butuh data mentah, RDKit, dan kode split.

## 1. Tabel per-molekul ClinTox

`clintox_per_molecule.csv` (296 baris = 148 molekul x 2 tugas; sumber: berkas prediksi di atas). Kolom: indeks uji, label, penanda kelas kecil, `p_solo` rata-rata antar-seed, `p_TTA` rata-rata, selisih (TTA - solo), jumlah seed (dari 10) yang membalik keputusan pada ambang 0,5, jumlah seed dengan selisih negatif/positif, std antar-varian (rata-rata antar-seed), dan rasio |selisih| / std.

Pengamatan (dihitung dari tabel itu, eksploratif):
- Kelas kecil: 9 molekul `FDA_APPROVED` (label 0) dan 10 molekul `CT_TOX` (label 1). Indeks uji yang sama muncul di kedua tugas (39, 43, 58, 73, 102, 112, 131, 133, 138; `CT_TOX` punya satu tambahan, indeks 47), jadi dua tugas ini bukan dua sampel independen.
- Pada `FDA_APPROVED`, 8 dari 9 molekul kelas kecil membalik di semua 10 seed; pada `CT_TOX`, 8 dari 10 membalik di semua seed (9 di seed mana pun). Satu molekul (indeks 43) tidak membalik di kedua tugas.
- Pada molekul yang membalik, `p_solo` rata-rata berkisar 0,01 sampai 0,28 (`FDA_APPROVED`) dan 0,84 sampai 0,9995 (`CT_TOX`), sedangkan `p_TTA` rata-rata berkisar 0,83 sampai 0,93 dan 0,013 sampai 0,064. Arahnya sama pada seluruh seed untuk molekul-molekul ini (selisih negatif di 10 dari 10 seed pada `CT_TOX`, positif di 10 dari 10 pada `FDA_APPROVED`), dan menuju kelas besar.

## 2. Pergeseran (bias) bersama atau varians antar-varian?

Ringkasan: `shift_vs_variant_std_summary.csv`; uji ketahanan dengan median dan trimmed mean sebagai pengganti rata-rata (varian enumerasi sama dengan berkas std): `shift_vs_variant_std_robustness.csv`.
Aturan pembacaan ditetapkan sebelum melihat hasil dan ditulis di docstring skrip: pergeseran |selisih| dibandingkan dengan std antar-varian; label "shift-like" bila >= 80% pasangan molekul-seed memiliki |selisih| > std dan konsistensi arah >= 80%, "variance-like" bila <= 20%, selain itu "mixed". Ambang ini sewenang-wenang, tidak disetel.

**Yang mendukung hipotesis pergeseran bersama (ClinTox, kelas kecil):**
- `FDA_APPROVED` (n = 9): median |selisih| 0,881, median std 0,091, median rasio 8,4; 93% pasangan molekul-seed punya |selisih| > std, 89% punya |selisih| > 2 std; konsistensi arah 0,99. `CT_TOX` (n = 10): median |selisih| 0,970, median std 0,050, median rasio 17,2; 95% dan 90%; konsistensi arah 0,99. Keduanya terbaca "shift-like" menurut aturan di atas. Hasil sama dengan median dan trimmed mean.
- Artinya awan varian sempit (std sekitar 0,05 sampai 0,10) tetapi berpusat jauh dari prediksi solo (sekitar 0,9). Varian-varian itu saling sepakat dan sama-sama berbeda dari solo; ini bukan sebaran lebar yang kebetulan rata-ratanya bergeser.

**Yang tidak mendukung, atau membatasi pembacaan:**
- Hanya 9 dan 10 molekul. Selang Clopper-Pearson 95% untuk porsi molekul dengan rasio > 1: 8/9 = 0,89 [0,52; 1,00] dan 9/10 = 0,90 [0,56; 1,00]. Lebar.
- Pergeseran ini tidak khas ClinTox kelas kecil. Di ClinTox kelas besar, BBBP, dan BACE hasilnya "mixed" (porsi pasangan dengan |selisih| > std 0,27 sampai 0,67; median rasio 0,70 sampai 1,26). Di BBBP konsistensi arah tinggi (0,93) tetapi pergeserannya sebanding dengan sebaran varian (median rasio 0,83 sampai 0,86), jadi di sana tidak bisa dipisahkan dari varians; di BACE kelas besar median rasio 1,26 dengan porsi 0,67.
- std dari probabilitas mengecil mendekati 0 dan 1 (batas [0, 1]); prediksi yang jenuh pada molekul kelas kecil ClinTox bisa membuat rasio tampak lebih besar dari semestinya. Skala logit tidak bisa dihitung karena hanya std dalam skala probabilitas yang tersimpan.
- Selisih dihitung terhadap `p_solo`, yang memakai notasi SMILES dataset (kanonik atau tidak belum diverifikasi), sedangkan rata-rata TTA mencakup satu varian kanonik RDKit dan penulisan acak. Data ini tidak bisa memisahkan "pergeseran karena notasi berbeda" dari "pergeseran karena sifat kelas kecil/ketidakseimbangan"; satu model, satu split.
- Rata-rata TTA (`chemberta_tta`) dan std berasal dari run berbeda (skrip 04 dan 11); konteks enumerasi tidak mempengaruhi seed (`enumeration.py`), sehingga varian seharusnya sama, tetapi ini tidak diverifikasi karena tidak ada berkas rata-rata dari run skrip 11. Uji ketahanan dengan median dan trimmed mean (satu run dengan std) memberi pembacaan yang sama.

**Kesimpulan yang didukung:** pada molekul kelas kecil ClinTox yang membalik, pergeseran rata-rata TTA jauh lebih besar daripada sebaran antar-varian dan searah antar-seed, konsisten dengan pergeseran bersama dan bukan varians antar-varian. Penyebabnya tidak ditentukan oleh data ini.
