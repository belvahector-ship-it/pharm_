# Inferensi dua tingkat (molekul uji dan seed)

Skrip: `scripts/19_two_level_inference.py` (deterministik, seed bootstrap 12345; dijalankan dua kali, keluaran identik byte demi byte).
Status semua angka di bawah: **eksploratif, belum diverifikasi dengan metode kedua**. Model dianggap tetap: selang di sini bersyarat pada model terlatih yang prediksinya tersimpan.
Sumber: `outputs/predictions/` (prediksi uji `{model}_{ds}_{seed}_{task}.npy`, prediksi validasi `*.val.npy`, `labels_{ds}_{test,val}.npy`). Berkas keluaran: `two_level_differences.csv` (semua kolom), `validation_baseline_selection.csv`, `sanity_vs_script18.csv`, `run_meta.json`.

## Dua tingkat, dilaporkan terpisah

- **Tingkat 1, molekul uji:** bootstrap atas molekul uji (B = 10000; molekul yang sama dipakai untuk semua seed dan metode); statistik = rata-rata 10 seed dari selisih macro ROC-AUC; selang persentil 95%.
- **Tingkat 2, seed:** 10 selisih per-seed pada set uji penuh; selang t (df = 9). Seluruh seed berbagi satu set uji, jadi tingkat ini hanya menangkap variasi pelatihan.
- Keduanya tidak digabung. Selang seed biasanya jauh lebih sempit; membaca hanya selang seed melebih-lebihkan kepastian.
- **p-value (untuk Holm):** dari bootstrap molekul, dua sisi: `p = min(1, 2 (min(#{delta<=0}, #{delta>=0}) + 1) / (B + 1))`. Ini inversi selang persentil, bukan uji permutasi atau uji distribusi-nol; batas bawah p = 2/(B+1) = 0,0002. p dari uji-t antar-seed hanya deskriptif (kolom `seed_p_t_descriptive`), tidak dipakai di Holm.

## Keluarga perbandingan tetap (m = 18), Holm satu keluarga

Per dataset: (1) TTA-rata-rata, (2) TTA-median, (3) TTA-trimmed, (4) TTA dengan gate per-molekul, semuanya dikurangi ChemBERTa solo (pembanding apriori: TTA memang modifikasi inferensi model yang sama); (5) ensemble rata-rata dan (6) ensemble berbobot dikurangi pembanding hasil pilihan validasi. Daftar ini ditulis di docstring skrip sebelum skrip dijalankan. Catatan jujur: daftar metode mengikuti `COMPARE` di `scripts/18`, yang hasilnya sudah dilihat; "ditetapkan sebelumnya" berlaku terhadap keluaran skrip 19, bukan terhadap eksplorasi sebelumnya.

## Pembanding dipilih dari AUC validasi (bisa dilakukan)

Prediksi validasi ada (`*.val.npy` untuk rf, chemberta, dmpnn dan semua varian TTA). Kandidat: {ECFP+RF, ChemBERTa solo, D-MPNN}; pilih rata-rata AUC validasi 10 seed tertinggi. Ensemble bukan kandidat (itu objek yang diuji). Sumber: `validation_baseline_selection.csv`.

| Dataset | AUC val RF | AUC val solo | AUC val D-MPNN | Terpilih (validasi) | Terpilih jika memakai uji (hanya pembanding) |
|---|---|---|---|---|---|
| BBBP | 0,972 | 0,989 | 0,933 | ChemBERTa solo | ChemBERTa solo |
| BACE | 0,724 | 0,644 | 0,650 | ECFP+RF | ECFP+RF |
| ClinTox | 0,832 | 0,961 | 0,857 | ChemBERTa solo | ChemBERTa solo |

Pilihan validasi sama dengan pilihan berbasis uji di ketiga dataset, jadi hasilnya tidak berubah dibanding pembanding lama. Catatan: AUC validasi BBBP (0,93 sampai 0,99) jauh di atas AUC uji (0,63 sampai 0,71), dan ClinTox validasi hanya punya 6 dan 7 molekul kelas minoritas per tugas (D-MPNN: SD antar-seed 0,14), jadi pemilihan berbasis validasi di sini berisik; sebabnya (mis. perbedaan distribusi scaffold) tidak diselidiki.

## Hasil (selisih rata-rata 10 seed; sumber `two_level_differences.csv`)

| Dataset | Perbandingan | Selisih | Selang molekul uji (95%) | Selang seed (95%) | p bootstrap | p Holm (m=18) |
|---|---|---|---|---|---|---|
| BBBP | TTA - solo | -0,0409 | [-0,0858; +0,0047] | [-0,0526; -0,0293] | 0,076 | 0,68 |
| BBBP | TTA-median - solo | -0,0469 | [-0,0932; -0,0003] | [-0,0612; -0,0327] | 0,049 | 0,54 |
| BBBP | TTA-trimmed - solo | -0,0431 | [-0,0887; +0,0033] | [-0,0545; -0,0318] | 0,065 | 0,65 |
| BBBP | TTA-gate - solo | -0,0000 | [-0,0001; 0,0000] | [-0,0001; 0,0000] | 1,0 | 1,0 |
| BBBP | ens. rata-rata - solo | +0,0119 | [-0,0185; +0,0426] | [+0,0043; +0,0194] | 0,447 | 1,0 |
| BBBP | ens. berbobot - solo | +0,0125 | [-0,0173; +0,0428] | [+0,0049; +0,0200] | 0,416 | 1,0 |
| BACE | TTA - solo | -0,0332 | [-0,0594; -0,0085] | [-0,0506; -0,0159] | 0,0086 | 0,11 |
| BACE | TTA-median - solo | -0,0392 | [-0,0669; -0,0132] | [-0,0587; -0,0196] | 0,0038 | 0,057 |
| BACE | TTA-trimmed - solo | -0,0360 | [-0,0626; -0,0107] | [-0,0538; -0,0182] | 0,0054 | 0,076 |
| BACE | TTA-gate - solo | -0,0147 | [-0,0289; -0,0010] | [-0,0233; -0,0061] | 0,034 | 0,41 |
| BACE | ens. rata-rata - RF | -0,0257 | [-0,0585; +0,0058] | [-0,0319; -0,0194] | 0,107 | 0,86 |
| BACE | ens. berbobot - RF | -0,0237 | [-0,0553; +0,0063] | [-0,0296; -0,0177] | 0,122 | 0,86 |
| ClinTox | TTA - solo | -0,5826 | [-0,7373; -0,4099] | [-0,6172; -0,5480] | 0,0002 | 0,0036 |
| ClinTox | TTA-median - solo | -0,6125 | [-0,7645; -0,4325] | [-0,6319; -0,5931] | 0,0002 | 0,0036 |
| ClinTox | TTA-trimmed - solo | -0,6077 | [-0,7686; -0,4271] | [-0,6340; -0,5813] | 0,0002 | 0,0036 |
| ClinTox | TTA-gate - solo | 0,0000 | [0,0000; 0,0000] | [0,0000; 0,0000] | 1,0 | 1,0 |
| ClinTox | ens. rata-rata - solo | -0,0062 | [-0,0281; +0,0057] | [-0,0081; -0,0043] | 0,601 | 1,0 |
| ClinTox | ens. berbobot - solo | -0,0056 | [-0,0261; +0,0055] | [-0,0077; -0,0034] | 0,634 | 1,0 |

(ClinTox memakai 9999 dari 10000 replikasi: satu replikasi tidak memuat molekul minoritas sama sekali sehingga AUC tak terdefinisi, dibuang; kolom `boot_n_valid`.)

## Apa yang didukung, apa yang tidak (eksploratif)

- **ClinTox, penurunan oleh TTA (rata-rata, median, trimmed):** lolos Holm (p terkoreksi 0,0036) dan kedua selang menyisihkan nol. Ini satu-satunya kelompok yang lolos koreksi dalam keluarga 18.
- **BACE, penurunan oleh TTA:** selang molekul uji menyisihkan nol untuk keempat varian dan selang seed juga (9 dari 10 seed negatif), tetapi setelah Holm atas 18 hipotesis tidak ada yang lolos pada 0,05 (terkoreksi 0,057 sampai 0,41). Arah konsisten, kepastian formal tidak cukup di bawah koreksi ini. Dengan B = 10000 p terkecil mungkin adalah 0,0002, jadi hasil ini bukan artefak resolusi.
- **BBBP, penurunan oleh TTA:** selang seed menyisihkan nol, selang molekul uji memuat nol untuk rata-rata dan trimmed (median nyaris tidak, batas atas -0,0003), tidak lolos Holm. Hanya arah.
- **Ensemble:** tidak ada yang lolos Holm. BBBP ensemble - solo (+0,012) menyisihkan nol di selang seed tetapi memuat nol di selang molekul uji; BACE ensemble - RF (-0,026) sama; ClinTox ensemble - solo (-0,006) sama. Selisih kecil dan tidak dapat dibedakan dari nol bila ketidakpastian molekul uji dihitung.
- **Gate per-molekul:** selisih terhadap solo -0,0000 (BBBP), -0,0147 (BACE, tidak lolos Holm), 0,0000 (ClinTox). Pada BBBP dan ClinTox gate praktis mematikan TTA sehingga hasilnya identik dengan solo (p = 1 secara degenerat), bukan bukti kesetaraan.
- Pola umum: pada hampir semua baris selang seed jauh lebih sempit daripada selang molekul uji (mis. BBBP ensemble - solo: lebar 0,015 vs 0,061), sehingga p-value uji-t antar-seed di laporan lama bukan ukuran kepastian tentang populasi molekul.

## Uji kewarasan terhadap `scripts/18`

Aliran bilangan acak per dataset sama dengan `scripts/18` (bootstrap polos), sehingga 2000 replikasi pertama di sini adalah 2000 replikasi `scripts/18`. Untuk 18 pasangan yang ada di kedua skrip (`sanity_vs_script18.csv`), selisih rata-rata dan batas selang cocok pada 4 desimal: TTA - solo BBBP -0,0409, BACE -0,0332, ClinTox -0,5826 (selang 2000-replikasi: [-0,0853; +0,0033], [-0,0601; -0,0083], [-0,7350; -0,4075], identik dengan `auc_differences.csv`). Selang B = 10000 di tabel di atas sedikit berbeda dari selang B = 2000 (mis. ClinTox TTA - solo [-0,7373; -0,4099] vs [-0,7350; -0,4075]) karena jumlah replikasi.

## Batasan

Satu set uji kecil (148 sampai 204 molekul; ClinTox 9 sampai 10 molekul minoritas), satu split utama, satu model pralatih, notasi SMILES belum diverifikasi, audit data belum dilakukan. Selang tingkat 1 tidak mencakup variasi pelatihan; selang tingkat 2 tidak mencakup variasi set uji. Holm hanya menjaga kesalahan tipe I dalam keluarga 18 ini, bukan atas seluruh analisis yang pernah dijalankan pada data yang sama.
