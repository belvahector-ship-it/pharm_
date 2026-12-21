"""Uji protokol C1 TANPA pelatihan: model tiruan deterministik berbasis string.

Yang dibuktikan:
  1. K salinan string sama -> rata-rata == solo (sanity_identity), dan uji ini BISA gagal (model tiruan yang
     bergantung pada posisi dalam batch harus ditangkap).
  2. enumerate_variants: kanonik di depan, unik, deterministik utk (smiles, seed), tersarang (prefix).
  3. isomeric=True/False benar-benar mengubah string untuk molekul bersterokimia.
  4. predict_variants: bentuk, padding NaN, n_eff, dan nilai per varian = prediksi tiruan string itu.
  5. arm_strings: A = apa adanya, B = kanonik.
Tidak menyentuh outputs/ atau data/.
"""
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.tta import c1_protocol as c1

MOLS = [
    "OC(=O)C(N)Cc1ccccc1",            # fenilalanin tanpa stereo
    "N[C@@H](Cc1ccccc1)C(=O)O",       # L-fenilalanin (stereo)
    "C[C@H](O)/C=C/c1ccccc1",         # stereo + ikatan ganda E
    "CCO",                            # sedikit penulisan unik
    "c1ccc2c(c1)[nH]c1ccccc12",       # karbazol
]


def stub(strings):
    """Prediksi tiruan: fungsi murni dari string (2 task)."""
    out = []
    for s in strings:
        h = zlib.crc32(s.encode()) / 2**32
        out.append([h, 1.0 - h])
    return np.array(out, dtype=np.float32)


def stub_batch_dependent(strings):
    """Model RUSAK: hasil bergantung pada posisi dalam panggilan -> sanity harus gagal."""
    p = stub(strings)
    p[:, 0] += 0.01 * np.arange(len(strings)) / max(len(strings), 1)
    return p


def main():
    # 1. sanity identity: lolos utk model benar, gagal utk model rusak
    d = c1.sanity_identity(stub, MOLS, k=20)
    assert d < 1e-5
    try:
        c1.sanity_identity(stub_batch_dependent, MOLS, k=20)
        raise SystemExit("sanity_identity TIDAK menangkap model rusak")
    except AssertionError:
        pass
    print("[ok] sanity_identity lolos utk model benar & menangkap model rusak")

    # 2. enumerasi
    for iso in (True, False):
        for m in MOLS:
            v = c1.enumerate_variants(m, 20, seed=3, isomeric=iso)
            assert v[0] == c1.canonical_string(m, iso), "kanonik harus di depan"
            assert len(v) == len(set(v)) <= 20
            assert v == c1.enumerate_variants(m, 20, seed=3, isomeric=iso), "tidak deterministik"
            v10 = c1.enumerate_variants(m, 10, seed=3, isomeric=iso)
            assert v[:len(v10)] == v10 or len(v10) < 10, "tidak tersarang"
    print("[ok] enumerasi: kanonik di depan, unik, deterministik, tersarang")

    # 3. isomeric menentukan string
    assert c1.canonical_string(MOLS[1], True) != c1.canonical_string(MOLS[1], False)
    assert "@" in c1.canonical_string(MOLS[1], True) and "@" not in c1.canonical_string(MOLS[1], False)
    print("[ok] isomeric True/False menghasilkan string berbeda utk molekul bersterokimia")

    # 4. predict_variants
    arm_in = c1.arm_strings("A", MOLS, True)
    r = c1.predict_variants(stub, arm_in, MOLS, k=20, seed=0, isomeric=True)
    assert r["solo"].shape == (len(MOLS), 2) and r["per_var"].shape == (len(MOLS), 20, 2)
    for i, vs in enumerate(r["variants"]):
        assert r["n_eff"][i] == len(vs)
        assert np.allclose(r["per_var"][i, :len(vs)], stub(vs), atol=1e-6)
        assert np.isnan(r["per_var"][i, len(vs):]).all()
        assert np.allclose(r["solo"][i], stub([arm_in[i]])[0], atol=1e-6)
    # tta_mean mengabaikan NaN & tersarang
    i_ccO = MOLS.index("CCO")
    assert r["n_eff"][i_ccO] < 20, "CCO harus punya K efektif < 20"
    assert np.allclose(c1.tta_mean(r["per_var"])[i_ccO], stub(r["variants"][i_ccO]).mean(axis=0), atol=1e-6)
    assert np.allclose(c1.tta_mean(r["per_var"], 1), r["per_var"][:, 0], atol=1e-9)
    print("[ok] predict_variants: bentuk, NaN, n_eff, nilai, tersarang")

    # 5. lengan
    assert c1.arm_strings("A", MOLS, True) == MOLS
    assert c1.arm_strings("B", MOLS, True) == [c1.canonical_string(m, True) for m in MOLS]
    print("[ok] arm_strings A/B")

    # 6. laporan
    L = c1.token_lengths(lambda xs: [len(x) for x in xs], MOLS)
    rep = c1.truncation_report(L, 10)
    assert rep["n_truncated"] == int((L > 10).sum())
    ek = c1.effective_k_report(r["n_eff"], 20)
    assert ek["n_molecules_below_k"] >= 1
    print("[ok] laporan pemotongan & K efektif")

    # 7. perbandingan versi: rdkit menulis "2026.03.3", pip menulis "2026.3.3" -> HARUS dianggap sama
    assert c1.version_tuple("2026.03.3") == c1.version_tuple("2026.3.3") == (2026, 3, 3)
    assert c1.version_tuple("2026.09.3") != c1.version_tuple("2026.3.3")
    assert c1.version_tuple("2025.03.1b1") == (2025, 3, 1)
    try:
        c1.version_tuple("abc")
        raise SystemExit("version_tuple menerima string yang bukan versi")
    except ValueError:
        pass
    print("[ok] version_tuple: 2026.03.3 == 2026.3.3, 2026.09.3 beda")
    print("\nPROTOKOL C1 OK (tanpa pelatihan)")


if __name__ == "__main__":
    main()
