"""Uji analisis RUN UTAMA (scripts/26) pada data TIRUAN, tanpa pelatihan dan tanpa menyentuh outputs/.

Yang dibuktikan:
  1. holm dan boot_p memberi angka yang benar pada kasus hitung-tangan (sama dengan scripts/19).
  2. equiv_status membedakan empat keadaan selang 90% terhadap ±δ.
  3. Ujung ke ujung (3 dataset tiruan, ClinTox dua tugas): semua CSV tertulis, I = E_A - E_B persis,
     lengan dengan TTA == solo memberi E = 0 persis, lengan yang dirusak memberi E < 0 dengan selang tanpa 0.
  4. TOST ditandai "tidak berlaku" bila lantai (1,645 x SE) > δ = 0,007 pada data berderau.
  5. Run gagal (val AUC <= 0,55) memunculkan varian 'tanpa_run_gagal' dan TIDAK membuang apa pun dari 'semua_run'.
  6. Penjaga: seed >= 100 ditolak; berkas hilang ditolak; berkas ber-tag ditolak.
  7. Tidak ada berkas yang ditulis ke outputs/results/c1_main di repo.
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np


def load26():
    spec = importlib.util.spec_from_file_location("c1_main", os.path.join(ROOT, "scripts", "26_c1_main_analysis.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_run(d, ds, arm, seed, y, solo, per_var, auc_val=0.9, tag="", iso=1):
    base = os.path.join(d, f"{ds}_arm{arm}_iso{iso}_seed{seed}" + (f"_{tag}" if tag else ""))
    np.savez_compressed(base + ".npz", solo=solo.astype(np.float32), per_var=per_var.astype(np.float32),
                        n_eff=np.full(len(y), per_var.shape[1]), y_test=y)
    meta = {"dataset": ds, "arm": arm, "seed": seed, "isomeric": iso, "K": per_var.shape[1], "tag": tag,
            "auc_solo": 0.8, "auc_tta": 0.8, "auc_val_solo": auc_val, "sanity_identity_maxdiff": 1e-7,
            "fit_seconds": 20.0, "device": "cuda:0", "gpu_name": "Tesla T4", "torch": "x", "rdkit": "2026.03.3",
            "effective_k": {"mean": float(per_var.shape[1]), "n_molecules_below_k": 0}, "truncation": None,
            "auc_tta_by_k_nested": {"1": 0.8, "5": 0.8, "10": 0.8, "20": 0.8}}
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f)


def make_dataset(d, ds, seeds, n=140, tasks=1, seed_noise=0.04, rng=None, degrade_A=True, failed_seed=None):
    rng = rng or np.random.default_rng(11)
    y = (rng.random((n, tasks)) < 0.4).astype(np.float64)
    y[0, :], y[1, :] = 1, 0                      # pastikan kedua kelas ada
    base_score = y * 1.2 + rng.normal(0, 1.0, size=y.shape)
    ysave = y[:, 0] if tasks == 1 else y
    K = 6
    for s in seeds:
        solo = 1 / (1 + np.exp(-(base_score + rng.normal(0, seed_noise * 8, size=y.shape))))
        # lengan B: TTA identik dengan solo (E_B = 0 persis)
        pvB = np.repeat(solo[:, None, :], K, axis=1)
        write_run(d, ds, "B", s, ysave, solo, pvB)
        # lengan A: varian berderau besar -> TTA lebih buruk
        soloA = 1 / (1 + np.exp(-(base_score + rng.normal(0, seed_noise * 8, size=y.shape))))
        pvA = 1 / (1 + np.exp(-(base_score[:, None, :] * 0.2 + rng.normal(0, 2.5, size=(n, K, tasks)))))
        if not degrade_A:
            pvA = np.repeat(soloA[:, None, :], K, axis=1)
        write_run(d, ds, "A", s, ysave, soloA, pvA,
                  auc_val=(0.5 if (failed_seed is not None and s == failed_seed) else 0.9))


def main():
    m = load26()
    # 1. hitung-tangan
    p = np.array([0.01, 0.04, 0.03])
    adj = m.holm(p)
    assert np.allclose(adj, [0.03, 0.06, 0.06]), adj          # 3*0.01, max(0.03,2*0.03)=0.06, max(0.06,1*0.04)=0.06
    assert abs(m.boot_p(np.array([1.0] * 100)) - min(1.0, 2 * 1 / 101)) < 1e-12
    assert m.boot_p(np.zeros(50)) == 1.0
    # 2. status
    d = 0.007
    assert m.equiv_status(-0.003, 0.003, d).startswith("CI90 di dalam")
    assert m.equiv_status(-0.08, -0.01, d) == "CI90 seluruhnya di bawah -δ"
    assert m.equiv_status(0.01, 0.05, d) == "CI90 seluruhnya di atas +δ"
    assert m.equiv_status(-0.08, -0.002, d).startswith("CI90 memuat")
    print("1-2 ok: holm, boot_p, equiv_status")

    tmp = tempfile.mkdtemp(prefix="c1main_")
    try:
        ind, outd = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        os.makedirs(ind)
        seeds = list(range(5))
        make_dataset(ind, "bbbp", seeds, rng=np.random.default_rng(1))
        make_dataset(ind, "bace", seeds, rng=np.random.default_rng(2), failed_seed=3)
        make_dataset(ind, "clintox", seeds, tasks=2, n=148, rng=np.random.default_rng(3))
        before = set(os.listdir(os.path.join(ROOT, "outputs", "results"))) if os.path.isdir(
            os.path.join(ROOT, "outputs", "results")) else set()
        argv = ["26", "--isomeric", "1", "--seeds", *map(str, seeds), "--in-dir", ind, "--out-dir", outd,
                "--n-boot", "400"]
        old = sys.argv
        sys.argv = argv
        try:
            m.main()
        finally:
            sys.argv = old
        import pandas as pd
        for name in ("estimates", "f1_f2", "decision_rows", "sensitivity", "k_nested", "run_checks"):
            assert os.path.exists(os.path.join(outd, f"{name}.csv")), name
        est = pd.read_csv(os.path.join(outd, "estimates.csv"))
        allrun = est[est.varian == "semua_run"]
        for ds in ("bbbp", "bace", "clintox"):
            g = allrun[allrun.dataset == ds].set_index("kuantitas")
            assert abs(g.loc["E_B", "mean"]) < 1e-9 and abs(g.loc["E_B", "lo95"]) < 1e-9 and abs(g.loc["E_B", "hi95"]) < 1e-9, ds
            assert g.loc["E_A", "mean"] < -0.02 and g.loc["E_A", "hi95"] < 0, (ds, g.loc["E_A"].to_dict())
            assert abs(g.loc["I", "mean"] - (g.loc["E_A", "mean"] - g.loc["E_B", "mean"])) < 1e-12
        print("3 ok: E_B = 0 persis, E_A < 0 dengan selang tanpa 0, I = E_A - E_B persis (3 dataset, ClinTox 2 tugas)")

        # 4. TOST berlaku/tidak. E_B = 0 persis -> lantai 0 -> TOST berlaku dan lolos (kasus degenerat, memang benar)
        f = pd.read_csv(os.path.join(outd, "f1_f2.csv"))
        r = f[(f.dataset == "bbbp") & (f.varian == "semua_run")].iloc[0]
        assert bool(r.tost_berlaku)
        dec =pd.read_csv(os.path.join(outd, "decision_rows.csv"))
        assert bool(dec[(dec.dataset == "bbbp") & (dec.varian == "semua_run")].iloc[0]["E_B_lolos_TOST"])
        # kasus berderau: lantai > δ -> tidak berlaku. Rakit langsung dari summarize().
        rng = np.random.default_rng(5)
        base = rng.normal(-0.03, 0.007, size=10)
        D = base[None, :] + rng.normal(0, 0.012, size=(2000, 1)) + rng.normal(0, 0.003, size=(2000, 10))
        sd = rng.integers(0, 10, size=(2000, 10))
        s = m.summarize(base, D, sd)
        c = m.decision_conditions(s, s, 0.2, m.DELTA)
        assert s["tost_floor"] > m.DELTA and not c["TOST_berlaku"] and not c["E_B_lolos_TOST"], s["tost_floor"]
        print(f"4 ok: lantai TOST {s['tost_floor']:.4f} > δ={m.DELTA} -> 'tidak berlaku'")

        # 5. run gagal
        assert (est[(est.dataset == "bace") & (est.varian == "tanpa_run_gagal")].shape[0] == 4)
        assert (est[(est.dataset == "bace") & (est.varian == "semua_run")].shape[0] == 4)
        assert est[(est.dataset == "bace") & (est.varian == "semua_run")]["n_seed"].eq(5).all()
        assert est[(est.dataset == "bace") & (est.varian == "tanpa_run_gagal")]["n_seed"].eq(4).all()
        assert est[(est.dataset == "bbbp")].varian.eq("semua_run").all()
        print("5 ok: run gagal -> dua varian, 'semua_run' tetap 5 seed, 'tanpa' 4 seed")

        # 6. penjaga
        for bad in (["--seeds", "100", "101"],):
            sys.argv = ["26", "--isomeric", "1", *bad, "--in-dir", ind, "--out-dir", outd]
            try:
                m.main()
                raise AssertionError("seed pilot harus ditolak")
            except SystemExit as e:
                assert "pilot" in str(e)
        sys.argv = ["26", "--isomeric", "1", "--seeds", "0", "1", "2", "3", "4", "5", "--in-dir", ind,
                    "--out-dir", outd]
        try:
            m.main()
            raise AssertionError("berkas hilang harus ditolak")
        except SystemExit as e:
            assert "tidak ada" in str(e)
        tagdir = os.path.join(tmp, "tag")
        os.makedirs(tagdir)
        make_dataset(tagdir, "bbbp", [0, 1], rng=np.random.default_rng(9))
        # sisipkan metadata ber-tag
        p0 = os.path.join(tagdir, "bbbp_armA_iso1_seed0.json")
        meta = json.load(open(p0)); meta["tag"] = "rep1"; json.dump(meta, open(p0, "w"))
        sys.argv = ["26", "--isomeric", "1", "--datasets", "bbbp", "--seeds", "0", "1", "--in-dir", tagdir,
                    "--out-dir", os.path.join(tmp, "o2"), "--n-boot", "100"]
        try:
            m.main()
            raise AssertionError("berkas ber-tag harus ditolak")
        except SystemExit as e:
            assert "ber-tag" in str(e)
        sys.argv = old
        print("6 ok: seed pilot, berkas hilang, berkas ber-tag ditolak")

        # 7. repo tidak tersentuh
        assert not os.path.exists(os.path.join(ROOT, "outputs", "results", "c1_main")), "skrip menulis ke repo"
        after = set(os.listdir(os.path.join(ROOT, "outputs", "results"))) if os.path.isdir(
            os.path.join(ROOT, "outputs", "results")) else set()
        assert before == after
        print("7 ok: outputs/ di repo tidak berubah")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nSEMUA UJI LOLOS (data tiruan; bukan uji angka eksperimen).")


if __name__ == "__main__":
    main()
