"""Uji analisis PILOT SE (scripts/24) TANPA pelatihan dan TANPA menyentuh outputs/.

Yang dibuktikan:
  1. browne_upper cocok dengan angka tabel PETA 1e (n=5 -> 1,558; n=10 -> 1,293; monoton turun thd n).
  2. tost_power & delta_for_power konsisten: pada margin hasil delta_for_power, daya tepat 0,80;
     di bawah lantai Z90*SE daya = 0.
  3. summarize_dispersion: SD antar-seed benar, SE dua tingkat >= SE molekul-saja (seed menambah
     variansi), dekomposisi porsi seed benar, dan proyeksi 10 seed memakai rumus yang dimaksud.
  4. PENJAGA KEBUTAAN: tak satu pun kolom keluaran memuat rerata/selang, dan penjaga MENANGKAP kolom
     terlarang yang sengaja ditanam (uji negatif, bukan hanya positif).
  5. Keluaran tidak bergantung pada pusat efek: menggeser SEMUA E_B dengan konstanta tidak mengubah
     ukuran sebaran apa pun. Ini bukti mekanis bahwa skrip buta terhadap rerata.
"""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_script24():
    """Impor scripts/24_pilot_se.py (nama modul diawali angka, jadi lewat importlib)."""
    path = os.path.join(ROOT, "scripts", "24_pilot_se.py")
    spec = importlib.util.spec_from_file_location("pilot_se", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_runs(ps, n=120, rng=None):
    """Bangun (base, D) tiruan dari efek per seed `ps` tanpa menyentuh berkas apa pun."""
    rng = rng or np.random.default_rng(3)
    base = np.asarray(ps, dtype=float)
    # D: tiap replikasi bootstrap = efek seed + derau molekul bersama antar seed (mirip kenyataan:
    # set uji yang sama dipakai semua seed, jadi derau molekul berkorelasi penuh antar kolom).
    mol_noise = rng.normal(0, 0.01, size=(2000, 1))
    D = base[None, :] + mol_noise + rng.normal(0, 0.001, size=(2000, len(base)))
    return base, D


def main():
    m = _load_script24()

    # 1. batas atas Browne
    assert abs(m.browne_upper(1.0, 5) - 1.558) < 5e-4, m.browne_upper(1.0, 5)
    assert abs(m.browne_upper(1.0, 10) - 1.293) < 5e-4, m.browne_upper(1.0, 10)
    assert abs(m.browne_upper(1.0, 10, gamma=0.10) - 1.469) < 5e-4
    seq = [m.browne_upper(1.0, k) for k in (3, 5, 10, 20)]
    assert seq == sorted(seq, reverse=True), seq
    assert m.browne_upper(0.02, 10) > 0.02
    assert not np.isfinite(m.browne_upper(0.02, 1))
    print("[ok] browne_upper cocok dgn tabel PETA 1e dan monoton turun thd n")

    # 2. daya TOST
    se = 0.01
    assert m.tost_power(se, m.Z90 * se) == 0.0            # tepat di lantai: daya 0
    assert m.tost_power(se, m.Z90 * se * 0.5) == 0.0      # di bawah lantai: tetap 0
    d80 = m.delta_for_power(se, 0.80)
    assert abs(m.tost_power(se, d80) - 0.80) < 1e-3, (d80, m.tost_power(se, d80))
    assert d80 > m.Z90 * se
    assert m.delta_for_power(se, 0.80) < m.delta_for_power(se, 0.95)
    assert not np.isfinite(m.delta_for_power(0.0))
    print(f"[ok] tost_power/delta_for_power konsisten (SE=0,01 -> margin daya 0,80 = {d80:.4f})")

    # 3. ringkasan sebaran
    ps = [0.031, 0.019, 0.044, 0.022, 0.038, 0.027, 0.035, 0.016, 0.041, 0.029]
    base, D = _fake_runs(ps)
    sd_draw = np.random.default_rng(11).integers(0, len(ps), size=(D.shape[0], len(ps)))
    r = m.summarize_dispersion(base, D, sd_draw, n_test=120)
    assert r["n_seed_pilot"] == 10
    assert abs(r["sd_seed"] - float(np.std(base, ddof=1))) < 1e-12
    assert r["sd_seed_upper80"] > r["sd_seed"]
    assert r["sd_seed_upper90"] > r["sd_seed_upper80"]
    assert r["se_two_level"] >= r["se_mol_only"], (r["se_two_level"], r["se_mol_only"])
    exp = np.sqrt(r["se_mol_only"] ** 2 + r["sd_seed"] ** 2 / m.N_MAIN_SEEDS)
    assert abs(r["se_proj10_titik"] - exp) < 1e-12
    share = (r["sd_seed"] ** 2 / m.N_MAIN_SEEDS) / (r["se_proj10_titik"] ** 2)
    assert abs(r["share_seed_titik"] - share) < 1e-12
    assert r["se_proj10_upper80"] > r["se_proj10_titik"]
    assert abs(r["delta_floor_titik"] - m.Z90 * r["se_proj10_titik"]) < 1e-12
    assert r["delta_power80_titik"] > r["delta_floor_titik"]
    print(f"[ok] summarize_dispersion benar (SD_seed={r['sd_seed']:.4f}, "
          f"SE_2tk={r['se_two_level']:.4f}, porsi seed={r['share_seed_titik']:.1%})")

    # 4a. penjaga kebutaan: keluaran bersih
    bad = [k for k in r if any(f in k.lower() for f in m.FORBIDDEN)]
    assert not bad, bad
    assert not any("mean" in k.lower() for k in r), [k for k in r if "mean" in k.lower()]
    print("[ok] tak ada kolom rerata/selang di keluaran")

    # 4b. uji NEGATIF: penjaga harus MENANGKAP kolom terlarang yang ditanam
    planted = dict(r)
    planted["mean_diff"] = 0.03
    caught = [k for k in planted if any(f in k.lower() for f in m.FORBIDDEN)]
    assert caught == ["mean_diff"], caught
    print("[ok] penjaga menangkap kolom terlarang yang ditanam (mean_diff)")

    # 5. buta terhadap pusat: geser semua efek -> sebaran tidak berubah
    shift = 0.5
    base2, D2 = base + shift, D + shift
    r2 = m.summarize_dispersion(base2, D2, sd_draw, n_test=120)
    for k in r:
        if isinstance(r[k], float) and np.isfinite(r[k]):
            assert abs(r[k] - r2[k]) < 1e-9, (k, r[k], r2[k])
    print(f"[ok] menggeser semua E_B sebesar {shift} tidak mengubah satu pun angka keluaran")

    print("\nANALISIS PILOT SE OK (tanpa pelatihan, tanpa menyentuh outputs/)")


if __name__ == "__main__":
    main()
