"""24_pilot_se.py — analisis PILOT SE lengan B (variansi saja, BUTA terhadap rerata efek).

Dasar keputusan: docs/audit/PETA_REFERENSI_PILOT.md (D2 jumlah seed, D3 batas atas Browne,
D5 buta rerata, D6 dua jenis SE, D10 lantai pengulangan, D11 kriteria run gagal) dan
docs/audit/RENCANA_C1_C3.md bagian 6f/6i/6j.

TUJUAN: menjawab "margin berapa yang terjangkau dengan 10 seed", BUKAN menentukan δ dan BUKAN
melaporkan hasil C1. Karena itu skrip ini SENGAJA tidak pernah menghitung, mencetak, atau menyimpan
rerata E_B maupun selang kepercayaannya (selang akan membocorkan pusatnya). Yang keluar hanya
ukuran SEBARAN: SD antar-seed, SE bootstrap, dekomposisi komponen, dan margin terjangkau.
Kebutaan ini PROSEDURAL, bukan kriptografis: nilai E_B per seed tetap ada di berkas JSON
keluaran scripts/23, jadi siapa pun bisa menghitungnya. Komitmennya: jangan dihitung sebelum
δ dibekukan dan alasannya ditulis.

Masukan : outputs/results/c1_notation_control/{ds}_armB_iso{0|1}_seed{s}.{npz,json}
Keluaran: outputs/results/pilot_se/{se_table,failed_runs,repeat_floor,timing}.csv + ringkasan.json

Bootstrap mengikuti konvensi scripts/19 dan scripts/22 persis: B=10000, rng seed 12345,
bobot molekul multinomial, seed diundi ulang untuk tingkat kedua.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.stats import chi2, norm

import config
from src.tta import c1_protocol as c1

IN_DIR = os.path.join(config.PATHS["results"], "c1_notation_control")
OUT_DIR = os.path.join(config.PATHS["results"], "pilot_se")
B = 10000
RNG_SEED = 12345
Z90 = norm.ppf(0.95)          # sama dengan scripts/22
GAMMA = 0.20                  # batas atas kepercayaan 80% untuk SD (Browne 1995 via Knopov; PETA D3)
FAIL_VAL_AUC = 0.55           # kriteria run gagal (PETA D11; ambang operasional, bukan dari sumber)
N_MAIN_SEEDS = 10             # jumlah seed run utama yang diproyeksikan

# Kunci yang HARAM muncul di keluaran apa pun (penjaga kebutaan, PETA D5).
FORBIDDEN = ("mean_diff", "mean_effect", "effect_mean", "e_mean", "mean_e",
             "lo95", "hi95", "ci_lo", "ci_hi", "auc_solo", "auc_tta")


# ---------------------------------------------------------------------------
# AUC berbobot — SALINAN dari scripts/22 (wajib identik; diperiksa di _self_check)
# ---------------------------------------------------------------------------
def _concord(y, s):
    sp, sn = s[y == 1][:, None], s[y == 0][None, :]
    return (sp > sn).astype(np.float64) + 0.5 * (sp == sn)


def _auc_boot(y, s, W):
    pos, neg = y == 1, y == 0
    M = _concord(y, s)
    Wp, Wn = W[:, pos], W[:, neg]
    num = np.einsum("bi,ij,bj->b", Wp, M, Wn, optimize=True)
    den = Wp.sum(1) * Wn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _macro_boot(Y, S, W):
    a = np.stack([_auc_boot(Y[:, k], S[:, k], W) for k in range(Y.shape[1])], 1)
    with np.errstate(all="ignore"):
        return np.nanmean(a, 1)


def _macro_full(Y, S):
    return _macro_boot(Y, S, np.ones((1, len(Y))))[0]


def _self_check():
    """AUC di sini harus sama dengan src.evaluation.metrics pada kasus tanpa bobot."""
    rng = np.random.default_rng(7)
    y = (rng.random((60, 1)) < 0.4).astype(float)
    s = rng.random((60, 1))
    mine = _macro_full(y, s)
    try:
        from src.evaluation import metrics
        theirs = float(metrics.roc_auc_macro(y, s))
    except Exception as e:                      # noqa: BLE001
        print(f"  [peringatan] pembanding metrics tak tersedia ({type(e).__name__}); self-check dilewati")
        return
    if abs(mine - theirs) > 1e-9:
        raise SystemExit(f"AUC skrip ini ({mine:.12f}) != src.evaluation.metrics ({theirs:.12f}). "
                         f"Salinan fungsi sudah menyimpang dari scripts/22 — perbaiki dulu.")
    print(f"  self-check AUC: cocok dengan src.evaluation.metrics (selisih {abs(mine - theirs):.1e})")


# ---------------------------------------------------------------------------
# Statistik pilot
# ---------------------------------------------------------------------------
def browne_upper(sd: float, n: int, gamma: float = GAMMA) -> float:
    """Batas atas kepercayaan 100(1-gamma)% untuk SD dari n pengamatan (asumsi normal).

    sd_atas = sd * sqrt(df / chi2_{gamma, df}). Untuk n=5, gamma=0,20 -> 1,558; n=10 -> 1,293.
    Asumsi normal pada SD antar-seed TIDAK dapat diuji dengan n sekecil ini; dicatat sebagai batas."""
    df = n - 1
    if df < 1:
        return float("nan")
    return float(sd * np.sqrt(df / chi2.ppf(gamma, df)))


def tost_power(se: float, delta: float, tau: float = 0.0) -> float:
    """Daya TOST (sama persis dengan scripts/22.tost_power)."""
    lo, hi = -delta + Z90 * se, delta - Z90 * se
    if lo >= hi:
        return 0.0
    return float(norm.cdf((hi - tau) / se) - norm.cdf((lo - tau) / se))


def delta_for_power(se: float, target: float = 0.80, tau: float = 0.0) -> float:
    """Margin terkecil yang mencapai `target` daya bila efek sebenarnya = tau. Bisektsi."""
    if not np.isfinite(se) or se <= 0:
        return float("nan")
    lo, hi = Z90 * se, Z90 * se * 50
    if tost_power(se, hi, tau) < target:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        if tost_power(se, mid, tau) < target:
            lo = mid
        else:
            hi = mid
    return float(hi)


def load_run(path_npz: str):
    d = np.load(path_npz)
    with open(path_npz[:-4] + ".json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return d, meta


def effect_per_seed(Y, runs, W):
    """E = AUC(TTA) - AUC(solo) per run. Mengembalikan (base, D) seperti scripts/22.contrast:
    base = selisih pada uji penuh per run; D = (B, n_run) selisih pada tiap replikasi bootstrap."""
    base, cols = [], []
    for d, _ in runs:
        solo = d["solo"].astype(np.float64)
        tta = c1.tta_mean(d["per_var"].astype(np.float64))
        base.append(_macro_full(Y, tta) - _macro_full(Y, solo))
        cols.append(_macro_boot(Y, tta, W) - _macro_boot(Y, solo, W))
    return np.asarray(base), np.stack(cols, 1)


def summarize_dispersion(base, D, seed_draw, n_test):
    """HANYA sebaran. Tidak ada rerata, tidak ada selang (selang membocorkan pusat)."""
    ok = np.isfinite(D).all(1)
    D, sd_draw = D[ok], seed_draw[ok]
    n = len(base)
    mol = D.mean(1)                                   # molekul diundi, seed tetap
    two = np.take_along_axis(D, sd_draw, 1).mean(1)    # molekul + seed diundi
    sd_seed = float(np.std(base, ddof=1))
    se_mol, se_two = float(np.std(mol, ddof=1)), float(np.std(two, ddof=1))
    out = {
        "n_seed_pilot": n, "n_test": int(n_test), "n_boot_valid": int(ok.sum()),
        "sd_seed": sd_seed,
        "sd_seed_upper80": browne_upper(sd_seed, n),
        "sd_seed_upper90": browne_upper(sd_seed, n, gamma=0.10),
        "se_mol_only": se_mol, "se_two_level": se_two,
    }
    # Dekomposisi & proyeksi ke run utama (N_MAIN_SEEDS seed), pada SD titik dan SD batas atas.
    for lbl, s in (("titik", sd_seed), ("upper80", out["sd_seed_upper80"])):
        var = se_mol ** 2 + s ** 2 / N_MAIN_SEEDS
        se = float(np.sqrt(var))
        out[f"se_proj{N_MAIN_SEEDS}_{lbl}"] = se
        out[f"share_seed_{lbl}"] = float((s ** 2 / N_MAIN_SEEDS) / var) if var > 0 else float("nan")
        out[f"delta_floor_{lbl}"] = float(Z90 * se)              # di bawah ini daya TOST = 0
        out[f"delta_power80_{lbl}"] = delta_for_power(se)        # margin terjangkau pada daya 0,80
    return out


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["bbbp", "bace"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(100, 110)))
    ap.add_argument("--isomeric", type=int, choices=[0, 1], required=True,
                    help="WAJIB: 1/0, harus sama dengan yang dipakai scripts/23")
    ap.add_argument("--arm", default="B", choices=["A", "B"])
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"PILOT SE — lengan {a.arm}, iso={a.isomeric}, B={B}, rng={RNG_SEED}")
    print("MODE BUTA: rerata E_B tidak dihitung, tidak dicetak, tidak disimpan.")
    _self_check()

    rng = np.random.default_rng(RNG_SEED)
    se_rows, fail_rows, timing_rows, floor_rows = [], [], [], []

    for ds in a.datasets:
        paths, metas = [], []
        for s in a.seeds:
            p = os.path.join(IN_DIR, f"{ds}_arm{a.arm}_iso{a.isomeric}_seed{s}.npz")
            if not os.path.exists(p):
                raise SystemExit(f"tidak ada: {p}. Jalankan scripts/23 untuk seed itu dulu.")
            paths.append(p)
        runs = [load_run(p) for p in paths]
        metas = [m for _, m in runs]
        Y = runs[0][0]["y_test"].astype(np.float64)
        if Y.ndim == 1:
            Y = Y[:, None]
        for (d, m) in runs[1:]:
            yy = d["y_test"].astype(np.float64)
            yy = yy[:, None] if yy.ndim == 1 else yy
            if not np.array_equal(yy, Y):
                raise SystemExit(f"label test berbeda antar seed di {ds}: berkas tidak sebanding.")
        n = len(Y)

        W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float64)
        seed_draw = rng.integers(0, len(runs), size=(B, len(runs)))
        base, D = effect_per_seed(Y, runs, W)
        row = summarize_dispersion(base, D, seed_draw, n)
        row.update(dataset=ds, arm=a.arm, isomeric=a.isomeric)
        se_rows.append(row)

        # --- run gagal (D11) ---
        for m in metas:
            v = m.get("auc_val_solo")
            fail_rows.append({"dataset": ds, "seed": m["seed"], "auc_val_solo": v,
                              "gagal": (v is not None and v <= FAIL_VAL_AUC),
                              "kriteria": f"val AUC <= {FAIL_VAL_AUC}"})
        # --- waktu & lingkungan ---
        fs = [m["fit_seconds"] for m in metas]
        timing_rows.append({"dataset": ds, "n_run": len(fs), "fit_s_min": float(np.min(fs)),
                            "fit_s_median": float(np.median(fs)), "fit_s_max": float(np.max(fs)),
                            "fit_s_total": float(np.sum(fs)),
                            "gpu_name": metas[0].get("gpu_name"), "device": metas[0].get("device"),
                            "n_params": metas[0].get("n_params"), "torch": metas[0].get("torch"),
                            "rdkit": metas[0].get("rdkit")})

        # --- lantai pengulangan (D10): berkas ber-tag vs tanpa tag, seed sama ---
        for rp in sorted(glob.glob(os.path.join(IN_DIR, f"{ds}_arm{a.arm}_iso{a.isomeric}_seed*_*.npz"))):
            stem = os.path.basename(rp)[:-4]
            seed_s = stem.split("_seed")[1].split("_")[0]
            orig = os.path.join(IN_DIR, f"{ds}_arm{a.arm}_iso{a.isomeric}_seed{seed_s}.npz")
            if not os.path.exists(orig):
                continue
            d1, m1 = load_run(orig)
            d2, m2 = load_run(rp)
            e1 = _macro_full(Y, c1.tta_mean(d1["per_var"].astype(np.float64))) - _macro_full(Y, d1["solo"].astype(np.float64))
            e2 = _macro_full(Y, c1.tta_mean(d2["per_var"].astype(np.float64))) - _macro_full(Y, d2["solo"].astype(np.float64))
            floor_rows.append({
                "dataset": ds, "seed": int(seed_s), "tag": m2.get("tag", ""),
                "maxabs_solo": float(np.max(np.abs(d1["solo"] - d2["solo"]))),
                "maxabs_tta": float(np.max(np.abs(c1.tta_mean(d1["per_var"].astype(np.float64))
                                                  - c1.tta_mean(d2["per_var"].astype(np.float64))))),
                "abs_delta_E": float(abs(e1 - e2)),       # selisih dua efek: tidak membocorkan pusat
                "bit_identik": bool(np.array_equal(d1["solo"], d2["solo"])),
            })

    # --- penjaga kebutaan sebelum menulis apa pun ---
    for rows in (se_rows, fail_rows, timing_rows, floor_rows):
        for r in rows:
            bad = [k for k in r if any(f in k.lower() for f in FORBIDDEN)]
            if bad:
                raise SystemExit(f"PENJAGA KEBUTAAN: kolom terlarang akan ditulis: {bad}")

    import pandas as pd
    for name, rows in (("se_table", se_rows), ("failed_runs", fail_rows),
                       ("timing", timing_rows), ("repeat_floor", floor_rows)):
        if rows:
            path = os.path.join(OUT_DIR, f"{name}.csv")
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"  -> {path}")

    with open(os.path.join(OUT_DIR, "ringkasan.json"), "w", encoding="utf-8") as f:
        json.dump({"B": B, "rng_seed": RNG_SEED, "gamma_browne": GAMMA,
                   "fail_val_auc": FAIL_VAL_AUC, "n_main_seeds": N_MAIN_SEEDS,
                   "blind": True, "se_table": se_rows, "timing": timing_rows,
                   "repeat_floor": floor_rows, "failed_runs": fail_rows}, f, ensure_ascii=False, indent=1)

    print("\n== SEBARAN (tanpa rerata) ==")
    for r in se_rows:
        print(f"{r['dataset']:7s} n_seed={r['n_seed_pilot']:2d} SD_seed={r['sd_seed']:.4f} "
              f"(batas atas 80%={r['sd_seed_upper80']:.4f}) SE_mol={r['se_mol_only']:.4f} "
              f"SE_2tk={r['se_two_level']:.4f}")
        print(f"{'':7s} proyeksi {N_MAIN_SEEDS} seed: SE={r[f'se_proj{N_MAIN_SEEDS}_titik']:.4f} "
              f"(upper80={r[f'se_proj{N_MAIN_SEEDS}_upper80']:.4f}), porsi seed="
              f"{r['share_seed_titik']:.1%} | margin daya 0,80: "
              f"{r[f'delta_power80_titik']:.4f} (upper80={r[f'delta_power80_upper80']:.4f})")
    n_fail = sum(1 for r in fail_rows if r["gagal"])
    print(f"\nrun gagal (val AUC <= {FAIL_VAL_AUC}): {n_fail} dari {len(fail_rows)}")
    for r in floor_rows:
        print(f"lantai pengulangan {r['dataset']} seed {r['seed']}: bit-identik={r['bit_identik']} "
              f"maks|Δsolo|={r['maxabs_solo']:.2e} |ΔE|={r['abs_delta_E']:.2e}")
    print("\nCATATAN: skrip ini TIDAK menentukan δ. δ dibekukan peneliti sebelum run utama "
          "dengan alasan tertulis (substantif atau berbasis sumber daya; Lakens 2017).")


if __name__ == "__main__":
    main()
