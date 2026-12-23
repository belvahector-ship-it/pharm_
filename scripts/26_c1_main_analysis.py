"""26_c1_main_analysis.py — analisis RUN UTAMA C1 (Gerbang 4). Tidak melatih apa pun.

Membaca keluaran scripts/23 (seed 0-9, dua lengan, tiga dataset) dan menghitung HANYA yang dikunci di
docs/audit/RENCANA_C1_C3.md bagian 4 dan 5, ditambah sensitivitas 0,5x/1x/2x δ (DELTA_NOISE_FLOOR.md):

  E_A, E_B  = AUC(TTA) - AUC(solo) per lengan          (selang dua tingkat; B=10000, rng 12345)
  I         = E_A - E_B                                  (DESKRIPTIF, bukan syarat klaim)
  solo_B - solo_A                                        (DESKRIPTIF, tanpa klaim)
  F1        : E_B != 0, p bootstrap dua tingkat, Holm m=2 (BBBP, BACE). ClinTox eksploratif, tanpa Holm.
  F2        : selang 90% E_B terhadap ±δ. δ = 0,007 DIBEKUKAN (RENCANA bagian 5). Lantai TOST (1,645 x SE)
              > δ, jadi TOST tidak dapat lolos; skrip tetap menghitungnya apa adanya dan menandai
              "tidak berlaku" bila lantai > δ. Tidak ada klaim ekuivalensi dari skrip ini.

Skrip ini TIDAK memilih satu baris tabel keputusan: ia mencetak kondisi tiap baris (benar/salah) dan
manusia menerapkan tabel apa adanya. Operasionalisasi (pilihan saya, belum disetujui pengguna):
  - "selang tanpa 0" = selang 95% dua tingkat tidak memuat 0; baris ±δ memakai selang 90% (setara TOST).
  - "E_B < -δ" = rerata E_B di bawah -δ.
  - run gagal (val AUC solo <= 0,55; PETA D11) TIDAK dibuang; hasil dilaporkan dengan dan tanpa run gagal
    (seed yang gagal di satu lengan dibuang dari kedua lengan pada varian "tanpa").

Dua tingkat = molekul uji (bobot multinomial) dan seed (undian ulang) — SAMA dengan scripts/22 dan 24
(bukan scripts/19, yang hanya mengundi molekul lalu merata-ratakan seed; selang itu dilaporkan sebagai
kolom *_mol). Satu aliran rng per dataset (seed 12345), lengan A dan B memakai bobot molekul dan undian
seed yang SAMA supaya I terpasang (paired).

Masukan : outputs/results/c1_notation_control/{ds}_arm{A|B}_iso{0|1}_seed{s}.{npz,json}
Keluaran: outputs/results/c1_main/{estimates,f1_f2,decision_rows,sensitivity,k_nested,run_checks}.csv + ringkasan.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from scipy.stats import norm

import config

DELTA = 0.007                       # DIBEKUKAN 2026-12-24 (RENCANA bagian 5). Jangan diubah setelah hasil terlihat.
SENS_K = (0.5, 1.0, 2.0)
B = 10000
RNG_SEED = 12345
Z90 = norm.ppf(0.95)
FAIL_VAL_AUC = 0.55                 # PETA D11 (ambang operasional)
SANITY_ATOL = 1e-5
FORMAL = ("bbbp", "bace")           # F1/F2 hanya di sini; ClinTox eksploratif
K_NESTED = ("1", "5", "10", "20")


def _load_script24():
    path = os.path.join(ROOT, "scripts", "24_pilot_se.py")
    spec = importlib.util.spec_from_file_location("pilot_se", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P24 = _load_script24()              # AUC berbobot & effect_per_seed: SATU salinan, bukan dua


# ---------------------------------------------------------------------------
# Statistik
# ---------------------------------------------------------------------------
def boot_p(delta: np.ndarray) -> float:
    """Persis scripts/19: p dua sisi inversi persentil; lantai 2/(B+1)."""
    d = delta[np.isfinite(delta)]
    k = min(int((d <= 0).sum()), int((d >= 0).sum()))
    return min(1.0, 2.0 * (k + 1) / (len(d) + 1))


def holm(pvals: np.ndarray) -> np.ndarray:
    """Persis scripts/19 (step-down, p terkoreksi)."""
    m = len(pvals)
    order = np.argsort(pvals, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def summarize(base: np.ndarray, D: np.ndarray, seed_draw: np.ndarray) -> dict:
    """base (S,): kontras pada uji penuh per seed. D (B,S): kontras per replikasi bootstrap molekul.
    seed_draw (B,S): indeks seed yang diundi. Dua tingkat = molekul + seed."""
    ok = np.isfinite(D).all(1)
    Dk, sd = D[ok], seed_draw[ok]
    two = np.take_along_axis(Dk, sd, 1).mean(1)
    mol = Dk.mean(1)
    lo95, hi95 = np.percentile(two, [2.5, 97.5])
    lo90, hi90 = np.percentile(two, [5, 95])
    mlo95, mhi95 = np.percentile(mol, [2.5, 97.5])
    se_two = float(np.std(two, ddof=1))
    return {
        "n_seed": int(len(base)), "mean": float(np.mean(base)), "sd_seed": float(np.std(base, ddof=1)),
        "seeds_pos": int((base > 0).sum()), "seeds_neg": int((base < 0).sum()),
        "se_two_level": se_two, "se_mol_only": float(np.std(mol, ddof=1)),
        "lo95": float(lo95), "hi95": float(hi95), "lo90": float(lo90), "hi90": float(hi90),
        "lo95_mol": float(mlo95), "hi95_mol": float(mhi95),
        "p_boot": boot_p(two), "p_boot_mol": boot_p(mol), "n_boot_valid": int(ok.sum()),
        "tost_floor": float(Z90 * se_two),
    }


def equiv_status(lo90: float, hi90: float, delta: float) -> str:
    if lo90 > -delta and hi90 < delta:
        return "CI90 di dalam ±δ (TOST lolos)"
    if hi90 < -delta:
        return "CI90 seluruhnya di bawah -δ"
    if lo90 > delta:
        return "CI90 seluruhnya di atas +δ"
    return "CI90 memuat nilai di dalam dan di luar ±δ"


def excludes_zero(lo: float, hi: float) -> bool:
    return bool(lo > 0 or hi < 0)


# ---------------------------------------------------------------------------
# Muat run
# ---------------------------------------------------------------------------
def load_arm(in_dir: str, ds: str, arm: str, iso: int, seeds: list[int]):
    runs, missing = [], []
    for s in seeds:
        p = os.path.join(in_dir, f"{ds}_arm{arm}_iso{iso}_seed{s}.npz")
        if not os.path.exists(p) or not os.path.exists(p[:-4] + ".json"):
            missing.append(p)
            continue
        d, m = P24.load_run(p)
        if int(m["seed"]) != s or m["arm"] != arm or int(m["isomeric"]) != iso or m["dataset"] != ds:
            raise SystemExit(f"metadata tidak cocok dengan nama berkas: {p}")
        if m.get("tag"):
            raise SystemExit(f"berkas ber-tag tidak boleh ada di run utama: {p}")
        runs.append((d, m))
    if missing:
        raise SystemExit(f"{len(missing)} berkas tidak ada untuk {ds} lengan {arm}, contoh: {missing[0]}")
    return runs


def _y(d) -> np.ndarray:
    y = d["y_test"].astype(np.float64)
    return y[:, None] if y.ndim == 1 else y


def solo_boot(Y, runs, W):
    """AUC solo per seed: (base (S,), D (B,S))."""
    base, cols = [], []
    for d, _ in runs:
        s = d["solo"].astype(np.float64)
        base.append(P24._macro_full(Y, s))
        cols.append(P24._macro_boot(Y, s, W))
    return np.asarray(base), np.stack(cols, 1)


# ---------------------------------------------------------------------------
def analyze_dataset(ds, runs_A, runs_B, seeds, n_boot, drop_seeds=()):
    """Mengembalikan dict hasil. drop_seeds: seed yang dibuang dari KEDUA lengan (varian 'tanpa run gagal')."""
    keep = [i for i, s in enumerate(seeds) if s not in set(drop_seeds)]
    rA = [runs_A[i] for i in keep]
    rB = [runs_B[i] for i in keep]
    Y = _y(rA[0][0])
    for d, _ in rA + rB:
        if not np.array_equal(_y(d), Y):
            raise SystemExit(f"label uji berbeda antar run di {ds}: tidak sebanding.")
    n = len(Y)
    rng = np.random.default_rng(RNG_SEED)            # satu aliran per dataset; A dan B berbagi undian
    W = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)
    seed_draw = rng.integers(0, len(rA), size=(n_boot, len(rA)))

    bA, DA = P24.effect_per_seed(Y, rA, W)
    bB, DB = P24.effect_per_seed(Y, rB, W)
    sA, DsA = solo_boot(Y, rA, W)
    sB, DsB = solo_boot(Y, rB, W)

    out = {
        "n_test": n, "n_seed": len(rA),
        "E_A": summarize(bA, DA, seed_draw),
        "E_B": summarize(bB, DB, seed_draw),
        "I": summarize(bA - bB, DA - DB, seed_draw),
        "solo_B_minus_A": summarize(sB - sA, DsB - DsA, seed_draw),
        "solo_A_auc_mean": float(sA.mean()), "solo_B_auc_mean": float(sB.mean()),
    }
    return out


def decision_conditions(E_A, E_B, p_holm, delta):
    """Kondisi tiap baris tabel keputusan (RENCANA bagian 5). Tidak memilih satu baris."""
    eq = equiv_status(E_B["lo90"], E_B["hi90"], delta)
    tost_applicable = E_B["tost_floor"] <= delta
    ci95_ex0 = excludes_zero(E_B["lo95"], E_B["hi95"])
    return {
        "E_B_lolos_TOST": bool(eq.startswith("CI90 di dalam")) and tost_applicable,
        "TOST_berlaku": bool(tost_applicable),
        "E_B_di_bawah_-δ_dan_Holm<0,05": bool(E_B["mean"] < -delta and p_holm is not None and p_holm < 0.05),
        "atribusi_parsial(E_B<0,|E_B|<|E_A|,CI95 tanpa 0)": bool(
            E_B["mean"] < 0 and abs(E_B["mean"]) < abs(E_A["mean"]) and ci95_ex0),
        "E_B_di_atas_+δ_CI95_tanpa_0": bool(E_B["mean"] > delta and ci95_ex0),
        "CI90_memuat_di_dalam_dan_di_luar_±δ": bool(eq.startswith("CI90 memuat")),
        "status_CI90_vs_±δ": eq,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isomeric", type=int, choices=[0, 1], required=True,
                    help="WAJIB; harus sama dengan scripts/23 (keputusan peneliti: 1)")
    ap.add_argument("--datasets", nargs="+", default=["bbbp", "bace", "clintox"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--in-dir", default=os.path.join(config.PATHS["results"], "c1_notation_control"))
    ap.add_argument("--out-dir", default=os.path.join(config.PATHS["results"], "c1_main"))
    ap.add_argument("--n-boot", type=int, default=B, help="hanya untuk uji; run sungguhan memakai 10000")
    a = ap.parse_args()
    if any(s >= 100 for s in a.seeds):
        raise SystemExit("seed >= 100 adalah seed pilot; jangan dicampur ke run utama.")

    import pandas as pd
    os.makedirs(a.out_dir, exist_ok=True)
    P24._self_check()
    print(f"ANALISIS RUN UTAMA C1 — iso={a.isomeric}, δ={DELTA} (beku), B={a.n_boot}, rng={RNG_SEED}")

    est_rows, f_rows, dec_rows, sens_rows, k_rows, chk_rows = [], [], [], [], [], []
    raw = {}
    for ds in a.datasets:
        rA = load_arm(a.in_dir, ds, "A", a.isomeric, a.seeds)
        rB = load_arm(a.in_dir, ds, "B", a.isomeric, a.seeds)
        raw[ds] = (rA, rB)
        failed = sorted({m["seed"] for _, m in rA + rB
                         if m.get("auc_val_solo") is not None and m["auc_val_solo"] <= FAIL_VAL_AUC})
        for arm, runs in (("A", rA), ("B", rB)):
            for d, m in runs:
                tr = m.get("truncation") or {}
                chk_rows.append({
                    "dataset": ds, "arm": arm, "seed": m["seed"], "auc_val_solo": m.get("auc_val_solo"),
                    "gagal": bool(m.get("auc_val_solo") is not None and m["auc_val_solo"] <= FAIL_VAL_AUC),
                    "sanity_maxdiff": m.get("sanity_identity_maxdiff"),
                    "sanity_ok": bool(m.get("sanity_identity_maxdiff") is not None
                                      and m["sanity_identity_maxdiff"] <= SANITY_ATOL),
                    "fit_seconds": m.get("fit_seconds"), "device": m.get("device"), "gpu_name": m.get("gpu_name"),
                    "torch": m.get("torch"), "rdkit": m.get("rdkit"),
                    "k_eff_mean": (m.get("effective_k") or {}).get("mean"),
                    "k_eff_n_below_k": (m.get("effective_k") or {}).get("n_molecules_below_k"),
                    "trunc_frac_solo": (tr.get("test_solo") or {}).get("frac_truncated"),
                    "trunc_frac_variants": (tr.get("test_variants") or {}).get("frac_truncated"),
                    "auc_solo_test": m["auc_solo"],
                })
        # arah AUC (gerbang sebelum membuka B; PETA/RENCANA bagian 6, Gerbang 3)
        for arm, runs in (("A", rA), ("B", rB)):
            for k in K_NESTED:
                vals = [m["auc_tta_by_k_nested"][k] - m["auc_solo"] for _, m in runs]
                k_rows.append({"dataset": ds, "arm": arm, "K": int(k), "E_mean": float(np.mean(vals)),
                               "E_sd_seed": float(np.std(vals, ddof=1)), "n_seed": len(vals)})

        variants = [("semua_run", ())]
        if failed:
            variants.append(("tanpa_run_gagal", tuple(failed)))
        for label, drop in variants:
            res = analyze_dataset(ds, rA, rB, a.seeds, a.n_boot, drop_seeds=drop)
            raw[(ds, label)] = res
            for q in ("E_A", "E_B", "I", "solo_B_minus_A"):
                row = {"dataset": ds, "varian": label, "kuantitas": q, "n_test": res["n_test"],
                       "seed_dibuang": ";".join(map(str, drop))}
                row.update(res[q])
                est_rows.append(row)

    # --- F1 (Holm m=2 pada BBBP, BACE; varian semua_run) dan F2 + baris keputusan ---
    formal = [d for d in a.datasets if d in FORMAL]
    p_raw = {d: raw[(d, "semua_run")]["E_B"]["p_boot"] for d in formal}
    p_adj = dict(zip(formal, holm(np.array([p_raw[d] for d in formal])))) if formal else {}
    for ds in a.datasets:
        for label in ("semua_run", "tanpa_run_gagal"):
            if (ds, label) not in raw:
                continue
            res = raw[(ds, label)]
            EA, EB = res["E_A"], res["E_B"]
            ph = float(p_adj[ds]) if (ds in p_adj and label == "semua_run") else None
            cond = decision_conditions(EA, EB, ph, DELTA)
            f_rows.append({
                "dataset": ds, "varian": label, "formal": ds in FORMAL,
                "E_B_mean": EB["mean"], "lo95": EB["lo95"], "hi95": EB["hi95"], "lo90": EB["lo90"], "hi90": EB["hi90"],
                "p_boot_F1": EB["p_boot"], "p_holm_F1": ph, "delta": DELTA, "tost_floor": EB["tost_floor"],
                "tost_berlaku": cond["TOST_berlaku"], "status_CI90_vs_±δ": cond["status_CI90_vs_±δ"],
                "catatan": ("eksploratif, di luar F1 dan F2" if ds not in FORMAL else "")})
            dec_rows.append({"dataset": ds, "varian": label,
                             **{k: v for k, v in cond.items() if k != "status_CI90_vs_±δ"},
                             "kondisi_terpenuhi": "; ".join(k for k, v in cond.items()
                                                            if isinstance(v, bool) and v and k != "TOST_berlaku")
                             or "TIDAK ADA -> lapor 'di luar rencana' dengan angkanya"})
            for k in SENS_K:
                dk = k * DELTA
                c = decision_conditions(EA, EB, ph, dk)
                sens_rows.append({
                    "dataset": ds, "varian": label, "k": k, "delta": dk, "E_B_mean": EB["mean"],
                    "lo90": EB["lo90"], "hi90": EB["hi90"], "status_CI90_vs_±δ": c["status_CI90_vs_±δ"],
                    "E_B_di_bawah_-δ": bool(EB["mean"] < -dk), "CI90_seluruhnya_di_bawah_-δ": bool(EB["hi90"] < -dk),
                    "TOST_berlaku": c["TOST_berlaku"], "E_B_lolos_TOST": c["E_B_lolos_TOST"]})

    wr = {"estimates": est_rows, "f1_f2": f_rows, "decision_rows": dec_rows, "sensitivity": sens_rows,
          "k_nested": k_rows, "run_checks": chk_rows}
    for name, rows in wr.items():
        pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, f"{name}.csv"), index=False)
    with open(os.path.join(a.out_dir, "ringkasan.json"), "w", encoding="utf-8") as f:
        json.dump({"delta": DELTA, "sens_k": SENS_K, "B": a.n_boot, "rng_seed": RNG_SEED, "iso": a.isomeric,
                   "seeds": a.seeds, "datasets": a.datasets, "p_holm_F1": {k: float(v) for k, v in p_adj.items()}},
                  f, ensure_ascii=False, indent=1)

    # --- cetak ---
    print("\n== GATE ARAH & KEWARASAN ==")
    bad =[r for r in chk_rows if not r["sanity_ok"]]
    print(f"run: {len(chk_rows)}; sanity gagal: {len(bad)}; run gagal (val AUC <= {FAIL_VAL_AUC}): "
          f"{sum(r['gagal'] for r in chk_rows)}")
    for ds in a.datasets:
        res = raw[(ds, 'semua_run')]
        flag = "  <-- DI BAWAH 0,5 (inversi?)" if min(res["solo_A_auc_mean"], res["solo_B_auc_mean"]) < 0.5 else ""
        print(f"  {ds:8s} AUC solo uji: A={res['solo_A_auc_mean']:.4f}  B={res['solo_B_auc_mean']:.4f}{flag}")
    print("\n== E per lengan (TTA - solo), selang 95% dua tingkat ==")
    for r in est_rows:
        if r["varian"] != "semua_run":
            continue
        print(f"  {r['dataset']:8s} {r['kuantitas']:15s} {r['mean']:+.4f} [{r['lo95']:+.4f}, {r['hi95']:+.4f}] "
              f"SD_seed={r['sd_seed']:.4f} SE_2tk={r['se_two_level']:.4f}")
    print(f"\n== F1/F2 (δ={DELTA}, beku) ==")
    for r in f_rows:
        if r["varian"] != "semua_run":
            continue
        ph = "-" if r["p_holm_F1"] is None else f"{r['p_holm_F1']:.4f}"
        print(f"  {r['dataset']:8s} E_B={r['E_B_mean']:+.4f} CI90=[{r['lo90']:+.4f},{r['hi90']:+.4f}] "
              f"p_F1={r['p_boot_F1']:.4f} p_Holm={ph} lantai TOST={r['tost_floor']:.4f} "
              f"(berlaku={r['tost_berlaku']}) | {r['status_CI90_vs_±δ']}")
    print("\n== Kondisi baris tabel keputusan (terapkan apa adanya; skrip tidak memilih) ==")
    for r in dec_rows:
        if r["varian"] == "semua_run":
            print(f"  {r['dataset']:8s} -> {r['kondisi_terpenuhi']}")
    print("\nTidak ada analisis tambahan di luar RENCANA bagian 4 dan 5.")


if __name__ == "__main__":
    main()
