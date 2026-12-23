"""25_delta_noise_floor.py - lantai derau (noise floor) untuk margin delta_nf; TANPA training baru.

Aturan (ditetapkan sebelum run utama, bukan dari hasil E_B):
    delta_nf(dataset) = k * SD_seed_pilot(dataset),  k = 1 (utama), 0.5 dan 2 (sensitivitas)
SD_seed_pilot = SD antar-seed AUC solo ChemBERTa Arm B dari pilot buta (seed 100-109; scripts/24).
Pilot dipakai karena (i) pipeline sama dengan run utama, (ii) seed terpisah dari seed 0-9, (iii) E_B tidak
pernah dihitung -> delta tidak bergantung pada data yang diuji (syarat independensi, Campbell & Gustafson).

Skrip juga melaporkan, sebagai pembanding (BUKAN penentu delta): SD antar-seed AUC lima model di split utama
(10 seed, lingkungan lama), SD selisih TTA - solo antar-seed, dan keterjangkauan TOST (daya) per delta.

Jalankan:  python scripts/25_delta_noise_floor.py [repo_root]
Keluaran:  outputs/results/noise_floor/{sd_models.csv, delta_table.csv, sensitivity.csv}
"""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "outputs", "predictions")
OUT = os.path.join(ROOT, "outputs", "results", "noise_floor")
PILOT = os.path.join(ROOT, "docs", "audit", "pilot_se_hasil", "isi", "pilot_se", "ringkasan.json")
OLD_SE = os.path.join(ROOT, "outputs", "results", "power_analysis", "se_table.csv")
TASKS = {"bbbp": ["all"], "bace": ["all"], "clintox": ["FDA_APPROVED", "CT_TOX"]}
MODELS = ["rf", "dmpnn", "chemberta", "chemberta_tta"]
Z90 = norm.ppf(0.95)
K_PRIMARY, K_GRID = 1.0, [0.5, 1.0, 2.0]


def load(m, ds, s):
    return np.stack([np.load(os.path.join(P, f"{m}_{ds}_{s}_{t}.npy")).reshape(-1) for t in TASKS[ds]], 1)


def macro_auc(y, s):
    return float(np.mean([roc_auc_score(y[:, k], s[:, k]) for k in range(y.shape[1])]))


def tost_power(se, delta, tau=0.0):
    lo, hi = -delta + Z90 * se, delta - Z90 * se
    return 0.0 if lo >= hi else float(norm.cdf((hi - tau) / se) - norm.cdf((lo - tau) / se))


def main():
    os.makedirs(OUT, exist_ok=True)
    # 1. SD antar-seed di split utama (pembanding)
    sd_rows = []
    for ds in TASKS:
        y = np.load(os.path.join(P, f"labels_{ds}_test.npy")); y = y.reshape(len(y), -1)
        auc = {m: np.array([macro_auc(y, load(m, ds, s)) for s in range(10)]) for m in MODELS}
        for m in MODELS:
            sd_rows.append(dict(dataset=ds, model=m, n_seed=10, auc_mean=round(auc[m].mean(), 4),
                                sd_seed=round(auc[m].std(ddof=1), 4)))
        e = auc["chemberta_tta"] - auc["chemberta"]
        sd_rows.append(dict(dataset=ds, model="E_seed(TTA-solo)", n_seed=10, auc_mean=round(e.mean(), 4),
                            sd_seed=round(e.std(ddof=1), 4)))
    # 2. SD pilot Arm B dan SE proyeksi 10 seed
    pil = {r["dataset"]: r for r in json.load(open(PILOT, encoding="utf-8"))["se_table"]}
    old = {}
    for r in csv.DictReader(open(OLD_SE, encoding="utf-8")):
        if r["proxy"] == "UPPER":
            old[r["dataset"]] = r
    d_rows, s_rows = [], []
    for ds in ("bbbp", "bace"):
        sd, se = pil[ds]["sd_seed"], pil[ds]["se_proj10_titik"]
        floor = Z90 * se
        refs = {"nf_k0.5": 0.5 * sd, "nf_k1 (UTAMA)": 1.0 * sd, "nf_k2": 2.0 * sd,
                "ROPE_1pct (Benavoli 2017)": 0.01, "daya80 (berbasis sumber daya)": pil[ds]["delta_power80_titik"]}
        for name, d in refs.items():
            d_rows.append(dict(dataset=ds, acuan=name, delta=round(d, 4), sd_pilot=round(sd, 5), se_proj10=round(se, 5),
                               lantai_TOST=round(floor, 4), terjangkau=bool(d > floor),
                               daya_tau0=round(tost_power(se, d), 3), daya_tau_setengah=round(tost_power(se, d, d / 2), 3)))
        # 3. sensitivitas pada kontras lama (Arm A, lingkungan lama; ILUSTRATIF, bukan E_B)
        m, hw = float(old[ds]["mean_diff"]), float(old[ds]["two_halfwidth90"])
        lo, hi = m - hw, m + hw
        for k in K_GRID:
            d = k * sd
            s_rows.append(dict(dataset=ds, k=k, delta=round(d, 4), E_lama=round(m, 4), CI90_lo=round(lo, 4), CI90_hi=round(hi, 4),
                               ekuivalen_TOST=bool(lo > -d and hi < d), CI_seluruhnya_di_bawah_minus_delta=bool(hi < -d),
                               daya_proyeksi_tau0=round(tost_power(se, d), 3)))
    for name, rows in (("sd_models.csv", sd_rows), ("delta_table.csv", d_rows), ("sensitivity.csv", s_rows)):
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"== {name}")
        for r in rows:
            print(r)


if __name__ == "__main__":
    main()
