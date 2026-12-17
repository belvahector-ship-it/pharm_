"""18_molecule_bootstrap.py — uncertainty over test molecules, from saved predictions (no training).

Computes:
  1. Differences in macro ROC-AUC between methods, averaged over the 10 seeds, with a 95% percentile
     interval from a bootstrap over TEST MOLECULES (the same resampled molecules are used for every
     seed and every method). Two variants: plain and label-stratified resampling.
  2. A seed-based t interval (n = 10) for comparison.
  3. Per-molecule decision flips (threshold 0.5) between solo and TTA predictions, with
     Clopper-Pearson intervals on the number of molecules that flip in every seed.
  4. Whether the spread across TTA variants (chemberta_tta_std) separates the molecules that flip.

Run:  python scripts/18_molecule_bootstrap.py [repo_root] [output_dir]
Defaults: repo root = parent of this script; output = outputs/results/molecule_bootstrap.
The model is treated as fixed: the intervals capture test-set sampling noise only, not
training-set or initialisation noise. Status: exploratory, not yet cross-checked by a second
implementation. Seed 12345, B = 2000.
"""
import sys, os, json
import numpy as np
from scipy.stats import rankdata, t as tdist, beta

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'outputs', 'results', 'molecule_bootstrap')
P = os.path.join(ROOT, "outputs", "predictions")
SEEDS = range(10)
B = 2000
RNG_SEED = 12345
TASKS = {"bbbp": ["all"], "bace": ["all"], "clintox": ["FDA_APPROVED", "CT_TOX"]}


def load(model, ds, sd):
    cols = [np.load(os.path.join(P, f"{model}_{ds}_{sd}_{t}.npy")).reshape(-1) for t in TASKS[ds]]
    return np.stack(cols, 1)


def labels(ds):
    y = np.load(os.path.join(P, f"labels_{ds}_test.npy"))
    return y.reshape(len(y), -1)


def auc(y, s):
    r = rankdata(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def macro(Y, S, idx):
    return np.nanmean([auc(Y[idx, k], S[idx, k]) for k in range(Y.shape[1])])


def strata_idx(Y):
    key = np.zeros(len(Y), int)
    for k in range(Y.shape[1]):
        key = key * 2 + Y[:, k].astype(int)
    return [np.where(key == u)[0] for u in np.unique(key)]


def boot_indices(n, strata, rng, stratified):
    if not stratified:
        return rng.integers(0, n, n)
    return np.concatenate([rng.choice(g, len(g), replace=True) for g in strata])


MODELS = {
    "solo": "chemberta", "tta": "chemberta_tta", "tta_median": "chemberta_tta_median",
    "tta_trimmed": "chemberta_tta_trimmed", "tta_igate": "chemberta_tta_igate",
    "rf": "rf", "dmpnn": "dmpnn", "ens_avg": "ensemble_avg", "ens_weighted": "ensemble_weighted",
}
COMPARE = [("tta", "solo"), ("tta_median", "solo"), ("tta_trimmed", "solo"), ("tta_igate", "solo"),
           ("ens_avg", "solo"), ("ens_weighted", "solo"), ("ens_avg", "rf"), ("ens_weighted", "rf"),
           ("rf", "solo")]


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


rows, flips, detect = [], [], []
for ds in TASKS:
    Y = labels(ds)
    n = len(Y)
    S = {m: [load(f, ds, sd) for sd in SEEDS] for m, f in MODELS.items()}
    full = np.arange(n)
    base = {m: np.array([macro(Y, S[m][s], full) for s in SEEDS]) for m in MODELS}
    strata = strata_idx(Y)
    for stratified in (False, True):
        rng = np.random.default_rng(RNG_SEED)
        D = {m: np.zeros((B, len(SEEDS))) for m in MODELS}
        for b in range(B):
            idx = boot_indices(n, strata, rng, stratified)
            for m in MODELS:
                for s in SEEDS:
                    D[m][b, s] = macro(Y, S[m][s], idx)
        for a, c in COMPARE:
            seed_d = base[a] - base[c]
            m_d = seed_d.mean()
            boot = (D[a] - D[c]).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            hw = tdist.ppf(0.975, len(SEEDS) - 1) * seed_d.std(ddof=1) / np.sqrt(len(SEEDS))
            rows.append(dict(dataset=ds, stratified=stratified, A=a, B=c, n_test=n,
                             mean_diff=round(float(m_d), 4), seed_sd=round(float(seed_d.std(ddof=1)), 4),
                             seed_ci_halfwidth=round(float(hw), 4), boot_lo=round(float(lo), 4),
                             boot_hi=round(float(hi), 4), boot_sd=round(float(boot.std(ddof=1)), 4),
                             ci_excludes_zero=bool(lo > 0 or hi < 0)))
    # flips dan detektor std
    for k, task in enumerate(TASKS[ds]):
        pos = Y[:, k] == 1
        for grp_name, grp in (("kelas1", pos), ("kelas0", ~pos)):
            per_seed, mol = [], np.zeros(grp.sum())
            for s in SEEDS:
                f = ((S["solo"][s][:, k] >= .5) != (S["tta"][s][:, k] >= .5))[grp]
                per_seed.append(int(f.sum())); mol += f
            ever = int((mol > 0).sum()); always = int((mol == len(SEEDS)).sum())
            flips.append(dict(dataset=ds, task=task, grup=grp_name, n=int(grp.sum()),
                              flips_per_seed=per_seed, mean_flip_rate=round(float(np.mean(per_seed) / grp.sum()), 4),
                              molekul_membalik_di_seed_mana_pun=ever, molekul_membalik_di_semua_seed=always,
                              cp95_semua_seed=cp(always, int(grp.sum()))))
        aucs = []
        for s in SEEDS:
            f = ((S["solo"][s][:, k] >= .5) != (S["tta"][s][:, k] >= .5))
            sd_ = np.load(os.path.join(P, f"chemberta_tta_std_{ds}_{s}_{TASKS[ds][k]}.npy")).reshape(-1)
            aucs.append(auc(f.astype(int), sd_) if f.sum() and (~f).sum() else np.nan)
        detect.append(dict(dataset=ds, task=task, auc_std_vs_flip_mean=round(float(np.nanmean(aucs)), 3),
                           auc_per_seed=[None if np.isnan(a) else round(float(a), 3) for a in aucs]))

import csv
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "auc_differences.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump(dict(flips=flips, detektor_std=detect, B=B, rng_seed=RNG_SEED), open(os.path.join(OUT, "flips_and_std_detector.json"), "w"), indent=1)
print("done:", len(rows), "rows")
