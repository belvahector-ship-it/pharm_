"""20_mechanism_analysis.py — mechanism analysis of the TTA collapse from saved predictions
(no training, no GPU, no checkpoints).

Status: exploratory, not yet cross-checked by a second implementation. Descriptive only: nothing
here establishes a cause; the design (one model family, one split, no intervention) cannot.

PART 1  Per-molecule table for ClinTox  -> clintox_per_molecule.csv
  One row per (task, test index). Columns: test index (row position in labels_clintox_test.npy, i.e.
  the scaffold-split test order), label, smaller-class flag (label with fewer molecules in that task; this is the true minority for ClinTox, only the smaller class for BBBP and BACE),
  p_solo mean over seeds, p_TTA mean over seeds, delta = p_TTA - p_solo, number of seeds (of 10) in
  which the 0.5-threshold decision flips between solo and TTA, number of seeds with delta < 0 / > 0,
  mean over seeds of chemberta_tta_std (spread across the <=20 enumerated variants, population std),
  and ratio = |delta| / std. There is no SMILES column: data/ holds no data
  files in this repo (only .gitkeep), and mapping test indices to SMILES would need RDKit and the
  split code, so only indices are given.

PART 2  Hypothesis: "the ClinTox collapse is a systematic (bias-like) shift, not between-variant variance"
  Statistic per molecule i (and per molecule-seed pair): the TTA shift delta = p_TTA_mean - p_solo versus
  the between-variant spread s = chemberta_tta_std. Reading, fixed before looking at results:
    - If |delta| is mostly larger than s, the variant cloud is centred away from the solo prediction by
      more than its own width: shift-like (bias-like) behaviour.
    - If |delta| is mostly smaller than s, the shift is within the variant scatter: variance-like.
  Summaries per dataset x task x class (smaller / larger class; and, for the smaller class, molecules
  that flip in >= 1 seed): n molecules, median delta, median |delta|, median s, median ratio, share of
  molecules with ratio > 1 (Clopper-Pearson 95% interval), share of molecule-seed pairs with
  |delta| > s and |delta| > 2 s, and direction consistency (share of molecule-seed pairs whose sign of
  delta equals the sign of that molecule's seed-mean delta).
  Labelling rule (arbitrary, stated for transparency, not tuned): "shift-like" if share of pairs with
  |delta| > s is >= 0.80 and direction consistency >= 0.80; "variance-like" if share <= 0.20;
  otherwise "mixed".
  Robustness: the same summaries with p_median / p_trimmed (same enumerated variants as the std file)
  in place of p_TTA mean.

WHAT CANNOT BE DONE: per-variant predictions were never saved (only mean, median, trimmed mean and std
across variants) and the checkpoints are not in the repo, so the share of variants that move in the
same direction, or the distribution of per-variant probabilities, cannot be recomputed. std is an
aggregate. Also, probabilities are bounded in [0, 1], so s is compressed near 0 and 1 and a ratio
on the probability scale can overstate shift-likeness for saturated predictions.

Run:  python scripts/20_mechanism_analysis.py [repo_root] [output_dir]
Defaults: repo root = parent of this script; output = outputs/results/mechanism_analysis.
"""
import sys, os, json, csv, glob
import numpy as np
from scipy.stats import beta

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "outputs", "results", "mechanism_analysis")
P = os.path.join(ROOT, "outputs", "predictions")
SEEDS = list(range(10))
TASKS = {"bbbp": ["all"], "bace": ["all"], "clintox": ["FDA_APPROVED", "CT_TOX"]}
EPS = 1e-8
SHIFT_THR, VAR_THR, CONSIST_THR = 0.80, 0.20, 0.80


def load(model, ds, sd, task):
    return np.load(os.path.join(P, f"{model}_{ds}_{sd}_{task}.npy")).reshape(-1).astype(np.float64)


def labels(ds):
    y = np.load(os.path.join(P, f"labels_{ds}_test.npy"))
    return y.reshape(len(y), -1)


def cp(k, n, a=0.05):
    if n == 0:
        return None, None
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def stack(model, ds, task):
    return np.stack([load(model, ds, s, task) for s in SEEDS], 0)  # (seeds, molecules)


def summarise(delta, std, solo, tta, mask):
    """delta, std, solo, tta: (seeds, molecules); mask: molecule subset."""
    d, s = delta[:, mask], std[:, mask]
    n = int(mask.sum())
    if n == 0:
        return None
    dm, sm = d.mean(0), s.mean(0)
    ratio = np.abs(dm) / np.maximum(sm, EPS)
    k_ratio = int((ratio > 1).sum())
    lo, hi = cp(k_ratio, n)
    pair_ratio = np.abs(d) / np.maximum(s, EPS)
    share1 = float((pair_ratio > 1).mean())
    share2 = float((pair_ratio > 2).mean())
    consist = float((np.sign(d) == np.sign(dm)[None, :]).mean())
    flips = ((solo[:, mask] >= .5) != (tta[:, mask] >= .5)).sum(0)
    if share1 >= SHIFT_THR and consist >= CONSIST_THR:
        reading = "shift-like"
    elif share1 <= VAR_THR:
        reading = "variance-like"
    else:
        reading = "mixed"
    return dict(n_molecules=n, median_delta=np.median(dm), median_abs_delta=np.median(np.abs(dm)),
                median_std=np.median(sm), median_ratio=np.median(ratio),
                share_molecules_ratio_gt1=k_ratio / n, cp95_lo=lo, cp95_hi=hi,
                share_pairs_abs_delta_gt_std=share1, share_pairs_abs_delta_gt_2std=share2,
                direction_consistency=consist, mean_flip_rate_per_seed=float(flips.mean() / len(SEEDS)),
                molecules_flipping_in_any_seed=int((flips > 0).sum()), reading=reading)


# ---------------------------------------------------------------------------------------------
# data availability (SMILES)
# ---------------------------------------------------------------------------------------------
data_files = [f for pat in ("*.csv", "*.smi", "*.json", "*.tsv", "*.parquet")
              for f in glob.glob(os.path.join(ROOT, "data", "**", pat), recursive=True)]
smiles_available = len(data_files) > 0
# Even if a file existed, the test order comes from the deterministic scaffold split (needs RDKit and the
# split code), so this script does not attach SMILES; it only reports availability.

# ---------------------------------------------------------------------------------------------
# computation
# ---------------------------------------------------------------------------------------------
per_mol_rows, summary_rows, robust_rows = [], [], []
for ds, tasks in TASKS.items():
    Y = labels(ds)
    for k, task in enumerate(tasks):
        solo, tta, std = stack("chemberta", ds, task), stack("chemberta_tta", ds, task), stack("chemberta_tta_std", ds, task)
        y = Y[:, k].astype(int)
        n1 = int(y.sum()); minority_label = 1 if n1 <= len(y) - n1 else 0
        minority = y == minority_label
        delta = tta - solo
        dm, sm = delta.mean(0), std.mean(0)
        flips = ((solo >= .5) != (tta >= .5)).sum(0)
        if ds == "clintox":
            for i in range(len(y)):
                per_mol_rows.append(dict(
                    task=task, test_index=i, label=int(y[i]), is_smaller_class=bool(minority[i]),
                    p_solo_mean=solo[:, i].mean(), p_tta_mean=tta[:, i].mean(), delta_tta_minus_solo=dm[i],
                    p_solo_sd_over_seeds=solo[:, i].std(ddof=1), seeds_flipping_at_0p5=int(flips[i]),
                    seeds_delta_negative=int((delta[:, i] < 0).sum()), seeds_delta_positive=int((delta[:, i] > 0).sum()),
                    tta_std_mean_over_seeds=sm[i], ratio_absdelta_over_std=abs(dm[i]) / max(sm[i], EPS)))
        groups = {f"smaller_class(label={minority_label})": minority, f"larger_class(label={1 - minority_label})": ~minority,
                  f"smaller_class_flipping_in_any_seed": minority & (flips > 0)}
        for g, mask in groups.items():
            r = summarise(delta, std, solo, tta, mask)
            if r:
                summary_rows.append(dict(dataset=ds, task=task, group=g, n_label1=n1, n_test=len(y), **r))
        for alt in ("chemberta_tta_median", "chemberta_tta_trimmed"):
            alt_p = stack(alt, ds, task)
            for g, mask in list(groups.items())[:2]:
                r = summarise(alt_p - solo, std, solo, alt_p, mask)
                if r:
                    robust_rows.append(dict(dataset=ds, task=task, group=g, aggregate=alt, **{
                        kk: r[kk] for kk in ("n_molecules", "median_delta", "median_abs_delta", "median_std",
                                             "median_ratio", "share_pairs_abs_delta_gt_std",
                                             "direction_consistency", "reading")}))

os.makedirs(OUT, exist_ok=True)


def write_csv(name, rows):
    rows = [{kk: (r4(v) if isinstance(v, (float, np.floating)) else v) for kk, v in r.items()} for r in rows]
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


write_csv("clintox_per_molecule.csv", per_mol_rows)
write_csv("shift_vs_variant_std_summary.csv", summary_rows)
write_csv("shift_vs_variant_std_robustness.csv", robust_rows)
with open(os.path.join(OUT, "run_meta.json"), "w", encoding="utf-8") as f:
    json.dump(dict(smiles_available=smiles_available, data_files_found=len(data_files),
                   per_variant_predictions_available=False, checkpoints_available=False,
                   thresholds=dict(shift_like_share=SHIFT_THR, variance_like_share=VAR_THR,
                                   direction_consistency=CONSIST_THR),
                   status="exploratory, not cross-checked by a second implementation"), f, indent=1)
print("done:", len(per_mol_rows), "per-molecule rows;", len(summary_rows), "summary rows; smiles_available =", smiles_available)
