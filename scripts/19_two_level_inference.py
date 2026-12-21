"""19_two_level_inference.py — two-level inference from saved predictions (no training, no GPU).

Status: exploratory, not yet cross-checked by a second implementation. Model checkpoints are
treated as fixed: every interval below is conditional on the trained models in outputs/predictions.

WHAT IS REPORTED, SEPARATELY, FOR EVERY COMPARISON
  Level 1 (test molecules): bootstrap over TEST MOLECULES. The same resampled molecule indices are
      used for every seed and every method; statistic = mean over the 10 seeds of the macro
      ROC-AUC difference. 95% percentile interval, B = 10000, rng seed 12345.
  Level 2 (seeds): the 10 per-seed differences on the full test set, t interval (df = 9) and the
      paired t p-value (descriptive only, NOT used for the Holm family).
  The two levels are never merged into one interval. Level 1 captures test-set sampling noise only,
  level 2 captures training/initialisation noise only (all seeds share one test set).

FIXED FAMILY OF COMPARISONS (written before running this script; m = 18)
  For each dataset d in {bbbp, bace, clintox}:
    H1  tta          - solo        (ChemBERTa + TTA mean over 20 variants   vs ChemBERTa solo)
    H2  tta_median   - solo
    H3  tta_trimmed  - solo
    H4  tta_igate    - solo        (per-molecule gate)
    H5  ens_avg      - baseline_d
    H6  ens_weighted - baseline_d
  Comparator for H1-H4 is a priori ChemBERTa solo, because TTA is by construction an
  inference-time modification of that same model (not selected from results).
  Comparator baseline_d for H5-H6 is chosen on VALIDATION data only: the model among
  {rf, chemberta (solo), dmpnn} with the highest mean (over 10 seeds) validation macro ROC-AUC,
  from outputs/predictions/{model}_{dataset}_{seed}_{task}.val.npy and labels_{dataset}_val.npy.
  The ensembles themselves are not candidates: they are the objects under test.
  Honest caveat: the list of methods follows scripts/18 (COMPARE), whose results had already been
  seen by the authors; "fixed in advance" holds relative to this script's output, not to the
  earlier exploration.

HOLM CORRECTION
  One family, all 18 raw bootstrap p-values, Holm step-down, alpha = 0.05 (adjusted p reported).

BOOTSTRAP P-VALUE (definition)
  delta_b = mean over seeds of [AUC_A(resample b) - AUC_B(resample b)], b = 1..B.
  Two-sided percentile-inversion p-value:
      p = min(1, 2 * (min(#{delta_b <= 0}, #{delta_b >= 0}) + 1) / (B + 1))
  This is the smallest alpha at which the percentile interval would exclude 0; it is not a
  permutation or null-distribution test. Floor of p is 2/(B+1). Ties at exactly 0 count on both sides.
  Replicates where a class is absent give NaN for that task and macro uses nanmean over tasks
  (same convention as scripts/18). A replicate with NO minority molecule in any task (only possible
  on ClinTox, probability about 5e-5 per replicate) has an undefined macro AUC and is dropped; the
  number of retained replicates is reported in column boot_n_valid. Bootstrap AUC is computed in a
  vectorised form (multiplicity-weighted Mann-Whitney), numerically equal to scripts/18's rank-based
  AUC up to floating-point rounding.

SANITY CHECK: the rng stream per dataset is identical to scripts/18 (plain, non-stratified), so the
first 2000 replicates of this script are the 2000 replicates of scripts/18; the interval from those
replicates is compared with outputs/results/molecule_bootstrap/auc_differences.csv.

Run:  python scripts/19_two_level_inference.py [repo_root] [output_dir]
Defaults: repo root = parent of this script; output = outputs/results/two_level_inference.
"""
import sys, os, json, csv
import numpy as np
from scipy.stats import rankdata, t as tdist

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "outputs", "results", "two_level_inference")
P = os.path.join(ROOT, "outputs", "predictions")
SEEDS = list(range(10))
B = 10000
B_SANITY = 2000
RNG_SEED = 12345
ALPHA = 0.05
TASKS = {"bbbp": ["all"], "bace": ["all"], "clintox": ["FDA_APPROVED", "CT_TOX"]}

MODELS = {
    "solo": "chemberta", "tta": "chemberta_tta", "tta_median": "chemberta_tta_median",
    "tta_trimmed": "chemberta_tta_trimmed", "tta_igate": "chemberta_tta_igate",
    "rf": "rf", "dmpnn": "dmpnn", "ens_avg": "ensemble_avg", "ens_weighted": "ensemble_weighted",
}
BASELINE_POOL = ["rf", "solo", "dmpnn"]  # candidates for H5-H6, validation-selected
TTA_METHODS = ["tta", "tta_median", "tta_trimmed", "tta_igate"]
FUSION_METHODS = ["ens_avg", "ens_weighted"]


def load(model, ds, sd, split="test"):
    suf = ".val.npy" if split == "val" else ".npy"
    cols = [np.load(os.path.join(P, f"{model}_{ds}_{sd}_{t}{suf}")).reshape(-1) for t in TASKS[ds]]
    return np.stack(cols, 1)


def labels(ds, split="test"):
    y = np.load(os.path.join(P, f"labels_{ds}_{split}.npy"))
    return y.reshape(len(y), -1)


def auc(y, s):
    r = rankdata(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def macro(Y, S, idx):
    return np.nanmean([auc(Y[idx, k], S[idx, k]) for k in range(Y.shape[1])])


def macro_boot(Y, scores, W):
    """Vectorised bootstrap macro AUC for all replicates at once. W: (B, n) draw counts per molecule.
    Mathematically identical to macro() on the resampled rows (Mann-Whitney with ties = 0.5, duplicated
    molecules counted with their multiplicity); NaN per task if a class is absent, nanmean over tasks."""
    per_task = []
    for k in range(Y.shape[1]):
        pos, neg = Y[:, k] == 1, Y[:, k] == 0
        sp, sn = scores[pos, k][:, None], scores[neg, k][None, :]
        M = (sp > sn).astype(np.float64) + 0.5 * (sp == sn)
        num = ((W[:, pos] @ M) * W[:, neg]).sum(1)
        den = W[:, pos].sum(1) * W[:, neg].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            per_task.append(np.where(den > 0, num / den, np.nan))
    A = np.stack(per_task, 1)
    ok = np.isfinite(A)
    cnt = ok.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, np.where(ok, A, 0.0).sum(1) / cnt, np.nan)


def boot_p(delta):
    d = delta[np.isfinite(delta)]
    k = min(int((d <= 0).sum()), int((d >= 0).sum()))
    return min(1.0, 2.0 * (k + 1) / (len(d) + 1))


def holm(pvals, alpha=ALPHA):
    m = len(pvals)
    order = np.argsort(pvals, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


# ---------------------------------------------------------------------------------------------
# 1. Validation-based baseline selection (no test information used)
# ---------------------------------------------------------------------------------------------
selection_rows, baseline = [], {}
for ds in TASKS:
    Yv, Yt = labels(ds, "val"), labels(ds, "test")
    full_v, full_t = np.arange(len(Yv)), np.arange(len(Yt))
    val_auc, test_auc = {}, {}
    for m in BASELINE_POOL:
        va = np.array([macro(Yv, load(MODELS[m], ds, s, "val"), full_v) for s in SEEDS])
        ta = np.array([macro(Yt, load(MODELS[m], ds, s, "test"), full_t) for s in SEEDS])
        val_auc[m], test_auc[m] = va, ta
    sel = max(BASELINE_POOL, key=lambda m: val_auc[m].mean())  # ties -> first in pool order
    sel_test = max(BASELINE_POOL, key=lambda m: test_auc[m].mean())
    baseline[ds] = sel
    minority_val = [int(min(Yv[:, k].sum(), len(Yv) - Yv[:, k].sum())) for k in range(Yv.shape[1])]
    for m in BASELINE_POOL:
        selection_rows.append(dict(
            dataset=ds, model=m, val_auc_mean=r4(val_auc[m].mean()), val_auc_seed_sd=r4(val_auc[m].std(ddof=1)),
            selected_on_validation=(m == sel), test_auc_mean=r4(test_auc[m].mean()),
            would_be_selected_on_test=(m == sel_test), n_val=len(Yv),
            val_minority_per_task=";".join(map(str, minority_val))))

# ---------------------------------------------------------------------------------------------
# 2. Family definition (fixed list; baseline resolved from validation above)
# ---------------------------------------------------------------------------------------------
family = []
for ds in TASKS:
    for meth in TTA_METHODS:
        family.append((ds, meth, "solo", "a priori: ChemBERTa solo"))
    for meth in FUSION_METHODS:
        family.append((ds, meth, baseline[ds], "validation-selected baseline"))
assert len(family) == 18

# ---------------------------------------------------------------------------------------------
# 3. Two-level estimates
# ---------------------------------------------------------------------------------------------
results = []
for ds in TASKS:
    Y = labels(ds, "test")
    n = len(Y)
    S = {m: [load(f, ds, sd) for sd in SEEDS] for m, f in MODELS.items()}
    full = np.arange(n)
    base = {m: np.array([macro(Y, S[m][s], full) for s in SEEDS]) for m in MODELS}
    rng = np.random.default_rng(RNG_SEED)  # same per-dataset stream as scripts/18 (plain bootstrap)
    W = np.zeros((B, n))                   # W[b, j] = how many times molecule j is drawn in replicate b
    for b in range(B):
        W[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    D = {m: np.stack([macro_boot(Y, S[m][s], W) for s in SEEDS], 1) for m in MODELS}  # (B, seeds)
    for (d_, a, c, rule) in [f for f in family if f[0] == ds]:
        seed_d = base[a] - base[c]
        boot_all = (D[a] - D[c]).mean(1)
        boot = boot_all[np.isfinite(boot_all)]   # drop replicates with no minority molecule in any task
        lo, hi = np.percentile(boot, [2.5, 97.5])
        sd_seed = seed_d.std(ddof=1)
        hw = tdist.ppf(0.975, len(SEEDS) - 1) * sd_seed / np.sqrt(len(SEEDS))
        if sd_seed > 0:
            tstat = seed_d.mean() / (sd_seed / np.sqrt(len(SEEDS)))
            p_seed = 2 * tdist.sf(abs(tstat), len(SEEDS) - 1)
        else:
            p_seed = 1.0 if seed_d.mean() == 0 else 0.0
        sub = boot_all[:B_SANITY]
        sub = sub[np.isfinite(sub)]
        results.append(dict(
            dataset=ds, method=a, comparator=c, comparator_rule=rule, n_test=n,
            mean_diff=seed_d.mean(), seed_sd=sd_seed, seed_lo=seed_d.mean() - hw, seed_hi=seed_d.mean() + hw,
            seed_p_t_descriptive=p_seed, seeds_diff_positive=int((seed_d > 0).sum()), seeds_diff_negative=int((seed_d < 0).sum()),
            boot_lo=lo, boot_hi=hi, boot_sd=boot.std(ddof=1), boot_n_valid=int(len(boot)), p_boot=boot_p(boot),
            sanity_lo2000=np.percentile(sub, 2.5), sanity_hi2000=np.percentile(sub, 97.5)))

adj = holm(np.array([r["p_boot"] for r in results]))
for r, a_ in zip(results, adj):
    r["p_holm"] = float(a_)
    r["holm_reject_0.05"] = bool(a_ < ALPHA)
    r["boot_excludes_zero"] = bool(r["boot_lo"] > 0 or r["boot_hi"] < 0)
    r["seed_excludes_zero"] = bool(r["seed_lo"] > 0 or r["seed_hi"] < 0)

# ---------------------------------------------------------------------------------------------
# 4. Sanity check against scripts/18 (plain bootstrap rows, B = 2000, same stream)
# ---------------------------------------------------------------------------------------------
sanity = []
ref_path = os.path.join(ROOT, "outputs", "results", "molecule_bootstrap", "auc_differences.csv")
ref = {}
with open(ref_path, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["stratified"] == "False":
            ref[(row["dataset"], row["A"], row["B"])] = row
for r in results:
    key = (r["dataset"], r["method"], r["comparator"])
    if key in ref:
        q = ref[key]
        sanity.append(dict(
            dataset=r["dataset"], A=r["method"], B=r["comparator"],
            mean_diff_here=r4(r["mean_diff"]), mean_diff_script18=float(q["mean_diff"]),
            lo2000_here=r4(r["sanity_lo2000"]), lo_script18=float(q["boot_lo"]),
            hi2000_here=r4(r["sanity_hi2000"]), hi_script18=float(q["boot_hi"]),
            match=bool(abs(r4(r["mean_diff"]) - float(q["mean_diff"])) < 1e-4
                       and abs(r4(r["sanity_lo2000"]) - float(q["boot_lo"])) < 1e-4
                       and abs(r4(r["sanity_hi2000"]) - float(q["boot_hi"])) < 1e-4)))
    else:
        sanity.append(dict(dataset=r["dataset"], A=r["method"], B=r["comparator"], match=None,
                           note="pair not in scripts/18 COMPARE (comparator is the validation-selected baseline)"))

# ---------------------------------------------------------------------------------------------
# 5. Write outputs (deterministic: no timestamps)
# ---------------------------------------------------------------------------------------------
os.makedirs(OUT, exist_ok=True)


def write_csv(name, rows, rounding=True):
    rows = [{k: (r4(v) if rounding and isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows]
    fields = list(rows[0])
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


write_csv("validation_baseline_selection.csv", selection_rows)
for r in results:
    r.pop("sanity_lo2000"); r.pop("sanity_hi2000")
write_csv("two_level_differences.csv", results)
write_csv("sanity_vs_script18.csv", sanity)
with open(os.path.join(OUT, "run_meta.json"), "w", encoding="utf-8") as f:
    json.dump(dict(B=B, B_sanity=B_SANITY, rng_seed=RNG_SEED, alpha=ALPHA, n_family=len(family),
                   baseline_selected_on_validation=baseline, baseline_pool=BASELINE_POOL,
                   status="exploratory, not cross-checked by a second implementation"), f, indent=1)
print("done:", len(results), "comparisons; baselines (validation):", baseline)
