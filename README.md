# molprop-ensemble

When does SMILES-enumeration test-time augmentation (TTA) and ensemble fusion hurt molecular
property prediction, and how sure can we be? A reliability study on three MoleculeNet
classification benchmarks (BBBP, BACE, ClinTox).

> **Status: manuscript in preparation, not submitted anywhere.** No version of this work has been
> submitted or published. An earlier IEEE-format draft is obsolete and was never sent out; the study
> is being re-framed, re-analysed with test-molecule uncertainty, and extended before submission to a
> peer-reviewed journal. The title is on hold until the framing is settled.

Three base models (ECFP+RF, D-MPNN, fine-tuned ChemBERTa-77M-MTR) are evaluated under one
deterministic scaffold split (80/10/10), ten seeds, macro ROC-AUC. The question is whether
SMILES-enumeration TTA and model ensembling, both widely assumed to be free accuracy gains, hold up
on small, imbalanced benchmarks.

## What the evidence supports

Evidence levels used below:
**A** = recomputed from the raw per-seed predictions in this repo (`scripts/05`, `09`, `15`, `18`–`22`);
**B** = bootstrap over test molecules (`scripts/18_molecule_bootstrap.py`, B = 2000, and
`scripts/19_two_level_inference.py`, B = 10000, which is the main inference; exploratory, not yet
cross-checked by an independent implementation, but `outputs/results/two_level_inference/sanity_vs_script18.csv`
compares the two scripts). Intervals quoted below are from `scripts/19`;
**C** = computed from files that are not in this repo (see "Known limitations").

| # | Finding | Evidence |
|---|---|---|
| 1 | TTA lowers ChemBERTa AUC on **BACE** (−0.033, 95% interval over test molecules [−0.059, −0.009]) and **ClinTox** (0.985 → 0.403, −0.583, [−0.737, −0.410]). On **BBBP** the drop is −0.041 but the interval includes zero ([−0.086, +0.005]), so BBBP is only a direction. | A, B (`scripts/19`) |
| 2 | Replacing the mean by the median or the trimmed mean over the 20 variants does not rescue TTA (differences to solo: median −0.047 / −0.039 / −0.613, trimmed −0.043 / −0.036 / −0.608 on BBBP / BACE / ClinTox). | A, B |
| 3 | On ClinTox, TTA flips the decision of 9 of 10 minority test molecules (CT_TOX) and 8 of 9 (FDA_APPROVED), the same molecules in every seed (8 of 10 and 8 of 9 flip in all ten seeds). The "~89%" is therefore a statement about roughly nine molecules per task, not ten independent samples. Majority-class flips average ≤ 2.3%. | A, B |
| 4 | Flips are not specific to ClinTox: on BBBP about 23% of molecules flip in both classes, on BACE 28% (class 1) and 10% (class 0). The spread across TTA variants separates flipped molecules on BBBP and BACE (AUC 0.73 and 0.76) but only weakly on ClinTox (0.61 and 0.58). Exploratory: it suggests that on ClinTox all variants shift in the same direction rather than scatter. | B |
| 5 | A dataset-level gate (TTA off when the validation minority ratio is below 0.15) restores ClinTox to the solo level (0.985). It never triggers on BBBP or BACE, so TTA stays on there and remains below solo. The 0.15 threshold has only been exercised by one dataset. | A |
| 6 | A per-molecule gate (disagreement between solo and TTA-mean predictions) beats the binary gate on all three datasets, mostly because it switches TTA off. Against solo ChemBERTa it is flat: +0.002 on BBBP (*p* = 0.15), −0.007 on BACE (*p* = 0.055), +0.001 on ClinTox (*p* = 0.034); seed-level, uncorrected. This is the gate of `scripts/14` (the definitive one); the `tta_igate` row in `scripts/19` (H4) uses the earlier gate of `scripts/11` and gives different differences to solo (BBBP −0.000, BACE −0.015, ClinTox 0.000), so the two must not be mixed. | A |
| 7 | **BBBP:** simple and weighted ensembles beat solo ChemBERTa by +0.012 (seed-level *p* ≈ 0.005, Holm-adjusted 0.019), but the interval over test molecules is [−0.018, +0.043]. **BACE:** no fusion beats ECFP+RF (ensemble − RF = −0.026, interval [−0.059, +0.006]); RF beats solo ChemBERTa by +0.076 ([+0.024, +0.128]). **ClinTox:** selective cross-validated fusion reaches 0.992 against 0.985 for solo ChemBERTa (seed-level *p* < 0.001). | A, B |
| 8 | Training-time loss re-weighting (focal loss, MCC loss) did not help either, and left BBBP and BACE unchanged for focal loss; it slightly lowered ClinTox AUC (focal −0.0045, *p* = 0.015; MCC with D-MPNN −0.164, *p* = 0.005; seed-level, uncorrected). | A |
| 9 | Training ChemBERTa on SMILES-enumerated data (B1, ClinTox only, 10 seeds) removes the collapse (TTA − solo = +0.056, *p* = 0.124, not significant) but lowers solo AUC to 0.745 (SD 0.128; one seed at 0.390). The result is consistent with a train–test notation mismatch contributing to the collapse; it does not show that mismatch is the only cause, and the role of class imbalance cannot be separated with this design. | C |
| 10 | Two additional scaffold splits (B2, 5 seeds, a different split protocol, so absolute AUCs are not comparable with the main split): TTA lowers AUC in 6 of 6 dataset-split combinations (−0.017 to −0.544). | C |
| 11 | On the ClinTox minority molecules the shift between the TTA mean and the solo prediction (median 0.88 and 0.97) is about ten times larger than the spread across TTA variants (0.09 and 0.05), so the collapse looks like a shared shift, not scatter. The pattern is not specific to ClinTox's minority class (other groups look mixed), it rests on 9–10 molecules, and its cause cannot be determined because per-variant predictions were not saved. | B (`scripts/20`) |
| 12 | In a fixed family of 18 comparisons with Holm correction on p-values from the molecule bootstrap, only the three TTA aggregations minus solo on ClinTox (mean, median, trimmed mean) survive (Holm *p* = 0.0036 each). The BACE TTA differences (mean, median, trimmed mean, and the earlier per-molecule gate) exclude zero but do not survive correction (Holm *p* 0.057–0.41), and BBBP median − solo only marginally excludes zero ([−0.093, −0.0003], Holm *p* = 0.54); no ensemble comparison survives. The comparator chosen on validation AUC equals the one chosen on test AUC, but validation is noisy (6–7 ClinTox minority molecules). The method list follows what `scripts/18` had already shown, so it is not a strict pre-registration. | B (`scripts/19`) |

### Result summary (10-seed macro ROC-AUC)

| Method            | BBBP  | BACE  | ClinTox |
|-------------------|:-----:|:-----:|:-------:|
| ECFP + RF         | 0.695 | **0.868** | 0.744 |
| ChemBERTa (solo)  | 0.708 | 0.792 | 0.985 |
| ChemBERTa + TTA   | 0.667 | 0.759 | 0.403 |
| D-MPNN            | 0.626 | 0.766 | 0.809 |
| Ensemble (weighted) | **0.720** | 0.844 | 0.980 |
| Selective + CV fusion (candidate chosen on validation AUC; `outputs/results/tuned_v2_best/`) | — | — | **0.992** |

Bold marks the best value in each column. Only ClinTox has a selective-fusion entry; the other datasets
selected a single model (`tuned_v2_best/best_config.json`).

| Instance-level TTA gate | BBBP | BACE | ClinTox |
|---|:---:|:---:|:---:|
| Solo (no TTA)   | 0.7075 | **0.7921** | 0.9851 |
| Binary gate (minority ratio) | 0.6666 | 0.7589 | 0.9851 |
| Instance gate (disagreement) | **0.7093** | 0.7851 | **0.9862** |

Full tables, significance tests (paired *t*-test, Cohen's *d*, Holm–Bonferroni, Wilcoxon),
calibration, PR-AUC, and the per-seed predictions are in `outputs/results/`. The molecule-level
intervals are in `outputs/results/molecule_bootstrap/`.

> **How to read the *p*-values.** The paired *t*-tests run over 10 seeds that share one fixed test
> set. They measure training variability, not test-set sampling variability, and give
> intervals roughly 1.5 to 5 times narrower than a bootstrap over test molecules (compared on the
> TTA − solo difference). They are descriptive here, not confirmatory.

## Known limitations

- **Small test sets:** 148–204 molecules; ClinTox has 9–10 minority molecules per task.
- **One main split:** all ten seeds share the same test molecules. The extra splits (B2) use a
  different protocol and only 5 seeds.
- **Three datasets, one pretrained model:** nothing here shows the effect for other chemical language
  models or for imbalanced datasets beyond ClinTox.
- **SMILES notation is mostly non-canonical (audited, `scripts/21`):** single-model training and
  inference use the dataset strings as provided, with no canonicalisation. Only 6.1% (BBBP), 0% (BACE)
  and 3.4% (ClinTox) of the strings equal their RDKit canonical form (0 of 152 and 0 of 148 test
  molecules for BACE and ClinTox). The first TTA variant is RDKit-canonical, so a train–test notation
  mismatch is an untested alternative explanation for the TTA collapse, next to class imbalance.
  Earlier notes that call the single-model input "canonical SMILES" were wrong.
- **Data audit (first pass, `scripts/21`):** no duplicates, conflicts or stereo-variants in the val or
  test folds; duplicate groups after canonicalisation exist only in train (BBBP 60 groups, 10 with
  conflicting labels; ClinTox 19 groups, all conflicting). The scaffold split reproduces the saved
  label vectors exactly. Test molecules with Tanimoto ≥ 0.8 to the training set: 4 (BBBP), 13 (BACE),
  0 (ClinTox). Not checked: whether today's downloaded files equal those used for the experiments,
  val→train similarity, and the B2 splits.
- **`final_table.csv` interval columns:** `bootstrap_ci_low/high` are bootstrap intervals over test
  molecules for the predictions of the **first seed only** (`scripts/05`, `07`, `08`), not intervals for
  `roc_auc_mean`. They can lie entirely away from the mean (for example the random baseline on BACE: mean
  0.520, interval [0.578, 0.754]). Use `outputs/results/two_level_inference/` for intervals of the mean.
- **Power (`scripts/22`, no new training):** with these test sets the TTA − solo contrast has a two-level
  standard error of 0.024 (BBBP), 0.015 (BACE) and 0.085 (ClinTox) in the old notation setting. An
  equivalence claim at a margin of ±0.02 AUC is not reachable there, and an interaction contrast between
  notation settings is underpowered (power 0.1–0.56 in the best case). Equivalence claims on ClinTox are
  not possible at any useful margin. See `outputs/results/power_analysis/`.
- **Post-hoc baseline:** the comparison baseline per dataset is the single model with the highest mean
  AUC, chosen after seeing the results. Holm correction is applied only in the post-hoc analysis.
- **B1/B2 provenance (evidence level C):** their per-seed CSVs are held outside this repo and were
  checked only at the CSV level, not from raw predictions. They are to be treated as descriptive until
  copied here and re-derived.
- **Restored file (2026-12-22):** `outputs/predictions/rf_bbbp_0_all.val.npy` (random forest, BBBP,
  seed 0, validation split) had been overwritten by an older version of `tests/verify_phase0.py` with a
  2×2 dummy array (shape (2, 2) instead of (204,)). The test is fixed (it now writes only to a temporary
  directory). A first retraining in a different software environment did not reproduce the original test
  predictions (max difference 0.27) and was discarded. The file was then regenerated with
  `scripts/02_train_baselines.py --model rf --datasets bbbp --seeds 0 … 9` on Google Colab (CPU) in the
  pinned environment of `requirements.txt` (Python 3.12.16, numpy 2.0.2, pandas 2.2.2, scipy 1.16.3,
  scikit-learn 1.6.1, rdkit 2026.3.3) and accepted **only because** all 19 other comparable files were
  reproduced bit for bit: the test predictions of seeds 0–9, the validation predictions of seeds 1–9 and
  both label files. The restored file is therefore a regeneration, not the original bytes (SHA-256
  `38ae9080…9b80`); the evidence that it equals the original is that identical reproduction, plus a
  consistency check: the recomputed 10-seed validation AUC (mean 0.9720, SD 0.0014) equals the figures
  recorded before the damage (0.972, 0.0014). The identical reproduction also shows that the BBBP file
  fetched today and the deterministic split give the same RF inputs as the original run; the BACE and
  ClinTox files remain unverified against the originals. The scripts that read this file were re-run on a
  scratch copy and reproduced the stored results: `03_run_fusion.py` (BBBP, 10 seeds: average, weighted
  and weighted-TTA ensembles identical; the stacking meta-learner within 3e-7), `08_evaluate_best.py`
  (BBBP: all 28 candidates have identical validation AUC, same ranking, same selected method) and
  `19_two_level_inference.py` (all output tables identical). `07_evaluate_tuned.py` and
  `15_ensemble_verify.py` also read validation predictions and were not re-run.
- **Chronology:** the repository dates from July 2026 and the main experiments were run before the research questions were written down; B1 and B2
  were added later in response to critique. Analyses beyond the main table are exploratory.

## Development plan

Work to be done before submission, in dependency order. Items marked (optional) need new training.

1. **Settle the framing and the title** (reliability of inference-time ensembling on imbalanced
   biomedical classification is the working direction).
2. **Two-level uncertainty as the main inference:** bootstrap over test molecules and variation over
   seeds reported separately; fixed family for Holm; baselines chosen on validation AUC rather than test.
   First pass done (`scripts/19`, finding 12); to be reviewed before it becomes the main analysis.
3. **Data and notation audit** of BBBP, BACE and ClinTox. First pass done (`scripts/21`, see Known
   limitations); it did not change the test molecules, so no re-evaluation was run. Open: whether the
   notation mismatch explains the collapse. Planned and pre-registered, not yet run: retrain ChemBERTa
   in two arms under identical software (A: dataset strings; B: RDKit-canonical strings, `rdkit==2026.3.3`,
   `isomericSmiles=True`), save per-variant predictions, and compare TTA − solo in each arm. The formal
   claim is the TTA effect after notation is controlled (BBBP and BACE; equivalence test plus a
   Holm-corrected test of a non-zero effect); the interaction between arms is descriptive, ClinTox
   exploratory. The equivalence margin δ was fixed on 2026-12-24, before the main run, at 0.007 ROC-AUC
   (one between-seed SD of the solo AUC from the blind pilot; a measurement-noise floor, not a
   practical-importance threshold; see `docs/audit/DELTA_NOISE_FLOOR.md`). It lies below the smallest
   margin the design can reach (about 0.017 to 0.018), so the equivalence test cannot succeed and no
   equivalence claim will be made; the 90% interval is reported next to ±δ. Cut from this plan: training on freshly randomised SMILES, a K
   curve, extra variants, seed-ensemble versus TTA.
4. **Mechanism analysis without new training:** first pass done (`scripts/20`, finding 11): the
   per-molecule ClinTox table and shift-versus-spread comparison. The cause stays open.
5. **Literature and reporting:** candidate list of 74 Crossref-verified references and a filled
   REFORMS checklist exist locally (not in git); most references are abstract-level only (63 of 74) and
   must be read before citing. Still open: anonymised reproducibility package; disclosure of thesis
   overlap.
6. **(optional) Generalisation:** one additional imbalanced benchmark, a second pretrained chemical
   language model, B1 on BBBP and BACE, and re-deriving B1/B2 from raw predictions.

## Repository structure

```
config.py                  # single source of truth: paths, hyperparameters, protocol flags
src/
  data_loader.py            # DATASET_SCHEMA + deterministic 80/10/10 scaffold split
  preprocessing/            # ECFP fingerprints, ChemBERTa tokenizer, graph builder, SMILES enumeration
  models/                   # common .fit / .predict_proba interface: rf, chemberta, dmpnn
  tta/                      # SMILES-enumeration TTA (val + test)
  fusion/                   # simple average, weighted average, stacking
  evaluation/               # macro ROC-AUC, significance testing, calibration
  utils/                    # seeding, I/O
scripts/                    # 00-26, numbered pipeline stages (see below) + make_fig1.py
                            #   23 notation-control run (C1, two arms), 24 pilot SE (blind), 25 delta noise floor,
                            #   26 C1 main analysis (F1/F2, sensitivity); 23 ran only for the pilot (arm B), 26 never on real data
tests/                      # staged verification scripts (data, splitter, fusion math, wiring)
outputs/
  results/                  # final_table.csv, significance.json, and every analysis stage
    molecule_bootstrap/     # intervals over test molecules, flip counts (scripts/18)
    two_level_inference/    # molecule + seed intervals, Holm family (scripts/19)
    mechanism_analysis/     # per-molecule ClinTox shift vs variant spread (scripts/20)
    data_audit/             # notation, duplicates, split fidelity, similarity (scripts/21)
    power_analysis/         # standard errors and equivalence-test power (scripts/22)
  figures/                  # calibration plots, Fig. 1 (TTA diagnostic)
  predictions/ checkpoints/ logs/   # per-seed artifacts (large; regenerated, not fully tracked)
```

## Reproducing the pipeline

Target environment: single-GPU T4 (Kaggle/Colab), Python 3.12 (the reported numbers were produced with
the versions in `requirements.txt` / `outputs/results/environment.txt`).

```bash
pip install -r requirements.txt

# 1. Data & deterministic scaffold split (shared by every model)
python scripts/01_prepare_data.py
python scripts/00_diagnose_split.py        # sanity check: scaffold overlap must be 0

# 2. Train the three base models (10 seeds each)
python scripts/02_train_baselines.py --model chemberta
python scripts/02_train_baselines.py --model dmpnn
python scripts/02_train_baselines.py --model rf

# 3. SMILES-enumeration TTA for ChemBERTa (val + test)
python scripts/04_run_tta.py

# 4. Fusion strategies: average / weighted / weighted+TTA / stacking
python scripts/03_run_fusion.py

# 5. Baseline evaluation + significance testing
python scripts/05_evaluate.py              # -> outputs/results/final_table.csv, significance.json

# 6. Adaptive gating, selective cross-validated ensembling, instance-level gate
python scripts/07_evaluate_tuned.py
python scripts/08_evaluate_best.py
python scripts/14_full_instance_gate.py

# 7. Post-hoc checks from saved predictions (PR-AUC, Holm-Bonferroni, Wilcoxon, calibration, cost)
python scripts/09_posthoc_analysis.py
python scripts/13_review_response.py       # flip rates, effect sizes, loss comparison
python scripts/15_ensemble_verify.py       # ensemble vs post-hoc baseline

# 8. Uncertainty over test molecules (no training; needs outputs/predictions/)
python scripts/18_molecule_bootstrap.py    # -> outputs/results/molecule_bootstrap/

# 9. Two-level inference, mechanism analysis, data audit, power analysis (no training; need outputs/predictions/)
python scripts/19_two_level_inference.py   # -> outputs/results/two_level_inference/
python scripts/20_mechanism_analysis.py    # -> outputs/results/mechanism_analysis/
python scripts/21_data_audit.py            # needs rdkit==2026.3.3 and the dataset files (see data_audit/README.md)
python scripts/22_power_analysis.py        # -> outputs/results/power_analysis/

# 10. Figures
python scripts/06_make_plots.py
python scripts/make_fig1.py
```

Loss re-weighting variants (focal loss, MCC loss, EMA): `scripts/10_train_v3.py`,
`scripts/11_run_tta_v3.py`, `scripts/12_fuse_evaluate_v3.py`.
Follow-up experiments (GPU): `scripts/16_train_augmented.py` (B1, training on enumerated SMILES) and
`scripts/17_multisplit_tta.py` (B2, extra scaffold-balanced splits). Their result files are not tracked
here (see Known limitations).

Staged verification (no GPU needed, run before trusting a given phase):

```bash
python tests/verify_phase0.py       # config / seed / I/O
python tests/verify_numpy_only.py   # fusion & evaluation math
python tests/verify_splitter.py     # deterministic, leak-free scaffold split
python tests/verify_wiring.py       # synthetic end-to-end phase 4→6→7
```

## Methodological safeguards

- **Deterministic scaffold split** (Bemis–Murcko), fixed once and reused by every model and seed;
  verified to have zero cross-fold scaffold overlap.
- **TTA is applied only to ChemBERTa** (the only string-based, SMILES-order-sensitive model), on both
  validation and test, so ensemble weights see the same representation the model uses at test time.
  TTA variants are generated with a seeded RDKit randomiser and are reproducible per (SMILES, seed).
- **Stacking's meta-learner is trained on validation predictions only** to prevent leakage into the
  test set.
- **ClinTox (two tasks) is fused task by task, then macro-averaged**, matching the reported metric.
- **Selective ensemble members are scored by 5-fold cross-validation inside the validation fold**, not
  by in-sample fit. An earlier in-sample version overstated a stacking result and was corrected.
- **The post-hoc comparison baseline is stated explicitly** (see Known limitations).
- Two sanity baselines (uniform random, majority class) confirm that the pipeline carries no label
  leakage on any dataset.

## Environment

Pinned dependency versions are in `requirements.txt` and match `outputs/results/environment.txt` and
`pip_freeze.txt` (RDKit 2026.3.3 matters: the form of "canonical" SMILES depends on the RDKit version).
Note that RDKit prints this release as `2026.03.3` (`rdkit.__version__`) while pip and
`environment.txt` write `2026.3.3`: it is the same version, and code that checks it compares the numbers,
not the strings.
Deep-learning stack: PyTorch, Transformers
(`DeepChem/ChemBERTa-77M-MTR` checkpoint), Chemprop (D-MPNN), RDKit, scikit-learn. The exact
environment used to produce the reported numbers is recorded in `outputs/results/environment.txt`.
