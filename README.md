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
**A** = recomputed from the raw per-seed predictions in this repo (`scripts/05`, `09`, `15`, `18`);
**B** = bootstrap over test molecules (`scripts/18_molecule_bootstrap.py`, exploratory, not yet
cross-checked by a second implementation);
**C** = computed from files that are not in this repo (see "Known limitations").

| # | Finding | Evidence |
|---|---|---|
| 1 | TTA lowers ChemBERTa AUC on **BACE** (−0.033, 95% interval over test molecules [−0.060, −0.008]) and **ClinTox** (0.985 → 0.403, −0.583, [−0.735, −0.408]). On **BBBP** the drop is −0.041 but the interval includes zero ([−0.085, +0.003]), so BBBP is only a direction. | A, B |
| 2 | Replacing the mean by the median or the trimmed mean over the 20 variants does not rescue TTA (differences to solo: median −0.047 / −0.039 / −0.613, trimmed −0.043 / −0.036 / −0.608 on BBBP / BACE / ClinTox). | A, B |
| 3 | On ClinTox, TTA flips the decision of 9 of 10 minority test molecules (CT_TOX) and 8 of 9 (FDA_APPROVED), the same molecules in every seed (8 of 10 and 8 of 9 flip in all ten seeds). The "~89%" is therefore a statement about roughly nine molecules per task, not ten independent samples. Majority-class flips average ≤ 2.3%. | A, B |
| 4 | Flips are not specific to ClinTox: on BBBP about 23% of molecules flip in both classes, on BACE 28% (class 1) and 10% (class 0). The spread across TTA variants separates flipped molecules on BBBP and BACE (AUC 0.73 and 0.76) but only weakly on ClinTox (0.61 and 0.58). Exploratory: it suggests that on ClinTox all variants shift in the same direction rather than scatter. | B |
| 5 | A dataset-level gate (TTA off when the validation minority ratio is below 0.15) restores ClinTox to the solo level (0.985). It never triggers on BBBP or BACE, so TTA stays on there and remains below solo. The 0.15 threshold has only been exercised by one dataset. | A |
| 6 | A per-molecule gate (disagreement between solo and TTA-mean predictions) beats the binary gate on all three datasets, mostly because it switches TTA off. Against solo ChemBERTa it is flat: +0.002 on BBBP (*p* = 0.15), −0.007 on BACE (*p* = 0.055), +0.001 on ClinTox (*p* = 0.034); seed-level, uncorrected. | A |
| 7 | **BBBP:** simple and weighted ensembles beat solo ChemBERTa by +0.012 (seed-level *p* ≈ 0.005, Holm-adjusted 0.019), but the interval over test molecules is [−0.018, +0.043]. **BACE:** no fusion beats ECFP+RF (ensemble − RF = −0.026, interval [−0.059, +0.006]); RF beats solo ChemBERTa by +0.076 ([+0.024, +0.128]). **ClinTox:** selective cross-validated fusion reaches 0.992 against 0.985 for solo ChemBERTa (seed-level *p* < 0.001). | A, B |
| 8 | Training-time loss re-weighting (focal loss, MCC loss) did not help either, and left BBBP and BACE unchanged for focal loss; it slightly lowered ClinTox AUC (focal −0.0045, *p* = 0.015; MCC with D-MPNN −0.164, *p* = 0.005; seed-level, uncorrected). | A |
| 9 | Training ChemBERTa on SMILES-enumerated data (B1, ClinTox only, 10 seeds) removes the collapse (TTA − solo = +0.056, *p* = 0.124, not significant) but lowers solo AUC to 0.745 (SD 0.128; one seed at 0.390). The result is consistent with a train–test notation mismatch contributing to the collapse; it does not show that mismatch is the only cause, and the role of class imbalance cannot be separated with this design. | C |
| 10 | Two additional scaffold splits (B2, 5 seeds, a different split protocol, so absolute AUCs are not comparable with the main split): TTA lowers AUC in 6 of 6 dataset-split combinations (−0.017 to −0.544). | C |

### Result summary (10-seed macro ROC-AUC)

| Method            | BBBP  | BACE  | ClinTox |
|-------------------|:-----:|:-----:|:-------:|
| ECFP + RF         | 0.695 | **0.868** | 0.744 |
| ChemBERTa (solo)  | **0.708** | 0.792 | **0.985** |
| ChemBERTa + TTA   | 0.667 | 0.759 | 0.403 |
| D-MPNN            | 0.626 | 0.766 | 0.809 |
| Ensemble (weighted) | 0.720 | 0.844 | 0.980 |
| Selective + CV fusion | — | — | **0.992** |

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
- **SMILES notation is unverified:** single-model training and inference use the dataset SMILES
  strings as provided. No canonicalisation step was found in the code, and whether the dataset strings
  are RDKit-canonical has not been checked (the raw data are not stored in this repo). Earlier notes
  that call the single-model input "canonical SMILES" were an assumption.
- **No data-integrity audit yet:** duplicates, conflicting labels, stereoisomers and cross-split
  similarity have not been quantified for the three datasets. The scaffold split only guarantees zero
  shared Bemis–Murcko scaffolds.
- **Post-hoc baseline:** the comparison baseline per dataset is the single model with the highest mean
  AUC, chosen after seeing the results. Holm correction is applied only in the post-hoc analysis.
- **B1/B2 provenance (evidence level C):** their per-seed CSVs are held outside this repo and were
  checked only at the CSV level, not from raw predictions. They are to be treated as descriptive until
  copied here and re-derived.
- **Chronology:** the repository dates from July 2026 and the main experiments were run before the research questions were written down; B1 and B2
  were added later in response to critique. Analyses beyond the main table are exploratory.

## Development plan

Work to be done before submission, in dependency order. Items marked (optional) need new training.

1. **Settle the framing and the title** (reliability of inference-time ensembling on imbalanced
   biomedical classification is the working direction).
2. **Two-level uncertainty as the main inference:** bootstrap over test molecules and variation over
   seeds reported separately; fixed family for Holm; baselines chosen on validation AUC rather than test
   (`scripts/18` is the starting point).
3. **Data and notation audit** of BBBP, BACE and ClinTox (re-download, RDKit canonical check, duplicate and
   label-conflict counts, per-split overlap); re-evaluate if the audit changes the test molecules.
4. **Mechanism analysis without new training:** per-molecule flip table for ClinTox, what separates
   flipped from stable molecules, and the common-direction shift versus variance question from finding 4.
5. **Literature and reporting:** at least 25 verified primary references from the last five years;
   REFORMS-style reporting checklist; anonymised reproducibility package; disclosure of prior drafts and
   thesis overlap.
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
scripts/                    # 00-18, numbered pipeline stages (see below) + make_fig1.py
tests/                      # staged verification scripts (data, splitter, fusion math, wiring)
outputs/
  results/                  # final_table.csv, significance.json, and every analysis stage
    molecule_bootstrap/     # intervals over test molecules, flip counts (scripts/18)
  figures/                  # calibration plots, Fig. 1 (TTA diagnostic)
  predictions/ checkpoints/ logs/   # per-seed artifacts (large; regenerated, not fully tracked)
```

## Reproducing the pipeline

Target environment: single-GPU T4 (Kaggle/Colab), Python 3.10+.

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

# 9. Figures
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

Pinned dependency versions are in `requirements.txt`. Deep-learning stack: PyTorch, Transformers
(`DeepChem/ChemBERTa-77M-MTR` checkpoint), Chemprop (D-MPNN), RDKit, scikit-learn. The exact
environment used to produce the reported numbers is recorded in `outputs/results/environment.txt`.
