"""23_c1_notation_control.py — eksperimen C1 (kontrol notasi, dua lengan). BELUM DIJALANKAN.

Lengan A: latih+validasi pada string dataset; Lengan B: latih+validasi pada SMILES kanonik RDKit.
Untuk tiap (dataset, lengan, seed): fine-tune ChemBERTa, simpan prediksi solo dan prediksi PER VARIAN (K=20),
lalu hitung AUC solo dan AUC TTA. Efek per lengan (E = TTA - solo) dan kontras antar lengan dianalisis di skrip
terpisah (inferensi dua tingkat, seperti scripts/19) agar tidak bercampur dengan pelatihan.

WAJIB eksplisit (keputusan peneliti, tidak ada default):
    --isomeric {true,false}    apakah stereokimia dipertahankan pada string kanonik/varian.

Mode:
    --check-only   TIDAK melatih. Memuat data, memeriksa enumerasi, K efektif, dan (bila `transformers` ada)
                   jumlah string yang terpotong pada max_length. Aman dijalankan kapan saja.
    (tanpa flag)   melatih. Jalankan hanya setelah keputusan dibekukan di docs/audit/RENCANA_C1_C3.md.

Keluaran: outputs/results/c1_notation_control/{dataset}_arm{A|B}_iso{0|1}_seed{s}.{npz,json}
Checkpoint bernama chemberta_c1{A|B}{i|n}_{dataset}_{seed}.pt (tidak menimpa checkpoint lama; `i`/`n` =
isomeric/non-isomeric supaya resume tidak pernah memakai bobot dari notasi lain).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import config
from src import data_loader
from src.tta import c1_protocol as c1

PINNED_RDKIT = "2026.3.3"   # sama dengan requirements.txt / outputs/results/environment.txt
OUT_DIR = os.path.join(config.PATHS["results"], "c1_notation_control")
K = config.TTA["n_variants"]


def _bool(s: str) -> bool:
    if s.lower() in ("true", "1", "yes"):
        return True
    if s.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("harus true atau false")


def _token_len_fn():
    """Fungsi panjang token TANPA pemotongan, atau None bila transformers/tokenizer tak tersedia."""
    try:
        from src.preprocessing import tokenizer as tok
        t = tok.get_tokenizer(config.CHEMBERTA["checkpoint"])
        return lambda xs: [len(ids) for ids in t(list(xs), truncation=False)["input_ids"]]
    except Exception as e:   # noqa: BLE001
        print(f"  [peringatan] penghitungan pemotongan dilewati: {type(e).__name__}: {str(e)[:80]}")
        return None


def require_raw_files(datasets):
    """data_loader mengunduh CSV dari internet bila berkas tak ada. Skrip ini TIDAK boleh mengunduh diam-diam:
    berkas harus sudah ada di data/raw/ dan identik dengan yang dipakai eksperimen (cek dgn scripts/21)."""
    missing = [d for d in datasets
               if not os.path.exists(os.path.join(config.PATHS["raw_data"], f"{d}.csv"))]
    if missing:
        urls = {d: data_loader.RAW_CSV_URLS[d] for d in missing}
        raise SystemExit(f"Berkas mentah tidak ada di {config.PATHS['raw_data']}: {missing}. "
                         f"Skrip tidak mengunduh sendiri. Sumber yang dipakai repo (unduh/salin sendiri, lalu "
                         f"verifikasi dengan scripts/21): {urls}")


def check_only(datasets, isomeric):
    import rdkit
    print(f"rdkit={rdkit.__version__} (dipin: {PINNED_RDKIT}) | K={K} | max_length={config.CHEMBERTA['max_length']}")
    tlf = _token_len_fn()
    for dataset in datasets:
        ds = data_loader.build_split(dataset, save=False)
        print(f"[{dataset}] train/val/test = {ds.n('train')}/{ds.n('val')}/{ds.n('test')}")
        for arm in ("A", "B"):
            strs = {sp: c1.arm_strings(arm, ds.smiles[sp], isomeric) for sp in ("train", "val", "test")}
            r = c1.predict_variants(lambda xs: np.zeros((len(xs), 1)), strs["test"], ds.smiles["test"],
                                    K, seed=0, isomeric=isomeric)
            print(f"  arm {arm}: K efektif (test) {c1.effective_k_report(r['n_eff'], K)}")
            if tlf is not None:
                allv = [v for vs in r["variants"] for v in vs]
                for name, xs in (("train", strs["train"]), ("test", strs["test"]), ("variants(test)", allv)):
                    print(f"    pemotongan {name}: "
                          f"{c1.truncation_report(c1.token_lengths(tlf, xs), config.CHEMBERTA['max_length'])}")


def run_one(dataset, arm, seed, isomeric, ds, force_env, tag="", blind=False):
    """tag: akhiran nama keluaran DAN nama checkpoint. Dipakai untuk repeat-run (lantai kebisingan
    numerik, PETA D10): tanpa tag yang berbeda, `resume_if_exists` akan memuat checkpoint run pertama
    sehingga "pengulangan" jadi identik secara sepele dan tidak mengukur apa pun.
    blind: jangan cetak AUC/E ke layar (pilot SE buta terhadap rerata efek, PETA D5). Nilai tetap
    disimpan di JSON; kebutaan di sini bersifat prosedural, bukan kriptografis."""
    import rdkit
    # rdkit.__version__ = "2026.03.3" sedangkan pip/requirements menulis "2026.3.3": versi yang sama, jadi
    # dibandingkan sebagai angka (string mentah akan menolak lingkungan yang benar).
    if c1.version_tuple(rdkit.__version__) != c1.version_tuple(PINNED_RDKIT) and not force_env:
        raise SystemExit(f"rdkit {rdkit.__version__} != {PINNED_RDKIT}: string kanonik bisa berbeda. "
                         f"Pakai lingkungan requirements.txt (atau --allow-env-mismatch, hanya untuk uji).")
    name = f"{dataset}_arm{arm}_iso{int(isomeric)}_seed{seed}" + (f"_{tag}" if tag else "")
    base = os.path.join(OUT_DIR, name)
    if os.path.exists(base + ".npz") and os.path.exists(base + ".json"):
        print(f"  [skip] {name} (sudah ada)")
        return False
    os.makedirs(OUT_DIR, exist_ok=True)

    from src.models.chemberta_model import ChemBERTaModel
    from src.evaluation import metrics
    from src.utils.seed import set_seed

    strs = {sp: c1.arm_strings(arm, ds.smiles[sp], isomeric) for sp in ("train", "val", "test")}
    variant = f"c1{arm}{'i' if isomeric else 'n'}" + (f"{tag}" if tag else "")  # checkpoint terpisah per lengan+notasi(+tag)
    set_seed(seed)
    model = ChemBERTaModel(dataset, seed, ds.tasks, variant=variant)

    t0 = time.perf_counter()
    model.fit(strs["train"], ds.labels["train"], strs["val"], ds.labels["val"])
    fit_s = time.perf_counter() - t0

    # kewarasan SEBELUM hasil apa pun disimpan: K salinan string sama == solo
    sanity = c1.sanity_identity(model.predict_proba, strs["test"][:8], K)

    # AUC validasi pada string solo: HANYA untuk kriteria run gagal (PETA D11: val AUC <= 0,55 atau
    # loss tak finit = run gagal, ditetapkan sebelum run). Tidak dipakai untuk memilih apa pun.
    auc_val = float(metrics.roc_auc_macro(ds.labels["val"], model.predict_proba(strs["val"])))

    r = c1.predict_variants(model.predict_proba, strs["test"], ds.smiles["test"], K, seed, isomeric)
    y = ds.labels["test"]
    auc_solo = metrics.roc_auc_macro(y, r["solo"])
    auc_tta = metrics.roc_auc_macro(y, c1.tta_mean(r["per_var"]))
    auc_k = {str(k): metrics.roc_auc_macro(y, c1.tta_mean(r["per_var"], k)) for k in (1, 5, 10, K)}

    tlf = _token_len_fn()
    trunc = None
    if tlf is not None:
        allv = [v for vs in r["variants"] for v in vs]
        trunc = {"test_solo": c1.truncation_report(c1.token_lengths(tlf, strs["test"]), config.CHEMBERTA["max_length"]),
                 "test_variants": c1.truncation_report(c1.token_lengths(tlf, allv), config.CHEMBERTA["max_length"])}

    import torch
    np.savez_compressed(base + ".npz", solo=r["solo"].astype(np.float32),
                        per_var=r["per_var"].astype(np.float32), n_eff=r["n_eff"], y_test=y)
    n_params = int(sum(p.numel() for p in model.net.parameters()))
    n_params_trainable = int(sum(p.numel() for p in model.net.parameters() if p.requires_grad))
    try:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:       # noqa: BLE001 -- nama GPU hanya untuk catatan, jangan menghentikan run
        gpu_name = None

    meta = {"dataset": dataset, "arm": arm, "seed": seed, "isomeric": isomeric, "K": K, "tag": tag,
            "auc_solo": auc_solo, "auc_tta": auc_tta, "effect_tta_minus_solo": auc_tta - auc_solo,
            "auc_val_solo": auc_val, "auc_tta_by_k_nested": auc_k,
            "fit_seconds": fit_s, "sanity_identity_maxdiff": sanity,
            "effective_k": c1.effective_k_report(r["n_eff"], K), "truncation": trunc,
            "device": str(model._resolve_device()), "gpu_name": gpu_name, "torch": torch.__version__,
            "rdkit": rdkit.__version__, "checkpoint_name": model.name,
            "n_params": n_params, "n_params_trainable": n_params_trainable,
            "variants_test": r["variants"]}
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    if blind:
        # Pilot SE: jangan tampilkan AUC/E. Yang boleh dilihat hanya kelayakan & diagnostik.
        print(f"  [ok] {name}: fit={fit_s:.0f}s params={n_params/1e6:.2f}M "
              f"val_auc={auc_val:.3f} (kriteria run gagal: <=0,55) sanity={sanity:.1e}")
    else:
        print(f"  [ok] {name}: solo={auc_solo:.4f} tta={auc_tta:.4f} E={auc_tta - auc_solo:+.4f} fit={fit_s:.0f}s")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isomeric", type=_bool, required=True, help="WAJIB: true/false (keputusan peneliti)")
    ap.add_argument("--datasets", nargs="+", default=["bbbp", "bace"])
    ap.add_argument("--arms", nargs="+", choices=["A", "B"], default=["A", "B"])
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--allow-env-mismatch", action="store_true")
    ap.add_argument("--tag", default="", help="akhiran keluaran+checkpoint; untuk repeat-run (mis. rep1)")
    ap.add_argument("--blind", action="store_true",
                    help="jangan cetak AUC/E (dipakai pilot SE; PETA D5)")
    ap.add_argument("--max-runs", type=int, default=None,
                    help="berhenti setelah N fine-tune; untuk gerbang 'ukur dulu fine-tune pertama'")
    a = ap.parse_args()

    require_raw_files(a.datasets)
    if a.check_only:
        check_only(a.datasets, a.isomeric)
        return

    # Rekam versi yang BENAR-BENAR terpasang (pin sering diabaikan di Kaggle; src/utils/io.py:94).
    os.makedirs(OUT_DIR, exist_ok=True)
    from src.utils.io import capture_environment
    env_path = capture_environment(os.path.join(OUT_DIR, "environment_c1.txt"))
    print(f"lingkungan run ini dicatat di: {env_path}")

    done = 0
    for dataset in a.datasets:
        ds = data_loader.build_split(dataset, save=False)
        for seed in a.seeds:
            for arm in a.arms:
                if a.max_runs is not None and done >= a.max_runs:
                    print(f"[berhenti] --max-runs={a.max_runs} tercapai.")
                    return
                if run_one(dataset, arm, seed, a.isomeric, ds, a.allow_env_mismatch,
                           tag=a.tag, blind=a.blind):
                    done += 1       # hanya fine-tune yang BENAR-BENAR dilatih yang dihitung


if __name__ == "__main__":
    main()
