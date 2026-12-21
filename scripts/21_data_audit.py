"""21_data_audit.py — audit data & notasi SMILES untuk BBBP, BACE, ClinTox.

Lima butir (semua dihitung dari berkas mentah MoleculeNet yang DIUNDUH ULANG + RDKit):
  1. Apakah SMILES sudah kanonik menurut RDKit; berapa yang gagal diparse.
  2. Duplikat (string identik / identik setelah kanonikalisasi) dan konflik label.
  3. Stereoisomer: molekul sama setelah stereokimia dihapus.
  4. Tumpang-tindih antar-split (duplikat kanonik lintas fold) dan kemiripan terdekat
     test -> train (Tanimoto ECFP4, 2048 bit).
  5. Fidelitas reproduksi split: ulangi pembagian dengan kode repo (src/data_loader.py,
     dipakai apa adanya) dan cocokkan dengan outputs/predictions/ (panjang & label).

Skrip ini HANYA membaca. Tidak menulis ke data/, outputs/predictions/, outputs/logs/, atau
berkas lama mana pun; tidak menyalin dataset mentah (keluaran hanya indeks baris & angka).

Pemakaian (jalankan dari akar repo; -I = mode terisolasi, disarankan untuk data tak tepercaya):
  python -I scripts/21_data_audit.py --data-dir <folder berisi bbbp/ bace/ clintox/> \
         --out-dir outputs/results/data_audit [--pred-dir outputs/predictions]

--data-dir berisi satu subfolder per dataset: bbbp/BBBP.csv, bace/bace.csv,
clintox/clintox.csv.gz (nama sama dengan basename URL di data_loader.RAW_CSV_URLS).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger, rdBase
from rdkit.Chem import rdFingerprintGenerator

import config
from src import data_loader
from src.utils import io as repo_io

RDLogger.DisableLog("rdApp.*")

# Tulis ulang: log SMILES invalid milik repo menulis ke outputs/logs/ -> jadikan no-op
# agar audit tidak mengubah berkas apa pun di repo.
repo_io.log_invalid_smiles = lambda smiles, context: None

DATASETS = list(config.DATASETS)
FILENAMES = {d: os.path.basename(u) for d, u in data_loader.RAW_CSV_URLS.items()}
SIM_THRESHOLD = 0.8
FP_RADIUS, FP_BITS = 2, 2048  # ECFP4, 2048 bit


# ---------------------------------------------------------------------------
# Pemuatan: ikuti data_loader._load_raw_dataframe (baris 161-184) persis
# ---------------------------------------------------------------------------
def load_raw_like_repo(dataset: str, path: str) -> pd.DataFrame:
    schema = config.DATASET_SCHEMA[dataset]
    smiles_col, label_cols = schema["smiles_col"], schema["label_cols"]
    df = pd.read_csv(path)
    missing = [c for c in [smiles_col] + label_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: kolom {missing} tidak ada. Tersedia: {list(df.columns)[:15]}")
    out = pd.DataFrame({"smiles": df[smiles_col].astype(str).values})
    for c in label_cols:
        out[c] = pd.to_numeric(df[c], errors="coerce").values
    return out


def nan_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9)))


def label_key(row_labels: np.ndarray) -> tuple:
    return tuple(None if np.isnan(v) else float(v) for v in row_labels)


def group_conflicts(groups: dict[str, list[int]], labels: np.ndarray, tasks: list[str]):
    """Untuk tiap grup >1 baris: konflik bila ada tugas dengan >1 nilai label non-NaN berbeda."""
    n_conf_any = 0
    n_conf_task = {t: 0 for t in tasks}
    rows = []
    for gid, (key, idxs) in enumerate(sorted(groups.items(), key=lambda kv: kv[1][0])):
        if len(idxs) < 2:
            continue
        conf_tasks = []
        for j, t in enumerate(tasks):
            vals = {float(v) for v in labels[idxs, j] if not np.isnan(v)}
            if len(vals) > 1:
                conf_tasks.append(t)
                n_conf_task[t] += 1
        n_conf_any += bool(conf_tasks)
        rows.append({"group_id": gid, "n_rows": len(idxs), "rows_pipeline_idx": " ".join(map(str, idxs)),
                     "label_conflict": bool(conf_tasks), "conflict_tasks": ",".join(conf_tasks)})
    return n_conf_any, n_conf_task, rows


def dup_stats(keys: list[str], labels: np.ndarray, tasks: list[str]):
    groups: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    multi = {k: v for k, v in groups.items() if len(v) > 1}
    n_conf, n_conf_task, rows = group_conflicts(multi, labels, tasks)
    return {
        "n_unique": len(groups),
        "n_dup_groups": len(multi),
        "n_rows_in_dup_groups": sum(len(v) for v in multi.values()),
        "n_excess_rows": sum(len(v) - 1 for v in multi.values()),
        "n_groups_label_conflict": n_conf,
        "conflict_per_task": n_conf_task,
    }, rows


# ---------------------------------------------------------------------------
def audit_dataset(dataset: str, data_dir: str, pred_dir: str, out_dir: str, S: list[dict]):
    path = os.path.join(data_dir, dataset, FILENAMES[dataset])
    schema = config.DATASET_SCHEMA[dataset]
    tasks = schema["label_cols"]

    def add(butir, metrik, nilai, dasar):
        S.append({"dataset": dataset, "butir": butir, "metrik": metrik, "nilai": nilai, "dihitung_dari": dasar})

    raw = load_raw_like_repo(dataset, path)
    n_raw = len(raw)
    add(0, "n_baris_berkas_mentah", n_raw, "berkas unduhan")

    # ------- (1a) gagal parse pada berkas mentah -------
    parse_ok_raw = np.array([Chem.MolFromSmiles(s) is not None for s in raw["smiles"]])
    n_fail = int((~parse_ok_raw).sum())
    add(1, "n_gagal_parse_mentah", n_fail, "RDKit MolFromSmiles atas berkas mentah")
    add(1, "frac_gagal_parse_mentah", round(n_fail / n_raw, 6), "idem")

    # ------- Pipeline repo apa adanya: drop invalid -> scaffold split -------
    # _drop_invalid_smiles milik repo (log invalid sudah dijadikan no-op di atas).
    df = data_loader._drop_invalid_smiles(raw, dataset)
    N = len(df)
    smiles = df["smiles"].tolist()
    labels = df[tasks].to_numpy(dtype=np.float32)
    add(0, "n_molekul_pipeline", N, "berkas mentah setelah buang SMILES tak-terparse (R1)")

    idx = data_loader.scaffold_split_indices(smiles, ratios=config.SPLIT["ratios"], seed=config.SPLIT["split_seed"])
    # Lintasan resmi build_split (force=True, save=False -> tidak menulis apa pun) sebagai pembanding.
    orig_loader = data_loader._load_raw_dataframe
    data_loader._load_raw_dataframe = lambda ds, _p=path: load_raw_like_repo(ds, _p)
    try:
        ds = data_loader.build_split(dataset, save=False, force=True)
    finally:
        data_loader._load_raw_dataframe = orig_loader
    for sp in ("train", "val", "test"):
        assert ds.smiles[sp] == [smiles[i] for i in idx[sp]], "build_split != scaffold_split_indices"
    split_of = np.empty(N, dtype=object)
    for sp in ("train", "val", "test"):
        split_of[idx[sp]] = sp

    mols = [Chem.MolFromSmiles(s) for s in smiles]
    can_iso = [Chem.MolToSmiles(m) for m in mols]
    can_noiso = [Chem.MolToSmiles(m, isomericSmiles=False) for m in mols]

    # ------- (1b) kanonik? -------
    is_can = np.array([c == s for c, s in zip(can_iso, smiles)])
    add(1, "n_kanonik_rdkit_isomerik", int(is_can.sum()), "MolToSmiles(MolFromSmiles(s)) == s (pipeline set)")
    add(1, "frac_kanonik_rdkit_isomerik", round(float(is_can.mean()), 6), "idem")
    is_can_noiso = np.array([c == s for c, s in zip(can_noiso, smiles)])
    add(1, "frac_kanonik_tanpa_stereo", round(float(is_can_noiso.mean()), 6),
        "MolToSmiles(m, isomericSmiles=False) == s (hanya informatif)")
    for sp in ("train", "val", "test"):
        m = split_of == sp
        add(1, f"frac_kanonik_{sp}", round(float(is_can[m].mean()), 6), f"idem, fold {sp} hasil reproduksi")
        add(1, f"n_kanonik_{sp}", f"{int(is_can[m].sum())}/{int(m.sum())}", f"idem, fold {sp}")

    # ------- (2) duplikat & konflik label -------
    st_raw, rows_raw = dup_stats(smiles, labels, tasks)
    st_can, rows_can = dup_stats(can_iso, labels, tasks)
    for tag, st, dasar in (("string_identik", st_raw, "string SMILES identik"),
                           ("kanonik_isomerik", st_can, "canonical SMILES RDKit (isomerik) identik")):
        add(2, f"{tag}.n_grup_duplikat", st["n_dup_groups"], dasar)
        add(2, f"{tag}.n_baris_dalam_grup_duplikat", st["n_rows_in_dup_groups"], dasar)
        add(2, f"{tag}.n_baris_berlebih", st["n_excess_rows"], dasar)
        add(2, f"{tag}.n_grup_konflik_label", st["n_groups_label_conflict"], dasar + "; label berbeda (NaN diabaikan)")
        for t, v in st["conflict_per_task"].items():
            add(2, f"{tag}.n_grup_konflik_label[{t}]", v, dasar)

    # ------- (3) stereoisomer -------
    n_stereo_annot = int(sum(a != b for a, b in zip(can_iso, can_noiso)))
    add(3, "n_molekul_dengan_stereokimia_tertulis", n_stereo_annot,
        "canonical isomerik != canonical tanpa stereo")
    add(3, "frac_molekul_dengan_stereokimia_tertulis", round(n_stereo_annot / N, 6), "idem")
    g_noiso: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(can_noiso):
        g_noiso[k].append(i)
    # grup yang BERBEDA hanya karena stereokimia = >1 canonical isomerik berbeda dalam satu grup
    # canonical tanpa stereo
    stereo_groups = {k: v for k, v in g_noiso.items() if len({can_iso[i] for i in v}) > 1}
    n_conf_s, n_conf_task_s, rows_s = group_conflicts(stereo_groups, labels, tasks)
    # versi "label berbeda ANTAR varian stereo" (bukan hanya duplikat identik)
    add(3, "n_grup_beda_hanya_stereo", len(stereo_groups),
        "kelompok molekul sama tanpa stereo tetapi >1 canonical isomerik")
    add(3, "n_baris_dalam_grup_beda_hanya_stereo", sum(len(v) for v in stereo_groups.values()), "idem")
    add(3, "n_grup_beda_hanya_stereo_konflik_label", n_conf_s, "idem; label berbeda antar anggota")
    for t, v in n_conf_task_s.items():
        add(3, f"n_grup_beda_hanya_stereo_konflik_label[{t}]", v, "idem")
    st_noiso, rows_noiso = dup_stats(can_noiso, labels, tasks)
    add(3, "tanpa_stereo.n_grup_duplikat", st_noiso["n_dup_groups"],
        "canonical tanpa stereo identik (gabungan duplikat persis + stereoisomer)")
    add(3, "tanpa_stereo.n_baris_berlebih", st_noiso["n_excess_rows"], "idem")
    add(3, "tanpa_stereo.n_grup_konflik_label", st_noiso["n_groups_label_conflict"], "idem")

    # ------- (4a) duplikat lintas fold -------
    def cross(keys, tag, dasar):
        by_split = {sp: set(keys[i] for i in idx[sp]) for sp in ("train", "val", "test")}
        for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
            inter = by_split[a] & by_split[b]
            add(4, f"lintas_fold.{tag}.{a}_{b}", len(inter), dasar + f"; himpunan unik di {a} dan {b}")
        # baris uji yang kuncinya ada di train / train+val
        trkeys = by_split["train"]
        trvakeys = by_split["train"] | by_split["val"]
        add(4, f"lintas_fold.{tag}.n_baris_test_ada_di_train", sum(keys[i] in trkeys for i in idx["test"]), dasar)
        add(4, f"lintas_fold.{tag}.n_baris_test_ada_di_train_atau_val",
            sum(keys[i] in trvakeys for i in idx["test"]), dasar)
        add(4, f"lintas_fold.{tag}.n_baris_val_ada_di_train", sum(keys[i] in trkeys for i in idx["val"]), dasar)

    cross(smiles, "string_identik", "string SMILES identik")
    cross(can_iso, "kanonik_isomerik", "canonical isomerik")
    cross(can_noiso, "kanonik_tanpa_stereo", "canonical tanpa stereo")

    # ------- (4b) kemiripan terdekat test -> train -------
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    fps = [gen.GetFingerprint(m) for m in mols]
    tr_idx, te_idx = idx["train"], idx["test"]
    tr_fps = [fps[i] for i in tr_idx]
    best, arg = [], []
    for i in te_idx:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], tr_fps), dtype=np.float64)
        j = int(np.argmax(sims))  # argmax -> indeks train PERTAMA bila seri (deterministik)
        best.append(float(sims[j]))
        arg.append(tr_idx[j])
    best = np.array(best)
    q = lambda p: float(np.percentile(best, p))
    n_ge = int((best >= SIM_THRESHOLD).sum())
    n_eq1 = int((best >= 1.0 - 1e-12).sum())
    dasar = f"Tanimoto ECFP4 (Morgan r={FP_RADIUS}, {FP_BITS} bit, tanpa kiralitas), test->train, maks per molekul uji"
    add(4, "sim.n_test", len(best), dasar)
    add(4, "sim.median", round(q(50), 4), dasar)
    add(4, "sim.persentil_5", round(q(5), 4), dasar)
    add(4, "sim.persentil_95", round(q(95), 4), dasar)
    add(4, "sim.rata_rata", round(float(best.mean()), 4), dasar)
    add(4, "sim.min", round(float(best.min()), 4), dasar)
    add(4, "sim.maks", round(float(best.max()), 4), dasar)
    add(4, f"sim.n_test_ge_{SIM_THRESHOLD}", n_ge, dasar)
    add(4, f"sim.frac_test_ge_{SIM_THRESHOLD}", round(n_ge / len(best), 4), dasar)
    add(4, "sim.n_test_eq_1.0", n_eq1, dasar + " (kesamaan sidik jari, belum tentu molekul identik)")
    # untuk yang sidik jarinya identik: apakah canonical (tanpa stereo) juga sama? label sama?
    same_fp_rows = [(te_idx[k], arg[k]) for k in range(len(best)) if best[k] >= 1.0 - 1e-12]
    n_same_noiso = sum(can_noiso[a] == can_noiso[b] for a, b in same_fp_rows)
    n_same_label = sum(label_key(labels[a]) == label_key(labels[b]) for a, b in same_fp_rows)
    add(4, "sim.n_eq_1.0_dan_kanonik_tanpa_stereo_sama", n_same_noiso, "dari yang sim=1.0")
    add(4, "sim.n_eq_1.0_dan_label_sama_dgn_tetangga_terdekat", n_same_label, "dari yang sim=1.0")
    # label test vs label tetangga terdekat (semua test), untuk konteks ambang
    hi = [(te_idx[k], arg[k]) for k in range(len(best)) if best[k] >= SIM_THRESHOLD]
    add(4, f"sim.n_ge_{SIM_THRESHOLD}_label_sama_dgn_tetangga_terdekat",
        sum(label_key(labels[a]) == label_key(labels[b]) for a, b in hi), f"dari yang sim>={SIM_THRESHOLD}")
    pd.DataFrame({
        "test_pos_in_fold": range(len(te_idx)),
        "test_pipeline_idx": te_idx,
        "max_tanimoto_to_train": np.round(best, 6),
        "nearest_train_pipeline_idx": arg,
        "label_test": ["|".join("NA" if v is None else str(int(v)) for v in label_key(labels[i])) for i in te_idx],
        "label_nearest_train": ["|".join("NA" if v is None else str(int(v)) for v in label_key(labels[j])) for j in arg],
    }).to_csv(os.path.join(out_dir, f"similarity_test_to_train_{dataset}.csv"), index=False)

    # simpan grup duplikat (tanpa SMILES)
    all_rows = ([dict(r, kind="string_identik") for r in rows_raw] +
                [dict(r, kind="kanonik_isomerik") for r in rows_can] +
                [dict(r, kind="beda_hanya_stereo") for r in rows_s] +
                [dict(r, kind="kanonik_tanpa_stereo") for r in rows_noiso])
    for r in all_rows:
        ids = [int(x) for x in r["rows_pipeline_idx"].split()]
        r["folds"] = ",".join(sorted({split_of[i] for i in ids}))
    # berapa baris tiap fold yang berada dalam grup duplikat / grup konflik (per jenis)
    kind_desc = {"string_identik": "string identik", "kanonik_isomerik": "canonical isomerik identik",
                 "beda_hanya_stereo": "beda hanya stereokimia", "kanonik_tanpa_stereo": "canonical tanpa stereo identik"}
    for kind, desc in kind_desc.items():
        for sp in ("train", "val", "test"):
            n_in = n_in_conf = 0
            for r in all_rows:
                if r["kind"] != kind:
                    continue
                ids = [int(x) for x in r["rows_pipeline_idx"].split()]
                k = sum(split_of[i] == sp for i in ids)
                n_in += k
                n_in_conf += k if r["label_conflict"] else 0
            add(4, f"baris_{sp}_dalam_grup[{kind}]", n_in, f"grup duplikat ({desc}); jumlah baris fold {sp}")
            add(4, f"baris_{sp}_dalam_grup_konflik_label[{kind}]", n_in_conf, f"idem, hanya grup dgn label berbeda")
    cols = ["kind", "group_id", "n_rows", "rows_pipeline_idx", "folds", "label_conflict", "conflict_tasks"]
    pd.DataFrame(all_rows, columns=cols).to_csv(
        os.path.join(out_dir, f"duplicate_groups_{dataset}.csv"), index=False)

    # ------- (5) fidelitas split vs outputs/predictions -------
    fid = []
    pred_files = glob.glob(os.path.join(pred_dir, "*.npy"))
    lens = {"test": defaultdict(int), "val": defaultdict(int)}
    pat = re.compile(rf"_{dataset}_\d+_[A-Za-z_]+(\.val)?\.npy$")
    for pf in pred_files:
        b = os.path.basename(pf)
        if b.startswith("labels_") or not pat.search(b):
            continue
        n = int(np.load(pf, mmap_mode="r").shape[0])
        lens["val" if b.endswith(".val.npy") else "test"][n] += 1
    for sp in ("val", "test"):
        ref_path = os.path.join(pred_dir, f"labels_{dataset}_{sp}.npy")
        mine = labels[idx[sp]]
        rec = {"dataset": dataset, "fold": sp, "n_hasil_reproduksi": len(idx[sp])}
        if os.path.exists(ref_path):
            ref = np.load(ref_path)
            if ref.ndim == 1:
                ref = ref[:, None]
            rec["n_labels_file"] = ref.shape[0]
            rec["ukuran_cocok"] = ref.shape[0] == len(idx[sp])
            for j, t in enumerate(tasks):
                rec[f"pos_reproduksi[{t}]"] = int(np.nansum(mine[:, j] == 1))
                rec[f"neg_reproduksi[{t}]"] = int(np.nansum(mine[:, j] == 0))
                if ref.shape[1] > j:
                    rec[f"pos_labels_file[{t}]"] = int(np.nansum(ref[:, j] == 1))
                    rec[f"neg_labels_file[{t}]"] = int(np.nansum(ref[:, j] == 0))
            rec["jumlah_kelas_cocok"] = all(
                rec.get(f"pos_reproduksi[{t}]") == rec.get(f"pos_labels_file[{t}]")
                and rec.get(f"neg_reproduksi[{t}]") == rec.get(f"neg_labels_file[{t}]") for t in tasks)
            same_shape = ref.shape == mine.shape
            rec["vektor_label_identik_urut"] = bool(same_shape and nan_equal(ref, mine))
            if same_shape and not rec["vektor_label_identik_urut"]:
                rec["n_posisi_label_beda"] = int((np.nan_to_num(ref, nan=-9) != np.nan_to_num(mine, nan=-9)).any(1).sum())
        else:
            rec["catatan"] = "labels_*.npy tidak ditemukan"
        rec["panjang_berkas_prediksi"] = json.dumps({str(k): v for k, v in sorted(lens[sp].items())})
        rec["n_berkas_prediksi"] = sum(lens[sp].values())
        rec["semua_panjang_prediksi_cocok"] = (len(lens[sp]) == 1 and list(lens[sp])[0] == len(idx[sp]))
        fid.append(rec)
    n_tr = len(idx["train"])
    for r in fid:
        r["n_train_reproduksi(tak_ada_acuan)"] = n_tr
        r["n_total_pipeline"] = N
    for r in fid:
        for k, v in r.items():
            if k.startswith(("ukuran", "jumlah_kelas", "vektor", "semua_panjang")):
                add(5, f"{r['fold']}.{k}", v, "perbandingan dgn outputs/predictions/")
        add(5, f"{r['fold']}.n_reproduksi_vs_n_file_label", f"{r['n_hasil_reproduksi']} vs {r.get('n_labels_file')}",
            "outputs/predictions/labels_*.npy")
    add(5, "n_train_reproduksi", n_tr, "tidak ada acuan di outputs/ (tidak diverifikasi)")
    return fid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pred-dir", default=config.PATHS["predictions"])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    S: list[dict] = []
    fid_all: list[dict] = []
    print(f"rdkit={rdBase.rdkitVersion} numpy={np.__version__} pandas={pd.__version__}")
    for d in DATASETS:
        print(f"\n=== {d} ===")
        fid_all += audit_dataset(d, a.data_dir, a.pred_dir, a.out_dir, S)
    meta = [
        {"dataset": "*", "butir": 0, "metrik": "rdkit_version", "nilai": rdBase.rdkitVersion,
         "dihitung_dari": f"versi eksperimen asli: {_experiment_rdkit()}"},
        {"dataset": "*", "butir": 0, "metrik": "numpy/pandas", "nilai": f"{np.__version__}/{pd.__version__}",
         "dihitung_dari": "lingkungan audit"},
    ]
    pd.DataFrame(meta + S).to_csv(os.path.join(a.out_dir, "audit_summary.csv"), index=False)
    pd.DataFrame(fid_all).to_csv(os.path.join(a.out_dir, "split_fidelity.csv"), index=False)
    print("\nSelesai ->", a.out_dir)


def _experiment_rdkit() -> str:
    p = os.path.join(config.PATHS["results"], "environment.txt")
    try:
        for line in open(p, encoding="utf-8"):
            if line.lower().startswith("rdkit"):
                return line.strip()
    except OSError:
        pass
    return "tidak diketahui"


if __name__ == "__main__":
    main()
