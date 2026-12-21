"""c1_protocol.py — protokol kontrol notasi SMILES untuk TTA (rencana C1, dua lengan).

Fungsi-fungsi di sini MURNI (tanpa torch, tanpa pelatihan) supaya bisa diuji dengan model tiruan.
Tidak mengubah apa pun di src/preprocessing/enumeration.py atau src/tta/run_tta.py (hasil lama tetap
reproducible); enumerasi di sini sengaja ditulis sendiri karena butuh kontrol `isomericSmiles`.

Definisi (lihat docs/audit/RENCANA_C1_C3.md):
  Lengan A : latih/validasi pada string dataset apa adanya; solo = string dataset.
  Lengan B : latih/validasi pada SMILES kanonik RDKit; solo = string kanonik.
  TTA      : K string per molekul = kanonik + (K-1) varian acak, seed = seed model (sama dgn TTA lama);
             prediksi = rata-rata atas string UNIK yang ada (K efektif bisa < K).
  Varian tersarang: himpunan K' < K adalah awalan (prefix) dari himpunan K.

`isomeric` WAJIB eksplisit di semua fungsi (tanpa default): itu keputusan peneliti, bukan keputusan kode.
"""
from __future__ import annotations

import re

import numpy as np


def version_tuple(v: str) -> tuple:
    """Tiga angka pertama sebuah string versi, sebagai tuple int.

    Perlu karena rdkit menulis versinya dengan nol di depan (`rdkit.__version__` = "2026.03.3"), sedangkan
    metadata pip dan outputs/results/environment.txt menulis "2026.3.3": itu versi yang SAMA, bukan beda.
    Membandingkan string mentah akan menolak lingkungan yang benar.
    """
    nums = re.findall(r"\d+", v)
    if len(nums) < 3:
        raise ValueError(f"string versi tidak dikenali: {v!r}")
    return tuple(int(n) for n in nums[:3])


# ---------------------------------------------------------------------------
# Notasi
# ---------------------------------------------------------------------------
def canonical_string(smiles: str, isomeric: bool) -> str:
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES tidak valid: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def arm_strings(arm: str, dataset_smiles: list[str], isomeric: bool) -> list[str]:
    """String yang dilihat model pada lengan `arm` (latih, validasi, uji, dan solo)."""
    if arm == "A":
        return list(dataset_smiles)
    if arm == "B":
        return [canonical_string(s, isomeric) for s in dataset_smiles]
    raise ValueError("arm harus 'A' atau 'B'")


def enumerate_variants(smiles: str, k: int, seed: int, isomeric: bool) -> list[str]:
    """Kanonik + varian acak unik, panjang <= k, deterministik untuk (smiles, seed, isomeric).

    Elemen pertama selalu string kanonik (sama dgn perilaku enumerate_smiles lama).
    Varian yang gagal di-parse dilewati (K efektif bisa < k)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES tidak valid: {smiles!r}")
    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)
    out, seen = [canon], {canon}
    raw = Chem.MolToRandomSmilesVect(mol, k * 3, randomSeed=int(seed), isomericSmiles=isomeric)
    for rnd in raw:
        if len(out) >= k:
            break
        if rnd in seen or Chem.MolFromSmiles(rnd) is None:
            continue
        seen.add(rnd)
        out.append(rnd)
    return out


# ---------------------------------------------------------------------------
# Prediksi per varian
# ---------------------------------------------------------------------------
def predict_variants(predict_proba, arm_input: list[str], dataset_smiles: list[str],
                     k: int, seed: int, isomeric: bool) -> dict:
    """Prediksi solo + prediksi per varian untuk satu set molekul (mis. test).

    predict_proba(list[str]) -> (M, T). Semua string dari semua molekul dikirim dalam SATU panggilan
    (model dalam mode eval, jadi urutan/batch tidak mengubah hasil selain galat numerik GPU).

    Return:
      solo      (N, T)    prediksi pada arm_input[i]
      variants  list[list[str]]  string TTA per molekul (kanonik dulu)
      per_var   (N, k, T) prediksi per varian, NaN di slot yang tidak terisi
      n_eff     (N,)      jumlah varian unik terisi
    """
    n = len(arm_input)
    variants = [enumerate_variants(s, k, seed, isomeric) for s in dataset_smiles]
    flat = list(arm_input) + [v for vs in variants for v in vs]
    pred = np.asarray(predict_proba(flat), dtype=np.float64)
    t = pred.shape[1]
    solo = pred[:n]
    per_var = np.full((n, k, t), np.nan)
    pos = n
    for i, vs in enumerate(variants):
        per_var[i, :len(vs)] = pred[pos:pos + len(vs)]
        pos += len(vs)
    n_eff = np.array([len(vs) for vs in variants])
    return {"solo": solo, "variants": variants, "per_var": per_var, "n_eff": n_eff}


def tta_mean(per_var: np.ndarray, k_use: int | None = None) -> np.ndarray:
    """Rata-rata TTA atas varian yang terisi; k_use = pakai hanya k_use varian pertama (tersarang)."""
    pv = per_var if k_use is None else per_var[:, :k_use]
    return np.nanmean(pv, axis=1)


# ---------------------------------------------------------------------------
# Pemeriksaan kewarasan
# ---------------------------------------------------------------------------
def sanity_identity(predict_proba, strings: list[str], k: int, atol: float = 1e-5) -> float:
    """K salinan string yang SAMA harus menghasilkan rata-rata == prediksi solo.

    Menangkap bug pengindeksan/pengurutan/padding pada jalur TTA. Return selisih maksimum; raise bila > atol."""
    strings = list(strings)
    solo = np.asarray(predict_proba(strings), dtype=np.float64)
    copies = [s for s in strings for _ in range(k)]
    pc = np.asarray(predict_proba(copies), dtype=np.float64)
    pc = pc.reshape(len(strings), k, -1)
    diff = float(np.max(np.abs(pc.mean(axis=1) - solo)))
    if diff > atol:
        raise AssertionError(f"sanity_identity gagal: selisih maks {diff:.2e} > {atol:.0e}")
    return diff


def token_lengths(token_len_fn, strings: list[str]) -> np.ndarray:
    """token_len_fn(list[str]) -> list[int] panjang token TANPA pemotongan."""
    return np.asarray(token_len_fn(list(strings)), dtype=int)


def truncation_report(lengths: np.ndarray, max_length: int) -> dict:
    over = lengths > max_length
    return {"n_strings": int(len(lengths)), "n_truncated": int(over.sum()),
            "frac_truncated": float(over.mean()) if len(lengths) else 0.0,
            "max_len": int(lengths.max()) if len(lengths) else 0, "max_length": int(max_length)}


def effective_k_report(n_eff: np.ndarray, k: int) -> dict:
    return {"k": int(k), "mean": float(n_eff.mean()), "min": int(n_eff.min()),
            "n_molecules_below_k": int((n_eff < k).sum()), "n_molecules": int(len(n_eff))}
