"""22_power_analysis.py — Gerbang 1 (RENCANA_C1_C3.md): analisis daya TOST dari prediksi yang SUDAH ADA.

Tidak ada pelatihan. Membaca outputs/predictions/{model}_{ds}_{seed}_{task}.npy dan labels_{ds}_test.npy.

Pertanyaan: pada n uji dan derau seed yang ada, delta (margin ekuivalensi) berapa yang masih bisa dicapai TOST
90% (selang 90% di dalam +-delta) untuk kontras AUC berpasangan 'TTA - solo'?

Dua kontras acuan, keduanya dari lengan A lama (string dataset; BUKAN lengan B yang akan dijalankan):
  UPPER : chemberta_tta - chemberta          (kedua inferensi sering tidak sepakat -> SE besar; proksi atas)
  LOWER : chemberta_tta_median - chemberta_tta  (dua agregasi dari prediksi varian yang sama -> sangat selaras; proksi bawah)
SE kontras B yang sebenarnya diharapkan berada di antara keduanya (ASUMSI, belum terbukti: bergantung pada seberapa
selaras solo dan TTA bila notasi cocok).

Metode (sama dengan scripts/19): bootstrap molekul uji (indeks sama untuk semua seed), statistik = rata-rata atas 10
seed dari selisih macro ROC-AUC; B = 10000, rng 12345. Ditambah selang dua tingkat: tiap replikasi juga mengundi
10 seed dengan pengembalian. Uji kebenaran: rata-rata dan selang 95% UPPER dibandingkan dengan angka audit.

Daya analitik memakai hampiran normal: lulus TOST bila  tau_hat - z*SE > -delta  dan  tau_hat + z*SE < delta,
z = 1,645 (selang 90%). Kontras interaksi I = E_A - E_B: SE_I ~ sqrt(SE_A^2 + SE_B^2) (ASUMSI tak berkorelasi).

Jalankan:  python scripts/22_power_analysis.py [repo_root]
Keluaran:  outputs/results/power_analysis/{se_table.csv, power_table.csv, README.md}
"""
import sys, os, json
import numpy as np
from scipy.stats import norm

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "results", "power_analysis")
P = os.path.join(ROOT, "outputs", "predictions")
SEEDS = list(range(10))
B = 10000
RNG_SEED = 12345
TASKS = {"bbbp": ["all"], "bace": ["all"], "clintox": ["FDA_APPROVED", "CT_TOX"]}
Z90 = norm.ppf(0.95)
DELTAS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]
AUDIT = {  # angka audit (docs/audit/AUDIT_Q3_MOLPROP.md), TTA - solo
    "bbbp": (-0.0409, -0.0858, 0.0047), "bace": (-0.0332, -0.0594, -0.0085), "clintox": (-0.5826, -0.7373, -0.4099)}


def load(model, ds, sd):
    cols = [np.load(os.path.join(P, f"{model}_{ds}_{sd}_{t}.npy")).reshape(-1) for t in TASKS[ds]]
    return np.stack(cols, 1)


def labels(ds):
    y = np.load(os.path.join(P, f"labels_{ds}_test.npy"))
    return y.reshape(len(y), -1)


def concord(y, s):
    """Matriks konkordansi (pos x neg): 1 bila s_pos > s_neg, 0,5 bila sama."""
    sp, sn = s[y == 1][:, None], s[y == 0][None, :]
    return (sp > sn).astype(np.float64) + 0.5 * (sp == sn)


def auc_boot(y, s, W):
    """AUC tiap replikasi bootstrap. W: (B, n) jumlah pengundian per molekul. NaN bila tak ada pos atau neg."""
    pos, neg = y == 1, y == 0
    M = concord(y, s)
    Wp, Wn = W[:, pos], W[:, neg]
    num = np.einsum("bi,ij,bj->b", Wp, M, Wn, optimize=True)
    den = Wp.sum(1) * Wn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def macro_boot(Y, S, W):
    a = np.stack([auc_boot(Y[:, k], S[:, k], W) for k in range(Y.shape[1])], 1)
    with np.errstate(all="ignore"):
        return np.nanmean(a, 1)


def macro_full(Y, S):
    return macro_boot(Y, S, np.ones((1, len(Y))))[0]


def contrast(Y, SA, SB, W, rng_seeds):
    """Mengembalikan: selisih per seed pada uji penuh; matriks (B, seed) selisih bootstrap."""
    base = np.array([macro_full(Y, SA[s]) - macro_full(Y, SB[s]) for s in SEEDS])
    D = np.stack([macro_boot(Y, SA[s], W) - macro_boot(Y, SB[s], W) for s in SEEDS], 1)
    return base, D


def summarize(base, D, seed_draw):
    ok = np.isfinite(D).all(1)
    D = D[ok]; sd = seed_draw[ok]
    mol = D.mean(1)                                   # tingkat molekul (rata-rata seed tetap)
    two = np.take_along_axis(D, sd, 1).mean(1)        # dua tingkat (seed ikut diundi)
    out = dict(mean_diff=float(base.mean()), seed_sd=float(base.std(ddof=1)), n_valid=int(ok.sum()))
    for name, v in (("mol", mol), ("two", two)):
        lo95, hi95 = np.percentile(v, [2.5, 97.5]); lo90, hi90 = np.percentile(v, [5, 95])
        out[f"{name}_se"] = float(v.std(ddof=1)); out[f"{name}_lo95"] = float(lo95); out[f"{name}_hi95"] = float(hi95)
        out[f"{name}_halfwidth90"] = float((hi90 - lo90) / 2)
    return out


def tost_power(se, delta, tau):
    lo, hi = -delta + Z90 * se, delta - Z90 * se
    if lo >= hi:
        return 0.0
    return float(norm.cdf((hi - tau) / se) - norm.cdf((lo - tau) / se))


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    se_rows, power_rows = [], []
    for ds in TASKS:
        Y = labels(ds); n = len(Y)
        S = {m: [load(m, ds, s) for s in SEEDS] for m in ("chemberta", "chemberta_tta", "chemberta_tta_median")}
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float64)
        seed_draw = rng.integers(0, len(SEEDS), size=(B, len(SEEDS)))
        minority = int(min(Y[:, k].sum() for k in range(Y.shape[1])))
        for tag, (a, c) in {"UPPER": ("chemberta_tta", "chemberta"), "LOWER": ("chemberta_tta_median", "chemberta_tta")}.items():
            base, D = contrast(Y, S[a], S[c], W, seed_draw)
            r = summarize(base, D, seed_draw)
            r.update(dataset=ds, proxy=tag, contrast=f"{a} - {c}", n_test=n, min_minority=minority)
            se_rows.append(r)
    # uji kebenaran terhadap angka audit (UPPER, selang 95% bootstrap molekul)
    check = []
    for r in se_rows:
        if r["proxy"] == "UPPER":
            m, lo, hi = AUDIT[r["dataset"]]
            check.append(dict(dataset=r["dataset"], mean_ini=round(r["mean_diff"], 4), mean_audit=m,
                              lo_ini=round(r["mol_lo95"], 4), lo_audit=lo, hi_ini=round(r["mol_hi95"], 4), hi_audit=hi))
    # tabel daya
    for r in se_rows:
        for scale_name, scale in (("SE penuh", 1.0), ("SE x0,5 (sensitivitas, ASUMSI)", 0.5)):
            se = r["two_se"] * scale
            for d in DELTAS:
                power_rows.append(dict(dataset=r["dataset"], proxy=r["proxy"], skala=scale_name, se_dua_tingkat=round(se, 4),
                                       delta=d, delta_min_tercapai=round(Z90 * se, 4),
                                       daya_tau0=round(tost_power(se, d, 0.0), 3),
                                       daya_tau_setengah_delta=round(tost_power(se, d, d / 2), 3),
                                       SE_interaksi_kira2=round(float(np.sqrt(2) * se), 4),
                                       delta_min_interaksi=round(float(Z90 * np.sqrt(2) * se), 4)))
    import csv
    def wcsv(name, rows):
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    wcsv("se_table.csv", se_rows); wcsv("power_table.csv", power_rows); wcsv("sanity_vs_audit.csv", check)
    print(json.dumps(check, indent=1))
    for r in se_rows:
        print(r["dataset"], r["proxy"], "mean", round(r["mean_diff"], 4), "SE mol", round(r["mol_se"], 4),
              "SE 2lvl", round(r["two_se"], 4), "hw90", round(r["two_halfwidth90"], 4), "seed_sd", round(r["seed_sd"], 4))


if __name__ == "__main__":
    main()
