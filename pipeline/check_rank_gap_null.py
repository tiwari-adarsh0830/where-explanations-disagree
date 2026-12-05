"""Why the PCA card projects ranks, not each method's gap to patching.

Each method's gap to patching, log2(method rank / patching rank), shares the patching rank, so two gaps correlate even
when the method ranks are unrelated. This compares the observed correlation between final-token attention's and DLA's
gaps with the same correlation after shuffling each method's ranks over heads (patching kept fixed).

Input: results/per_head_scores.csv (IOI, default patching setting). Heads in the top 30 of patching or of any of the
three methods in that file. Usage, from the repo root: python3 pipeline/check_rank_gap_null.py
"""
import csv, os
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = list(csv.DictReader(open(os.path.join(R, "results", "per_head_scores.csv"))))
P = np.array([int(r["Patching rank"]) for r in rows])
M = {k: np.array([int(r[c]) for r in rows]) for k, c in [("attn_end", "Attention rank"), ("dla", "DLA rank"), ("attr", "Attr patching rank")]}

def gap_corr(ranks):
    pool = (P <= 30) | np.any(np.stack([ranks[k] for k in ranks]) <= 30, axis=0)
    a = np.log2(ranks["attn_end"][pool] / P[pool]); b = np.log2(ranks["dla"][pool] / P[pool])
    return np.corrcoef(a, b)[0, 1], int(pool.sum())

obs, n = gap_corr(M)
rng = np.random.default_rng(0)
null = np.array([gap_corr({k: rng.permutation(v) for k, v in M.items()})[0] for _ in range(2000)])
print(f"heads in pool: {n}")
print(f"observed correlation of the two gaps: {obs:.2f}")
print(f"shuffled method ranks, 2000 times: mean {null.mean():.2f}, 95th percentile {np.quantile(null, 0.95):.2f}, max {null.max():.2f}")
print(f"shuffles at or above the observed value: {(null >= obs).sum()}")
print(f"correlation of the ranks themselves (no shared term): {np.corrcoef(np.log2(M['attn_end'][(P <= 30) | (M['attn_end'] <= 30) | (M['dla'] <= 30) | (M['attr'] <= 30)]), np.log2(M['dla'][(P <= 30) | (M['attn_end'] <= 30) | (M['dla'] <= 30) | (M['attr'] <= 30)]))[0, 1]:.2f}")
