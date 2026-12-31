"""R1 reanalysis for MD-D-26-13261. Rules: input/rule_lock.json (locked before this ran)."""
import hashlib, json, math, sys, warnings
from itertools import product
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, gammaln, logsumexp
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
import orx_run as orx

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent; IN = HERE / "input"
SMOKE = "--smoke" in sys.argv  # derivation data in both slots, so replication results stay unseen
OUT = HERE / ("smoke" if SMOKE else "results"); OUT.mkdir(exist_ok=True)
LOCK_SHA = "1e46aed81809a0870961736af6d1709fcfcc416621afb690d186cb602c90180d"
NODES = ["D1_anhedonia", "D2_depressed_mood", "D3_fatigue", "D4_appetite", "D5_worthlessness", "D6_concentration",
         "D7_psychomotor", "D8_death_self_harm", "S1_sleep_disturbance", "S2_short_sleep", "S3_frequent_snoring",
         "S4_sdb_symptom", "S5_daytime_sleepiness"]
P, B, SEED, TOL = 13, (4 if SMOKE else 500), 20260820, 1e-8
C_GRID, GAMMA = np.logspace(-2.5, 1.5, 25), 0.5
ST = np.array(list(product([0.0, 1.0], repeat=P)))
DEP = np.arange(P) < 8
OPP = (DEP[:, None] != DEP[None, :]).astype(float)  # opposite-domain mask
OTHER = 1.0 - np.eye(P)


def fit_logit(X, y, C):  # as in the frozen pipeline; liblinear also penalizes the intercept
    if np.unique(y).size < 2:
        p0 = (y.sum() + 0.5) / (len(y) + 1.0)
        return np.zeros(X.shape[1]), math.log(p0 / (1 - p0))
    m = LogisticRegression(penalty="l1", solver="liblinear", C=float(C), fit_intercept=True,
                           max_iter=5000, tol=1e-8, random_state=SEED).fit(X, y)
    return m.coef_[0], float(m.intercept_[0])


def select(X, y):  # EBIC selection, as in the frozen phase123.py
    p, best = X.shape[1], None
    if np.unique(y).size < 2:
        return (*fit_logit(X, y, C_GRID[0]), C_GRID[0])
    for C in C_GRID:
        co, h = fit_logit(X, y, C)
        q = np.clip(expit(h + X @ co), 1e-12, 1 - 1e-12)
        k = int((np.abs(co) > TOL).sum())
        comb = 0.0 if k in (0, p) else float(gammaln(p + 1) - gammaln(k + 1) - gammaln(p - k + 1))
        e = -2 * np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)) + (k + 1) * math.log(len(y)) + 2 * GAMMA * comb
        if best is None or (e, C) < best[0]:
            best = ((e, C), co, h)
    return best[1], best[2], best[0][1]


def fit(X, C=None):
    D, h, Cs = np.zeros((P, P)), np.zeros(P), np.zeros(P)
    for i in range(P):
        idx = [j for j in range(P) if j != i]; y = X[:, i].astype(int)
        if C is None:
            D[i, idx], h[i], Cs[i] = select(X[:, idx], y)
        else:
            (D[i, idx], h[i]), Cs[i] = fit_logit(X[:, idx], y, C[i]), C[i]
    keep = (np.abs(D) > TOL) & (np.abs(D.T) > TOL)
    return np.where(keep, (D + D.T) / 2, 0.0), h, Cs


def refit_h(X, J):  # unpenalized nodewise MLE of h_i with offset X @ J fixed
    h = np.zeros(P); off = X @ J
    for i in range(P):
        s = min(max(X[:, i].sum(), 0.5), len(X) - 0.5)
        h[i] = brentq(lambda a: expit(a + off[:, i]).sum() - s, -40, 40)
    return h


def summarize(E0, change):
    return np.stack([(change * OTHER).sum(1), (change * OPP).sum(1), E0])


def contrast(J, h):  # rows: Rprop, Rcross, E[X]
    en = ST @ h + 0.5 * ((ST @ J) * ST).sum(1); pr = np.exp(en - logsumexp(en)); m = pr @ ST
    cond = np.stack([(pr * (ST[:, j] == 0)) @ ST / pr[ST[:, j] == 0].sum() for j in range(P)])
    return summarize(m, m - cond)


def sample_contrast(X):
    m = X.mean(0)
    return summarize(m, m - np.stack([X[X[:, j] == 0].mean(0) for j in range(P)]))


def one(a):
    X, C, mode = a
    if mode == "ebic":
        J, h, _ = fit(X); return contrast(J, h)[None]
    J, h, _ = fit(X, C)
    return np.stack([contrast(J, h), contrast(J, refit_h(X, J)), sample_contrast(X)])


def classify(d, v, dlo, vlo):
    if abs(d) <= TOL and abs(v) <= TOL: return "No detectable contrast"
    if dlo > TOL and vlo > TOL: return "Supported in both cycles"
    if min(abs(d), abs(v)) > TOL and np.sign(d) == np.sign(v): return "Directionally concordant, uncertain"
    return "Non-replicating"


def main():
    assert hashlib.sha256((IN / "rule_lock.json").read_bytes()).hexdigest() == LOCK_SHA, "rule lock changed"
    orx.plan(["validate"] + [{"phase": f"{m}_{c}", "of": B, "unit": "resamples"} for m in ("fixed", "ebic") for c in ("derivation", "replication")] + ["summary"])
    run = orx.progress(phase="validate")
    files = [("derivation", "2015_2016", "derivation"), ("replication", "2017_2018", "validation")]
    if SMOKE: files[1] = ("replication", "2015_2016", "derivation")
    X, C, pt, boot, base = {}, {}, {}, {}, {}
    prev = []
    for c, y, t in files:
        X[c] = pd.read_csv(IN / f"analysis_ready_{y}.csv")[NODES].to_numpy(float)
        C[c] = pd.read_csv(IN / f"node_metrics_{t}.csv").selected_C.to_numpy(float)
        J, h, Cs = fit(X[c])
        err = max(abs(J - np.load(IN / f"J_{t}.npy")).max(), abs(h - np.load(IN / f"h_{t}.npy")).max(), abs(Cs - C[c]).max())
        assert err < 1e-6, f"{c}: frozen fit not reproduced ({err})"
        print(f"{c} n={len(X[c])} frozen EBIC fit reproduced, max error {err:.1e}", flush=True)
        h2 = refit_h(X[c], J)
        pt[c] = np.stack([contrast(J, h), contrast(J, h2), sample_contrast(X[c])]); base[c] = J
        # identity Rprop(j) = sum_k Cov(Xj,Xk) / P(Xj=0), checked on the sample version
        S = np.cov(X[c].T, ddof=0); assert np.allclose((S * OTHER).sum(1) / (1 - X[c].mean(0)), pt[c][2, 0])
        for i, n in enumerate(NODES):
            prev.append(dict(cycle=c, node=n, observed=X[c][:, i].mean(), model_primary=pt[c][0, 2, i], model_h_refit=pt[c][1, 2, i], h_primary=h[i], h_refit=h2[i]))
    pd.DataFrame(prev).to_csv(OUT / "calibration_prevalence.csv", index=False)
    old = pd.read_csv(IN / "bootstrap_R_prop_replicates.csv").iloc[:, 1:].to_numpy()
    with Pool() as pool:
        for mode in ("fixed", "ebic"):
            for c, _, _ in files:
                rng = np.random.default_rng(SEED); n = len(X[c])
                jobs = [(X[c][rng.integers(0, n, size=n)], C[c], mode) for _ in range(B)]
                res = []
                with run.phase(f"{mode}_{c}", total=B, unit="resamples") as ph:
                    for r in pool.imap(one, jobs, chunksize=2):
                        res.append(r); ph.step(len(res))
                boot[mode, c] = np.stack(res)  # B x variant x (Rprop,Rcross,E) x node
                if mode == "fixed" and c == "derivation":
                    err = abs(boot[mode, c][:, 0, 0] - old[:B]).max()
                    assert err < 1e-6, f"archived derivation bootstrap not reproduced ({err})"
                    print(f"archived derivation bootstrap reproduced ({B} resamples), max error {err:.1e}", flush=True)
                print(f"done {mode} {c}", flush=True)
    variants = {"primary": ("fixed", 0, 0), "S1_ebic_reselection": ("ebic", 0, 0), "S2_intercept_refit": ("fixed", 1, 1), "S3_model_free": ("fixed", 2, 2)}
    rows = []
    for v, (mode, bi, pi) in variants.items():
        for q, quantity in enumerate(("Rprop", "Rcross")):
            for i, n in enumerate(NODES):
                row = dict(variant=v, quantity=quantity, node=n)
                for c in ("derivation", "replication"):
                    b = boot[mode, c][:, bi, q, i]
                    row |= {f"{c}": pt[c][pi, q, i], f"{c}_lo": np.quantile(b, .025), f"{c}_hi": np.quantile(b, .975), f"{c}_p_gt0": (b > TOL).mean()}
                row["classification"] = classify(row["derivation"], row["replication"], row["derivation_lo"], row["replication_lo"])
                rows.append(row)
    T = pd.DataFrame(rows); T.to_csv(OUT / "contrasts_all_variants.csv", index=False)
    np.savez_compressed(OUT / "bootstrap_draws.npz", **{f"{m}_{c}": a for (m, c), a in boot.items()})
    a = pt["derivation"][0, 0]; b = pt["replication"][0, 0]; u = np.triu_indices(P, 1); e, f = base["derivation"][u] != 0, base["replication"][u] != 0
    summ = dict(B=B, lock_sha256=LOCK_SHA, supported={f"{v}|{q}": g[g.classification == "Supported in both cycles"].node.tolist() for (v, q), g in T.groupby(["variant", "quantity"])},
                rprop_spearman={v: float(spearmanr(g.derivation.round(10), g.replication.round(10))[0]) for v, g in T[T.quantity == "Rprop"].groupby("variant")},
                rprop_mean_abs_diff=float(abs(a - b).mean()), rprop_max_abs_diff=float(abs(a - b).max()),
                edges=dict(shared=int((e & f).sum()), derivation_only=int((e & ~f).sum()), replication_only=int((~e & f).sum()), union=int((e | f).sum())))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for (v, q), g in T.groupby(["variant", "quantity"], sort=False):
        print(f"\n== {v} {q}\n" + g.drop(columns=["variant", "quantity"]).round(4).to_string(index=False), flush=True)
    print(pd.DataFrame(prev).round(4).to_string(index=False)); print(json.dumps(summ, indent=2))
    run.step(1, supported=len(summ["supported"]["primary|Rprop"]))


if __name__ == "__main__":
    main()
