"""Library for 'Confidence Calibration of Quantized Indic LLMs' (v2 pipeline).

Improvements over the pilot:
  * option-order shuffling (cyclic permutations, probabilities mapped back and averaged) to remove letter bias
  * paired bootstrap over questions for every delta (no ANOVA on bootstrap replicates)
  * precisions FP16 / INT8 / NF4, English baseline, several models
  * tokens-per-word (TPW) per language and tokenizer, RQ2 regression with FP16 accuracy covariate
  * adaptive-bin ECE, Brier (with uniform baseline), NLL, AUROC, risk-coverage
  * cross-fitted temperature scaling (fit on one half of the questions, evaluate on the other)
Nothing here fabricates data; every number comes from model outputs saved by `score_model`.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import rankdata, spearmanr

LANGS = ["English", "Hindi", "Bengali", "Tamil", "Telugu"]
LETTERS = ["A", "B", "C", "D"]
UNIFORM_BRIER = 0.75          # Brier score (sum over 4 options) of always predicting 25% each


# ----------------------------------------------------------------------------- data
def load_milu(milu_dir, langs=LANGS, n=500, seed=0, split="test"):
    """Sample n MILU test questions per language. Returns {lang: dict(q, opts, gold, translated, subject)}."""
    out = {}
    for l in langs:
        f = glob.glob(os.path.join(milu_dir, l, f"{split}-*.parquet"))[0]
        d = pd.read_parquet(f)
        if n and len(d) > n:
            d = d.sample(n=n, random_state=seed)
        d = d.reset_index(drop=True)
        out[l] = dict(q=d["question"].astype(str).tolist(),
                      opts=d[["option1", "option2", "option3", "option4"]].astype(str).values,
                      gold=d["target"].astype(str).str[-1].astype(int).values - 1,
                      translated=d["is_translated"].values.astype(bool),
                      subject=d["subject"].astype(str).values)
    return out


def tpw(tok, texts):
    """Tokens per whitespace-delimited word for one tokenizer and a list of texts."""
    words = sum(len(t.split()) for t in texts)
    toks = sum(len(tok.encode(t, add_special_tokens=False)) for t in texts)
    return toks / max(words, 1)


# ----------------------------------------------------------------------------- prompts and option shuffling
def perm_orders(n_perm=4):
    """Cyclic orders: displayed position j shows original option (j + k) % 4. k = 0 is the original order."""
    return [[(j + k) % 4 for j in range(4)] for k in range(n_perm)]


def build_prompt(q, opts, order):
    body = "\n".join(f"{LETTERS[j]}. {opts[o]}" for j, o in enumerate(order))
    return f"Answer the multiple-choice question with a single letter.\n\nQuestion: {q}\n{body}\nAnswer:"


def unpermute(p_disp, order):
    """Map probabilities over displayed letters back to the ORIGINAL option order. p_disp: (N, 4)."""
    out = np.zeros_like(p_disp)
    for j, o in enumerate(order):
        out[:, o] = p_disp[:, j]
    return out


def letter_ids(tok):
    """Token ids of the answer letters, scored identically for every model and precision."""
    for pref in (" ", ""):
        ids = [tok.encode(pref + l, add_special_tokens=False)[-1] for l in LETTERS]
        if len(set(ids)) == 4:
            return ids
    raise ValueError("answer-letter tokens collide for this tokenizer; change the scoring method")


def last_logits(model, x):
    """Logits at the last position only. Asking the model for just the last position avoids a (batch x length x vocabulary) tensor,
    which is several GB for long Indic prompts and is what ran a 15 GB GPU out of memory."""
    try:
        return model(**x, logits_to_keep=1).logits[:, -1, :]
    except TypeError:                                   # older transformers without logits_to_keep
        return model(**x).logits[:, -1, :]


def score_model(model, tok, qs, opts, orders, bs=8, max_len=1536):
    """Returns (orig, disp): orig (N, P, 4) probabilities over ORIGINAL options for each permutation,
    disp (N, P, 4) probabilities over DISPLAYED letters (for letter-bias diagnostics)."""
    import torch
    tok.padding_side, tok.truncation_side = "left", "left"          # keep the end of the prompt ("Answer:")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = letter_ids(tok)
    N, P = len(qs), len(orders)
    disp = np.zeros((N, P, 4), np.float32)
    items = sorted(((i, k, build_prompt(qs[i], opts[i], orders[k])) for i in range(N) for k in range(P)), key=lambda t: len(t[2]))
    def run(batch):
        """Probabilities over the answer letters for one batch; on a CUDA out-of-memory error the batch is split in two and retried."""
        try:
            x = tok([b[2] for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(model.device)
            logits = last_logits(model, x)
            return torch.softmax(logits[:, ids].float(), -1).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            h = len(batch) // 2
            return np.concatenate([run(batch[:h]), run(batch[h:])])
    with torch.no_grad():
        for s in range(0, len(items), bs):
            batch = items[s:s + bs]
            p = run(batch)
            for (i, k, _), pi in zip(batch, p):
                disp[i, k] = pi
    orig = np.stack([unpermute(disp[:, k], orders[k]) for k in range(P)], 1)
    return orig, disp


def load_scores(cache_dir, models, precs, langs):
    """Assemble res[(model, prec, lang)] = dict(probs=(N,4) mean over permutations, id=(N,4) original order only,
    disp=(N,P,4), gold=(N,)) from the npz files written by the notebook."""
    res = {}
    for m in models:
        for p in precs:
            f = os.path.join(cache_dir, f"scores_{m}_{p}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f)
            for l in langs:
                if f"orig_{l}" in z:
                    o = z[f"orig_{l}"]
                    res[(m, p, l)] = dict(probs=o.mean(1), id=o[:, 0], disp=z[f"disp_{l}"], gold=z[f"gold_{l}"])
    return res


# ----------------------------------------------------------------------------- metrics
def auroc_fast(score, y):
    y = np.asarray(y).astype(bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece_adaptive(conf, correct, bins=10):
    """Equal-mass bins (more stable than fixed-width bins at a few hundred questions)."""
    parts = np.array_split(np.argsort(conf, kind="stable"), bins)
    return sum(len(p) / len(conf) * abs(conf[p].mean() - correct[p].mean()) for p in parts if len(p))


def ece_fixed(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


def metrics(probs, gold):
    conf, pred = probs.max(1), probs.argmax(1); correct = (pred == gold).astype(float)
    n = len(gold)
    brier = ((probs - np.eye(4)[gold]) ** 2).sum(1).mean()
    s = np.sort(probs, 1)
    return dict(acc=correct.mean(), ece_adapt=ece_adaptive(conf, correct), ece_fixed=ece_fixed(conf, correct),
                brier=brier, brier_skill=1 - brier / UNIFORM_BRIER,
                nll=-np.log(np.clip(probs[np.arange(n), gold], 1e-12, 1)).mean(),
                auroc=auroc_fast(conf, correct), margin=(s[:, -1] - s[:, -2]).mean(),
                entropy=(-(probs * np.log(probs + 1e-12)).sum(1)).mean(), mean_conf=conf.mean())


DELTA_KEYS = ("acc", "ece_adapt", "brier", "nll", "auroc", "mean_conf")


def metrics_table(res, models, langs, precs, ref="fp16", exclude_below=0.30):
    """Per cell metrics, with the pre-set exclusion flag (FP16 accuracy below `exclude_below`)."""
    rows = []
    for m in models:
        for l in langs:
            for p in precs:
                if (m, p, l) not in res:
                    continue
                r = res[(m, p, l)]
                row = dict(model=m, lang=l, prec=p, n=len(r["gold"]), **metrics(r["probs"], r["gold"]))
                row["acc_unshuffled"] = (r["id"].argmax(1) == r["gold"]).mean()
                row["ece_unshuffled"] = ece_adaptive(r["id"].max(1), (r["id"].argmax(1) == r["gold"]).astype(float))
                if (m, ref, l) in res:
                    row["excluded_chance"] = metrics(res[(m, ref, l)]["probs"], res[(m, ref, l)]["gold"])["acc"] < exclude_below
                else:   # no FP16 reference for this model (e.g. Qwen3-8B on a 15 GB GPU): the chance rule cannot be applied
                    row["excluded_chance"] = False
                rows.append(row)
    return pd.DataFrame(rows)


def native_table(res, D, models, langs, precs, min_n=30):
    """Metrics on the NON-translated questions only (is_translated == False), per model x language x precision.
    Part of MILU is machine-translated from English (about 20-27% in Tamil, Telugu, Kannada; about 75% in Malayalam), so language
    effects mix with translation quality; this table shows whether the picture changes on questions written in the language.
    D is the dict returned by load_milu (same n and seed as the scoring run, so the rows line up)."""
    rows = []
    for m in models:
        for l in langs:
            if l not in D:
                continue
            keep = ~np.asarray(D[l]["translated"], bool)
            for p in precs:
                if (m, p, l) not in res:
                    continue
                r = res[(m, p, l)]
                if len(r["gold"]) != len(keep) or not np.array_equal(r["gold"], D[l]["gold"]):
                    continue                       # cached scores come from a different sample: skip rather than mislabel
                row = dict(model=m, lang=l, prec=p, n_native=int(keep.sum()), n_all=len(keep))
                if keep.sum() >= min_n:
                    row.update(metrics(r["probs"][keep], r["gold"][keep]))
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- paired bootstrap
def paired_deltas(res, models, langs, precs, ref="fp16", B=2000, seed=0):
    """Quantized minus reference, with 95% percentile CIs from a PAIRED bootstrap over questions
    (the same resampled questions are used for both precisions)."""
    rng = np.random.default_rng(seed); rows = []
    for m in models:
        for l in langs:
            if (m, ref, l) not in res:
                continue
            A = res[(m, ref, l)]; g = A["gold"]; n = len(g); idx = rng.integers(0, n, (B, n))
            for p in precs:
                if p == ref or (m, p, l) not in res:
                    continue
                Q = res[(m, p, l)]["probs"]; pt0, pt1 = metrics(A["probs"], g), metrics(Q, g)
                draws = {k: np.empty(B) for k in DELTA_KEYS}
                for b in range(B):
                    ii = idx[b]; a_, q_ = metrics(A["probs"][ii], g[ii]), metrics(Q[ii], g[ii])
                    for k in DELTA_KEYS:
                        draws[k][b] = q_[k] - a_[k]
                row = dict(model=m, lang=l, prec=p, n=n, fp16_acc=pt0["acc"])
                for k in DELTA_KEYS:
                    lo, hi = np.nanpercentile(draws[k], [2.5, 97.5])
                    row.update({f"d_{k}": pt1[k] - pt0[k], f"d_{k}_lo": lo, f"d_{k}_hi": hi})
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- RQ2: delta ECE vs tokens per word
def _ols_tpw(cells, y_key="d"):
    X = [np.ones(len(cells)), np.array([c["tpw"] for c in cells]), np.array([c["fp16_acc"] for c in cells])]
    mods = sorted({c["model"] for c in cells})
    for m in mods[1:]:
        X.append(np.array([float(c["model"] == m) for c in cells]))
    X = np.column_stack(X); y = np.array([c[y_key] for c in cells])
    return np.linalg.lstsq(X, y, rcond=None)[0][1]            # coefficient of TPW


def rq2_regression(res, tpw_df, models, langs, precs_q, ref="fp16", B=1000, seed=0, exclude_below=0.30):
    """delta ECE ~ TPW + FP16 accuracy + model fixed effect, one regression per quantized precision.
    The bootstrap resamples questions inside each (model, language) cell and recomputes everything."""
    rng = np.random.default_rng(seed); rows = []
    tp = tpw_df.set_index(["model", "lang"]).tpw
    for p in precs_q:
        cells = [(m, l) for m in models for l in langs
                 if (m, ref, l) in res and (m, p, l) in res and metrics(res[(m, ref, l)]["probs"], res[(m, ref, l)]["gold"])["acc"] >= exclude_below]
        if len(cells) < 5:
            rows.append(dict(prec=p, n_cells=len(cells), note="too few non-excluded cells")); continue

        def build(ii_map):
            out = []
            for m, l in cells:
                g = res[(m, ref, l)]["gold"]; ii = ii_map[(m, l)] if ii_map else np.arange(len(g))
                a, q = metrics(res[(m, ref, l)]["probs"][ii], g[ii]), metrics(res[(m, p, l)]["probs"][ii], g[ii])
                out.append(dict(model=m, tpw=tp.loc[(m, l)], fp16_acc=a["acc"], d=q["ece_adapt"] - a["ece_adapt"]))
            return out
        pt = build(None); coef = _ols_tpw(pt)
        draws = []
        for _ in range(B):
            ii_map = {(m, l): rng.integers(0, len(res[(m, ref, l)]["gold"]), len(res[(m, ref, l)]["gold"])) for m, l in cells}
            draws.append(_ols_tpw(build(ii_map)))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rho = spearmanr([c["tpw"] for c in pt], [c["d"] for c in pt])[0]
        rows.append(dict(prec=p, n_cells=len(cells), coef_tpw=coef, lo=lo, hi=hi, spearman_tpw_dECE=rho))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- temperature scaling (cross-fitted)
def fit_temperature(probs, gold):
    logits = np.log(np.clip(probs, 1e-12, 1))
    f = lambda t: -np.log(np.clip(softmax(logits / np.exp(t), axis=1)[np.arange(len(gold)), gold], 1e-12, 1)).mean()
    return float(np.exp(minimize_scalar(f, bounds=(-3, 3), method="bounded").x))


def apply_temperature(probs, T):
    return softmax(np.log(np.clip(probs, 1e-12, 1)) / T, axis=1)


def crossfit_ts(probs, gold, seed=0):
    """Two-fold cross-fitting: temperature fitted on one half, applied to the other half (and vice versa)."""
    perm = np.random.default_rng(seed).permutation(len(gold)); a, b = perm[: len(gold) // 2], perm[len(gold) // 2:]
    out = np.empty_like(probs); Ts = []
    for fit, ev in ((a, b), (b, a)):
        T = fit_temperature(probs[fit], gold[fit]); out[ev] = apply_temperature(probs[ev], T); Ts.append(T)
    return out, Ts


def ts_table(res, models, langs, precs, ref="fp16", seed=0):
    """Adds res[...]['probs_ts'] and returns one row per cell plus a summary of the recovered calibration."""
    rows = []
    for m in models:
        for l in langs:
            for p in precs:
                if (m, p, l) not in res:
                    continue
                r = res[(m, p, l)]; r["probs_ts"], Ts = crossfit_ts(r["probs"], r["gold"], seed)
                raw, ts = metrics(r["probs"], r["gold"]), metrics(r["probs_ts"], r["gold"])
                rows.append(dict(model=m, lang=l, prec=p, T_mean=np.mean(Ts), ece_raw=raw["ece_adapt"], ece_ts=ts["ece_adapt"],
                                 nll_raw=raw["nll"], nll_ts=ts["nll"], brier_raw=raw["brier"], brier_ts=ts["brier"]))
    cell = pd.DataFrame(rows); summ = []
    for m in models:
        for p in precs:
            if p == ref:
                continue
            a = cell[(cell.model == m) & (cell.prec == ref)].set_index("lang"); q = cell[(cell.model == m) & (cell.prec == p)].set_index("lang")
            common = a.index.intersection(q.index)
            if len(common) == 0:
                continue
            d_raw = (q.ece_raw - a.ece_raw).loc[common].mean()
            d_ts_vs_fp16raw = (q.ece_ts - a.ece_raw).loc[common].mean()
            d_ts_vs_fp16ts = (q.ece_ts - a.ece_ts).loc[common].mean()
            summ.append(dict(model=m, prec=p, mean_dECE_raw=d_raw, mean_dECE_quantTS_vs_fp16raw=d_ts_vs_fp16raw,
                             mean_dECE_quantTS_vs_fp16TS=d_ts_vs_fp16ts))
    return cell, pd.DataFrame(summ)


# ----------------------------------------------------------------------------- letter-bias diagnostic
def letter_bias(res, models, langs, precs):
    """Share of questions for which each DISPLAYED letter is chosen (all permutations pooled); an unbiased model gives 25%."""
    rows = []
    for m in models:
        for p in precs:
            for l in langs:
                if (m, p, l) not in res:
                    continue
                d = res[(m, p, l)]["disp"]; ch = d.argmax(2).ravel()
                share = np.bincount(ch, minlength=4) / len(ch)
                rows.append(dict(model=m, prec=p, lang=l, **{f"share_{LETTERS[j]}": share[j] for j in range(4)},
                                 max_abs_dev_from_25=np.abs(share - 0.25).max()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- plots
def _plt():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; return plt


COLORS = {"fp16": "#1f77b4", "int8": "#2ca02c", "nf4": "#d62728", "mp10": "#ff7f0e", "mp25": "#9467bd", "mp50": "#8c564b"}


def reliability_grid(res, models, langs, precs, path, bins=6):
    plt = _plt(); fig, axes = plt.subplots(len(models), len(langs), figsize=(3.2 * len(langs), 3.1 * len(models)), sharex=True, sharey=True, squeeze=False)
    for i, m in enumerate(models):
        for j, l in enumerate(langs):
            ax = axes[i][j]; ax.plot([0, 1], [0, 1], "k--", lw=0.7)
            for p in precs:
                if (m, p, l) not in res:
                    continue
                pr = res[(m, p, l)]["probs"]; g = res[(m, p, l)]["gold"]; conf = pr.max(1); cor = (pr.argmax(1) == g).astype(float)
                parts = np.array_split(np.argsort(conf), bins)
                ax.plot([conf[q].mean() for q in parts], [cor[q].mean() for q in parts], "o-", ms=3, color=COLORS.get(p), label=p)
            ax.set_title(f"{m} | {l}", fontsize=8)
    axes[0][0].legend(fontsize=7); fig.supxlabel("confidence (equal-mass bins)"); fig.supylabel("accuracy")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def forest_plot(deltas, path, key="d_ece_adapt"):
    plt = _plt(); d = deltas.copy(); d["label"] = d.model + " | " + d.lang + " | " + d.prec
    d = d.sort_values(["prec", "model", "lang"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(d) + 1.2))
    ax.errorbar(d[key], range(len(d)), xerr=[d[key] - d[key + "_lo"], d[key + "_hi"] - d[key]], fmt="o", ms=3, color="#14213D", ecolor="#999", lw=1)
    ax.axvline(0, color="k", lw=0.8); ax.set_yticks(range(len(d))); ax.set_yticklabels(d.label, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("change in ECE vs FP16 (paired bootstrap 95% CI)"); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def tpw_scatter(deltas, tpw_df, path):
    plt = _plt(); d = deltas.merge(tpw_df, on=["model", "lang"]); fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for (m, p), g in d.groupby(["model", "prec"]):
        ax.scatter(g.tpw, g.d_ece_adapt, label=f"{m} {p}", s=30)
        for _, r in g.iterrows():
            ax.annotate(r.lang[:3], (r.tpw, r.d_ece_adapt), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.7); ax.set_xlabel("tokens per word"); ax.set_ylabel("change in ECE vs FP16"); ax.legend(fontsize=6)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def risk_coverage_grid(res, models, langs, precs, path):
    plt = _plt(); fig, axes = plt.subplots(len(models), len(langs), figsize=(3.0 * len(langs), 2.8 * len(models)), sharey=True, squeeze=False)
    for i, m in enumerate(models):
        for j, l in enumerate(langs):
            ax = axes[i][j]
            for p in precs:
                if (m, p, l) not in res:
                    continue
                pr = res[(m, p, l)]["probs"]; g = res[(m, p, l)]["gold"]; o = np.argsort(-pr.max(1)); err = (pr.argmax(1) != g)[o]
                ax.plot(np.arange(1, len(err) + 1) / len(err), np.cumsum(err) / np.arange(1, len(err) + 1), color=COLORS.get(p), label=p)
            ax.set_title(f"{m} | {l}", fontsize=8)
    axes[0][0].legend(fontsize=7); fig.supxlabel("coverage"); fig.supylabel("risk (error rate)")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
