#!/usr/bin/env python3
"""
K=4 and K=5 identified Bayesian mixture sensitivity models for the Add Health
joint trajectory analysis.

Purpose
-------
The preliminary Gaussian mixture (GMM) class-enumeration stage showed BIC/AIC
still decreasing at K=4 and K=5, even though the 3-class solution was chosen
for the primary analysis on substantive/interpretability grounds (balanced
class sizes, no degenerate tiny class, clean severity ordering). This script
re-estimates the *identified Bayesian mixture model* (same specification as
bmm_identified_singlefolder.py: GMM-informed anchors, ordered-severity
constraint, lower-bounded class SDs) at K=4 and K=5, so the manuscript can
report a direct sensitivity comparison rather than relying on the GMM-stage
AIC/BIC alone.

This mirrors bmm_identified_singlefolder.py's model specification exactly
(same priors, same anchoring logic, same hard ordering constraint) --
only K changes.

Run this from inside the addhealth_bayes folder (same convention as the other
*_singlefolder.py scripts). Expects one of:
  1) preliminary_gmm_classes.csv, or
  2) addhealth_analytic_wide_women.csv
All outputs are written directly into the same folder. No subfolders.

Usage:
    python bmm_k4_k5_sensitivity_singlefolder.py            # runs K=4 and K=5
    python bmm_k4_k5_sensitivity_singlefolder.py --k 4       # runs K=4 only
    python bmm_k4_k5_sensitivity_singlefolder.py --k 5       # runs K=5 only
"""

from pathlib import Path
import argparse
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import pytensor.tensor as pt

from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

SEED = 123
DRAWS = 2000
TUNE = 2000
CHAINS = 4
CORES = 4
TARGET_ACCEPT = 0.97

TRAJECTORY_COLS = [
    "mh_score_w3", "mh_score_w4", "mh_score_w5",
    "phys_health_w3", "phys_health_w4", "phys_health_w5"
]

HERE = Path.cwd()


def load_data():
    if (HERE / "preliminary_gmm_classes.csv").exists():
        df = pd.read_csv(HERE / "preliminary_gmm_classes.csv")
        source = "preliminary_gmm_classes.csv"
    elif (HERE / "addhealth_analytic_wide_women.csv").exists():
        df = pd.read_csv(HERE / "addhealth_analytic_wide_women.csv")
        source = "addhealth_analytic_wide_women.csv"
    else:
        raise FileNotFoundError(
            "Expected preliminary_gmm_classes.csv or addhealth_analytic_wide_women.csv in this folder."
        )

    missing_cols = [c for c in TRAJECTORY_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required trajectory columns: {missing_cols}")

    df = df.dropna(subset=TRAJECTORY_COLS).copy()
    return df, source


def run_for_k(K, Y, n):
    # Fresh GMM class enumeration at this K (same approach as the preliminary
    # staging step, and the same approach add_or_recreate_gmm_classes() falls
    # back to in bmm_identified_singlefolder.py when no pre-existing class
    # labels are found for this K).
    gmm = GaussianMixture(n_components=K, covariance_type="full", random_state=SEED, n_init=30)
    labels = gmm.fit_predict(Y) + 1
    bic = gmm.bic(Y)
    aic = gmm.aic(Y)

    ydf = pd.DataFrame(Y, columns=TRAJECTORY_COLS)
    ydf["gmm_class"] = labels

    anchor_means_raw = ydf.groupby("gmm_class")[TRAJECTORY_COLS].mean()
    anchor_sds_raw = ydf.groupby("gmm_class")[TRAJECTORY_COLS].std().clip(lower=0.35)
    anchor_props_raw = ydf["gmm_class"].value_counts(normalize=True).sort_index()

    severity_raw = anchor_means_raw.mean(axis=1)
    ordered_classes = severity_raw.sort_values().index.tolist()

    anchor_means = anchor_means_raw.loc[ordered_classes].to_numpy(dtype="float64")
    anchor_sds = anchor_sds_raw.loc[ordered_classes].to_numpy(dtype="float64")
    anchor_props = anchor_props_raw.loc[ordered_classes].to_numpy(dtype="float64")

    class_names = [f"class_{i+1}" for i in range(K)]
    coords = {"class": class_names, "feature": TRAJECTORY_COLS}

    initvals = []
    for _ in range(CHAINS):
        initvals.append({
            "class_weights": anchor_props,
            "mu": anchor_means,
            "sigma": np.maximum(anchor_sds, 0.35)
        })

    with pm.Model(coords=coords) as model:
        class_weights = pm.Dirichlet(
            "class_weights", a=np.maximum(anchor_props * 40, 1.5), dims="class"
        )
        mu = pm.Normal("mu", mu=anchor_means, sigma=0.30, dims=("class", "feature"))
        sigma = pm.TruncatedNormal(
            "sigma", mu=np.maximum(anchor_sds, 0.45), sigma=0.20,
            lower=0.30, upper=3.0, dims=("class", "feature")
        )
        severity = pm.Deterministic("severity", mu.mean(axis=1), dims="class")
        pm.Potential(
            "ordered_severity_constraint",
            pt.switch(pt.all(pt.diff(severity) > 0), 0.0, -1e9)
        )

        Y_obs = pt.as_tensor_variable(Y)
        logp_matrix = pm.logp(
            pm.Normal.dist(mu=mu[None, :, :], sigma=sigma[None, :, :]),
            Y_obs[:, None, :]
        )
        logp_class = logp_matrix.sum(axis=2)
        weighted_logp = pt.log(class_weights)[None, :] + logp_class
        log_lik_i = pm.math.logsumexp(weighted_logp, axis=1)
        pm.Potential("mixture_likelihood", log_lik_i.sum())

        idata = pm.sample(
            draws=DRAWS, tune=TUNE, chains=CHAINS, cores=CORES,
            target_accept=TARGET_ACCEPT, random_seed=SEED,
            init="adapt_diag", initvals=initvals,
            progressbar=True, return_inferencedata=True
        )

    idata.to_netcdf(f"BMM_identified_K{K}_idata.nc")

    summary = az.summary(idata, var_names=["class_weights", "severity", "mu", "sigma"])
    summary.to_csv(f"BMM_identified_K{K}_summary.csv")

    key_diag = summary.loc[[idx for idx in summary.index
                             if idx.startswith("class_weights") or idx.startswith("severity")]]
    key_diag.to_csv(f"BMM_identified_K{K}_key_diagnostics.csv")

    # Posterior-mean hard classification (mirrors main script's approach)
    post = idata.posterior
    mu_hat = post["mu"].mean(dim=("chain", "draw")).values
    sigma_hat = post["sigma"].mean(dim=("chain", "draw")).values
    w_hat = post["class_weights"].mean(dim=("chain", "draw")).values

    logp = []
    for k in range(K):
        lp_features = -0.5 * np.log(2 * np.pi * sigma_hat[k] ** 2) - 0.5 * ((Y - mu_hat[k]) / sigma_hat[k]) ** 2
        lp = np.log(w_hat[k]) + lp_features.sum(axis=1)
        logp.append(lp)
    logp = np.vstack(logp).T
    logp_max = logp.max(axis=1, keepdims=True)
    probs = np.exp(logp - logp_max)
    probs = probs / probs.sum(axis=1, keepdims=True)

    hard_class = probs.argmax(axis=1) + 1
    max_prob = probs.max(axis=1)
    class_out = pd.DataFrame({
        "bayes_class_ordered": hard_class,
        "max_posterior_probability": max_prob
    })
    class_out.to_csv(f"BMM_identified_K{K}_class_probabilities.csv", index=False)

    empirical_sizes = pd.Series(hard_class).value_counts().sort_index()
    min_class_prop = float((empirical_sizes / n).min())

    sev_post = post["severity"].mean(dim=("chain", "draw")).values
    sev_sorted = np.sort(sev_post)
    min_gap = float(np.min(np.diff(sev_sorted))) if K > 1 else float("nan")

    result = {
        "K": K,
        "gmm_BIC": float(bic),
        "gmm_AIC": float(aic),
        "n": int(n),
        "gmm_class_size_proportions": [round(float(x), 4) for x in anchor_props],
        "empirical_posterior_class_sizes": empirical_sizes.tolist(),
        "min_empirical_class_proportion": min_class_prop,
        "mean_max_posterior_probability": float(max_prob.mean()),
        "median_max_posterior_probability": float(np.median(max_prob)),
        "min_severity_gap_between_adjacent_classes": min_gap,
        "rhat_max": float(summary["r_hat"].max()),
        "ess_bulk_min": float(summary["ess_bulk"].min()),
        "n_divergences": int(idata.sample_stats["diverging"].sum().item())
                           if "diverging" in idata.sample_stats else None,
    }

    metadata = {
        "K": K,
        "n": int(n),
        "trajectory_cols": TRAJECTORY_COLS,
        "ordered_gmm_classes_low_to_high": [int(x) for x in ordered_classes],
        "gmm_class_size_proportions_low_to_high": anchor_props.tolist(),
        "draws": DRAWS, "tune": TUNE, "chains": CHAINS, "cores": CORES,
        "target_accept": TARGET_ACCEPT, "seed": SEED,
    }
    Path(f"BMM_identified_K{K}_metadata.json").write_text(json.dumps(metadata, indent=2))

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, choices=[4, 5], default=None,
                         help="Run a single K (4 or 5). Omit to run both.")
    args = parser.parse_args()

    df, source = load_data()
    scaler = StandardScaler()
    Y = scaler.fit_transform(df[TRAJECTORY_COLS]).astype("float64")
    n = Y.shape[0]

    print(f"Loaded {n} rows from {source}")

    k_list = [args.k] if args.k else [4, 5]
    results = []
    for K in k_list:
        print(f"\n=== Running identified BMM sensitivity: K={K} ===", flush=True)
        res = run_for_k(K, Y, n)
        print(json.dumps(res, indent=2))
        results.append(res)

    out_path = "BMM_k4_k5_sensitivity_summary.csv" if args.k is None else f"BMM_k{args.k}_sensitivity_summary.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"\nDONE. Wrote {out_path}")
    print("Per-K outputs: BMM_identified_K{K}_summary.csv, _key_diagnostics.csv, "
          "_class_probabilities.csv, _metadata.json, _idata.nc")


if __name__ == "__main__":
    main()
