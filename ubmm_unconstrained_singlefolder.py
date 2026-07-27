#!/usr/bin/env python3
"""
Single-folder unconstrained Bayesian 3-class mixture model for Add Health trajectories.

Run from inside addhealth_bayes. Expected input in the same folder:
  - preliminary_gmm_classes.csv OR addhealth_analytic_wide_women.csv

Outputs are written directly into the same folder. No subfolders are created.

Model type:
  - fixed K = 3 Bayesian mixture model
  - symmetric Dirichlet class weights
  - broad priors on class means and SDs
  - no ordering constraint during sampling
  - post-hoc relabeling by posterior severity for summaries

Important: This model is intentionally less identified and may show label switching.
The post-hoc relabeled summaries are saved separately.
"""

from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import pytensor.tensor as pt
from sklearn.preprocessing import StandardScaler

SEED = 123
K = 3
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
        raise FileNotFoundError("Expected preliminary_gmm_classes.csv or addhealth_analytic_wide_women.csv in this folder.")

    missing = [c for c in TRAJECTORY_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing trajectory columns: {missing}")

    keep = [c for c in ["AID", "gmm_class"] if c in df.columns] + TRAJECTORY_COLS
    df = df[keep].dropna(subset=TRAJECTORY_COLS).copy()
    return df, source


def quantile_initial_values(Y):
    severity = Y.mean(axis=1)
    q1, q2 = np.quantile(severity, [1/3, 2/3])
    init_class = np.where(severity <= q1, 0, np.where(severity <= q2, 1, 2))
    mu_init = []
    sigma_init = []
    weights_init = []
    for k in range(K):
        subset = Y[init_class == k]
        mu_init.append(subset.mean(axis=0))
        sigma_init.append(np.clip(subset.std(axis=0), 0.50, 2.50))
        weights_init.append(len(subset) / len(Y))
    return np.vstack(mu_init), np.vstack(sigma_init), np.array(weights_init)


def summarize_relabelled(idata, var_name, labels):
    """Summarize post-hoc relabeled posterior array with shape draws x K."""
    rows = []
    for k, label in enumerate(labels):
        vals = var_name[:, k]
        rows.append({
            "parameter": label,
            "mean": np.mean(vals),
            "sd": np.std(vals),
            "q2.5": np.quantile(vals, 0.025),
            "q50": np.quantile(vals, 0.50),
            "q97.5": np.quantile(vals, 0.975)
        })
    return pd.DataFrame(rows)


def main():
    df, source = load_data()
    scaler = StandardScaler()
    Y = scaler.fit_transform(df[TRAJECTORY_COLS]).astype("float64")
    n, p = Y.shape

    mu_init, sigma_init, weights_init = quantile_initial_values(Y)

    metadata = {
        "model": "unconstrained_BMM_with_posthoc_relabeling",
        "data_source": source,
        "n": int(n),
        "trajectory_cols": TRAJECTORY_COLS,
        "draws": DRAWS,
        "tune": TUNE,
        "chains": CHAINS,
        "cores": CORES,
        "target_accept": TARGET_ACCEPT,
        "seed": SEED,
        "note": "Unconstrained during sampling; posterior draws relabeled post hoc by class severity."
    }
    Path("UBMM_metadata.json").write_text(json.dumps(metadata, indent=2))

    coords = {"class": ["class_1", "class_2", "class_3"], "feature": TRAJECTORY_COLS}

    initvals = []
    for _ in range(CHAINS):
        initvals.append({
            "class_weights": weights_init,
            "mu": mu_init,
            "sigma": sigma_init
        })

    with pm.Model(coords=coords) as model:
        class_weights = pm.Dirichlet("class_weights", a=np.ones(K), dims="class")
        mu = pm.Normal("mu", mu=0.0, sigma=2.0, dims=("class", "feature"))
        sigma = pm.TruncatedNormal("sigma", mu=1.0, sigma=0.75, lower=0.30, upper=4.0, dims=("class", "feature"))
        severity = pm.Deterministic("severity", mu.mean(axis=1), dims="class")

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
            draws=DRAWS,
            tune=TUNE,
            chains=CHAINS,
            cores=CORES,
            target_accept=TARGET_ACCEPT,
            random_seed=SEED,
            init="adapt_diag",
            initvals=initvals,
            progressbar=True,
            return_inferencedata=True
        )

    idata.to_netcdf("UBMM_idata.nc")

    raw_summary = az.summary(idata, var_names=["class_weights", "severity", "mu", "sigma"], hdi_prob=0.95)
    raw_summary.to_csv("UBMM_raw_summary_95CrI.csv")

    # Post-hoc relabel each posterior draw by severity: low, moderate, high.
    post = idata.posterior
    weights = post["class_weights"].stack(sample=("chain", "draw")).transpose("sample", "class").values
    severity = post["severity"].stack(sample=("chain", "draw")).transpose("sample", "class").values
    mu = post["mu"].stack(sample=("chain", "draw")).transpose("sample", "class", "feature").values
    sigma = post["sigma"].stack(sample=("chain", "draw")).transpose("sample", "class", "feature").values

    S = weights.shape[0]
    weights_rel = np.zeros_like(weights)
    severity_rel = np.zeros_like(severity)
    mu_rel = np.zeros_like(mu)
    sigma_rel = np.zeros_like(sigma)

    for s in range(S):
        order = np.argsort(severity[s, :])
        weights_rel[s, :] = weights[s, order]
        severity_rel[s, :] = severity[s, order]
        mu_rel[s, :, :] = mu[s, order, :]
        sigma_rel[s, :, :] = sigma[s, order, :]

    labels = ["low_resilient", "moderate_worsening", "high_chronic"]
    pd.DataFrame({
        "parameter": [f"class_weights[{x}]" for x in labels],
        "mean": weights_rel.mean(axis=0),
        "sd": weights_rel.std(axis=0),
        "q2.5": np.quantile(weights_rel, 0.025, axis=0),
        "q50": np.quantile(weights_rel, 0.50, axis=0),
        "q97.5": np.quantile(weights_rel, 0.975, axis=0)
    }).to_csv("UBMM_relabelled_class_weights_95CrI.csv", index=False)

    pd.DataFrame({
        "parameter": [f"severity[{x}]" for x in labels],
        "mean": severity_rel.mean(axis=0),
        "sd": severity_rel.std(axis=0),
        "q2.5": np.quantile(severity_rel, 0.025, axis=0),
        "q50": np.quantile(severity_rel, 0.50, axis=0),
        "q97.5": np.quantile(severity_rel, 0.975, axis=0)
    }).to_csv("UBMM_relabelled_severity_95CrI.csv", index=False)

    # Save relabeled mu and sigma summaries.
    long_rows = []
    for k, label in enumerate(labels):
        for j, feat in enumerate(TRAJECTORY_COLS):
            vals = mu_rel[:, k, j]
            long_rows.append({
                "parameter": f"mu[{label}, {feat}]",
                "mean": np.mean(vals),
                "sd": np.std(vals),
                "q2.5": np.quantile(vals, 0.025),
                "q50": np.quantile(vals, 0.50),
                "q97.5": np.quantile(vals, 0.975)
            })
    pd.DataFrame(long_rows).to_csv("UBMM_relabelled_mu_95CrI.csv", index=False)

    long_rows = []
    for k, label in enumerate(labels):
        for j, feat in enumerate(TRAJECTORY_COLS):
            vals = sigma_rel[:, k, j]
            long_rows.append({
                "parameter": f"sigma[{label}, {feat}]",
                "mean": np.mean(vals),
                "sd": np.std(vals),
                "q2.5": np.quantile(vals, 0.025),
                "q50": np.quantile(vals, 0.50),
                "q97.5": np.quantile(vals, 0.975)
            })
    pd.DataFrame(long_rows).to_csv("UBMM_relabelled_sigma_95CrI.csv", index=False)

    key = pd.concat([
        pd.read_csv("UBMM_relabelled_class_weights_95CrI.csv"),
        pd.read_csv("UBMM_relabelled_severity_95CrI.csv")
    ], ignore_index=True)
    key.to_csv("UBMM_key_relabelled_95CrI.csv", index=False)

    print("DONE: unconstrained Bayesian mixture model completed.")
    print("Raw summary saved to UBMM_raw_summary_95CrI.csv")
    print("Post-hoc relabeled key summary saved to UBMM_key_relabelled_95CrI.csv")
    print(key)


if __name__ == "__main__":
    main()
