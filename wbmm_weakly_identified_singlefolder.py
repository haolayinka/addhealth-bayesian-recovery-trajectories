#!/usr/bin/env python3
"""
Single-folder weakly identified Bayesian 3-class mixture model for Add Health trajectories.

Run from inside addhealth_bayes. Expected input in the same folder:
  - preliminary_gmm_classes.csv OR addhealth_analytic_wide_women.csv

Outputs are written directly into the same folder. No subfolders are created.

Model type:
  - Bayesian mixture model
  - fixed K = 3
  - weak class-severity ordering constraint
  - weakly informed class means from empirical quantiles, not GMM anchors
  - post hoc class probabilities saved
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
from sklearn.mixture import GaussianMixture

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


def main():
    df, source = load_data()
    scaler = StandardScaler()
    Y = scaler.fit_transform(df[TRAJECTORY_COLS]).astype("float64")
    n, p = Y.shape

    severity_index = Y.mean(axis=1)
    q25, q50, q75 = np.quantile(severity_index, [0.25, 0.50, 0.75])

    # Weak empirical initial class allocation by severity tertiles, used only for init/prior centers.
    init_class = np.where(severity_index <= q25, 0, np.where(severity_index >= q75, 2, 1))
    init_means = []
    init_sds = []
    for k in range(K):
        subset = Y[init_class == k]
        init_means.append(subset.mean(axis=0))
        init_sds.append(np.clip(subset.std(axis=0), 0.50, 2.50))
    init_means = np.vstack(init_means)
    init_sds = np.vstack(init_sds)

    # Mild centers only. This is much weaker than the identified GMM-anchored BMM.
    severity_centers = np.array([-0.45, 0.00, 0.45])
    mu_prior = np.tile(severity_centers[:, None], (1, p))

    metadata = {
        "model": "weakly_identified_BMM",
        "data_source": source,
        "n": int(n),
        "trajectory_cols": TRAJECTORY_COLS,
        "draws": DRAWS,
        "tune": TUNE,
        "chains": CHAINS,
        "cores": CORES,
        "target_accept": TARGET_ACCEPT,
        "seed": SEED,
        "note": "Weakly identified: broad priors plus ordered severity constraint; no GMM-informed priors."
    }
    Path("WBMM_metadata.json").write_text(json.dumps(metadata, indent=2))

    coords = {
        "class": ["low_resilient", "moderate_worsening", "high_chronic"],
        "feature": TRAJECTORY_COLS
    }

    initvals = []
    for _ in range(CHAINS):
        initvals.append({
            "class_weights": np.array([1/3, 1/3, 1/3]),
            "mu": init_means,
            "sigma": init_sds
        })

    with pm.Model(coords=coords) as model:
        class_weights = pm.Dirichlet("class_weights", a=np.ones(K), dims="class")

        # Broad priors with only weak severity-centered information.
        mu = pm.Normal("mu", mu=mu_prior, sigma=1.25, dims=("class", "feature"))

        # Lower bounded to avoid degenerate components.
        sigma = pm.TruncatedNormal(
            "sigma",
            mu=1.0,
            sigma=0.75,
            lower=0.30,
            upper=4.0,
            dims=("class", "feature")
        )

        severity = pm.Deterministic("severity", mu.mean(axis=1), dims="class")

        # Weak identification: ordering only, no GMM anchor.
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

    idata.to_netcdf("WBMM_idata.nc")
    summary = az.summary(idata, var_names=["class_weights", "severity", "mu", "sigma"], hdi_prob=0.95)
    summary.to_csv("WBMM_summary_95CrI.csv")

    key = summary.loc[[idx for idx in summary.index if idx.startswith("class_weights") or idx.startswith("severity")]]
    key.to_csv("WBMM_key_diagnostics_95CrI.csv")

    print("DONE: weakly identified Bayesian mixture model completed.")
    print(key)


if __name__ == "__main__":
    main()
