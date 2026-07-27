#!/usr/bin/env python3
"""
Single-folder identified Bayesian 3-class mixture model for Add Health trajectories.

Run this from inside the addhealth_bayes folder. The script expects one of:
  1) preliminary_gmm_classes.csv, or
  2) addhealth_analytic_wide_women.csv

All outputs are written directly into the same folder. No subfolders are created.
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
        raise FileNotFoundError(
            "Expected preliminary_gmm_classes.csv or addhealth_analytic_wide_women.csv in this folder."
        )

    missing_cols = [c for c in TRAJECTORY_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required trajectory columns: {missing_cols}")

    keep_cols = [c for c in ["AID", "gmm_class"] if c in df.columns] + TRAJECTORY_COLS
    df = df[keep_cols].dropna(subset=TRAJECTORY_COLS).copy()

    return df, source


def add_or_recreate_gmm_classes(df, Y):
    if "gmm_class" in df.columns and df["gmm_class"].notna().all():
        gmm_class = df["gmm_class"].astype(int).to_numpy()
        return gmm_class, "existing_gmm_class"

    gmm = GaussianMixture(n_components=K, covariance_type="full", random_state=SEED, n_init=30)
    labels = gmm.fit_predict(Y) + 1
    return labels, "recreated_gmm_3class"


def main():
    df, source = load_data()

    scaler = StandardScaler()
    Y = scaler.fit_transform(df[TRAJECTORY_COLS]).astype("float64")
    n, p = Y.shape

    gmm_class, gmm_source = add_or_recreate_gmm_classes(df, Y)
    df["gmm_class"] = gmm_class

    ydf = pd.DataFrame(Y, columns=TRAJECTORY_COLS)
    ydf["gmm_class"] = df["gmm_class"].astype(int).values

    # GMM anchors on standardized outcome scale.
    anchor_means_raw = ydf.groupby("gmm_class")[TRAJECTORY_COLS].mean()
    anchor_sds_raw = ydf.groupby("gmm_class")[TRAJECTORY_COLS].std().clip(lower=0.35)
    anchor_props_raw = ydf["gmm_class"].value_counts(normalize=True).sort_index()

    # Order classes from lowest to highest overall burden.
    severity_raw = anchor_means_raw.mean(axis=1)
    ordered_classes = severity_raw.sort_values().index.tolist()

    anchor_means = anchor_means_raw.loc[ordered_classes].to_numpy(dtype="float64")
    anchor_sds = anchor_sds_raw.loc[ordered_classes].to_numpy(dtype="float64")
    anchor_props = anchor_props_raw.loc[ordered_classes].to_numpy(dtype="float64")

    pd.DataFrame(anchor_means, columns=TRAJECTORY_COLS).to_csv("BMM_anchor_means_standardized.csv", index=False)
    pd.DataFrame(anchor_sds, columns=TRAJECTORY_COLS).to_csv("BMM_anchor_sds_standardized.csv", index=False)

    metadata = {
        "data_source": source,
        "gmm_source": gmm_source,
        "n": int(n),
        "trajectory_cols": TRAJECTORY_COLS,
        "ordered_gmm_classes_low_to_high": [int(x) for x in ordered_classes],
        "anchor_props_low_to_high": anchor_props.tolist(),
        "draws": DRAWS,
        "tune": TUNE,
        "chains": CHAINS,
        "cores": CORES,
        "target_accept": TARGET_ACCEPT,
        "seed": SEED,
        "note": "Class order in Bayesian model: 1=low/resilient, 2=moderate/worsening, 3=high/chronic."
    }
    Path("BMM_metadata.json").write_text(json.dumps(metadata, indent=2))

    coords = {
        "class": ["low_resilient", "moderate_worsening", "high_chronic"],
        "feature": TRAJECTORY_COLS
    }

    # Initial values keep chains near the identified solution.
    initvals = []
    for _ in range(CHAINS):
        initvals.append({
            "class_weights": anchor_props,
            "mu": anchor_means,
            "sigma": np.maximum(anchor_sds, 0.35)
        })

    with pm.Model(coords=coords) as model:
        class_weights = pm.Dirichlet(
            "class_weights",
            a=np.maximum(anchor_props * 40, 1.5),
            dims="class"
        )

        # Anchored means reduce label switching but still allow data movement.
        mu = pm.Normal(
            "mu",
            mu=anchor_means,
            sigma=0.30,
            dims=("class", "feature")
        )

        # Lower bound prevents component variance collapse.
        sigma = pm.TruncatedNormal(
            "sigma",
            mu=np.maximum(anchor_sds, 0.45),
            sigma=0.20,
            lower=0.30,
            upper=3.0,
            dims=("class", "feature")
        )

        severity = pm.Deterministic("severity", mu.mean(axis=1), dims="class")

        # Hard ordering to prevent label switching.
        pm.Potential(
            "ordered_severity_constraint",
            pt.switch(pt.all(pt.diff(severity) > 0), 0.0, -1e9)
        )

        Y_obs = pt.as_tensor_variable(Y)

        # N x K x P log-density.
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

    idata.to_netcdf("BMM_identified_idata.nc")

    summary = az.summary(idata, var_names=["class_weights", "severity", "mu", "sigma"])
    summary.to_csv("BMM_identified_summary.csv")

    # Practical posterior classification using posterior mean parameters.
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

    class_out = pd.DataFrame()
    if "AID" in df.columns:
        class_out["AID"] = df["AID"].values
    class_out["gmm_class_original"] = df["gmm_class"].values
    class_out["post_prob_low_resilient"] = probs[:, 0]
    class_out["post_prob_moderate_worsening"] = probs[:, 1]
    class_out["post_prob_high_chronic"] = probs[:, 2]
    class_out["bayes_class_ordered"] = probs.argmax(axis=1) + 1
    class_out.to_csv("BMM_identified_class_probabilities.csv", index=False)

    diag = summary.loc[[idx for idx in summary.index if idx.startswith("class_weights") or idx.startswith("severity")]]
    diag.to_csv("BMM_key_diagnostics.csv")

    print("DONE: identified Bayesian mixture model completed.")
    print("Main outputs:")
    print("  BMM_identified_summary.csv")
    print("  BMM_identified_idata.nc")
    print("  BMM_identified_class_probabilities.csv")
    print("  BMM_metadata.json")
    print(diag)


if __name__ == "__main__":
    main()
