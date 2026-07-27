#!/usr/bin/env python3
"""
Single-folder domain-specific identified Bayesian mixture models for Add Health.

Runs two separate K=3 Bayesian mixture models:
  1) Mental health burden indicators only:
     mh_score_w3, mh_score_w4, mh_score_w5
  2) Physical health burden indicators only:
     phys_health_w3, phys_health_w4, phys_health_w5

Run from inside addhealth_bayes. Expected input in the same folder:
  - preliminary_gmm_classes.csv OR addhealth_analytic_wide_women.csv

All outputs are written directly into the same folder. No subfolders are created.

Model type:
  - fixed K = 3
  - domain-specific Gaussian mixture anchors
  - ordered class-severity constraint
  - lower-bounded class-specific SDs
  - posterior class probabilities saved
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
DRAWS = 4000
TUNE = 2000
CHAINS = 4
CORES = 4
TARGET_ACCEPT = 0.97

HERE = Path.cwd()

DOMAINS = {
    "MH": {
        "label": "mental_health",
        "cols": ["mh_score_w3", "mh_score_w4", "mh_score_w5"],
        "class_labels": ["low_mental_burden", "moderate_mental_burden", "high_mental_burden"]
    },
    "PH": {
        "label": "physical_health",
        "cols": ["phys_health_w3", "phys_health_w4", "phys_health_w5"],
        "class_labels": ["low_physical_burden", "moderate_physical_burden", "high_physical_burden"]
    }
}


def load_data(all_cols):
    if (HERE / "preliminary_gmm_classes.csv").exists():
        df = pd.read_csv(HERE / "preliminary_gmm_classes.csv")
        source = "preliminary_gmm_classes.csv"
    elif (HERE / "addhealth_analytic_wide_women.csv").exists():
        df = pd.read_csv(HERE / "addhealth_analytic_wide_women.csv")
        source = "addhealth_analytic_wide_women.csv"
    else:
        raise FileNotFoundError("Expected preliminary_gmm_classes.csv or addhealth_analytic_wide_women.csv in this folder.")

    missing = [c for c in all_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    keep = [c for c in ["AID"] if c in df.columns] + all_cols
    df = df[keep].drop_duplicates(subset=["AID"]).copy()
    return df, source


def make_domain_anchors(Y):
    # Domain-specific GMM anchors, independent of joint GMM labels.
    gmm = GaussianMixture(n_components=K, covariance_type="full", random_state=SEED, n_init=50)
    labels = gmm.fit_predict(Y)

    tmp = pd.DataFrame(Y, columns=[f"y{j}" for j in range(Y.shape[1])])
    tmp["class"] = labels

    means_raw = tmp.groupby("class").mean()
    sds_raw = tmp.groupby("class").std().clip(lower=0.35)
    props_raw = tmp["class"].value_counts(normalize=True).sort_index()

    severity_raw = means_raw.mean(axis=1)
    ordered = severity_raw.sort_values().index.tolist()

    means = means_raw.loc[ordered].to_numpy(dtype="float64")
    sds = sds_raw.loc[ordered].to_numpy(dtype="float64")
    props = props_raw.loc[ordered].to_numpy(dtype="float64")
    ordered_original_classes = [int(x) for x in ordered]

    return means, sds, props, ordered_original_classes, labels


def fit_domain_bmm(df, domain_key, domain_info, source):
    cols = domain_info["cols"]
    label = domain_info["label"]
    class_labels = domain_info["class_labels"]

    d = df[["AID"] + cols].dropna(subset=cols).copy()
    scaler = StandardScaler()
    Y = scaler.fit_transform(d[cols]).astype("float64")
    n, p = Y.shape

    anchor_means, anchor_sds, anchor_props, ordered_original_classes, raw_labels = make_domain_anchors(Y)

    pd.DataFrame(anchor_means, columns=cols).to_csv(f"{domain_key}_BMM_anchor_means_standardized.csv", index=False)
    pd.DataFrame(anchor_sds, columns=cols).to_csv(f"{domain_key}_BMM_anchor_sds_standardized.csv", index=False)

    metadata = {
        "model": f"{label}_identified_BMM",
        "data_source": source,
        "n": int(n),
        "trajectory_cols": cols,
        "ordered_domain_gmm_classes_low_to_high": ordered_original_classes,
        "anchor_props_low_to_high": anchor_props.tolist(),
        "draws": DRAWS,
        "tune": TUNE,
        "chains": CHAINS,
        "cores": CORES,
        "target_accept": TARGET_ACCEPT,
        "seed": SEED,
        "note": "Domain-specific identified BMM with domain GMM anchors and ordered severity constraint."
    }
    Path(f"{domain_key}_BMM_metadata.json").write_text(json.dumps(metadata, indent=2))

    coords = {"class": class_labels, "feature": cols}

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

        mu = pm.Normal(
            "mu",
            mu=anchor_means,
            sigma=0.30,
            dims=("class", "feature")
        )

        sigma = pm.TruncatedNormal(
            "sigma",
            mu=np.maximum(anchor_sds, 0.45),
            sigma=0.20,
            lower=0.30,
            upper=3.0,
            dims=("class", "feature")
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

    idata.to_netcdf(f"{domain_key}_BMM_idata.nc")

    summary = az.summary(idata, var_names=["class_weights", "severity", "mu", "sigma"], hdi_prob=0.95)
    summary.to_csv(f"{domain_key}_BMM_summary_95CrI.csv")

    key = summary.loc[[idx for idx in summary.index if idx.startswith("class_weights") or idx.startswith("severity")]]
    key.to_csv(f"{domain_key}_BMM_key_diagnostics_95CrI.csv")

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

    class_out = pd.DataFrame({"AID": d["AID"].values})
    for k, cname in enumerate(class_labels):
        class_out[f"post_prob_{cname}"] = probs[:, k]
    class_out[f"{domain_key}_bayes_class_ordered"] = probs.argmax(axis=1) + 1
    class_out.to_csv(f"{domain_key}_BMM_class_probabilities.csv", index=False)

    # Classification diagnostics.
    prob_cols = [f"post_prob_{c}" for c in class_labels]
    class_out["max_post_prob"] = class_out[prob_cols].max(axis=1)
    P = class_out[prob_cols].clip(lower=1e-12).to_numpy()
    class_out["normalized_entropy"] = -(P * np.log(P)).sum(axis=1) / np.log(K)
    class_out["classification_certainty"] = 1 - class_out["normalized_entropy"]

    overall_diag = pd.DataFrame({
        "domain": [label],
        "N": [len(class_out)],
        "mean_max_posterior_probability": [class_out["max_post_prob"].mean()],
        "median_max_posterior_probability": [class_out["max_post_prob"].median()],
        "mean_normalized_entropy": [class_out["normalized_entropy"].mean()],
        "mean_classification_certainty": [class_out["classification_certainty"].mean()],
        "prop_max_prob_ge_0_80": [(class_out["max_post_prob"] >= 0.80).mean()],
        "prop_max_prob_ge_0_90": [(class_out["max_post_prob"] >= 0.90).mean()]
    })
    overall_diag.to_csv(f"{domain_key}_BMM_classification_overall_diagnostics.csv", index=False)

    print(f"DONE: {label} identified BMM")
    print(key)
    print(overall_diag)

    return key, overall_diag


def main():
    all_cols = sorted(set(sum([x["cols"] for x in DOMAINS.values()], [])))
    df, source = load_data(all_cols)

    keys = []
    diags = []
    for domain_key, domain_info in DOMAINS.items():
        key, diag = fit_domain_bmm(df, domain_key, domain_info, source)
        keys.append(key.assign(domain=domain_info["label"]))
        diags.append(diag)

    combined_diag = pd.concat(diags, ignore_index=True)
    combined_diag.to_csv("DOMAIN_BMM_classification_overall_diagnostics.csv", index=False)

    print("DONE: all domain-specific BMMs completed.")
    print(combined_diag)


if __name__ == "__main__":
    main()
