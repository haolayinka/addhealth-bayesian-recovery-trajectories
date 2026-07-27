#!/usr/bin/env python3
"""
Prior sensitivity check for the fully adjusted Bayesian class-membership
model (Class 2, high chronic burden, vs. Class 3, low-burden/resilient).

Re-estimates the model three times, varying only the prior standard
deviation on the logistic coefficients (N(0,1^2), N(0,2^2) [primary],
N(0,5^2)), with all predictors standardized for direct comparability
across the three runs. Confirms that the primary findings are not an
artifact of the chosen prior.

Run this from inside the addhealth_bayes folder (same convention as the
other *_singlefolder.py scripts). Expects:
  - addhealth_analytic_wide_women.csv
  - BMM_identified_class_probabilities.csv
Both in the same folder. Outputs are written directly into that folder.
"""

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az

wide = pd.read_csv("addhealth_analytic_wide_women.csv")
wide = wide.sort_values("AID").drop_duplicates("AID", keep="first").copy()

cp = pd.read_csv("BMM_identified_class_probabilities.csv")
class_df = cp[["AID","bayes_class_ordered"]].drop_duplicates("AID").copy()
class_df["gmm_class"] = class_df["bayes_class_ordered"].map({1:3, 2:1, 3:2})
class_df = class_df[["AID","gmm_class"]]

predictors = ["any_forced_sex","age_w3","hispanic_w3","h3od4a","h3od4b","h3od4c","h3od4d",
              "hcare_access_index_w3","hcare_access_index_w4","close_friends_w4"]

model_df = class_df.merge(wide[["AID"]+predictors], on="AID", how="left").dropna(
    subset=["gmm_class"]+predictors).copy()
print("Model 4 sample:", model_df.shape, flush=True)

def bayesian_binary_logit(df, target_class, ref_class, predictors, prior_sd, draws=2000, tune=2000, chains=4, cores=4, seed=123):
    d = df[df["gmm_class"].isin([target_class, ref_class])].copy()
    y = (d["gmm_class"] == target_class).astype(int).values
    X = d[predictors].values.astype(float)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    with pm.Model() as m:
        intercept = pm.Normal("intercept", 0, prior_sd)
        beta = pm.Normal("beta", 0, prior_sd, shape=X.shape[1])
        logits = intercept + pm.math.dot(X, beta)
        pm.Bernoulli("y", logit_p=logits, observed=y)
        idata = pm.sample(draws=draws, tune=tune, chains=chains, cores=cores,
                           target_accept=0.9, random_seed=seed, progressbar=False)
    summ = az.summary(idata, var_names=["beta"], round_to="none", ci_prob=0.95, ci_kind="hdi")
    or_df = pd.DataFrame({
        "predictor": predictors,
        "OR_median": np.exp(summ["mean"].values),
        "CI_lower": np.exp(summ["hdi95_lb"].values),
        "CI_upper": np.exp(summ["hdi95_ub"].values),
        "rhat": summ["r_hat"].values
    })
    return or_df

results = {}
for prior_sd, label in [(1.0,"narrow_N01"), (2.0,"primary_N02"), (5.0,"wide_N05")]:
    print(f"\n=== Prior SD={prior_sd} ({label}) ===", flush=True)
    or_c2 = bayesian_binary_logit(model_df, target_class=2, ref_class=3, predictors=predictors, prior_sd=prior_sd)
    print(or_c2, flush=True)
    results[label] = or_c2

for label, df in results.items():
    df.to_csv(f"prior_sensitivity_{label}_class2_vs_class3.csv", index=False)

print("\nDONE", flush=True)
