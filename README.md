# Bayesian Recovery Trajectories Following Forced Sexual Experience: Analysis Code

This repository contains the analysis code used to produce the results reported in:

> *Bayesian Recovery Trajectories Following Forced Sexual Experience: Healthcare Access and Social Support Among Women in Add Health* (manuscript under review)

The study uses data from the National Longitudinal Study of Adolescent to Adult Health (Add Health) to identify joint mental and physical health recovery trajectory classes among women with forced sexual experience, using identified Bayesian mixture modeling, and to test healthcare access and social connectedness as correlates of trajectory membership.

## What is (and is not) in this repository

**Included:** all analysis code — data construction, class enumeration, Bayesian mixture models, class-membership models, sensitivity analyses, and figure/table generation.

**Not included:** the underlying Add Health data files. Add Health is a restricted/public-use dataset distributed under a data use agreement by the Carolina Population Center at UNC Chapel Hill. Redistributing the raw data files is not permitted under that agreement. To run this code, you must obtain your own copy of the relevant Add Health waves directly:

- **Data access:** <https://addhealth.cpc.unc.edu>

Once you have the data, place your constructed analytic extract (see `notebooks/01_full_analysis_notebook.ipynb`, first few cells, for the expected variable names and construction logic) in the same folder as the scripts below.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── notebooks/
│   └── 01_full_analysis_notebook.ipynb    # full analysis: data checks, descriptives,
│                                           # GMM enumeration, frequentist comparison models,
│                                           # figures/tables, exposure audits, sensitivity analyses
├── scripts/
│   ├── bmm_identified_singlefolder.py            # primary identified Bayesian mixture model (3-class)
│   ├── wbmm_weakly_identified_singlefolder.py     # weakly identified robustness specification
│   ├── ubmm_unconstrained_singlefolder.py         # unconstrained specification + post-hoc relabeling
│   ├── domain_bmm_identified_singlefolder.py      # domain-specific (mental- / physical-health-only) BMMs
│   ├── bmm_k4_k5_sensitivity_singlefolder.py      # 4-class / 5-class sensitivity check
│   └── prior_sensitivity_class_membership.py      # prior-sensitivity check for the class-membership model
└── slurm/
    └── submit_bmm_k45_sensitivity.slurm    # example SLURM array job (K=4, K=5) for an HPC cluster
```

## How the pieces fit together

1. **Data construction and preliminary analysis** (`notebooks/01_full_analysis_notebook.ipynb`): builds the analytic sample from raw Add Health extracts, constructs the six joint trajectory indicators, runs the preliminary Gaussian mixture class enumeration (K = 2–5), produces descriptive tables/figures, and runs the frequentist comparison models and most of the sensitivity analyses (exposure-definition, domain-specific, survey-weighted, moderation, pathway).
2. **Primary Bayesian mixture model** (`scripts/bmm_identified_singlefolder.py`): the identified 3-class model reported as the primary specification.
3. **Robustness specifications** (`scripts/wbmm_weakly_identified_singlefolder.py`, `scripts/ubmm_unconstrained_singlefolder.py`): same trajectory data, different prior/identification strategy, used to confirm the 3-class structure isn't an artifact of the primary model's priors.
4. **Domain-specific models** (`scripts/domain_bmm_identified_singlefolder.py`): mental-health-only and physical-health-only versions of the same model, used for the cross-domain overlap sensitivity check.
5. **Class-count sensitivity** (`scripts/bmm_k4_k5_sensitivity_singlefolder.py`): re-runs the identified model at K = 4 and K = 5 to test whether more classes are actually better-supported (they are not — see the manuscript's Sensitivity Analyses section).
6. **Prior sensitivity** (`scripts/prior_sensitivity_class_membership.py`): re-runs the fully adjusted class-membership model under three different prior widths to confirm the reported odds ratios aren't prior-dependent.

## Running the Bayesian scripts

Each `*_singlefolder.py` script is self-contained: put it in the same folder as your constructed analytic CSV(s), `cd` into that folder, and run it directly:

```bash
python bmm_identified_singlefolder.py
```

The 4-/5-class sensitivity check and the domain-specific models are the most compute-intensive (four MCMC chains, thousands of draws each). For these, the included SLURM template (`slurm/submit_bmm_k45_sensitivity.slurm`) is a starting point for running on a shared HPC cluster — adjust the module/conda-activation lines for your own cluster, and note the comment in that file about an arviz cache-directory race condition that can affect concurrent array-job tasks.

## Software environment

The original analysis was run with **Python 3.11** and **PyMC 5.28.5**. See `requirements.txt` for a full pinned list.

**A practical note on `arviz` versions:** the exact keyword arguments and column names returned by `arviz.summary()` (e.g., `hdi_prob` vs. `ci_prob`, and `hdi_3%`/`hdi_97%` vs. `hdi95_lb`/`hdi95_ub`-style column names) changed between arviz releases used during this project's development. If you hit a `TypeError` or `KeyError` around `az.summary(...)` calls, check your installed `arviz` version against the pinned one in `requirements.txt` first — this was the most common source of friction when moving this code between environments.

## Citation

If you use this code, please cite the manuscript (citation details to be added upon publication).

## License

Code is released under the MIT License (see `LICENSE`). This license applies to the analysis code only, not to any data.
