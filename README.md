[README.md](https://github.com/user-attachments/files/25087335/README.md)
# Red-crowned Crane nest-site selection (landscape metrics)

This repository provides a **public, reproducible R script** to model nest-site selection using landscape metrics (e.g., FRAGSTATS outputs) under a binary logistic regression framework, with robust evaluation and plotting.

> **Data note (important):** do **not** upload raw nest coordinates or any sensitive spatial layers.  
> The script expects a CSV containing **only** the response label and landscape metrics.

---

## What the script does

Given one CSV file (e.g., 600 m or 1200 m buffer metrics), the script:

1. Reads the CSV and converts predictors to numeric (treats common tokens like `N/A` as missing).
2. Generates missing-value reports and stops by default (no silent row dropping).
3. Fits a full-variable binomial GLM and performs stepwise selection (AIC; falls back to BIC if needed).
4. Refits the final model using **bias-reduced logistic regression** (`brglm2`) and exports **OR + 95% CI**.
5. Evaluates model performance: **AUC**, **Nagelkerke pseudo-R²**, confusion matrices (0.5 and Youden threshold).
6. Runs **5-fold CV** (stepwise is performed within each training fold; no information leakage).
7. Runs **LASSO** (lambda.min and lambda.1se).
8. Saves publication-ready plots (ROC, probability histogram, variable importance, effect curves, LOESS exploration).

---

## Requirements

- R (>= 4.3 recommended)
- Packages: `dplyr`, `ggplot2`, `pROC`, `pscl`, `caret`, `glmnet`, `brglm2`
- Optional (recommended): `detectseparation`

Install packages:

```r
install.packages(c("dplyr","ggplot2","pROC","pscl","caret","glmnet","brglm2","detectseparation"))
