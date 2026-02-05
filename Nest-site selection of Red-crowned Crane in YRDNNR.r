#!/usr/bin/env Rscript
# ============================================================
# Public, reproducible script (GitHub-ready):
# Red-crowned Crane nest-site selection using landscape metrics
#
# Workflow (single CSV per run):
#   1) Read CSV (no absolute paths)
#   2) Clean/convert predictors to numeric; report missing values
#   3) Full-variable GLM (binomial) -> stepwise selection (AIC)
#   4) Bias-reduced logistic regression (brglm2) for OR + 95% CI
#   5) Performance: AUC, Nagelkerke pseudo-R2, confusion matrices
#   6) 5-fold CV with within-fold stepwise (no leakage)
#   7) LASSO (lambda.min & lambda.1se)
#   8) Plots: ROC, histogram, importance, effect curves, LOESS
#
# NOTE:
#   - This script is "data-agnostic": it contains no personal info.
#   - Do NOT publish raw nest coordinates. This script expects only metrics + nest label.
# ============================================================

suppressWarnings(options(stringsAsFactors = FALSE))

# ----------------------------
# 0) Argument parsing (base R)
# ----------------------------
args <- commandArgs(trailingOnly = TRUE)

get_arg <- function(flag, default = NULL) {
  idx <- which(args == flag)
  if (length(idx) == 0) return(default)
  if (idx == length(args)) return(default)
  args[idx + 1]
}

cfg <- list(
  file      = get_arg("--file",  "data/input.csv"),
  out       = get_arg("--out",   "outputs"),
  id_col    = get_arg("--id",    "LID"),
  y_col     = get_arg("--y",     "nest"),
  scale_tag = get_arg("--scale", "NA"),   # optional label used in output naming (e.g., 600 or 1200)
  seed      = as.integer(get_arg("--seed", "123")),
  k_folds   = as.integer(get_arg("--kfold", "5")),
  thr       = as.numeric(get_arg("--thr", "0.5")),
  cor_cutoff = get_arg("--cor_cutoff", "0.95"),  # set to "NULL" to disable
  na_action  = tolower(get_arg("--na_action", "stop")), # stop | drop
  top_k_plots = as.integer(get_arg("--topk", "6"))
)

if (identical(cfg$cor_cutoff, "NULL")) cfg$cor_cutoff <- NULL
if (!is.null(cfg$cor_cutoff)) cfg$cor_cutoff <- as.numeric(cfg$cor_cutoff)

if (!file.exists(cfg$file)) {
  stop(sprintf("Input CSV not found: %s", cfg$file), call. = FALSE)
}
if (!(cfg$na_action %in% c("stop", "drop"))) {
  stop("--na_action must be 'stop' or 'drop'", call. = FALSE)
}

set.seed(cfg$seed)

# ----------------------------
# 1) Packages (do NOT auto-install in public script)
# ----------------------------
required <- c("dplyr","ggplot2","pROC","pscl","caret","glmnet","brglm2")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  stop(
    paste0("Missing packages: ", paste(missing, collapse = ", "),
           "\nInstall with: install.packages(c(", paste(sprintf('"%s"', missing), collapse = ", "), "))"),
    call. = FALSE
  )
}

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(pROC)
  library(pscl)
  library(caret)
  library(glmnet)
  library(brglm2)
})

# detectseparation is optional (better separation check)
has_detectsep <- requireNamespace("detectseparation", quietly = TRUE)

# ----------------------------
# 2) Helpers
# ----------------------------
stopf <- function(...) stop(sprintf(...), call. = FALSE)

make_run_dir <- function(base_out, scale_tag) {
  ts <- format(Sys.time(), "%Y%m%d_%H%M%S")
  tag <- ifelse(is.na(scale_tag) || scale_tag == "NA", "run", paste0("scale", scale_tag))
  out_dir <- file.path(base_out, paste0(tag, "_", ts))
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  out_dir
}

recode_nest01 <- function(x) {
  if (is.factor(x)) x <- as.character(x)

  if (is.numeric(x) || is.integer(x)) {
    ux <- sort(unique(x[!is.na(x)]))
    if (length(ux) != 2) stopf("Response '%s' must have exactly 2 unique values.", cfg$y_col)
    if (all(ux %in% c(0,1))) return(as.integer(x))
    # map min->0, max->1
    return(as.integer(ifelse(x == max(ux), 1L, 0L)))
  }

  if (is.character(x)) {
    x_trim <- trimws(x)
    # try numeric coercion
    tmp <- suppressWarnings(as.numeric(x_trim))
    if (!all(is.na(tmp))) {
      ux <- sort(unique(tmp[!is.na(tmp)]))
      if (length(ux) != 2) stopf("Response '%s' must have exactly 2 unique values.", cfg$y_col)
      if (all(ux %in% c(0,1))) return(as.integer(tmp))
      return(as.integer(ifelse(tmp == max(ux), 1L, 0L)))
    } else {
      ux <- unique(x_trim[!is.na(x_trim) & x_trim != ""])
      if (length(ux) != 2) stopf("Response '%s' must have exactly 2 classes/levels.", cfg$y_col)
      warning(sprintf("Response '%s' is non-numeric. Mapping '%s'->0 and '%s'->1. Please verify.",
                      cfg$y_col, ux[1], ux[2]))
      return(as.integer(x_trim == ux[2]))
    }
  }

  stopf("Unsupported response type for '%s'.", cfg$y_col)
}

to_num_lenient <- function(x) {
  if (is.numeric(x) || is.integer(x)) return(as.numeric(x))
  if (is.factor(x)) x <- as.character(x)
  x <- trimws(as.character(x))
  # treat common missing tokens as NA
  miss_tokens <- c("", "NA", "N/A", "na", "n/a", "null", "NULL", ".", "-", "--")
  x[x %in% miss_tokens] <- NA
  suppressWarnings(as.numeric(x))
}

write_na_reports <- function(df, out_dir, id_col, y_col) {
  rep_dir <- file.path(out_dir, "NA_reports")
  dir.create(rep_dir, showWarnings = FALSE, recursive = TRUE)

  na_rows <- which(!complete.cases(df))
  if (length(na_rows) == 0) return(invisible(NULL))

  rows_df <- df[na_rows, , drop = FALSE]
  write.csv(rows_df, file.path(rep_dir, "rows_with_missing_values.csv"), row.names = FALSE)

  na_by_col <- data.frame(
    column = names(df),
    na_count = vapply(df, function(z) sum(is.na(z)), numeric(1)),
    stringsAsFactors = FALSE
  ) %>% arrange(desc(na_count))
  write.csv(na_by_col, file.path(rep_dir, "NA_summary_by_column.csv"), row.names = FALSE)

  file.path(rep_dir, "rows_with_missing_values.csv")
}

calc_auc <- function(y01, prob) {
  if (length(unique(y01)) < 2) return(NA_real_)
  roc_obj <- pROC::roc(y01, prob, quiet = TRUE, direction = "<")
  as.numeric(pROC::auc(roc_obj))
}

youden_threshold <- function(y01, prob) {
  if (length(unique(y01)) < 2) return(NA_real_)
  if (length(unique(prob)) < 2) return(NA_real_)
  roc_obj <- tryCatch(pROC::roc(y01, prob, quiet = TRUE, direction = "<"), error=function(e) NULL)
  if (is.null(roc_obj)) return(NA_real_)
  th <- tryCatch(pROC::coords(roc_obj, x="best", best.method="youden", ret="threshold"),
                 error=function(e) NULL)
  if (is.null(th)) return(NA_real_)
  if (is.list(th) && !is.null(th$threshold)) return(as.numeric(th$threshold[1]))
  if (is.matrix(th) || is.data.frame(th)) return(as.numeric(th[1,1]))
  as.numeric(th[1])
}

conf_metrics <- function(y01, prob, thr) {
  pred01 <- ifelse(prob >= thr, 1L, 0L)
  cm <- table(Predicted = pred01, Actual = y01)
  acc <- sum(diag(cm)) / sum(cm)
  list(cm = cm, acc = acc)
}

nagelkerke_r2_safe <- function(glm_model) {
  r <- tryCatch(pscl::pR2(glm_model), error=function(e) NULL)
  if (is.null(r)) return(NA_real_)
  if ("Nagelkerke" %in% names(r)) return(as.numeric(r[["Nagelkerke"]]))
  NA_real_
}

safe_vif_report <- function(glm_model) {
  tx <- attr(terms(glm_model), "term.labels")
  if (length(tx) < 2) return(NULL)
  out <- tryCatch(car::vif(glm_model), error=function(e) NULL)
  if (is.null(out)) return(NULL)
  if (is.matrix(out)) out <- out[,1]
  out
}

drop_aliased_predictors <- function(dat, y = "nest01", preds) {
  keep <- preds
  repeat {
    fml <- as.formula(paste(y, "~", paste(keep, collapse = " + ")))
    m <- glm(fml, data = dat, family = binomial)
    al <- tryCatch(alias(m)$Complete, error=function(e) NULL)
    if (is.null(al) || length(al) == 0) break
    aliased <- rownames(al)
    aliased <- aliased[aliased %in% keep]
    if (length(aliased) == 0) break
    message("Dropping aliased predictors: ", paste(aliased, collapse = ", "))
    keep <- setdiff(keep, aliased)
    if (length(keep) == 0) stopf("All predictors removed due to aliasing.")
  }
  keep
}

is_separated <- function(glm_model) {
  if (has_detectsep) {
    ds <- tryCatch(detectseparation::detect_separation(glm_model), error=function(e) NULL)
    if (!is.null(ds) && isTRUE(ds$separation)) return(TRUE)
  }
  # fallbacks: near-zero deviance or extreme fitted probs
  if (isTRUE(deviance(glm_model) < 1e-6)) return(TRUE)
  p <- tryCatch(fitted(glm_model), error=function(e) NULL)
  if (!is.null(p)) {
    extreme <- mean(p < 1e-6 | p > 1 - 1e-6)
    if (is.finite(extreme) && extreme > 0.8) return(TRUE)
  }
  FALSE
}

fit_bias_reduced <- function(formula, data) {
  glm(formula = formula, data = data, family = binomial("logit"),
      method = "brglmFit", type = "AS_mixed")
}

wald_or_ci <- function(model) {
  b <- coef(model)
  se <- sqrt(diag(vcov(model)))
  z <- 1.96
  l <- b - z * se
  u <- b + z * se
  data.frame(
    term = names(b),
    beta = as.numeric(b),
    SE   = as.numeric(se),
    OR   = exp(as.numeric(b)),
    LCI  = exp(as.numeric(l)),
    UCI  = exp(as.numeric(u)),
    stringsAsFactors = FALSE
  )
}

beautify_theme <- function() {
  theme_minimal(base_size = 12) +
    theme(
      panel.grid.minor = element_blank(),
      plot.title = element_text(face = "bold"),
      axis.title = element_text(face = "bold")
    )
}

# ----------------------------
# 3) Load & clean data
# ----------------------------
out_dir <- make_run_dir(cfg$out, cfg$scale_tag)

df_raw <- read.csv(cfg$file, header = TRUE, stringsAsFactors = FALSE)
if (nrow(df_raw) == 0) stopf("The dataset is empty.")
if (!(cfg$y_col %in% names(df_raw))) stopf("Missing response column: %s", cfg$y_col)

# Keep ID (optional)
id_vec <- if (cfg$id_col %in% names(df_raw)) df_raw[[cfg$id_col]] else NULL

df_raw$nest01 <- recode_nest01(df_raw[[cfg$y_col]])
df_raw$nest_fac <- factor(ifelse(df_raw$nest01 == 1, "Pres", "Abs"),
                          levels = c("Abs","Pres"))

# Predictor candidates
drop_cols <- intersect(c(cfg$id_col, cfg$y_col, "nest01", "nest_fac"), names(df_raw))
pred_cols <- setdiff(names(df_raw), drop_cols)

# Convert predictors to numeric (lenient)
df <- df_raw %>%
  select(nest01, nest_fac, all_of(pred_cols))

for (cc in pred_cols) df[[cc]] <- to_num_lenient(df[[cc]])

# Missing value handling
na_report_path <- write_na_reports(df, out_dir, cfg$id_col, cfg$y_col)
if (!is.null(na_report_path)) {
  msg <- sprintf("NA detected after conversion. Report saved to: %s",
                 normalizePath(na_report_path, winslash = "/", mustWork = FALSE))
  if (cfg$na_action == "stop") stop(msg, call. = FALSE)
  warning(msg)
  df <- df[complete.cases(df), , drop = FALSE]
}

# Basic summary
n_total <- nrow(df)
pres <- sum(df$nest01 == 1)
absn <- sum(df$nest01 == 0)
if (pres == 0 || absn == 0) stopf("Response must contain both 0 and 1 after cleaning.")
sink(file.path(out_dir, "data_summary.txt"))
cat("INPUT FILE: ", cfg$file, "\n", sep="")
cat("SCALE TAG: ", cfg$scale_tag, "\n", sep="")
cat("N (after cleaning): ", n_total, "\n", sep="")
cat("Presences: ", pres, "  Absences: ", absn, "\n", sep="")
cat("Predictor columns: ", paste(pred_cols, collapse = ", "), "\n", sep="")
sink()

# Correlation pruning (near-duplicates)
pred_num <- pred_cols
if (!is.null(cfg$cor_cutoff) && length(pred_num) >= 2) {
  cmat <- suppressWarnings(cor(df[, pred_num, drop = FALSE], use = "pairwise.complete.obs"))
  write.csv(round(cmat, 4), file.path(out_dir, "correlation_matrix.csv"))
  drop_corr <- caret::findCorrelation(cmat, cutoff = cfg$cor_cutoff, names = TRUE, exact = TRUE)
  if (length(drop_corr) > 0) {
    pred_num <- setdiff(pred_num, drop_corr)
    write.csv(data.frame(dropped_by_corr = drop_corr),
              file.path(out_dir, "predictors_dropped_by_corr.csv"), row.names = FALSE)
  } else {
    write.csv(data.frame(dropped_by_corr = character()),
              file.path(out_dir, "predictors_dropped_by_corr.csv"), row.names = FALSE)
  }
}

# Drop aliased predictors (perfect collinearity)
pred_num <- drop_aliased_predictors(df, "nest01", pred_num)
write.csv(data.frame(predictors_used = pred_num),
          file.path(out_dir, "predictors_used.csv"), row.names = FALSE)

# ----------------------------
# 4) Full GLM -> Stepwise -> Bias-reduced final model
# ----------------------------
fml_full <- as.formula(paste("nest01 ~", paste(pred_num, collapse = " + ")))
glm_full <- glm(fml_full, data = df, family = binomial)

sink(file.path(out_dir, "glm_full_summary.txt"))
cat("FULL GLM\n"); print(summary(glm_full))
sink()

# VIF report-only (do NOT delete variables based on VIF)
vifs <- safe_vif_report(glm_full)
if (!is.null(vifs)) {
  write.csv(data.frame(variable = names(vifs), vif = as.numeric(vifs)),
            file.path(out_dir, "vif_report.csv"), row.names = FALSE)
}

glm_step <- step(glm_full, direction = "both", trace = 0)
sel_method <- "AIC"

# If separation/near-perfect fit occurs, fall back to BIC-stepwise
if (is_separated(glm_step)) {
  glm_step <- step(glm_full, direction = "both", trace = 0, k = log(nrow(df)))
  sel_method <- "BIC"
}

terms_final <- attr(terms(glm_step), "term.labels")
if (length(terms_final) == 0) stopf("Stepwise returned intercept-only model.")

sink(file.path(out_dir, "glm_stepwise_summary.txt"))
cat("STEPWISE GLM (", sel_method, ")\n", sep="")
cat("Selected terms: ", paste(terms_final, collapse = ", "), "\n\n", sep="")
print(summary(glm_step))
sink()

fml_final <- as.formula(paste("nest01 ~", paste(terms_final, collapse = " + ")))
m_br <- fit_bias_reduced(fml_final, df)

sink(file.path(out_dir, "final_biasreduced_summary.txt"))
cat("FINAL bias-reduced logistic regression (brglm2)\n")
cat("Selected by ", sel_method, ": ", paste(terms_final, collapse = ", "), "\n\n", sep="")
print(summary(m_br))
sink()

coef_tab <- wald_or_ci(m_br)
write.csv(coef_tab, file.path(out_dir, "final_OR_95CI.csv"), row.names = FALSE)

# Pseudo-R2 computed on standard GLM with same terms (may be NA under separation)
glm_same <- glm(fml_final, data = df, family = binomial)
nk_r2 <- if (is_separated(glm_same)) NA_real_ else nagelkerke_r2_safe(glm_same)

# ----------------------------
# 5) In-sample performance
# ----------------------------
prob <- predict(m_br, type = "response")
auc_in <- calc_auc(df$nest01, prob)
thrY <- youden_threshold(df$nest01, prob)
if (is.na(thrY)) thrY <- cfg$thr

m05 <- conf_metrics(df$nest01, prob, cfg$thr)
mY  <- conf_metrics(df$nest01, prob, thrY)

write.csv(as.data.frame.matrix(m05$cm), file.path(out_dir, "confusion_threshold0.5.csv"))
write.csv(as.data.frame.matrix(mY$cm),  file.path(out_dir, "confusion_youden.csv"))

metrics <- data.frame(
  selection = sel_method,
  n = n_total,
  pres = pres,
  abs = absn,
  selected_terms = paste(terms_final, collapse = ", "),
  AUC_in = auc_in,
  Nagelkerke_R2 = nk_r2,
  YoudenThr = thrY,
  Acc_0.5 = m05$acc,
  Acc_Youden = mY$acc,
  stringsAsFactors = FALSE
)
write.csv(metrics, file.path(out_dir, "metrics_in_sample.csv"), row.names = FALSE)

# ----------------------------
# 6) Variable importance (absolute standardized beta from bias-reduced model)
# ----------------------------
df_std <- df
df_std[, terms_final] <- scale(df_std[, terms_final, drop = FALSE])
m_br_std <- fit_bias_reduced(fml_final, df_std)
b <- coef(m_br_std)
b <- b[names(b) != "(Intercept)"]
imp <- data.frame(
  Variable = names(b),
  StdBeta = as.numeric(b),
  AbsStdBeta = abs(as.numeric(b)),
  stringsAsFactors = FALSE
) %>% arrange(desc(AbsStdBeta))
write.csv(imp, file.path(out_dir, "importance_abs_std_beta.csv"), row.names = FALSE)

# ----------------------------
# 7) 5-fold CV (within-fold stepwise; no leakage)
# ----------------------------
set.seed(cfg$seed)
folds <- caret::createFolds(df$nest01, k = cfg$k_folds, returnTrain = TRUE)

cv_rows <- list()
for (i in seq_along(folds)) {
  tr <- df[folds[[i]], , drop = FALSE]
  te <- df[setdiff(seq_len(nrow(df)), folds[[i]]), , drop = FALSE]

  # Recompute correlation pruning + alias dropping ONLY on training set
  preds_i <- pred_cols
  for (cc in preds_i) tr[[cc]] <- tr[[cc]] # already numeric

  if (!is.null(cfg$cor_cutoff) && length(preds_i) >= 2) {
    cmat_i <- suppressWarnings(cor(tr[, preds_i, drop = FALSE], use = "pairwise.complete.obs"))
    drop_corr_i <- caret::findCorrelation(cmat_i, cutoff = cfg$cor_cutoff, names = TRUE, exact = TRUE)
    if (length(drop_corr_i) > 0) preds_i <- setdiff(preds_i, drop_corr_i)
  }

  preds_i <- drop_aliased_predictors(tr, "nest01", preds_i)
  if (length(preds_i) == 0) next

  fml_full_i <- as.formula(paste("nest01 ~", paste(preds_i, collapse = " + ")))
  m_full_i <- glm(fml_full_i, data = tr, family = binomial)
  m_step_i <- step(m_full_i, direction = "both", trace = 0)
  sel_i <- "AIC"
  if (is_separated(m_step_i)) {
    m_step_i <- step(m_full_i, direction = "both", trace = 0, k = log(nrow(tr)))
    sel_i <- "BIC"
  }

  terms_i <- attr(terms(m_step_i), "term.labels")
  if (length(terms_i) == 0) next

  fml_i <- as.formula(paste("nest01 ~", paste(terms_i, collapse = " + ")))
  m_i <- fit_bias_reduced(fml_i, tr)

  te_prob <- predict(m_i, newdata = te, type = "response")
  te_auc  <- calc_auc(te$nest01, te_prob)
  te_m05  <- conf_metrics(te$nest01, te_prob, cfg$thr)

  cv_rows[[length(cv_rows) + 1]] <- data.frame(
    Fold = i,
    selection = sel_i,
    AUC = te_auc,
    Acc_0.5 = te_m05$acc,
    terms = paste(terms_i, collapse = ", "),
    stringsAsFactors = FALSE
  )
}

cv_df <- if (length(cv_rows) > 0) do.call(rbind, cv_rows) else data.frame()
write.csv(cv_df, file.path(out_dir, "CV_performance.csv"), row.names = FALSE)

# ----------------------------
# 8) LASSO (lambda.min + lambda.1se)
# ----------------------------
X <- model.matrix(as.formula(paste("nest01 ~", paste(pred_num, collapse = " + "))), df)[, -1, drop = FALSE]
y <- df$nest01
set.seed(cfg$seed)
lasso_cv <- cv.glmnet(X, y, family = "binomial", alpha = 1)

lam_min <- lasso_cv$lambda.min
lam_1se <- lasso_cv$lambda.1se

coef_min <- as.matrix(coef(lasso_cv, s = "lambda.min"))
coef_1se <- as.matrix(coef(lasso_cv, s = "lambda.1se"))

sel_min <- setdiff(rownames(coef_min)[as.numeric(coef_min[,1]) != 0], "(Intercept)")
sel_1se <- setdiff(rownames(coef_1se)[as.numeric(coef_1se[,1]) != 0], "(Intercept)")

write.csv(data.frame(lambda_min = lam_min, lambda_1se = lam_1se),
          file.path(out_dir, "lasso_lambdas.csv"), row.names = FALSE)
write.csv(data.frame(term = rownames(coef_min), coef = as.numeric(coef_min[,1])),
          file.path(out_dir, "lasso_coef_lambdaMin.csv"), row.names = FALSE)
write.csv(data.frame(term = rownames(coef_1se), coef = as.numeric(coef_1se[,1])),
          file.path(out_dir, "lasso_coef_lambda1se.csv"), row.names = FALSE)
write.csv(data.frame(selected_lambdaMin = sel_min),
          file.path(out_dir, "lasso_selected_lambdaMin.csv"), row.names = FALSE)
write.csv(data.frame(selected_lambda1se = sel_1se),
          file.path(out_dir, "lasso_selected_lambda1se.csv"), row.names = FALSE)

# ----------------------------
# 9) Plots (saved to out_dir)
# ----------------------------
# ROC curve
roc_obj <- pROC::roc(df$nest01, prob, quiet = TRUE, direction = "<")
p_roc <- ggplot(data.frame(
  fpr = 1 - roc_obj$specificities,
  tpr = roc_obj$sensitivities
), aes(x = fpr, y = tpr)) +
  geom_line(size = 1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  labs(title = sprintf("ROC curve (AUC = %.3f)", auc_in),
       x = "False positive rate", y = "True positive rate") +
  beautify_theme()
ggsave(file.path(out_dir, "plot_ROC.png"), p_roc, width = 6.5, height = 5, dpi = 300)

# Predicted probability histogram
p_hist <- ggplot(data.frame(prob = prob), aes(x = prob)) +
  geom_histogram(bins = 20, alpha = 0.75, color = "black") +
  labs(title = "Predicted nest probability (final model)",
       x = "Predicted probability", y = "Frequency") +
  beautify_theme()
ggsave(file.path(out_dir, "plot_predprob_hist.png"), p_hist, width = 6.5, height = 5, dpi = 300)

# Importance plot
p_imp <- ggplot(imp, aes(x = reorder(Variable, AbsStdBeta), y = AbsStdBeta)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  labs(title = "Variable importance (|standardized beta|)",
       x = "Predictor", y = "|Standardized beta|") +
  beautify_theme()
ggsave(file.path(out_dir, "plot_importance.png"), p_imp, width = 7.2, height = 5.2, dpi = 300)

# Effect curves (logistic smooth)
plot_df <- df %>% mutate(prob = prob)
for (v in terms_final) {
  if (!(v %in% names(plot_df))) next
  p_eff <- ggplot(plot_df, aes(x = .data[[v]], y = nest01)) +
    geom_point(alpha = 0.55, position = position_jitter(height = 0.03, width = 0)) +
    geom_smooth(method = "glm", method.args = list(family = "binomial"), se = TRUE) +
    labs(title = paste0("Effect curve: ", v),
         x = v, y = "Nest presence (0/1)") +
    beautify_theme()
  ggsave(file.path(out_dir, paste0("plot_effect_", v, ".png")),
         p_eff, width = 7.2, height = 5.2, dpi = 300)
}

# LOESS exploratory curves for top-k important variables
top_vars <- head(imp$Variable, cfg$top_k_plots)
for (v in top_vars) {
  if (!(v %in% names(plot_df))) next
  p_lo <- ggplot(plot_df, aes(x = .data[[v]], y = nest01)) +
    geom_point(alpha = 0.45, position = position_jitter(height = 0.03, width = 0)) +
    geom_smooth(method = "loess", se = TRUE) +
    labs(title = paste0("LOESS (exploration): ", v),
         x = v, y = "Nest presence (0/1)") +
    beautify_theme()
  ggsave(file.path(out_dir, paste0("plot_loess_", v, ".png")),
         p_lo, width = 7.2, height = 5.2, dpi = 300)
}

# Session info (safe to publish; contains versions)
sink(file.path(out_dir, "sessionInfo.txt"))
print(sessionInfo())
sink()

# ----------------------------
# 10) Console summary
# ----------------------------
cat("\n==============================\n")
cat("PUBLIC RUN COMPLETED\n")
cat("Output directory: ", normalizePath(out_dir, winslash = "/", mustWork = FALSE), "\n", sep = "")
cat("Selection method: ", sel_method, "\n", sep = "")
cat("Selected terms: ", paste(terms_final, collapse = ", "), "\n", sep = "")
cat(sprintf("AUC(in-sample)=%.4f  NagelkerkeR2=%s  Acc(0.5)=%.4f  Acc(Youden)=%.4f  YoudenThr=%.4f\n",
            auc_in,
            ifelse(is.na(nk_r2), "NA", format(round(nk_r2, 4), nsmall = 4)),
            m05$acc, mY$acc, thrY))
cat("LASSO lambda.min selected: ", paste(sel_min, collapse = ", "), "\n", sep = "")
cat("LASSO lambda.1se selected: ", paste(sel_1se, collapse = ", "), "\n", sep = "")
cat("==============================\n")
