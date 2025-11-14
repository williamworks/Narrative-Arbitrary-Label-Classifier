import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util
from sklearn.metrics import (
    precision_score, recall_score, f1_score, average_precision_score,
    roc_auc_score
)

# ---------------- CONFIG ----------------
script_dir = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(script_dir, "data/2024_labeled_responses_clean.csv")   # Response + multi-hot labels
MODEL_DIR = os.path.join(script_dir, "models/survey_finetuned_contrastive")  # your fine-tuned ST
TEXT_COL = "Response"
THRESH_GRID = np.round(np.linspace(0.20, 0.80, 25), 3)  # global sweep
OUTPUT_DIR = os.path.join(script_dir,"eval_outputs")

# ----------------------------------------

# Load data
df = pd.read_csv(DATA_PATH)
df = df[df[TEXT_COL].notna() & (df[TEXT_COL].astype(str).str.strip() != "")]
non_label_cols = {
    "Response", "ResponseID", "RespondentID", "QuestionID",
    "SurveyID", "Dept", "Role", "DateTime"
}
label_cols = [c for c in df.columns if c not in non_label_cols]
y_true = df[label_cols].fillna(0).astype(int).values

# Load model + embed
model = SentenceTransformer(str(MODEL_DIR))
label_embeddings = model.encode(label_cols, convert_to_tensor=True, show_progress_bar=True)
resp_embeddings  = model.encode(df[TEXT_COL].astype(str).tolist(), convert_to_tensor=True, show_progress_bar=True)

# Cosine scores matrix: shape [n_samples, n_labels]
S = util.cos_sim(resp_embeddings, label_embeddings).cpu().numpy()

# --- Helper metrics ---
def compute_macro_micro(y_true, y_pred):
    micro_p = precision_score(y_true, y_pred, average="micro", zero_division=0)
    micro_r = recall_score(y_true, y_pred, average="micro", zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)

    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    w_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return dict(micro_p=micro_p, micro_r=micro_r, micro_f1=micro_f1,
                macro_p=macro_p, macro_r=macro_r, macro_f1=macro_f1,
                weighted_f1=w_f1)

# --- 1) Global threshold sweep ---
rows = []
for t in THRESH_GRID:
    y_pred = (S >= t).astype(int)
    m = compute_macro_micro(y_true, y_pred)
    rows.append({"threshold": t, **m})
global_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
best_global = global_df.iloc[0].to_dict()

# --- 2) Per-label threshold selection (by F1) ---
per_label = []
for j, label in enumerate(label_cols):
    # For each label, sweep thresholds on that column only
    y_true_j = y_true[:, j]
    scores_j = S[:, j]
    best = {"label": label, "best_threshold": None, "f1": -1, "precision": 0, "recall": 0,
            "auprc": np.nan, "roc_auc": np.nan}

    # AUPRC & ROC-AUC give threshold-free signal (optional, robust for imbalanced labels)
    # Guard: if all 0s or all 1s, AUC metrics are undefined
    if y_true_j.sum() not in (0, len(y_true_j)):
        try:
            best["auprc"] = average_precision_score(y_true_j, scores_j)
        except Exception:
            pass
        try:
            best["roc_auc"] = roc_auc_score(y_true_j, scores_j)
        except Exception:
            pass

    for t in THRESH_GRID:
        y_pred_j = (scores_j >= t).astype(int)
        f1 = f1_score(y_true_j, y_pred_j, zero_division=0)
        if f1 > best["f1"]:
            best.update({
                "best_threshold": float(t),
                "f1": float(f1),
                "precision": float(precision_score(y_true_j, y_pred_j, zero_division=0)),
                "recall": float(recall_score(y_true_j, y_pred_j, zero_division=0)),
            })
    per_label.append(best)

per_label_df = pd.DataFrame(per_label).sort_values("f1", ascending=False)

# Build predictions using per-label thresholds
thr_map = {r["label"]: r["best_threshold"] for _, r in per_label_df.iterrows()}
Y_pred_per_label = np.zeros_like(y_true)
for j, label in enumerate(label_cols):
    t = thr_map[label]
    Y_pred_per_label[:, j] = (S[:, j] >= t).astype(int)
metrics_per_label = compute_macro_micro(y_true, Y_pred_per_label)

# Save artifacts
global_df.to_csv(os.path.join(OUTPUT_DIR, "global_threshold_sweep.csv"), index=False)
per_label_df.to_csv(os.path.join(OUTPUT_DIR, "per_label_thresholds.csv"), index=False)

# Summary printout
print("\n=== Global threshold sweep (top 5 by macro F1) ===")
print(global_df.head(5).to_string(index=False))

print("\n>>> Best global threshold:",
      round(best_global["threshold"], 3),
      " Macro-F1:", round(best_global["macro_f1"], 4),
      " Micro-F1:", round(best_global["micro_f1"], 4),
      " Weighted-F1:", round(best_global["weighted_f1"], 4))

print("\n=== Per-label best thresholds (top 10 by label F1) ===")
print(per_label_df.head(10).to_string(index=False))

print("\n>>> Metrics using per-label thresholds:",
      {k: round(v, 4) for k, v in metrics_per_label.items()})

# Also report metrics using the best global threshold for comparison:
t_star = best_global["threshold"]
Y_pred_global = (S >= t_star).astype(int)
metrics_global = compute_macro_micro(y_true, Y_pred_global)
print("\n>>> Metrics using best global threshold:",
      {k: round(v, 4) for k, v in metrics_global.items()})

# Optionally: write a predictions file for spot-checking
pred_df = pd.DataFrame(S, columns=[f"score::{c}" for c in label_cols])
pred_bin_global = pd.DataFrame(Y_pred_global, columns=[f"pred_global::{c}" for c in label_cols])
pred_bin_pl = pd.DataFrame(Y_pred_per_label, columns=[f"pred_pl::{c}" for c in label_cols])
out = pd.concat([df[[TEXT_COL]].reset_index(drop=True), pred_df, pred_bin_global, pred_bin_pl], axis=1)
out.to_csv(os.path.join(OUTPUT_DIR, "scored_predictions_preview.csv"), index=False, encoding="utf-8-sig")
print(f"\n[Saved] global sweep → {os.path.join(OUTPUT_DIR,'global_threshold_sweep.csv')}")
print(f"[Saved] per-label thresholds → {os.path.join(OUTPUT_DIR,'per_label_thresholds.csv')}")
print(f"[Saved] scored preview → {os.path.join(OUTPUT_DIR,'scored_predictions_preview.csv')}")

# ------------------- EVALUATE IMPROVEMENT -------------------
print("\n=== Evaluation: Global vs. Per-Label Thresholds ===")
print("Global threshold:", round(best_global['threshold'], 3))
print("Global metrics:", {k: round(v, 4) for k, v in metrics_global.items()})
print("Per-label metrics:", {k: round(v, 4) for k, v in metrics_per_label.items()})

# Calculate absolute and percent improvements
improvement = {
    k: metrics_per_label[k] - metrics_global[k]
    for k in metrics_global.keys()
}
improvement_pct = {
    k: (improvement[k] / metrics_global[k] * 100) if metrics_global[k] != 0 else np.nan
    for k in improvement.keys()
}

print("\n=== Macro/Micro F1 Improvements (Per-Label Thresholds vs Global) ===")
for k in ["micro_f1", "macro_f1", "weighted_f1"]:
    print(f"{k}: Δ = {improvement[k]:.4f} ({improvement_pct[k]:.2f}%)")

# Optional: overall accuracy (not usually used for multilabel, but can check)
exact_match_ratio = np.all(Y_pred_per_label == y_true, axis=1).mean()
print(f"\nExact match ratio (all labels correct per row): {exact_match_ratio:.4f}")

# Save comparison summary
summary_df = pd.DataFrame([
    {"metric": k,
     "global": metrics_global[k],
     "per_label": metrics_per_label[k],
     "delta": improvement[k],
     "pct_change": improvement_pct[k]} for k in metrics_global.keys()
])
summary_df.to_csv(os.path.join(OUTPUT_DIR, "threshold_comparison_summary.csv"), index=False)
print(f"[Saved] threshold comparison summary → {os.path.join(OUTPUT_DIR, 'threshold_comparison_summary.csv')}")
# -------------------------------------------------------------

import json
with open(os.path.join(OUTPUT_DIR, "best_thresholds.json"), "w") as f:
    json.dump(thr_map, f, indent=2)

