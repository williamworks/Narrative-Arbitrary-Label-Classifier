import os
import json
from sentence_transformers import SentenceTransformer, util
import torch
import pandas as pd
from pathlib import Path

# ---------------- CONFIG ----------------
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
INPUT_DIR = Path(os.path.join(script_dir, "data"))
OUTPUT_DIR = Path(os.path.join(script_dir, "output"))
MODEL_DIR = Path(os.path.join(project_root, "training/models/survey_finetuned_contrastive"))
THRESHOLD_FILE = Path(os.path.join(project_root, "training/eval_outputs", "best_thresholds.json"))
DEFAULT_THRESHOLD = 0.55
for folder in [INPUT_DIR, OUTPUT_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)
# ----------------------------------------

# ----- LOAD THRESHOLDS -----
if THRESHOLD_FILE.exists():
    try:
        with open(THRESHOLD_FILE, "r", encoding="utf-8") as f:
            best_thresholds = json.load(f)
        print(f"[INFO] Loaded per-label thresholds from {THRESHOLD_FILE}")
    except Exception as e:
        print(f"[WARN] Failed to load thresholds: {e}")
        best_thresholds = {}
else:
    print(f"[WARN] Threshold file not found. Using global default {DEFAULT_THRESHOLD}")
    best_thresholds = {}

# ----- LOAD DATASET -----
csv_path = max(INPUT_DIR.glob("employee_survey_*.csv"), key=lambda p: p.stat().st_mtime)
print(f"[INFO] Using input file: {csv_path}")
df = pd.read_csv(csv_path)

# ----- LABELS -----
labels = [
    "I love working here and my job is great",
    "Communication is poor",
    "Communication is good",
    "I approve of the agency's direction overall or upper leadership is good",
    "I don't approve of the agency's direction overall or upper leadership is innadequate",
    "I don't trust my peers or leadership",
    "I don't feel supported",
    "I feel like my work is not recognized",
    "My enviornment feels segmented by cliques",
    "I am bothered by workplace gossip",
    "Nepotisim or favoritisim is a problem",
    "Overall poor workplace culture",
    "My environment is generally unprofessional",
    "My feedback is ignored",
    "I expereince conflict with other departments",
    "Working from home has eroded teamwork",
    "I like my supervisor",
    "I do not like my supervisor",
    "Diversity efforts are welcome or needed",
    "Diversity, equity, and inclusion efforts have interfered with quality of work",
    "We aren't hiring the right people for the job",
    "We need more or better training",
    "We need to have more team-building or social events",
    "I am satisfied with my pay or benefits",
    "We need better pay or benefits",
    "Not much opportunity for growth or upwards mobility",
    "Turnover interferes with productivity",
    "My workload is too much and I am stressed",
    "I've had poor interactions with clients",
    "I don't feel safe at work or the facilities are substandard",
    "I have IT related issues",
    "There aren't enough placement resources",
    "We need to better serve underserved communities",
    "We need a company vehicle"
]

# ----- LOAD MODEL -----
model = SentenceTransformer(str(MODEL_DIR))
print(f"[INFO] Loaded model from {MODEL_DIR}")

# ----- EMBEDDINGS -----
label_embeddings = model.encode(labels, convert_to_tensor=True, show_progress_bar=True)
response_embeddings = model.encode(df["Response"].astype(str).tolist(), convert_to_tensor=True, show_progress_bar=True)

# Compute cosine similarity
cosine_scores = util.cos_sim(response_embeddings, label_embeddings)

# ----- APPLY THRESHOLDS -----
for i, label in enumerate(labels):
    threshold = float(best_thresholds.get(label, DEFAULT_THRESHOLD))
    df[label] = (cosine_scores[:, i] >= threshold).int().cpu().numpy()

# Optional: top label by cosine similarity
df["top_label"] = [labels[torch.argmax(row).item()] for row in cosine_scores]

# ----- EXPORT -----
OUTPUT_DIR.mkdir(exist_ok=True)
out_path = OUTPUT_DIR / f"classified_responses_{csv_path.stem}.csv"
df.to_csv(out_path, index=False, encoding="utf-8-sig")

print(f"[SUCCESS] Exported labeled dataset to {out_path}")
print(f"[INFO] Used default threshold {DEFAULT_THRESHOLD} where missing ({len(labels) - len(best_thresholds)} labels).")
