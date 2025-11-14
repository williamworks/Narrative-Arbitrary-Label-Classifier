from sentence_transformers import SentenceTransformer
import pandas as pd
import torch
from pathlib import Path

INPUT_DIR = Path("Inference/data")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# ---- Load data ----
csv_path = max(INPUT_DIR.glob("employee_survey_*.csv"), key=lambda p: p.stat().st_mtime)
print(f"[INFO] Using input file: {csv_path}")
df = pd.read_csv(csv_path)

# ---- Labels (in same order as during training) ----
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

# ---- Load fine-tuned model ----
model = SentenceTransformer("training/models/survey_finetuned")

# ---- Predict probabilities ----
# Returns a NumPy array [n_samples, n_labels] if the head is Softmax or Sigmoid
probs = model.predict(df["Response"].tolist())

# ---- Convert to DataFrame ----
probs_df = pd.DataFrame(probs, columns=labels)

# Apply threshold for 1/0 assignment
threshold = 0.5
binary_df = (probs_df >= threshold).astype(int)

# Attach predictions to main DataFrame
df = pd.concat([df, binary_df], axis=1)

# Optional: include top label
df["top_label"] = probs_df.idxmax(axis=1)

# ---- Export ----
out_path = OUTPUT_DIR / f"classified_responses_{csv_path.stem}.csv"
df.to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"[SUCCESS] Exported labeled dataset to {out_path}")
