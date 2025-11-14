# train_contrastive.py
import os
import random
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

script_dir = os.path.dirname(os.path.abspath(__file__))
# ---------------- CONFIG ----------------
MODEL_NAME = "all-MiniLM-L6-v2"
DATA_PATH = os.path.join(script_dir,"data/labeled_responses_clean.csv")
OUTPUT_DIR = os.path.join(script_dir,"models/survey_finetuned_contrastive")
OUTPUT_PATH = os.path.join(script_dir,"data/training_pairs_preview_new.csv")
EPOCHS = 3
BATCH_SIZE = 16
NEGATIVE_RATIO = 2   # how many negative label samples per positive
# ----------------------------------------

# Load dataset
df = pd.read_csv(DATA_PATH)
label_cols = [c for c in df.columns if c.lower() != "response"]
df = df[df["Response"].notna() & (df["Response"].str.strip() != "")]
print(f"[INFO] Loaded {len(df)} responses and {len(label_cols)} labels.")

# Build response ↔ label training pairs
pairs = []

for _, row in tqdm(df.iterrows(), total=len(df), desc="Building pairs"):
    text = str(row["Response"]).strip()

    # Positive label(s)
    positive_labels = [label for label in label_cols if row[label] == 1]
    for label in positive_labels:
        pairs.append(InputExample(texts=[text, label], label=1.0))

        # Add negatives: random other labels
        negative_labels = random.sample(
            [l for l in label_cols if l not in positive_labels],
            k=min(NEGATIVE_RATIO, len(label_cols) - len(positive_labels)),
        )
        for neg in negative_labels:
            pairs.append(InputExample(texts=[text, neg], label=0.0))

random.shuffle(pairs)
print(f"[INFO] Total training pairs: {len(pairs):,}")

# Convert to DataFrame
pairs_df = pd.DataFrame(pairs)
print(f"[INFO] Generated {len(pairs_df):,} total pairs.")

# # Export a sample just to check it out
# pairs_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
# print(f"[SUCCESS] Exported training pairs preview → {OUTPUT_PATH}")

# Optional peek
print(pairs_df.head(10))

# DataLoader
train_dataloader = DataLoader(pairs, shuffle=True, batch_size=BATCH_SIZE)

# Model + loss
model = SentenceTransformer(MODEL_NAME)
loss = losses.CosineSimilarityLoss(model=model)

# Train
print(f"[INFO] Starting training on {len(pairs):,} pairs...")
model.fit(
    train_objectives=[(train_dataloader, loss)],
    epochs=EPOCHS,
    warmup_steps=int(len(train_dataloader) * 0.1),
    output_path=OUTPUT_DIR,
    show_progress_bar=True,
)

print(f"[SUCCESS] Model saved to {OUTPUT_DIR}")
