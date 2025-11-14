# train_finetune.py
import os
import pandas as pd
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer, InputExample, losses, evaluation
from torch.utils.data import DataLoader, random_split
from sklearn.model_selection import train_test_split
from pathlib import Path
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
# ------------- CONFIG -------------
MODEL_NAME = "all-MiniLM-L6-v2"
DATA_PATH =  os.path.join(script_dir, "labeled_responses_clean.csv")
OUTPUT_DIR = os.path.join(script_dir, "models/survey_finetuned")
EPOCHS = 4
BATCH_SIZE = 16
LR = 2e-5  # learning rate
VALIDATION_SPLIT = 0.1  # 10% validation
# ---------------------------------

# Load data
cols = pd.read_csv(DATA_PATH, nrows=0).columns
df = pd.read_csv(DATA_PATH, usecols=cols[7:])
label_cols = [c for c in df.columns if c.lower() != "response"]

# Check GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device: {device}")

# Convert to InputExamples
examples = []
for _, row in tqdm(df.iterrows(), total=len(df)):
    text = str(row["Response"])
    labels = row[label_cols].astype(float).values.tolist()  # ← list of floats, not tensor
    examples.append(InputExample(texts=[text], label=labels))

# Split train/test
train_size = int(len(examples) * (1 - VALIDATION_SPLIT))
val_size = len(examples) - train_size
train_examples, val_examples = random_split(examples, [train_size, val_size])

# Create dataloaders
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=BATCH_SIZE)
val_dataloader = DataLoader(val_examples, shuffle=False, batch_size=BATCH_SIZE)

# Load model
model = SentenceTransformer(MODEL_NAME, device=device)

# Define loss: Multiple label classification → BCE (binary cross entropy)
class MultiLabelBCEWithLogitsLoss(nn.Module):
    def __init__(self, model, num_labels):
        super().__init__()
        self.model = model
        self.classifier = nn.Linear(model.get_sentence_embedding_dimension(), num_labels)
        self.loss_fct = nn.BCEWithLogitsLoss()

    def forward(self, sentence_features, labels):
        embeddings = self.model(sentence_features[0])["sentence_embedding"]
        logits = self.classifier(embeddings)
        return self.loss_fct(logits, labels)

num_labels = len(label_cols)
loss = MultiLabelBCEWithLogitsLoss(model, num_labels)

# Optional: WeightedLoss if you have imbalanced classes
# loss = losses.CosineSimilarityLoss(model)

# Define evaluator (optional for progress tracking)
# dev_sentences = [ex.texts[0] for ex in val_examples]
# dev_labels = [ex.label for ex in val_examples]
# evaluator = evaluation.EmbeddingSimilarityEvaluator(dev_sentences, dev_sentences, [1]*len(dev_sentences))

# Train
print(f"[INFO] Starting training on {len(train_examples)} samples...")
model.fit(
    train_objectives=[(train_dataloader, loss)],
#    evaluator=evaluator,
    epochs=EPOCHS,
    warmup_steps=int(len(train_dataloader) * 0.1),
    output_path=str(OUTPUT_DIR),
    optimizer_params={"lr": LR},
    show_progress_bar=True
)

print(f"[SUCCESS] Model saved to {OUTPUT_DIR}")
