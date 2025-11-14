from transformers import AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained(
    "answerdotai/ModernBERT-base",
    num_labels = <number_of_your_labels>,
    problem_type = "multi_label_classification"  # if your labels are not mutually exclusive
)
tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
