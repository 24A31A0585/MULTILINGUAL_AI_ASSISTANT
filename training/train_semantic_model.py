
import os
import joblib
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_FILE = os.path.join(
    BASE_DIR,
    "datasets",
    "combined_questions_answers.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading multilingual embedding model...")

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

print("Loading question-answer dataset...")

df = pd.read_csv(DATASET_FILE, encoding="utf-8-sig")

df = df.dropna(subset=["question", "answer"])
df["question"] = df["question"].astype(str).str.strip()
df["answer"] = df["answer"].astype(str).str.strip()

df = df[
    (df["question"] != "") &
    (df["answer"] != "")
]

print("Total records:", len(df))

print("Generating semantic embeddings...")

embeddings = model.encode(
    df["question"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

print("Saving semantic model data...")

np.save(
    os.path.join(MODEL_DIR, "qa_embeddings.npy"),
    embeddings
)

joblib.dump(
    df.to_dict(orient="records"),
    os.path.join(MODEL_DIR, "semantic_records.joblib")
)

print("\nSemantic model preparation completed!")
print("Indexed questions:", len(df))
