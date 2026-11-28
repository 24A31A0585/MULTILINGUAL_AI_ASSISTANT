import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_DIR = os.path.join(PROJECT_DIR, "datasets")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

INPUT_FILE = os.path.join(
    DATASET_DIR,
    "combined_questions_answers.csv"
)

def train_retrieval_model():

    if not os.path.exists(INPUT_FILE):
        print("Question-answer dataset not found.")
        print("Run download_indic_rag.py first.")
        return

    print("Loading question-answer dataset...")

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    df = df.dropna(subset=["question", "answer"])

    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()

    df = df[
        (df["question"] != "") &
        (df["answer"] != "")
    ]

    df = df.drop_duplicates(
        subset=["language", "question"]
    )

    if df.empty:
        print("No valid question-answer records found.")
        return

    print("Total records:", len(df))
    print("Preparing retrieval model...")

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=1,
        max_features=200000,
        sublinear_tf=True
    )

    question_matrix = vectorizer.fit_transform(
        df["question"].tolist()
    )

    joblib.dump(
        vectorizer,
        os.path.join(MODEL_DIR, "qa_vectorizer.joblib")
    )

    joblib.dump(
        question_matrix,
        os.path.join(MODEL_DIR, "qa_matrix.joblib")
    )

    joblib.dump(
        df.to_dict(orient="records"),
        os.path.join(MODEL_DIR, "qa_records.joblib")
    )

    print("\nRetrieval model prepared successfully!")
    print("Files saved inside the models folder.")
    print("Indexed questions:", len(df))


if __name__ == "__main__":
    train_retrieval_model()
