
import os
import pandas as pd

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_DIR = os.path.join(BASE_DIR, "datasets")

indic_file = os.path.join(
    DATASET_DIR, "questions_answers.csv"
)

quest_file = os.path.join(
    DATASET_DIR, "indicquest_qa.csv"
)

output_file = os.path.join(
    DATASET_DIR, "combined_questions_answers.csv"
)

print("Loading existing Indic-Rag-Suite data...")

df1 = pd.read_csv(indic_file, encoding="utf-8-sig")

print("Loading IndicQuest data...")

df2 = pd.read_csv(quest_file, encoding="utf-8-sig")

# Make sure both datasets have compatible columns
if "category" not in df1.columns:
    df1["category"] = "General"

if "context" not in df1.columns:
    df1["context"] = ""

if "category" not in df2.columns:
    df2["category"] = "General"

if "context" not in df2.columns:
    df2["context"] = ""

columns = [
    "language",
    "category",
    "question",
    "answer",
    "context"
]

df1 = df1[columns]
df2 = df2[columns]

# Combine both datasets
combined = pd.concat(
    [df1, df2],
    ignore_index=True
)

# Remove empty questions and answers
combined = combined.dropna(
    subset=["language", "question", "answer"]
)

for column in columns:
    combined[column] = (
        combined[column].fillna("").astype(str).str.strip()
    )

combined = combined[
    (combined["question"] != "") &
    (combined["answer"] != "")
]

# Remove duplicate questions within each language
combined = combined.drop_duplicates(
    subset=["language", "question"]
)

# Save combined dataset
combined.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\nDataset combination completed!")
print("Total records:", len(combined))

print("\nRecords by language:")
print(combined.groupby("language").size())

print("\nSaved at:", output_file)
