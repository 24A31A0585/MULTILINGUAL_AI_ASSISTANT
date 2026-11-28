
from datasets import load_dataset
import pandas as pd
import os

# Find the main project folder
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_DIR = os.path.join(BASE_DIR, "datasets")
os.makedirs(DATASET_DIR, exist_ok=True)

# Download only these four languages
LANGUAGES = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil"
}

# Number of examples per language
SAMPLE_SIZE = 500

all_records = []

for code, language in LANGUAGES.items():

    print(f"\nDownloading {language} dataset...")

    try:

        dataset = load_dataset(
            "ai4bharat/Indic-Rag-Suite",
            name=code,
            split="train",
            streaming=True
        )

        count = 0

        for item in dataset.take(SAMPLE_SIZE):

            question = str(
                item.get("question", "")
            ).strip()

            answer = str(
                item.get("answer", "")
            ).strip()

            context = str(
                item.get("paragraph", "")
            ).strip()

            if not question or not answer:
                continue

            all_records.append({
                "language": language,
                "question": question,
                "answer": answer,
                "context": context
            })

            count += 1

        print(f"Saved {count} examples for {language}")

    except Exception as error:

        print(f"Download failed for {language}: {error}")

# Save downloaded data
if all_records:

    df = pd.DataFrame(all_records)

    output_file = os.path.join(
        DATASET_DIR,
        "questions_answers.csv"
    )

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nIndic-Rag-Suite download completed!")
    print("Total records:", len(df))
    print("Saved at:", output_file)

else:

    print("\nNo records downloaded. Check the error messages.")
