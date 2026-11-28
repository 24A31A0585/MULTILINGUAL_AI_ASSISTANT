
import os
import pandas as pd
from huggingface_hub import hf_hub_download

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_DIR = os.path.join(BASE_DIR, "datasets")
os.makedirs(DATASET_DIR, exist_ok=True)

REPO_ID = "l3cube-pune/IndicQuest-v2"

LANGUAGES = {
    "English.csv": "English",
    "Hindi.csv": "Hindi",
    "Tamil.csv": "Tamil",
    "Telugu.csv": "Telugu"
}

all_records = []

for filename, language in LANGUAGES.items():

    print(f"\nDownloading {language} data...")

    try:
        file_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="dataset"
        )

        df = pd.read_csv(file_path)

        # Standardize column names
        df.columns = df.columns.str.strip().str.lower()

        print("Columns:", list(df.columns))

        for _, row in df.iterrows():

            question = str(row["question"]).strip()
            answer = str(row["answer"]).strip()
            category = str(row["domain"]).strip()

            if not question or not answer:
                continue

            all_records.append({
                "language": language,
                "category": category,
                "question": question,
                "answer": answer,
                "context": ""
            })

        print(
            f"Successfully loaded {language}: {len(df)} records"
        )

    except Exception as error:
        print(f"Error downloading {language}: {error}")

if all_records:

    result = pd.DataFrame(all_records)

    output_file = os.path.join(
        DATASET_DIR,
        "indicquest_qa.csv"
    )

    result.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDownload completed successfully!")
    print("Total valid records:", len(result))
    print("Saved file:", output_file)

else:
    print("\nNo records downloaded.")



