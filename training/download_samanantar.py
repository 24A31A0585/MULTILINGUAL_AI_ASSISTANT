
from datasets import load_dataset
import pandas as pd
import os

# Find project folder
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_DIR = os.path.join(BASE_DIR, "datasets")
os.makedirs(DATASET_DIR, exist_ok=True)

# Only the required translation languages
LANGUAGES = {
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil"
}

SAMPLE_SIZE = 500

all_records = []

for code, language in LANGUAGES.items():

    print(f"\nDownloading English-{language} data...")

    try:

        dataset = load_dataset(
            "ai4bharat/samanantar",
            name=code,
            split="train",
            streaming=True
        )

        count = 0

        for item in dataset.take(SAMPLE_SIZE):

            english = str(
                item.get("src", "")
            ).strip()

            translation = str(
                item.get("tgt", "")
            ).strip()

            if not english or not translation:
                continue

            all_records.append({
                "language": language,
                "english": english,
                "translation": translation
            })

            count += 1

        print(
            f"Saved {count} translation pairs for {language}"
        )

    except Exception as error:

        print(f"Download failed for {language}: {error}")

# Save translations
if all_records:

    df = pd.DataFrame(all_records)

    output_file = os.path.join(
        DATASET_DIR,
        "translations.csv"
    )

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSamanantar download completed!")
    print("Total translation pairs:", len(df))
    print("Saved at:", output_file)

else:

    print("\nNo translation records downloaded.")
