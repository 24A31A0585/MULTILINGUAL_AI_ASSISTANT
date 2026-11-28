
import os
import time
from pathlib import Path
from huggingface_hub import hf_hub_download

# Increase network timeouts
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "180"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "indictrans2" / "indic-en"

REPO_ID = "ai4bharat/indictrans2-indic-en-dist-200M"

# Only this file is missing.
# special_tokens_map.json is not required here.
REQUIRED_FILES = [
    "tokenization_indictrans.py",
]

MODEL_DIR.mkdir(parents=True, exist_ok=True)

for filename in REQUIRED_FILES:
    print(f"\nDownloading: {filename}")

    success = False

    for attempt in range(1, 7):
        try:
            result = hf_hub_download(
                repo_id=REPO_ID,
                filename=filename,
                local_dir=str(MODEL_DIR),
                etag_timeout=60,
                token=True,
            )

            print(f"SUCCESS: {result}")
            success = True
            break

        except Exception as error:
            print(f"Attempt {attempt}/6 failed: {error}")

            if attempt < 6:
                wait = attempt * 10
                print(f"Retrying in {wait} seconds...")
                time.sleep(wait)

    if not success:
        print(f"\nFAILED: {filename}")
        print("Check your internet/DNS connection and run again.")
        raise SystemExit(1)

print("\nAll required tokenizer files are ready!")
