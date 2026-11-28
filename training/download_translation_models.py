
from pathlib import Path
from huggingface_hub import snapshot_download

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "indictrans2"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

models = {
    "en-indic": "ai4bharat/indictrans2-en-indic-dist-200M",
    "indic-en": "ai4bharat/indictrans2-indic-en-dist-200M",
}

for name, repo_id in models.items():
    destination = MODEL_DIR / name

    print(f"\nDownloading {repo_id}...")

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(destination),
    )

    print(f"Saved successfully: {destination}")

print("\nAll translation models downloaded!")
