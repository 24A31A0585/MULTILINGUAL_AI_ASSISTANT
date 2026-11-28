from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

models = [
    "models/indictrans2/en-indic",
    "models/indictrans2/indic-en"
]

for path in models:
    print("\nTesting:", path)

    tokenizer = AutoTokenizer.from_pretrained(
        path,
        trust_remote_code=True,
        local_files_only=True
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        path,
        trust_remote_code=True,
        local_files_only=True
    )

    print("Tokenizer loaded successfully!")
    print("Model loaded successfully!")

print("\nBoth models tested!")