
import os
import re
from functools import lru_cache

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from IndicTransToolkit.processor import IndicProcessor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models", "indictrans2")

INDIC_EN_PATH = os.path.join(MODEL_DIR, "indic-en")
EN_INDIC_PATH = os.path.join(MODEL_DIR, "en-indic")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LANGUAGE_CODES = {
    "English": "eng_Latn",
    "Telugu": "tel_Telu",
    "Hindi": "hin_Deva",
    "Tamil": "tam_Taml",
    "Kannada": "kan_Knda",
    "Malayalam": "mal_Mlym",
    "Bengali": "ben_Beng",
    "Marathi": "mar_Deva",
}

processor = IndicProcessor(inference=True)

def detect_language(text):
    """Detect supported Indian scripts from Unicode characters."""

    script_ranges = {
        "Telugu": (0x0C00, 0x0C7F),
        "Hindi": (0x0900, 0x097F),
        "Tamil": (0x0B80, 0x0BFF),
        "Kannada": (0x0C80, 0x0CFF),
        "Malayalam": (0x0D00, 0x0D7F),
        "Bengali": (0x0980, 0x09FF),
    }

    counts = {language: 0 for language in script_ranges}

    for character in text:
        code = ord(character)

        for language, (start, end) in script_ranges.items():
            if start <= code <= end:
                counts[language] += 1

    detected = max(counts, key=counts.get)

    if counts[detected] > 0:
        return detected

    # Devanagari is shared by Hindi and Marathi.
    # Auto-detection cannot reliably distinguish these two.
    if any(0x0900 <= ord(char) <= 0x097F for char in text):
        return "Hindi"

    if re.search(r"[A-Za-z]", text):
        return "English"

    return None

@lru_cache(maxsize=2)
def load_model(model_type):
    """Load each local model once and reuse it."""

    if model_type == "indic-en":
        model_path = INDIC_EN_PATH
    elif model_type == "en-indic":
        model_path = EN_INDIC_PATH
    else:
        raise ValueError("Unknown IndicTrans2 model.")

    if not os.path.isdir(model_path):
        raise FileNotFoundError(
            f"IndicTrans2 model folder not found: {model_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model

def run_model(text, source_code, target_code, model_type):
    tokenizer, model = load_model(model_type)

    processed = processor.preprocess_batch(
        [text],
        src_lang=source_code,
        tgt_lang=target_code
    )

    inputs = tokenizer(
        processed,
        truncation=True,
        padding="longest",
        return_tensors="pt",
        return_attention_mask=True
    )

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            use_cache=True,
            num_beams=5,
            max_length=256
        )

    decoded = tokenizer.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )

    result = processor.postprocess_batch(
        decoded,
        lang=target_code
    )

    return result[0] if result else ""

def translate_with_indictrans(text, source_language, target_language):
    """
    Translate supported languages using local IndicTrans2 models.

    Returns None when a language is unsupported, allowing the
    Flask application to use Gemini as a fallback.
    """

    if not text or not text.strip():
        raise ValueError("Please enter text to translate.")

    if source_language == "Auto Detect":
        source_language = detect_language(text)

        if source_language is None:
            raise ValueError(
                "Could not detect the source language. "
                "Please select it manually."
            )

    if source_language not in LANGUAGE_CODES:
        return None

    if target_language not in LANGUAGE_CODES:
        return None

    if source_language == target_language:
        return text

    source_code = LANGUAGE_CODES[source_language]
    target_code = LANGUAGE_CODES[target_language]

    # English to an Indian language
    if source_language == "English":
        return run_model(
            text,
            source_code,
            target_code,
            "en-indic"
        )

    # An Indian language to English
    if target_language == "English":
        return run_model(
            text,
            source_code,
            target_code,
            "indic-en"
        )

    # Indian language to Indian language:
    # Translate through English as an intermediate language.
    english_text = run_model(
        text,
        source_code,
        "eng_Latn",
        "indic-en"
    )

    return run_model(
        english_text,
        "eng_Latn",
        target_code,
        "en-indic"
    )