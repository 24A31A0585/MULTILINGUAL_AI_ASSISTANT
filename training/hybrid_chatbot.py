
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# -------------------------------------------------
# PROJECT SETTINGS
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

load_dotenv(BASE_DIR / ".env")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

SIMILARITY_THRESHOLD = 0.50
TOP_K = 3

# -------------------------------------------------
# LOAD DATASET AND SEMANTIC MODEL
# -------------------------------------------------

print("Loading chatbot resources...")

records_file = MODEL_DIR / "semantic_records.joblib"
embeddings_file = MODEL_DIR / "qa_embeddings.npy"

if not records_file.exists() or not embeddings_file.exists():
    raise FileNotFoundError(
        "Semantic model files are missing from the models folder."
    )

records = joblib.load(records_file)

if hasattr(records, "to_dict"):
    records = records.to_dict(orient="records")

embeddings = np.load(embeddings_file)

if len(records) != len(embeddings):
    raise ValueError(
        "Dataset records and embeddings do not have matching lengths."
    )

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Chatbot resources loaded successfully!")


# -------------------------------------------------
# LANGUAGE PROCESSING
# -------------------------------------------------

LANGUAGES = {
    "1": "English",
    "2": "Telugu",
    "3": "Hindi",
    "4": "Tamil"
}


def get_language_name(language):
    language = str(language).strip().lower()

    for name in LANGUAGES.values():
        if language == name.lower():
            return name

    return "English"



# -------------------------------------------------
# DATASET RETRIEVAL
# -------------------------------------------------

def search_dataset(question, language="English"):

    language = get_language_name(language)

    # Find records belonging to the selected language first
    matching_indices = []

    for index, record in enumerate(records):

        record_language = str(
            record.get("language", "")
        ).strip().lower()

        if record_language == language.lower():
            matching_indices.append(index)

    if not matching_indices:
        print("\nNo records found for this language.")
        return []

    # Convert the question into an embedding
    query_embedding = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    # Calculate similarity only against the selected language
    language_embeddings = embeddings[matching_indices]

    scores = np.dot(
        language_embeddings,
        query_embedding
    )

    # Sort results by similarity
    ranked_results = []

    for position, score in enumerate(scores):

        original_index = matching_indices[position]

        ranked_results.append({
            "score": float(score),
            "record": records[original_index]
        })

    ranked_results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # Confidence checks
    best_score = ranked_results[0]["score"]

    second_score = (
        ranked_results[1]["score"]
        if len(ranked_results) > 1
        else 0.0
    )

    similarity_gap = best_score - second_score

    print("\nDataset search results:")

    for item in ranked_results[:TOP_K]:
        print(
            f"Similarity: {item['score']:.3f} | "
            f"Question: {item['record'].get('question', '')}"
        )

    # Reject low-confidence matches
    if best_score < 0.60:
        print("\nNo sufficiently relevant dataset match found.")
        return []

    # Reject ambiguous matches
    if similarity_gap < 0.02:
        print("\nDataset results are too similar to distinguish reliably.")
        return []

    print("\nRelevant dataset match accepted.")

    return ranked_results[:TOP_K]



# -------------------------------------------------
# DETECT QUESTION LANGUAGE
# -------------------------------------------------

def detect_question_language(question):

    for character in question:

        code = ord(character)

        # Telugu
        if 0x0C00 <= code <= 0x0C7F:
            return "Telugu"

        # Hindi
        if 0x0900 <= code <= 0x097F:
            return "Hindi"

        # Tamil
        if 0x0B80 <= code <= 0x0BFF:
            return "Tamil"

    return "English"


# -------------------------------------------------
# PREPARE AI PROMPT
# -------------------------------------------------

def create_prompt(question, language, results):

    # Detect the language of the question
    detected_language = detect_question_language(question)

    # Use detected language when available
    response_language = detected_language or language

    language_names = {
        "English": "English",
        "Telugu": "Telugu",
        "Hindi": "Hindi",
        "Tamil": "Tamil"
    }

    response_language = language_names.get(
        response_language,
        language
    )

    if results:

        evidence = ""

        for number, item in enumerate(results, start=1):

            record = item["record"]

            evidence += f"""
SOURCE {number}

Question: {record.get('question', '')}

Answer: {record.get('answer', '')}

Additional context: {record.get('context', '')}

Similarity: {item['score']:.3f}
"""

        instructions = f"""
You are an accurate multilingual AI assistant.

IMPORTANT LANGUAGE RULE:
The user's question is written in {response_language}.
You MUST answer entirely in {response_language}.

Do not switch to English unless the user asks for English.

IMPORTANT ANSWERING RULES:

1. Understand the user's question carefully.
2. Use dataset evidence only when it directly answers
   the user's question.
3. Never combine unrelated dataset information.
4. Never invent dataset facts.
5. If the dataset evidence is unrelated, ignore it.
6. If the dataset does not contain the answer, use
   your general knowledge.
7. Give a clear, natural, grammatically correct answer.
8. Avoid meaningless or invented words.
9. Keep the answer easy for a student to understand.

DATASET EVIDENCE:
{evidence}

USER QUESTION:
{question}

Provide your final answer in {response_language}.
"""

    else:

        instructions = f"""
You are an intelligent multilingual AI assistant.

The user's question is in {response_language}.

Answer entirely in {response_language}.

IMPORTANT RULES:

1. Understand the question before answering.
2. Give a correct and useful explanation.
3. Use simple, natural language.
4. For educational questions, explain the concept
   clearly with a simple example when useful.
5. Do not invent facts.
6. Do not produce meaningless words.
7. Do not mention irrelevant dataset information.
8. If uncertain, clearly say so.

The custom dataset did not provide a sufficiently
relevant answer.

USER QUESTION:
{question}

Write your final answer in {response_language}.
"""

    return instructions


# -------------------------------------------------
# OLLAMA GENERATION
# -------------------------------------------------

def generate_with_ollama(prompt):

    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    data = response.json()

    return data["message"]["content"]


# -------------------------------------------------
# OPENAI FALLBACK
# -------------------------------------------------

def generate_with_openai(prompt):

    if not OPENAI_API_KEY:
        raise RuntimeError("OpenAI API key is not configured.")

    from openai import OpenAI

    client = OpenAI(api_key=OPENAI_API_KEY)

    response = client.responses.create(
        model=OPENAI_MODEL,
        input=prompt
    )

    return response.output_text


# -------------------------------------------------
# MAIN CHATBOT FUNCTION
# -------------------------------------------------

def answer_question(question, language="English"):

    question = str(question).strip()
    language = get_language_name(language)

    if not question:
        return "Please enter a question.", "none"

    # Step 1: Search the custom dataset
    results = search_dataset(question, language)

    # Step 2: Prepare prompt
    prompt = create_prompt(question, language, results)

    # Step 3: Try local Ollama first
    try:
        answer = generate_with_ollama(prompt)

        return answer, "Ollama"

    except Exception as ollama_error:

        print("\nOllama error:", ollama_error)

    # Step 4: Try OpenAI if Ollama fails
    if OPENAI_API_KEY:

        try:
            answer = generate_with_openai(prompt)

            return answer, "OpenAI"

        except Exception as openai_error:

            print("\nOpenAI error:", openai_error)

    return (
        "Sorry, the AI services are currently unavailable. "
        "Please try again later.",
        "unavailable"
    )


# -------------------------------------------------
# TEST CHATBOT FROM TERMINAL
# -------------------------------------------------

if __name__ == "__main__":

    print("\n===================================")
    print(" MULTILINGUAL AI CHATBOT")
    print("===================================")

    print("\nChoose your language:")

    for number, language in LANGUAGES.items():
        print(f"{number}. {language}")

    choice = input("\nEnter choice (1-4): ").strip()

    language = LANGUAGES.get(choice, "English")

    print(f"\nSelected language: {language}")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        answer, provider = answer_question(
            question,
            language
        )

        print(f"\nAssistant ({provider}):")
        print(answer)
        print("\n" + "-" * 45)

