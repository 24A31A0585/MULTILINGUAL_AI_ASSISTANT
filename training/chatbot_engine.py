
import os
import joblib
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

vectorizer = joblib.load(
    os.path.join(MODEL_DIR, "qa_vectorizer.joblib")
)

question_matrix = joblib.load(
    os.path.join(MODEL_DIR, "qa_matrix.joblib")
)

records = joblib.load(
    os.path.join(MODEL_DIR, "qa_records.joblib")
)


def get_answer(user_question, language="English"):

    user_question = user_question.strip()

    if not user_question:
        return "Please enter a question."

    # Handle simple greetings
    if user_question.lower() in [
        "hello", "hi", "hey", "good morning",
        "good afternoon", "good evening"
    ]:
        return "Hello! How can I help you?"

    # Find records belonging to the selected language
    language_indices = [
        i for i, record in enumerate(records)
        if str(record.get("language", "")).lower()
        == language.lower()
    ]

    if not language_indices:
        return "Sorry, no dataset is available for this language."

    # Convert the question into numerical features
    question_vector = vectorizer.transform([user_question])

    # Compare only with questions in the selected language
    language_matrix = question_matrix[language_indices]

    similarities = cosine_similarity(
        question_vector,
        language_matrix
    ).flatten()

    best_position = similarities.argmax()
    best_score = similarities[best_position]

    best_index = language_indices[best_position]

    matched_question = records[best_index]["question"]

    print("\n--- Matching information ---")
    print("Your question:", user_question)
    print("Matched dataset question:", matched_question)
    print("Similarity score:", round(float(best_score), 3))

    # Reject unrelated questions
    if best_score < 0.30:
        return (
            "Sorry, I couldn't find a sufficiently relevant "
            "answer in my dataset. Please try another question."
        )

    return records[best_index]["answer"]


if __name__ == "__main__":

    print("Dataset chatbot is ready!")

    while True:

        question = input("\nYou: ")

        if question.lower() in ["exit", "quit"]:
            break

        answer = get_answer(question, "English")

        print("\nAssistant:", answer)
