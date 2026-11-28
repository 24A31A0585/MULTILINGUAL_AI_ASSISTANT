
import os
import sqlite3
import requests

from functools import wraps
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    jsonify,
    flash
)
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv

from translation_engine import translate_with_indictrans


# ---------------- ENVIRONMENT SETTINGS ----------------

load_dotenv()

app = Flask(__name__)

app.secret_key = os.getenv("FLASK_SECRET_KEY")

OLLAMA_MODELS = {
    "Fast": "qwen2.5:3b",
    "Quality": "qwen2.5:7b"
}

DEFAULT_MODE = "Quality"

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    OLLAMA_MODELS[DEFAULT_MODE]
)

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://127.0.0.1:11434"
)

DATABASE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assistant.db"
)

if not app.secret_key:
    raise RuntimeError(
        "FLASK_SECRET_KEY is missing from your .env file."
    )


# ---------------- SUPPORTED LANGUAGES ----------------

LANGUAGES = {
    "English": "English",
    "Telugu": "Telugu",
    "Hindi": "Hindi",
    "Tamil": "Tamil",
    "Kannada": "Kannada",
    "Malayalam": "Malayalam",
    "Bengali": "Bengali",
    "Marathi": "Marathi",
    "French": "French",
    "German": "German",
    "Spanish": "Spanish",
    "Arabic": "Arabic",
    "Japanese": "Japanese",
    "Chinese": "Chinese"
}


# ---------------- DATABASE ----------------

def get_db():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    connection = get_db()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.commit()

    finally:
        connection.close()


init_db()


# ---------------- OLLAMA CONNECTION ----------------

def call_ollama(messages, options=None, model=None):

    selected_model = model or OLLAMA_MODEL

    if selected_model not in OLLAMA_MODELS.values():
        raise ValueError("Unsupported AI model.")

    payload = {
        "model": selected_model,
        "messages": messages,
        "stream": False,
        "keep_alive": "10m",
        "options": options or {
            "temperature": 0.2,
            "num_predict": 200,
            "num_ctx": 2048
        }
    }

    try:
        response = requests.post(
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json=payload,
            timeout=300
        )

        response.raise_for_status()

        data = response.json()

        answer = data.get(
            "message", {}
        ).get("content", "").strip()

        if not answer:
            raise RuntimeError(
                "Ollama returned an empty response."
            )

        return answer

    except requests.RequestException as e:
        app.logger.exception("Ollama connection failed")
        raise RuntimeError(
            f"Ollama connection error: {e}"
        )


# ---------------- OLLAMA CHAT ----------------

def ask_ollama(user_message, language="English", model=None):

    if language not in LANGUAGES:
        language = "English"

    language_name = LANGUAGES[language]

    system_prompt = f"""
You are an intelligent multilingual AI assistant.

Answer the user's question clearly and accurately.

Language requirements:
- Respond entirely in {language_name}.
- Use the correct native script.
- Use natural, grammatically correct language.
- Do not mix languages.
- Do not invent facts.
- Keep answers relevant and useful.
"""

    messages = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    return call_ollama(messages, model=model)


# ---------------- OLLAMA TRANSLATION ----------------

def translate_with_ollama(
    text_to_translate,
    source_language,
    target_language
):

    prompt = f"""
Translate the following text into {target_language}.

Source language: {source_language}
Target language: {target_language}

If the source language is Auto Detect, identify it automatically.

Rules:
1. Return only the translated text.
2. Do not add explanations or introductions.
3. Do not add quotation marks.
4. Preserve the original meaning and tone.
5. Use the correct writing script for {target_language}.

Text to translate:
{text_to_translate}
"""

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    return call_ollama(
        messages,
        options={
            "temperature": 0.2,
            "num_predict": 300,
            "num_ctx": 2048
        }
    )


# ---------------- LOGIN REQUIRED ----------------

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# ---------------- HOME PAGE ----------------

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- REGISTER PAGE ----------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip()

        password = request.form.get("password", "")

        if not username or not email or not password:
            flash("Please fill in all fields.")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        connection = get_db()

        try:
            connection.execute(
                """
                INSERT INTO users (username, email, password)
                VALUES (?, ?, ?)
                """,
                (username, email, hashed_password)
            )

            connection.commit()

            flash("Registration successful. Please log in.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("Username or email already exists.")

        finally:
            connection.close()

    return render_template("register.html")


# ---------------- LOGIN PAGE ----------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        connection = get_db()

        try:
            user = connection.execute(
                "SELECT * FROM users WHERE email = ?",
                (email,)
            ).fetchone()

        finally:
            connection.close()

        if user and check_password_hash(
            user["password"], password
        ):

            session["user_id"] = user["id"]
            session["username"] = user["username"]

            return redirect(url_for("dashboard"))

        flash("Invalid email or password.")

    return render_template("login.html")


# ---------------- LOGOUT ----------------

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html")


# ---------------- CHAT PAGE ----------------

@app.route("/chat")
@login_required
def chat():
    return render_template(
        "chat.html",
        languages=LANGUAGES
    )


# ---------------- CHAT API ----------------

@app.route("/api/chat", methods=["POST"])
@login_required
def chat_api():

    data = request.get_json(silent=True) or {}

    user_message = data.get("message", "")
    selected_language = data.get("language", "English")

    selected_mode = data.get(
        "model_mode",
        DEFAULT_MODE
    )

    if selected_mode not in OLLAMA_MODELS:
        return jsonify({
            "error": "Invalid model selection."
        }), 400

    selected_model = OLLAMA_MODELS[selected_mode]

    if not isinstance(user_message, str):
        return jsonify({
            "error": "Invalid message."
        }), 400

    user_message = user_message.strip()

    if not user_message:
        return jsonify({
            "error": "Please enter a message."
        }), 400

    if selected_language not in LANGUAGES:
        return jsonify({
            "error": "Please select a supported language."
        }), 400

    try:

        app.logger.info(
            "Selected model: %s | Language: %s",
            selected_model,
            selected_language
        )

        bot_reply = ask_ollama(
            user_message,
            selected_language,
            selected_model
        )

        connection = get_db()

        try:

            connection.execute(
                """
                INSERT INTO messages (user_id, role, message)
                VALUES (?, ?, ?)
                """,
                (
                    session["user_id"],
                    "user",
                    user_message
                )
            )

            connection.execute(
                """
                INSERT INTO messages (user_id, role, message)
                VALUES (?, ?, ?)
                """,
                (
                    session["user_id"],
                    "assistant",
                    bot_reply
                )
            )

            connection.commit()

        finally:
            connection.close()

        return jsonify({
            "reply": bot_reply,
            "language": selected_language,
            "model_mode": selected_mode
        }), 200

    except RuntimeError:

        app.logger.exception(
            "Chat API Ollama error"
        )

        return jsonify({
            "error": "AI service failed. Make sure Ollama is running."
        }), 502

    except Exception:

        app.logger.exception(
            "Chat API failed"
        )

        return jsonify({
            "error": "Something went wrong while generating the response."
        }), 500


# ---------------- TRANSLATE PAGE ----------------

@app.route("/translate")
@login_required
def translate():
    return render_template("translate.html")


# ---------------- TRANSLATE API ----------------

@app.route("/api/translate", methods=["POST"])
@login_required
def translate_api():

    data = request.get_json(silent=True) or {}

    text_to_translate = data.get("text", "")
    source_language = data.get("source", "Auto Detect")
    target_language = data.get("target", "English")

    if not isinstance(text_to_translate, str):
        return jsonify({
            "error": "Invalid text."
        }), 400

    text_to_translate = text_to_translate.strip()

    if not text_to_translate:
        return jsonify({
            "error": "Please enter text to translate."
        }), 400

    if (
        source_language != "Auto Detect"
        and source_language not in LANGUAGES
    ):
        return jsonify({
            "error": "Please select a valid source language."
        }), 400

    if target_language not in LANGUAGES:
        return jsonify({
            "error": "Please select a valid target language."
        }), 400

    result = None
    translation_method = None

    # First try IndicTrans2 when a specific source language is selected.

    if source_language != "Auto Detect":

        try:

            result = translate_with_indictrans(
                text_to_translate,
                source_language,
                target_language
            )

            if result and str(result).strip():
                result = str(result).strip()
                translation_method = "IndicTrans2"

        except Exception:

            app.logger.exception(
                "IndicTrans2 failed. Trying Ollama translation."
            )

    # Use Ollama if IndicTrans2 is unavailable or failed.

    if not result:

        try:

            result = translate_with_ollama(
                text_to_translate,
                source_language,
                target_language
            )

            translation_method = "Ollama"

        except RuntimeError:

            app.logger.exception(
                "Ollama translation failed"
            )

            return jsonify({
                "error": "Translation failed. Make sure Ollama is running."
            }), 502

        except Exception:

            app.logger.exception(
                "Unexpected translation error"
            )

            return jsonify({
                "error": "An unexpected error occurred during translation."
            }), 500

    if not result or not str(result).strip():
        return jsonify({
            "error": "The translation result was empty."
        }), 500

    return jsonify({
        "translation": str(result).strip(),
        "method": translation_method,
        "source": source_language,
        "target": target_language
    }), 200


# ---------------- VOICE PAGE ----------------

@app.route("/voice")
@login_required
def voice():
    return render_template("voice.html")


# ---------------- HISTORY PAGE ----------------

@app.route("/history")
@login_required
def history():

    connection = get_db()

    try:

        messages = connection.execute(
            """
            SELECT * FROM messages
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 100
            """,
            (session["user_id"],)
        ).fetchall()

    finally:
        connection.close()

    return render_template(
        "history.html",
        messages=messages
    )


# ---------------- SETTINGS PAGE ----------------

@app.route("/settings")
@login_required
def settings():
    return render_template("settings.html")


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":
    app.run(
        debug=True,
        use_reloader=False
    )


