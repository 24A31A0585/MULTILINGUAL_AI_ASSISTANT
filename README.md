# 🌐 MULTILINGUAL AI ASSISTANT

An AI-powered multilingual assistant that helps users communicate, ask questions, translate text, and interact through voice in multiple languages.

## 📌 Project Overview

The **Multilingual AI Assistant** is a web-based application developed using Python and Flask. It integrates Large Language Models (LLMs), translation technologies, and voice interaction to provide an interactive multilingual experience.

The application allows users to communicate with an AI assistant in different languages through a simple and user-friendly interface.

## ✨ Features

- **AI Chatbot:** Interact with an AI assistant and receive intelligent responses.
- **Multilingual Support:** Communicate in multiple Indian and international languages.
- **Text Translation:** Translate text between supported languages.
- **Voice Interaction:** Use voice input and speech output.
- **User Authentication:** Register, log in, and manage user sessions.
- **Chat History:** Access previous conversations.
- **AI Model Selection:** Choose between different Qwen models for faster or higher-quality responses.
- **Responsive Interface:** Simple and user-friendly web interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Flask | Web application framework |
| HTML5 | Web page structure |
| CSS3 | Styling and design |
| JavaScript | Frontend interactions |
| SQLite | Database management |
| Ollama | Local AI model execution |
| Qwen 2.5 3B | Fast AI responses |
| Qwen 2.5 7B | Higher-quality AI responses |
| IndicTrans2 | Indic language translation |
| Hugging Face | AI models and datasets |

## 🏗️ Project Structure

```text
MULTILINGUAL_AI_ASSISTANT/
│
├── app.py
├── translation_engine.py
├── requirements.txt
├── test_openai.py
│
├── datasets/
│   ├── combined_questions_answers.csv
│   ├── conversations.csv
│   ├── indicquest_qa.csv
│   ├── questions_answers.csv
│   └── translations.csv
│
├── static/
│   ├── app.js
│   └── style.css
│
├── templates/
│   ├── about.html
│   ├── base.html
│   ├── chat.html
│   ├── dashboard.html
│   ├── history.html
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── settings.html
│   ├── translate.html
│   └── voice.html
│
└── training/
    ├── chatbot_engine.py
    ├── combine_datasets.py
    ├── download_indic_rag.py
    ├── download_indicquest.py
    ├── download_samanantar.py
    ├── download_translation_models.py
    ├── hybrid_chatbot.py
    ├── prepare_dataset.py
    ├── train_model.py
    └── train_semantic_model.py
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/24A31A0585/MULTILINGUAL_AI_ASSISTANT.git
```

### 2. Navigate to the Project Folder

```bash
cd MULTILINGUAL_AI_ASSISTANT
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Install and Start Ollama

Download Ollama from:

https://ollama.com/

Pull the required AI models:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
```

Make sure Ollama is running locally.

### 7. Configure Environment Variables

Create a `.env` file in the project root directory.

Add your own secret key:

```env
FLASK_SECRET_KEY=your_secret_key
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:7b
```

Never upload your `.env` file or expose your secret key publicly.

### 8. Run the Application

```bash
python app.py
```

Open your browser and visit:

http://127.0.0.1:5000

## 🤖 AI Models

This project uses Ollama to run Qwen models locally.

| Model | Description |
|---|---|
| Qwen 2.5 3B | Faster responses with lower resource requirements |
| Qwen 2.5 7B | More capable responses with higher resource requirements |

IndicTrans2 is used for Indic language translation.

**Note:** Model files are not included in this repository. They must be downloaded or configured separately.

## 🔒 Security

- Passwords are stored using password hashing.
- Sensitive environment variables are excluded from Git.
- Local databases and downloaded model files are excluded from the repository.
- Do not publish API keys, access tokens, or secret credentials.

## 🚀 Future Enhancements

- Add more regional Indian languages.
- Improve translation accuracy.
- Enhance voice recognition and speech synthesis.
- Integrate additional AI language models.
- Improve response speed and performance.
- Deploy the application to a cloud platform.

## 👩‍💻 Developer

**GitHub:** [24A31A0585](https://github.com/24A31A0585)

**Repository:** [MULTILINGUAL_AI_ASSISTANT](https://github.com/24A31A0585/MULTILINGUAL_AI_ASSISTANT)

## 📄 License

This project is intended for educational and research purposes. A formal open-source license has not yet been specified.
