
document.addEventListener("DOMContentLoaded", function () {

    // ==========================================
    // COMMON HELPER: SEND MESSAGE TO FLASK/OLLAMA
    // ==========================================

    async function getAIResponse(message, language, modelMode = "Quality") {

        const response = await fetch("/api/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: message,
                language: language,
                model_mode: modelMode
            })
        });

        const contentType = response.headers.get("content-type");

        if (!contentType || !contentType.includes("application/json")) {
            throw new Error("Unexpected server response. Please log in again.");
        }

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "AI response failed.");
        }

        if (!data.reply) {
            throw new Error("AI returned an empty response.");
        }

        return data.reply;
    }


    // ==========================================
    // 1. AI CHAT
    // ==========================================

    const chatForm = document.getElementById("chatForm");
    const messageInput = document.getElementById("messageInput");
    const chatMessages = document.getElementById("chatMessages");
    const languageSelect = document.getElementById("languageSelect");
    const modelMode = document.getElementById("modelMode");
    const sendButton = document.getElementById("sendButton");

    if (chatForm && messageInput && chatMessages && sendButton) {

        function addChatMessage(message, sender) {

            const div = document.createElement("div");
            div.className = "message " + sender;

            const content = document.createElement("div");
            content.className = "message-content";
            content.textContent = message;

            div.appendChild(content);
            chatMessages.appendChild(div);

            chatMessages.scrollTop = chatMessages.scrollHeight;
        }

        chatForm.addEventListener("submit", async function (event) {

            event.preventDefault();

            const message = messageInput.value.trim();

            if (!message || sendButton.disabled) return;

            const language = languageSelect
                ? languageSelect.value
                : "English";

            const selectedModel = modelMode
                ? modelMode.value
                : "Quality";

            addChatMessage(message, "user");

            messageInput.value = "";
            messageInput.disabled = true;
            sendButton.disabled = true;

            if (modelMode) modelMode.disabled = true;

            const loading = document.createElement("div");
            loading.id = "chatLoading";
            loading.className = "message assistant";
            loading.textContent = "AI is thinking...";

            chatMessages.appendChild(loading);

            try {

                const reply = await getAIResponse(
                    message,
                    language,
                    selectedModel
                );

                addChatMessage(reply, "assistant");

            } catch (error) {

                console.error("Chat error:", error);

                addChatMessage(
                    "Error: " + error.message,
                    "assistant"
                );

            } finally {

                const loader = document.getElementById("chatLoading");

                if (loader) loader.remove();

                messageInput.disabled = false;
                sendButton.disabled = false;

                if (modelMode) modelMode.disabled = false;

                messageInput.focus();
            }
        });

        messageInput.addEventListener("keydown", function (event) {

            if (event.key === "Enter" && !event.shiftKey) {

                event.preventDefault();

                chatForm.requestSubmit();
            }
        });
    }


    // ==========================================
    // 2. TRANSLATION
    // ==========================================

    const translateButton = document.getElementById("translateButton");
    const sourceText = document.getElementById("sourceText");
    const sourceLanguage = document.getElementById("sourceLanguage");
    const targetLanguage = document.getElementById("targetLanguage");
    const translationResult = document.getElementById("translationResult");

    if (translateButton && sourceText && targetLanguage && translationResult) {

        translateButton.addEventListener("click", async function () {

            const text = sourceText.value.trim();

            if (!text) {
                translationResult.textContent = "Please enter text to translate.";
                return;
            }

            translateButton.disabled = true;
            translationResult.textContent = "Translating...";

            try {

                const response = await fetch("/api/translate", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({
                        text: text,
                        source: sourceLanguage
                            ? sourceLanguage.value
                            : "Auto Detect",
                        target: targetLanguage.value
                    })
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || "Translation failed.");
                }

                translationResult.textContent = data.translation;

                const copyButton = document.getElementById("copyTranslation");

                if (copyButton) {
                    copyButton.disabled = false;
                }

                const status = document.getElementById("translationStatus");

                if (status) {
                    status.textContent = "Translation completed.";
                }

            } catch (error) {

                console.error("Translation error:", error);

                translationResult.textContent = "Error: " + error.message;

            } finally {

                translateButton.disabled = false;
            }
        });
    }


    // ==========================================
    // 3. VOICE ASSISTANT
    // ==========================================

    const voiceInput = document.getElementById("voiceInput");
    const startRecording = document.getElementById("startRecording");
    const stopRecording = document.getElementById("stopRecording");
    const voiceLanguage = document.getElementById("voiceLanguage");
    const voiceStatus = document.getElementById("voiceStatus");
    const sendVoice = document.getElementById("sendVoice");
    const voiceResponse = document.getElementById("voiceResponse");
    const speakButton = document.getElementById("speakButton");

    if (voiceInput) {

        const languageCodes = {
            "English": "en-US",
            "Telugu": "te-IN",
            "Hindi": "hi-IN",
            "Tamil": "ta-IN",
            "Kannada": "kn-IN",
            "Malayalam": "ml-IN",
            "Bengali": "bn-IN",
            "Marathi": "mr-IN",
            "French": "fr-FR",
            "German": "de-DE",
            "Spanish": "es-ES",
            "Arabic": "ar-SA",
            "Japanese": "ja-JP",
            "Chinese": "zh-CN"
        };

        const SpeechRecognition =
            window.SpeechRecognition ||
            window.webkitSpeechRecognition;

        let recognition = null;

        if (SpeechRecognition) {

            recognition = new SpeechRecognition();

            recognition.continuous = false;
            recognition.interimResults = false;

            recognition.onstart = function () {

                if (voiceStatus) {
                    voiceStatus.textContent = "Listening... Speak now.";
                }

                if (startRecording) startRecording.disabled = true;
                if (stopRecording) stopRecording.disabled = false;
            };

            recognition.onresult = function (event) {

                const transcript = event.results[0][0].transcript;

                voiceInput.value = transcript;

                if (voiceStatus) {
                    voiceStatus.textContent = "Speech recognized successfully.";
                }
            };

            recognition.onerror = function (event) {

                if (voiceStatus) {
                    voiceStatus.textContent =
                        "Voice recognition error: " + event.error;
                }
            };

            recognition.onend = function () {

                if (startRecording) startRecording.disabled = false;
                if (stopRecording) stopRecording.disabled = true;
            };

        } else {

            if (voiceStatus) {
                voiceStatus.textContent =
                    "Voice recognition is not supported. Please use Chrome or Edge.";
            }
        }


        // START RECORDING

        if (startRecording) {

            startRecording.addEventListener("click", function () {

                if (!recognition) {

                    if (voiceStatus) {
                        voiceStatus.textContent =
                            "Please use Google Chrome or Microsoft Edge for voice input.";
                    }

                    return;
                }

                const selectedLanguage = voiceLanguage
                    ? voiceLanguage.value
                    : "English";

                recognition.lang =
                    languageCodes[selectedLanguage] || "en-US";

                try {

                    recognition.start();

                } catch (error) {

                    if (voiceStatus) {
                        voiceStatus.textContent =
                            "Recording is already active. Please try again.";
                    }
                }
            });
        }


        // STOP RECORDING

        if (stopRecording) {

            stopRecording.disabled = true;

            stopRecording.addEventListener("click", function () {

                if (recognition) {
                    recognition.stop();
                }
            });
        }


        // SEND VOICE TEXT TO AI

        if (sendVoice && voiceResponse) {

            sendVoice.addEventListener("click", async function () {

                const message = voiceInput.value.trim();

                if (!message) {

                    if (voiceStatus) {
                        voiceStatus.textContent =
                            "Please record or type a message first.";
                    }

                    return;
                }

                const selectedLanguage = voiceLanguage
                    ? voiceLanguage.value
                    : "English";

                sendVoice.disabled = true;
                sendVoice.textContent = "Thinking...";

                voiceResponse.textContent =
                    "AI is generating your response...";

                try {

                    const reply = await getAIResponse(
                        message,
                        selectedLanguage,
                        "Quality"
                    );

                    voiceResponse.textContent = reply;

                    if (voiceStatus) {
                        voiceStatus.textContent = "AI response received.";
                    }

                } catch (error) {

                    console.error("Voice assistant error:", error);

                    voiceResponse.textContent =
                        "Error: " + error.message;

                    if (voiceStatus) {
                        voiceStatus.textContent =
                            "Unable to get AI response.";
                    }

                } finally {

                    sendVoice.disabled = false;
                    sendVoice.textContent = "Ask AI";
                }
            });
        }


        // SPEAK THE AI RESPONSE

        if (speakButton && voiceResponse) {

            speakButton.addEventListener("click", function () {

                const text = voiceResponse.textContent.trim();

                if (
                    !text ||
                    text.startsWith("AI is generating") ||
                    text.startsWith("Error:")
                ) {

                    if (voiceStatus) {
                        voiceStatus.textContent =
                            "There is no AI response to speak yet.";
                    }

                    return;
                }

                if (!("speechSynthesis" in window)) {

                    if (voiceStatus) {
                        voiceStatus.textContent =
                            "Text-to-speech is not supported in this browser.";
                    }

                    return;
                }

                window.speechSynthesis.cancel();

                const utterance = new SpeechSynthesisUtterance(text);

                const selectedLanguage = voiceLanguage
                    ? voiceLanguage.value
                    : "English";

                utterance.lang =
                    languageCodes[selectedLanguage] || "en-US";

                utterance.onstart = function () {

                    if (voiceStatus) {
                        voiceStatus.textContent = "Speaking AI response...";
                    }
                };

                utterance.onend = function () {

                    if (voiceStatus) {
                        voiceStatus.textContent = "Finished speaking.";
                    }
                };

                utterance.onerror = function () {

                    if (voiceStatus) {
                        voiceStatus.textContent =
                            "Unable to speak the response.";
                    }
                };

                window.speechSynthesis.speak(utterance);
            });
        }
    }

});

