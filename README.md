# Phi-2 Local Chatbot

A local GUI chatbot built using the Hugging Face **Phi-2** text generation model.  
This chatbot maintains a short-term memory of previous exchanges and provides **short, factual answers**. The GUI is built with **Tkinter** and runs fully locally (CPU or GPU).

---

## Features

- Uses a **local FP16 model** for fast inference.
- Maintains **conversation context** using a sliding memory window.
- Provides **short, factual answers** to user queries.
- Supports **GUI interface** with text input and scrollable chat history.
- Exits gracefully when typing `/exit`.

---

## Project Structure

phi2_chatbot/
├── model_loader.py # Load local model and tokenizer
├── chat_memory.py # Sliding memory buffer for conversation context
├── interface.py # Tkinter GUI interface
├── phi2_model/ # Local folder containing the downloaded Phi-2 model
├── requirements.txt # Python dependencies
└── README.md # Project documentation


---

## Setup Instructions

1. **Clone the repository** or download the zip folder:

```bash
git clone <your-repo-url>
cd phi2_chatbot
```

2. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

3. **Download the Phi-2 model locally:**
Create a folder phi2_model/ in the project directory.

Download the model from Hugging Face (microsoft/phi-2) and place it inside phi2_model/.
You can also use the HF CLI:

```bash
huggingface-cli login
git lfs install
git clone https://huggingface.co/microsoft/phi-2 phi2_model
```

4. **Run the chatbot GUI:**

```bash
python interface.py
Exit the chatbot:
```
Type /exit in the input box, or close the window.

## Usage Example

Welcome! Type your message below.

You: What is the capital of France?
Bot: Paris

You: And what about Rome?
Bot: Rome

You: /exit
The chatbot saves all conversation history in memory during the session.

Responses are short, factual, and consistent with previous turns.

## Notes
GPU is optional. If available, the model will automatically use it. Otherwise, CPU will be used.

Memory window defaults to the last 5 exchanges (user + bot).

The chatbot only generates short factual answers; it avoids extra explanations or hallucinations.

