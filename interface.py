import tkinter as tk
from tkinter import scrolledtext
import threading
import torch
from transformers import GenerationConfig
from model_loader import load_model
from chat_memory import ChatMemory

# Load local model
model, tokenizer = load_model()
memory = ChatMemory(max_turns=5)

def generate_response(user_input, chat_box, send_button, loading_label):
    loading_label.config(text="🤖 Loading...", fg="gray")
    send_button.config(state=tk.DISABLED)
    chat_box.insert(tk.END, f"You: {user_input}\n", "user")

    def run_model():
        # Build prompt with memory
        prompt = memory.get_context() + user_input + "\nBot:"

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        gen_config = GenerationConfig(
            max_new_tokens=50,        # short, factual replies
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            eos_token_id=tokenizer.eos_token_id
        )

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                generation_config=gen_config
            )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        bot_reply = response.split("Bot:")[-1].strip()

        memory.add_turn(user_input, bot_reply)

        # Update GUI safely
        chat_box.after(0, lambda: display_bot_reply(bot_reply, chat_box, send_button, loading_label))

    threading.Thread(target=run_model).start()


def display_bot_reply(reply, chat_box, send_button, loading_label):
    loading_label.config(text="")
    chat_box.insert(tk.END, f"Bot: {reply}\n\n", "bot")
    chat_box.yview(tk.END)
    send_button.config(state=tk.NORMAL)


def start_gui():
    root = tk.Tk()
    root.title("Phi-2 Chatbot")
    root.geometry("600x600")
    root.configure(bg="#f4f4f4")

    chat_box = scrolledtext.ScrolledText(root, wrap=tk.WORD, font=("Segoe UI", 11))
    chat_box.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
    chat_box.tag_config("user", foreground="#0b5394", font=("Segoe UI", 11, "bold"))
    chat_box.tag_config("bot", foreground="#38761d", font=("Segoe UI", 11))
    chat_box.insert(tk.END, "Welcome! Type your message below.\n\n", "bot")

    input_frame = tk.Frame(root, bg="#f4f4f4")
    input_frame.pack(fill=tk.X, padx=10, pady=5)

    user_entry = tk.Entry(input_frame, font=("Segoe UI", 12))
    user_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))

    loading_label = tk.Label(root, text="", bg="#f4f4f4", font=("Segoe UI", 10, "italic"))
    loading_label.pack()

    def on_send():
        user_input = user_entry.get().strip()
        if not user_input:
            return

        # Handle /exit command
        if user_input.lower() in ["/exit", "exit"]:
            root.destroy()  # closes the GUI
            return

        user_entry.delete(0, tk.END)
        generate_response(user_input, chat_box, send_button, loading_label)

    send_button = tk.Button(
        input_frame, text="Send", command=on_send,
        bg="#0b5394", fg="white", font=("Segoe UI", 11, "bold")
    )
    send_button.pack(side=tk.RIGHT)

    root.bind("<Return>", lambda event: on_send())
    root.mainloop()


if __name__ == "__main__":
    start_gui()
