# chat_memory.py

class ChatMemory:
    def __init__(self, max_turns=5):
        """
        Keeps last `max_turns` user-bot exchanges.
        """
        self.history = []
        self.max_turns = max_turns

    def add_turn(self, user_input, bot_output):
        """Add a (user, bot) turn to memory."""
        self.history.append((user_input, bot_output))
        if len(self.history) > self.max_turns:
            self.history.pop(0)

    def get_context(self):
        """Return formatted conversation history with strict instruction prompt."""
        prompt = (
            "You are a helpful AI assistant. Always respond with short, factual answers. "
            "Do not add extra explanations.\n\n"
        )
        for u, b in self.history:
            prompt += f"User: {u}\nBot: {b}\n"
        prompt += "User: "
        return prompt
