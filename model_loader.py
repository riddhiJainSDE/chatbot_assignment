# model_loader.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_model(model_dir="./phi2_model"):
    """
    Load the locally downloaded quantized Phi-2 model.
    Works on CPU or GPU without bitsandbytes.
    """
    print("Loading tokenizer and model from local folder...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir)
    tokenizer.pad_token = tokenizer.eos_token

    # Auto device: GPU if available, else CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Model loaded on {device}")
    return model, tokenizer
