import os
from huggingface_hub import InferenceClient

HF_TOKEN = os.getenv("HF_TOKEN")
HF_CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "microsoft/Phi-3-mini-4k-instruct")

if not HF_TOKEN:
    raise RuntimeError("HF_TOKEN missing. Please set it before running.")

client = InferenceClient(model=HF_CHAT_MODEL, token=HF_TOKEN)

def chat(messages, temperature: float = 0.3, max_new_tokens: int = 512) -> str:
    """
    messages: list of {role: 'system'|'user'|'assistant', content: str}
    We turn them into a prompt string and send to Hugging Face Inference API.
    """
    prompt = ""
    for m in messages:
        role = m.get("role", "user").capitalize()
        prompt += f"{role}: {m.get('content','')}\n"
    prompt += "Assistant:"
    text = client.text_generation(
        prompt,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        return_full_text=False,
    )
    return text.strip()
