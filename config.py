from dataclasses import dataclass
import os

@dataclass
class Config:
    api_url: str = "https://openrouter.ai/api/v1/chat/completions"
    api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    model: str = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct")
    max_tokens: int = int(os.getenv("OPENROUTER_MAX_TOKENS", "450"))
    temperature: float = float(os.getenv("OPENROUTER_TEMPERATURE", "0.4"))
