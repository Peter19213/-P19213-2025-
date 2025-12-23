import json
import requests
from typing import List, Dict
from .config import Config

class OpenRouterLLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        if not self.cfg.api_key:
            raise RuntimeError("Δεν βρέθηκε OPENROUTER_API_KEY στο περιβάλλον.")

    def chat(self, messages: List[Dict[str, str]]) -> str:
        payload = {
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
        }
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        r = requests.post(self.cfg.api_url, headers=headers, data=json.dumps(payload), timeout=60)
        if r.status_code != 200:
            raise RuntimeError(f"OpenRouter error {r.status_code}: {r.text[:200]}")
        data = r.json()
        return data["choices"][0]["message"]["content"]
