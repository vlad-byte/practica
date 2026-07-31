"""Тонкий клиент к YandexGPT (OpenAI-совместимый endpoint, structured output)."""
import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = "https://ai.api.cloud.yandex.net/v1/chat/completions"
API_KEY = os.environ["YANDEX_API_KEY"]
FOLDER_ID = os.environ["YANDEX_FOLDER_ID"]


class YandexGPTError(Exception):
    pass


class YandexGPTModerationBlocked(YandexGPTError):
    """Модель отказалась отвечать (content_filter) — детерминированный блок, ретраить бессмысленно."""


def call_structured(system_prompt: str, user_text: str, schema: dict, *,
                     model: str = "yandexgpt-lite", temperature: float = 0.1,
                     max_tokens: int = 200, max_retries: int = 5) -> dict:
    headers = {
        "Authorization": f"Api-Key {API_KEY}",
        "Content-Type": "application/json",
        "OpenAI-Project": FOLDER_ID,
    }
    payload = {
        "model": f"gpt://{FOLDER_ID}/{model}",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "review_label", "schema": schema},
        },
    }

    last_err = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=30)
            if resp.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                time.sleep(1.5 ** attempt)
                continue
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "content_filter":
                raise YandexGPTModerationBlocked(choice["message"].get("content", ""))
            content = choice["message"]["content"]
            return json.loads(content)
        except (requests.RequestException, KeyError, json.JSONDecodeError) as e:
            last_err = str(e)
            time.sleep(1.5 ** attempt)
    raise YandexGPTError(f"Failed after {max_retries} attempts: {last_err}")
