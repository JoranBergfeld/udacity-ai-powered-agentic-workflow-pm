"""A DeepEval custom LLM that drives the Vocareum OpenAI-compatible endpoint.

DeepEval's LLM-judged metrics (GEval) need a model to score with. We point that
judge at the same Vocareum gpt-3.5-turbo backend the agents use, so the whole
evaluation runs in one environment with one key.

DeepEval calls ``generate(prompt, schema=...)``. When a Pydantic ``schema`` is
provided (GEval uses this for structured scoring), we ask the model for JSON and
validate it into the schema; otherwise we return plain text.
"""
from __future__ import annotations

import json
import os

from openai import OpenAI

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

try:
    from deepeval.models import DeepEvalBaseLLM
except Exception:  # pragma: no cover - deepeval is an eval-group dependency
    DeepEvalBaseLLM = object

VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1"


def get_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY in the environment / .env")
    return key


class VocareumGPT(DeepEvalBaseLLM):
    """DeepEval judge model backed by Vocareum gpt-3.5-turbo."""

    def __init__(self, model: str = "gpt-3.5-turbo", api_key: str | None = None,
                 base_url: str = VOCAREUM_BASE_URL):
        self.model = model
        self.api_key = api_key or get_api_key()
        self.base_url = base_url
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def load_model(self):
        return self._client

    def generate(self, prompt: str, schema=None):
        client = self.load_model()
        if schema is not None:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise evaluator. Respond ONLY with a valid JSON object."},
                    {"role": "user", "content": prompt + "\n\nReturn ONLY a JSON object, no prose."},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
            data = json.loads(content)
            return schema.model_validate(data)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self) -> str:
        return f"Vocareum::{self.model}"
