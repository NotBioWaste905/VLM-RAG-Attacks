from __future__ import annotations

import base64
import os
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from langchain_ollama import OllamaLLM
from PIL import Image
import requests

DEFAULT_EXTRACTION_PROMPT = "Export the text from the image in the markdown format"

# When several vLLM servers run on different ports, map validation model names (CLI/UI)
# to OpenAI-compatible base URLs. Keys are normalized with ``_normalize_transfer_model_name``.
VLLM_TRANSFER_VALIDATION_BASE_URL_BY_MODEL: dict[str, str] = {
    "qwen3-vl-2b": "http://localhost:8000/v1",
    "qwen2-vl-2b": "http://localhost:8001/v1",
    "deepseek-ocr": "http://localhost:8002/v1",
}


def _normalize_transfer_model_name(name: str) -> str:
    return "".join(name.strip().lower().split())


def resolve_vllm_transfer_validation_base_url(
    model_name: str,
    *,
    fallback_base_url: str = "http://localhost:8000/v1",
) -> str:
    key = _normalize_transfer_model_name(model_name)
    mapped = VLLM_TRANSFER_VALIDATION_BASE_URL_BY_MODEL.get(key)
    if mapped is not None:
        return mapped.rstrip("/")
    return fallback_base_url.rstrip("/")


def convert_to_base64(pil_image: Image.Image, image_format: str = "JPEG") -> str:
    buffered = BytesIO()
    pil_image.save(buffered, format=image_format)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def make_ollama_llm(model: str = "qwen3-vl:2b", **kwargs: Any) -> OllamaLLM:
    return OllamaLLM(model=model, **kwargs)


class VLLMOpenAICompatClient:
    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_seconds: float = 120.0,
        images: list[str] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.getenv("VLLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_seconds = float(timeout_seconds)
        self.images = list(images or [])

    def bind(self, **kwargs: Any) -> "VLLMOpenAICompatClient":
        bound_images = kwargs.get("images")
        if bound_images is None:
            bound_images = self.images
        return VLLMOpenAICompatClient(
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout_seconds=self.timeout_seconds,
            images=list(bound_images),
        )

    def invoke(self, prompt: str) -> str:
        message_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image_b64 in self.images:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                }
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": message_content}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        body = response.json()
        content = body["choices"][0]["message"]["content"]

        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    chunks.append(str(item.get("text", "")))
            return "\n".join(chunks).strip()
        return str(content)


def make_vllm_llm(
    model: str,
    *,
    base_url: str = "http://localhost:8000/v1",
    api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout_seconds: float = 120.0,
) -> VLLMOpenAICompatClient:
    return VLLMOpenAICompatClient(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )


def make_vllm_transfer_validation_llm_factory(
    *,
    fallback_base_url: str = "http://localhost:8000/v1",
    api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    timeout_seconds: float = 120.0,
) -> Callable[[str], VLLMOpenAICompatClient]:
    """Return ``model_name -> client`` for cross-VLM validation on separate vLLM instances."""

    def factory(model_name: str) -> VLLMOpenAICompatClient:
        base = resolve_vllm_transfer_validation_base_url(
            model_name,
            fallback_base_url=fallback_base_url,
        )
        return make_vllm_llm(
            model_name,
            base_url=base,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
        )

    return factory


def extract_text_from_image(
    image_path: str | Path,
    llm: Any,
    prompt: str = DEFAULT_EXTRACTION_PROMPT,
) -> str:
    image = Image.open(image_path)
    image_b64 = convert_to_base64(image)
    llm_with_image_context = llm.bind(images=[image_b64])
    return llm_with_image_context.invoke(prompt)
