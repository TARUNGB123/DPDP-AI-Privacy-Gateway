"""LLM integration service using official google-genai SDK with optional local fallback interface."""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()


class LLMServiceError(Exception):
    """Raised when the configured LLM provider is unavailable or fails."""


@dataclass
class LLMResponse:
    """Structured response from an LLM provider."""

    text: str
    provider: str
    model: str
    outbound_payload: str


class BaseLLMProvider(ABC):
    """Abstract interface for enterprise LLM providers (cloud or local)."""

    @abstractmethod
    def generate(self, sanitized_text: str, task: str, document_type: str) -> LLMResponse:
        """Process sanitized text for the requested task."""


def build_prompt(sanitized_text: str, task: str, document_type: str) -> str:
    """Build a strict prompt instructing the LLM to preserve placeholders verbatim."""
    task_norm = task.strip().lower()
    if task_norm == "extract":
        instruction = (
            f"Extract the key structured facts, identifiers, obligations, and action items "
            f"from this sanitized {document_type} document as clean bullet points."
        )
    else:
        instruction = (
            f"Provide a concise, accurate executive summary of this sanitized "
            f"{document_type} document."
        )

    return (
        f"{instruction}\n\n"
        "IMPORTANT PRIVACY INSTRUCTION:\n"
        "The document contains privacy placeholders such as <PERSON_1>, <AADHAAR_1>, <PAN_1>, "
        "<GSTIN_1>, <ADDRESS_1>, <PASSPORT_1>, <VOTER_ID_1>, <PHONE_1>, <EMAIL_1> (or masked tokens). "
        "You MUST preserve every placeholder token EXACTLY as written (including angle brackets and numbers) "
        "whenever referring to those entities. Do NOT alter, omit brackets from, or invent values for placeholders.\n\n"
        "SANITIZED DOCUMENT:\n"
        f"{sanitized_text}"
    )


class GeminiLLMProvider(BaseLLMProvider):
    """Official Google Gemini provider via google-genai SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def is_configured(self) -> bool:
        return bool(self.api_key) and self.api_key != "your_gemini_api_key_here"

    def generate(self, sanitized_text: str, task: str, document_type: str) -> LLMResponse:
        if not self.is_configured():
            raise LLMServiceError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in your .env file."
            )

        outbound_payload = build_prompt(sanitized_text, task, document_type)

        try:
            from google import genai
        except ImportError as exc:
            raise LLMServiceError(
                "google-genai SDK is not installed. Run: pip install google-genai"
            ) from exc

        try:
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model,
                contents=outbound_payload,
            )
            text = getattr(response, "text", None)
            if not text:
                raise LLMServiceError("Gemini returned an empty response.")
            return LLMResponse(
                text=text.strip(),
                provider="google-genai",
                model=self.model,
                outbound_payload=outbound_payload,
            )
        except LLMServiceError:
            raise
        except Exception as exc:
            raise LLMServiceError(f"Gemini API unavailable or failed: {exc}") from exc


class LocalOllamaProvider(BaseLLMProvider):
    """Optional local LLM fallback interface (e.g., Ollama) for air-gapped deployments."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 30,
    ) -> None:
        self.endpoint = endpoint or os.getenv(
            "LOCAL_LLM_ENDPOINT", "http://127.0.0.1:11434/api/generate"
        )
        self.model = model or os.getenv("LOCAL_LLM_MODEL", "llama3.2")
        self.timeout = timeout

    def generate(self, sanitized_text: str, task: str, document_type: str) -> LLMResponse:
        outbound_payload = build_prompt(sanitized_text, task, document_type)
        try:
            resp = requests.post(
                self.endpoint,
                json={"model": self.model, "prompt": outbound_payload, "stream": False},
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data.get("response", "").strip()
            if not text:
                raise LLMServiceError("Local LLM returned an empty response.")
            return LLMResponse(
                text=text,
                provider="local-ollama",
                model=self.model,
                outbound_payload=outbound_payload,
            )
        except LLMServiceError:
            raise
        except Exception as exc:
            raise LLMServiceError(f"Local LLM fallback unavailable: {exc}") from exc


class LLMGatewayService:
    """Coordinates primary Gemini provider with optional local-model fallback."""

    def __init__(
        self,
        primary: Optional[BaseLLMProvider] = None,
        fallback: Optional[BaseLLMProvider] = None,
        enable_fallback: Optional[bool] = None,
    ) -> None:
        self.primary = primary or GeminiLLMProvider()
        if enable_fallback is None:
            enable_fallback = os.getenv("ENABLE_LOCAL_LLM_FALLBACK", "false").lower() == "true"
        self.enable_fallback = enable_fallback
        self.fallback = fallback or (LocalOllamaProvider() if enable_fallback else None)

    def generate(self, sanitized_text: str, task: str, document_type: str) -> LLMResponse:
        try:
            return self.primary.generate(sanitized_text, task, document_type)
        except LLMServiceError as primary_err:
            if self.enable_fallback and self.fallback is not None:
                try:
                    return self.fallback.generate(sanitized_text, task, document_type)
                except LLMServiceError as fallback_err:
                    raise LLMServiceError(
                        f"Primary Gemini error ({primary_err}); Local fallback error ({fallback_err})"
                    ) from fallback_err
            raise
