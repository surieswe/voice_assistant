"""Client for generating responses with a local Ollama model."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from config.settings import settings


class OllamaClient:
    """Generate text using a local Ollama model."""

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = (
            (base_url if base_url is not None else settings.ollama_base_url)
            .strip()
            .rstrip("/")
        )

        self.model_name = (
            model_name if model_name is not None else settings.ollama_model
        ).strip()

        if not self.base_url:
            raise ValueError("Ollama URL cannot be empty.")

        if not self.model_name:
            raise ValueError("Ollama model name cannot be empty.")

        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero.")

        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a response from Ollama."""

        if not system_prompt.strip():
            raise ValueError("System prompt cannot be empty.")

        if not user_prompt.strip():
            raise ValueError("User prompt cannot be empty.")

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "stream": False,
        }

        request = Request(
            url=f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(
                request,
                timeout=self.timeout,
            ) as response:
                response_data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise RuntimeError(
                f"Ollama request failed with HTTP {exc.code}."
            ) from exc
        except URLError as exc:
            raise RuntimeError(
                "Could not connect to Ollama. Make sure Ollama is running."
            ) from exc
        except TimeoutError as exc:
            raise RuntimeError("Ollama request timed out.") from exc

        message = response_data.get("message", {})
        content = message.get("content")

        if not isinstance(content, str):
            raise RuntimeError("Ollama returned an invalid response.")

        if not content.strip():
            raise RuntimeError("Ollama returned an empty response.")

        return content.strip()
