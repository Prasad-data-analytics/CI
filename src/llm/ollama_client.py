
import requests
from typing import Optional
import json


class OllamaClient:

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        # Stores conversation messages in memory
        self.messages = []

    
    def chat_json(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None
    ) -> dict:

        if not user_prompt or not user_prompt.strip():
            raise ValueError("User prompt cannot be empty.")

        json_system_prompt = (
            "You are an AI assistant that returns structured data. "
            "Return only valid JSON. Do not include Markdown fences."
        )

        if system_prompt:
            json_system_prompt += "\n" + system_prompt

        # Construct messages for this JSON request
        messages = [
            {
                "role": "system",
                "content": json_system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0
            }
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

            result = response.json()

            content = result.get("message", {}).get("content", "")

            if not content:
                raise RuntimeError("Ollama returned an empty response.")

            # Convert JSON text into a Python dictionary
            parsed_result = json.loads(content)

            if not isinstance(parsed_result, dict):
                raise ValueError("Expected a JSON object.")

            return parsed_result

        except requests.exceptions.ConnectionError as exc:
            raise ConnectionError(
                "Cannot connect to Ollama."
            ) from exc

        except requests.exceptions.Timeout as exc:
            raise TimeoutError(
                "Ollama request timed out."
            ) from exc

        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(
                f"Ollama API error: {exc}"
            ) from exc

        except json.JSONDecodeError as exc:
            raise ValueError(
                "The LLM returned invalid JSON."
            ) from exc


    def chat(
        self,
        user_prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2
    ) -> str:

        if not user_prompt or not user_prompt.strip():
            raise ValueError("User prompt cannot be empty.")

        # Add or update system instructions
        if system_prompt:
            if self.messages and self.messages[0]["role"] == "system":
                self.messages[0]["content"] = system_prompt
            elif not self.messages:
                self.messages.append({
                    "role": "system",
                    "content": system_prompt
                })

        # Add the current user question
        user_message = {
            "role": "user",
            "content": user_prompt
        }

        request_messages = self.messages + [user_message]

        payload = {
            "model": self.model,
            "messages": request_messages,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

            result = response.json()

            assistant_response = (
                result.get("message", {}).get("content", "")
            )

            if not assistant_response:
                raise RuntimeError(
                    "Ollama returned an empty response."
                )

            # Save successful conversation exchange
            self.messages.append(user_message)

            self.messages.append({
                "role": "assistant",
                "content": assistant_response
            })

            return assistant_response.strip()

        except requests.exceptions.ConnectionError as exc:
            raise ConnectionError(
                "Cannot connect to Ollama. "
                "Check whether the Ollama server is running."
            ) from exc

        except requests.exceptions.Timeout as exc:
            raise TimeoutError(
                f"Ollama did not respond within {self.timeout} seconds."
            ) from exc

        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(
                f"Ollama API returned an HTTP error: {exc}"
            ) from exc

    def reset_conversation(self):
        """Clear all stored conversation messages."""
        self.messages = []

    def get_history(self):
        """Return a copy of the conversation history."""
        return self.messages.copy()
