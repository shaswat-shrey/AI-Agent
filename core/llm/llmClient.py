from typing import List, Dict
import logging
from google import genai # type: ignore
import os
from dotenv import load_dotenv
load_dotenv()
class LLMClient:
    """
    LLMClient
    ---------
    A thin, provider-specific adapter responsible ONLY for
    communicating with the LLM.

    Agents must NEVER talk to the LLM SDK directly.
    """
    def __init__(
            self, 
            model_name: str = "gemini-2.5-flash",
        ):

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not found in environment")

        self.logger = logging.getLogger("LLMClient")
        self.logger.setLevel(logging.INFO)

        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        timeout: int = 60,
    ) -> str:
        """
        Sends a chat-style request to the LLM and returns raw text output.
        """
        prompt = self._format_messages(messages)

        self.logger.info("Sending request to LLM")

        response = self.client.models.generate_content(
            model = self.model_name,
            contents = prompt,
            config={
                "temperature": temperature,
            }
        )

        if not response or not response.text:
            raise RuntimeError("Empty response from LLM")

        try:
            return response.text.strip()
        except AttributeError:
            # Fallback for structured responses
            return response.candidates[0].content.parts[0].text.strip()
    
    # -------------------------
    # INTERNAL HELPERS
    # -------------------------
    def _format_messages(self, messages: List[Dict[str, str]]) -> str:
        """
        Converts role-based messages into a single prompt string.
        """
        formatted = []

        for message in messages:
            role = message.get("role", "").upper()
            content = message.get("content", "")
            formatted.append(f"{role}:\n{content}")

        return "\n\n".join(formatted)