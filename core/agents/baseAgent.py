from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any
import uuid
import logging
import time

class BaseAgent(ABC):
    """
    Base class is for all agent
    Defines share LLM interaction, retries, logging and message handling.

    """
    def __init__ (
            self,
            llm_client,
            name: str,
            agent_type: str,
            system_prompt: str,
            max_retries: int = 3,
            temperature: float = 0.2,
            timeout: int = 60,
    ):
        self.id = str(uuid.uuid4())
        self.llm_client = llm_client
        self.name = name
        self.agent_type = agent_type
        self.system_prompt = system_prompt
        self.max_retries = max_retries
        self.temperature = temperature
        self.timeout = timeout

        self.logger = logging.getLogger(self.name)
        self.logger.setLevel(logging.INFO)
    
    # -------------------------------
    # Public Entry Point
    # -------------------------------
    def run(self,
            user_input: str,
            context: Optional[List[Dict[str, str]]] = None,
            metadata: Optional[Dict[str, Any]] = None
        ) -> str:
        """
        Main method called by Orchestrator
        Handles retries, formatting and execution

        """
        run_id = metadata.get("run_id") if metadata else "N/A"

        messages = self._build_messages(user_input, context)

        for attempt in range(1, self.max_retries + 1):
            try:

                self.logger.info(
                f"[run_id={run_id}] [{self.name}] Attempt {attempt}"
                )
                response = self._call_llm(messages)

                return self._postProcess(response)
            
            except Exception as e:

                self.logger.error(
                f"[run_id={run_id}] [{self.name}] Error on attempt {attempt}: {str(e)}"
                )

                if self._is_rate_limit_error(e):
                    self.logger.error(
                        f"[run_id={run_id}][{self.name}] Rate limit issues. Aborting retries."
                    )
                    raise

                if not self._is_retryable_error(e):
                    self.logger.error(
                        f"[run_id={run_id}][{self.name}] Non-retryable error. Aborting."
                    )
                    raise

                if attempt == self.max_retries:
                    self.logger.error(
                        f"[run_id={run_id}][{self.name}] Max retries reached."
                    )
                    raise

                sleep_time = 2 ** attempt
                self.logger.info(
                    f"[run_id={run_id}][{self.name}] Retrying in {sleep_time}s..."
                )
                time.sleep(sleep_time)

    # -------------------------------
    # Internal Methods
    # -------------------------------

    def _build_messages(self, 
                        user_input, 
                        context: Optional[List[Dict[str, str]]],
                        ) -> List[Dict[str, str]]:
        """
        Construct LLM compatible Messages.
        """
        messages = [{
            "role": "system",
            "content": self.system_prompt,
            "agent": self.agent_type,
            }]

        if context:
            messages.extend(context)
        
        messages.append({"role": "user", "content": user_input})

        return messages

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        """
        Centrelise LLM calling
        """
        response = self.llm_client.chat(
            messages = messages,
            temperature = self.temperature,
            timeout = self.timeout,
        )
        
        if response is None:
            raise RuntimeError("LLM returned None")
        
        return response

        
        
    def _postProcess(self, response: str) -> str:
        """ 
        Clean the response given by the LLM and validation
        """
        return response.strip()
    
    def _is_rate_limit_error(self, error: Exception) -> bool:
        msg = str(error).lower()

        return (
            "429" in msg
            or "rate limit" in msg
            or "quota" in msg
            or "resource_exhausted" in msg
        )
    
    def _is_retryable_error(self, error: Exception) -> bool:
        msg = str(error).lower()

        if self._is_rate_limit_error(msg):
            return False
        
        retryable_signals = (
            "timeout",
            "temporarily unavailable",
            "connection reset",
            "connection error",
            "5xx",
            "internal server error",
        )

        return Any(signal in msg for signal in retryable_signals)
        