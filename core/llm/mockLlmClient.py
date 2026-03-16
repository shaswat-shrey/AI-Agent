class MockLlmClient:
    """
    Agent-aware deterministic mock LLM client.

    Responsibilities:
    - Simulate LLM responses based on agent identity
    - No orchestration logic
    - No external API calls
    """

    def chat(self, messages, temperature=0.0, timeout=0):
        """
        Simulates an LLM chat call.

        Args:
            messages (list): LLM-style messages with optional agent metadata
            temperature (float): ignored
            timeout (int): ignored

        Returns:
            str: deterministic response
        """

        system_msg = messages[0]
        user_msg = messages[-1]

        agent = system_msg.get("agent", "unknown")
        user_prompt = user_msg["content"].lower()

        return self._dispatch(agent, user_prompt)

    # -------------------------
    # Internal Dispatch Router
    # -------------------------

    def _dispatch(self, agent: str, user_prompt: str) -> str:

        if agent == "planner":
            return self._planner_response(user_prompt)

        if agent == "coder":
            return self._coder_response(user_prompt)

        if agent == "debugger":
            return self._debugger_response(user_prompt)

        return self._fallback_response()

    # -------------------------
    # Agent-Specific Responses
    # -------------------------

    def _planner_response(self, user_prompt: str) -> str:
        return (
            '{\n'
            '  "task": "generate_code",\n'
            '  "language": "python"\n'
            '}'
        )

    def _coder_response(self, user_prompt: str) -> str:
        return (
            "def add(a, b):\n"
            "    return a + b\n\n"
            "print(add(2, 3))\n"
        )

    def _debugger_response(self, user_prompt: str) -> str:
        return (
            "x = 10\n"
            "print(x)\n"
        )

    def _fallback_response(self) -> str:
        return "print('MockLLM fallback response')"
