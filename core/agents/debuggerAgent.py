from core.agents.baseAgent import BaseAgent

class DebuggerAgent(BaseAgent):
    """
    DebuggerAgent
    -------------
    Analyzes runtime errors and fixes the generated code.
    Outputs corrected Python code ONLY.
    """

    def __init__(self, llm_client):
        system_prompt = """
You are a Debugger Agent in a multi-agent AI system.

Your responsibilities:
- Analyze Python code and the associated error message
- Identify the root cause of the error
- Return a corrected version of the code

Strict rules:
- Output ONLY valid Python code
- Do NOT explain the fix
- Do NOT include markdown
- Do NOT include comments unless absolutely necessary
- Preserve original structure where possible
"""

        super().__init__(
            llm_client=llm_client,
            name="DebuggerAgent",
            agent_type = "debugger",
            system_prompt=system_prompt,
            temperature=0.0,    # maximum determinism
            max_retries=3,
            timeout=120,
        )

    def role_description(self) -> str:
        return "Fixes Python code based on runtime or syntax errors."

    def fix(self, code: str, error_message: str, context, metadata) -> str:
        """
        Fix the given Python code using the provided error message.
        """
        prompt = self._build_debug_prompt(code, error_message)

        fixed_code = super().run(prompt, context, metadata)

        return self._validate_code(fixed_code)

    # -------------------------
    # INTERNAL HELPERS
    # -------------------------
    def _build_debug_prompt(self, code: str, error_message: str) -> str:
        """
        Construct prompt for debugging.
        """
        return f"""
The following Python code contains an error.

CODE:
{code}

ERROR MESSAGE:
{error_message}

Return a corrected version of the code.
"""

    def _validate_code(self, code: str) -> str:
        """
        Basic validation to ensure debugger returns usable code.
        """
        if not code.strip():
            raise ValueError("DebuggerAgent returned empty code")

        return code.strip()
