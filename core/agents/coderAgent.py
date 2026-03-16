from typing import Dict
from core.agents.baseAgent import BaseAgent

class CoderAgent(BaseAgent):
    """
    Coder Agent
    -------------------------
    Genarate Source Code based on validated plan
    """ 
    def __init__(self, llm_client):
        system_prompt = """

You are a Coder Agent in a Multi Agent AI System

You may receive prior context including earlier code.
Use it to modify or extend existing code when appropriate.

Your responsibilites are:
- Generate clean, clear, productoion quality code
- Follow best practices
- Do Note exaplain the code
- Do not include Markdowm
- Do not include comments unless it is necessary
- OUTPUT only Code

Rules to follow:
- Language will always be python
- Use standard libraires unless its specified

"""
        super().__init__(
            llm_client = llm_client,
            name = "CoderAgent",
            agent_type = "coder",
            system_prompt = system_prompt,
            max_retries = 3,
            temperature = 0.2,    #Flexibility
            timeout = 120,
        )

    def role_description(self) -> str:
        return "Generate Python source Code based on Planner Output"

    def generate_code(self, user_input: str, plan: Dict, context, metadata) -> str:
        """
        Generate code based on planner's Decision
        """
        if plan["task"] != "generate_code":
            raise ValueError(
                f"CoderAgent cannot handle task: {plan['task']}"
                )
        
        prompt = self._build_coding_prompt(user_input, context)

        code = super().run(prompt, context, metadata)

        return self._validate_code(code)
    
    # -------------------------
    # INTERNAL HELPERS
    # -------------------------
    def _build_coding_prompt(self, user_input: str, context) -> str:
        """
        Build prompt for code generation.
        """
        return f"""
        Generate Python code for the following request.

        USER REQUEST:
        {user_input}

        PRIOR CONTEXT:
        {context}


        OUTPUT:
        - Code only
        - No explanations
        """

    def _validate_code(self, code: str) -> str:
        """
        Basic validation to prevent empty or junk output.
        """
        if not code.strip():
            raise ValueError("CoderAgent generated empty code")

        return code.strip()
