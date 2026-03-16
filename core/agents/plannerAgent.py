import json
import re
from typing import Dict, Any, Optional, List

from core.agents.baseAgent import BaseAgent

class PlannerAgent(BaseAgent):
    """ 
    Planner Agent
    ----------------------
    Decides what task should be done next
    Follows STRICT JSON Format
    Does not generate Code

    """

    def __init__(self, llm_client):
        system_prompt = """
You are a STRICT Planner Agent in a Multi-Agent AI System.

Your job:
- Determine if the user's intent is CODE GENERATION.
- If and ONLY if the intent is code generation, output a plan.
- Otherwise, FAIL.

SUPPORTED TASKS:
- generate_code
- handle context 

STRICT OUTPUT RULES:
- Output ONLY valid JSON
- Do NOT explain
- Do NOT add text outside JSON

FAILURE RULE (CRITICAL):
- If the user request is NOT about generating code,
  output EXACTLY this JSON and NOTHING ELSE:

{
  "error": "unsupported_intent"
}

SUCCESS FORMAT:
{
  "task": "generate_code",
  "language": "python"
  "memory: "context"
}
"""
        super().__init__(
                llm_client = llm_client,
                name = "Planner Agent",
                agent_type= "planner",
                system_prompt = system_prompt,
                max_retries = 3,
                temperature = 0.0,
                timeout = 60
        )
    
    def role_description(self) -> str:
        return "Analyze user input and outputs a structured execution plan"
    
    def plan(self,
            user_input: str,
            context: Optional[List[Dict[str, str]]] = None,
            metadata: Optional[Dict[str, Any]] = None,
        ):

        """
        Public Method used by Orchestrator
        Return a validated planned journey
        """

        raw_response = self.run(user_input=user_input,
                                context=context, 
                                metadata = metadata)

        plan = self._parse_json(raw_response)
        self._validate_json(plan)

        return plan
    
    # -------------------------------
    # INSIDE HELPERS
    # -------------------------------

    def _parse_json(self, response: str) -> Dict:
        """
        Safely parse LLM output into JSON
        """
        cleaned = response.strip()
        cleaned = re.sub(r"```(json)?", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.replace("```", "").strip()

    # Try direct JSON parse
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Try extracting JSON block
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        raise ValueError("LLM returned unsupported response format")
        
    def _validate_json(self, plan: Dict):

        """
        Validate the schemma strictly
        """
        if "error" in plan:
            raise ValueError(f"Planner rejected input: {plan['error']}")

        required_keys = {"task", "language", "memory"}

        if not isinstance(plan, Dict):
            raise ValueError("Planner Agent ouput is not a Dictionary")
        
        if not required_keys.issubset(plan.keys()):
            raise ValueError(
                f"Planner Agent output missing required keys: {required_keys}"
            )
        
        if plan["task"] !="generate_code":
            raise ValueError(f"Unsupported task: {plan['task']}")
        
        if plan["language"] != "python":
            raise ValueError(f"Unsupported language: {plan['language']}")
        
        