import logging
from typing import Dict
import uuid
import time

from core.agents.plannerAgent import PlannerAgent
from core.agents.coderAgent import CoderAgent
from core.agents.debuggerAgent import DebuggerAgent
from core.tools.codeExecutor import CodeExecutor
from core.memory.shortTermMemory import ShortTermMemory


class Orchestrator:
    """
    Orchestrator
    ------------
    Central controller of the multi-agent system.
    Manages planning, coding, execution, debugging, and retries.
    """

    def __init__(self, llm_client, max_debug_attempts: int = 2):
        self.logger = logging.getLogger("Orchestrator")
        self.logger.setLevel(logging.INFO)

        # Agents
        self.planner = PlannerAgent(llm_client)
        self.coder = CoderAgent(llm_client)
        self.debugger = DebuggerAgent(llm_client)

        # Tools
        self.executor = CodeExecutor()

        # Memory
        self.memory = ShortTermMemory()

        # Limits
        self.max_debug_attempts = max_debug_attempts

    # -------------------------
    # PUBLIC ENTRY POINT
    # -------------------------
    def execute(self, user_input: str) -> Dict:
        """
        Main system entry point.

        """
        run_id = str(uuid.uuid4())[:8]
        start_time = time.time()

        self.logger.info(f"[run_id={run_id}] Execution started")

        self.memory.add("assistant", user_input)
        # Planning
        try:
            plan = self._plan(user_input, run_id)

            # Routing
            if plan["task"] == "generate_code":
                output = self._handle_code_generation(user_input, plan, run_id)
            else:
                raise ValueError(f"Unsupported task: {plan['task']}")

            self.logger.info("Execution Completed Successfully")
            duration = round(time.time() - start_time, 3)
            self.logger.info(
                f"[run_id={run_id}] Execution completed in {duration}s"
            )

            return {
                "status": "success",
                "run_id": run_id,
                "plan": plan,
                "output": output,
            }
        
        except Exception as e:
            duration = round(time.time() - start_time, 3)
            error_info = self._classify_error(e)

            self.logger.error(
                f"[run_id={run_id}] Execution failed after {duration}s: {str(e)}"
            )
            
            return {
            "run_id": run_id,
            "status": "error",
            "error_type": error_info["error_type"],
            "message": error_info["message"],
            }

    # -------------------------
    # INTERNAL STEPS
    # -------------------------
    def _plan(self, user_input: str, run_id: str) -> Dict:

        self.logger.info("Planning phase started")

        plan = self.planner.plan(user_input,
                                 context = self.memory.context(),
                                 metadata = {"run_id": run_id}
                                )
        
        self.logger.info(f"Plan decided: {plan}")

        return plan

    def _handle_code_generation(self, user_input: str, plan: Dict, run_id: str) -> str:
        """
        Handles code generation, execution and debugging loop.
        """
        self.logger.info("Routing to CoderAgent")

        code = self.coder.generate_code(user_input,
                                        plan, 
                                        context = self.memory.context(),
                                        metadata={"run_id": run_id}
                                        )

        # Execution + Debug loop
        for attempt in range(1, self.max_debug_attempts + 2):

            self.logger.info(f"Execution attempt {attempt}")

            success, result = self.executor.execute(code)

            if success:
                self.logger.info("Code executed successfully")
                self.memory.add("assistant", code)
                return code

            self.logger.warning("Execution failed")
            self.logger.warning(result)

            if attempt > self.max_debug_attempts:
                raise RuntimeError(
                    "Maximum debug attempts exceeded"
                )

            self.logger.info("Routing to DebuggerAgent")
            code = self.debugger.fix(code, result, self.memory.context(), metadata={"run_id": run_id})

        raise RuntimeError("Unreachable execution state")
    
    def _classify_error(self, error: Exception) -> dict:
        msg = str(error).lower()

        if "429" in msg or "rate limit" in msg or "quota" in msg:
            return {
                "error_type": "rate_limit",
                "message": "LLM quota exceeded. Try again later."
            }

        if "json" in msg or "schema" in msg:
            return {
                "error_type": "validation",
                "message": "Invalid structured output from agent."
            }

        if "syntaxerror" in msg or "traceback" in msg:
            return {
                "error_type": "execution",
                "message": "Generated code failed during execution."
            }

        return {
            "error_type": "internal",
            "message": "Unexpected internal error occurred."
        }