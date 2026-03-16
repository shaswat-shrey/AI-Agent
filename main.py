import logging
from core.llm.llmClient import LLMClient
from core.orchestration.orchestrator import Orchestrator
from core.llm.mockLlmClient import MockLlmClient
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
)

DEV_MODE = False

def main():
    if DEV_MODE:
        llm_client = MockLlmClient()
        orchestrator = Orchestrator(llm_client)

        response = orchestrator.execute(
            "write a code two add two numbers!"
        )

        print(response)

    else:
        llm_client = LLMClient()        
        orchestrator = Orchestrator(llm_client)

        response = orchestrator.execute(
            "do not use recursive method and add comments"
        )
        if response["status"] == "success":
            print(response["output"])
        else:
            print(f"[{response['error_type']}] {response['message']}")


if __name__ == "__main__":
    main()
