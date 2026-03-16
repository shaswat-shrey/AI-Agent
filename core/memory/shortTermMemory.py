from typing import Dict, List, Any
import time
from collections import deque

class ShortTermMemory():
    """
    Short Term Memory
    -----------------------
    Help to retain the context of the chat(

    """
    def __init__(self, maxItems: int = 10):
        self.maxItems = maxItems
        self.buffer = deque(maxlen = maxItems)

    def add(self, role: str, content: str):
        self.buffer.append({
            "role": role,
            "content": content,
            "time": time.time(),
        })

    def context(self) -> List[Dict[str, str]]:
        """
        Returns memory in LLM-compatible format.
        """
        return  [
            {"role": item["role"], "content": item["content"]}
            for item in self.buffer
        ]
    
    def clear(self):
        self.buffer.clear()
        