import subprocess
import tempfile
import sys
import os
from typing import Tuple

class  CodeExecutor():
    """
    CodeExecutor
    ------------
    Safely executes Python code in an isolated subprocess.
    Returns execution status and captured output/error.
    
    """
    def __init__(self, timout: int = 5):
        self.timeout = timout

    def execute(self, code: str) -> Tuple[bool, str]:
        """
        Execute Python code safely.

        Returns:
            (success, output_or_error)
        """
        with tempfile.NamedTemporaryFile(
            mode = "w",
            suffix = ".py",
            delete = False
        ) as temp_py_file:
            temp_py_file.write(code)
            temp_file_path = temp_py_file.name

        try: 
            result = subprocess.run(
                [sys.executable, temp_file_path],
                capture_output= True,
                text= True,
                timeout=self.timeout,
            )
            if result.returncode == 0:
                return True, result.stdout.strip()

            return False, result.stderr.strip()
        
        except subprocess.TimeoutExpired:
            return False, "Execution Timed Out"
        
        finally:
            try:
                os.remove(temp_file_path)
            except OSError:
                pass