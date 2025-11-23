"""
Code assistant for extracting and executing Python code from LLM responses.
Mostly for math problem solving.
"""
import os
import re
import math
import tempfile
import subprocess
from typing import *
import logging
import requests
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
from typing import *
from .config import ExperimentConfig

class AnswerExtractor:
    @staticmethod
    def extract_python_code(text: str) -> List[str]:
        pattern = r"```python\s*(.*?)\s*```"
        matches = re.findall(pattern, text, re.DOTALL)
        res = [matches[-1]] if matches else []
        if not res:
            # add ``` at end, possibly because of max token limit
            pattern1 = r"```python\s*(.*)"
            matches1 = re.findall(pattern1, text, re.DOTALL)
            res = [matches1[-1]] if matches1 else []
        return res

    @staticmethod
    def process_python_code(query: str) -> Tuple[str, int]:
        query = "import math\nimport numpy as np\nimport sympy as sp\n" + query
        current_rows = query.strip().split("\n")
        new_rows = []
        new_rows_codes = []

        for row in current_rows:
            stripped_row = row.strip()
            new_rows.append(row)
            if stripped_row and not stripped_row.startswith("#"):
                new_rows_codes.append(stripped_row)

        ans = "\n".join(new_rows)
        return ans

    @staticmethod
    def extract_boxed_text(text: str) -> int:
        pattern = r"oxed{(.*?)}"
        matches = re.findall(pattern, text)
        if matches:
            return AnswerExtractor.canonicalize_number(matches[-1])
        return None

    @staticmethod
    def canonicalize_number(content: str) -> int:
        try:
            num = int(content)
            return num % 1000
        except ValueError:
            try:
                # try to convert it to int
                num = int(float(content))
                if math.isinf(num):
                    print(f"Parsed infinite value from {content}.")
                return num % 1000
            except (ValueError, OverflowError):
                return None


class PythonREPL:
    """Python code execution environment"""

    def __init__(self, timeout=20):
        self.timeout = timeout

    def __call__(self, query: str) -> Tuple[bool, str]:
        temp_dir = '/tmp/'            
        temp_file_path = os.path.join(temp_dir, "tmp.py")
        with open(temp_file_path, "w", encoding="utf-8") as f:
            f.write(query)

        try:
            python_cmd = "python3"

            checkPython3 = subprocess.run(f"{python_cmd} -c 'import numpy; import sympy; import math'", 
                shell=True, capture_output=True, text=True)
            
            if checkPython3.returncode != 0:
                python_cmd = "python"
            result = subprocess.run(
                [python_cmd, temp_file_path],
                capture_output=True,
                check=False,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return False, f"Execution timed out after {self.timeout} seconds."

        stdout = result.stdout.strip()
        stderr = result.stderr.strip()

        if result.returncode == 0:
            return True, stdout
        else:
            # Process the error message to remove the temporary file path
            error_lines = stderr.split("\n")
            cleaned_errors = []
            for line in error_lines:
                if temp_file_path in line:
                    # Remove the path from the error line
                    line = line.replace(temp_file_path, "<temporary_file>")
                cleaned_errors.append(line)
            cleaned_error_msg = "\n".join(cleaned_errors)
            # Include stdout in the error case
            combined_output = (
                f"{stdout}\n{cleaned_error_msg}" if stdout else cleaned_error_msg
            )
            return False, combined_output



def _try_parse_code_answer(answer_extractor, python_executor, text, previous_code=None) -> Tuple[int, str, str]:
    answer, code_exec_error, python_code = None, None, None
    try:
        # extract python code
        python_codes = answer_extractor.extract_python_code(text)
        if python_codes:
            python_code = answer_extractor.process_python_code(python_codes[-1])
            if previous_code is not None:
                if previous_code == python_code:
                    # same code as before, avoid infinite loop
                    return answer, "Repeated code execution failure.", python_code
                
            exec_success, exec_output = python_executor(python_code)
            if exec_success:
                answer = exec_output
                code_exec_error = None
            else:
                answer = None
                code_exec_error = exec_output
    except Exception as e:
        print(f"Error parsing code answer: {e}")
        code_exec_error = str(e)
        answer = -1
    return answer, code_exec_error, python_code


def _solve_math_question_using_code(system_prompt:str, user_prompt:str, question: str, port:int, max_new_tokens:int=128, max_completion_timeout:int=60, model_name:str='', previous_code=None, error=None) :
    
    if model_name.startswith('Qwen'):
        # disable thinking
        prompt_text = '/no_think ' + user_prompt.format(question=question)
    else:
        prompt_text = user_prompt.format(question=question)
    
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt_text}
    ]

    if previous_code is not None and error is not None:
        messages.append({"role": "assistant", "content": f"```python\n{previous_code}\n```"})
        messages.append({"role": "user", "content": f"Your code resulted in an error:\n```\n{error}\n```\nPlease fix the code and provide the correct answer."})

    # # Step 3: Generate response with topic-specific prompt
    data_json = {
        'messages':messages,
        "model": "LLaMA_CPP",
        "stream": False,
        "n_predict": max_new_tokens,
        'max_tokens': max_new_tokens,
        'max_completion_tokens': max_new_tokens,
        "cache_prompt": True,
        'temperature': 0.0,
        'top_k': 1,
        'min_p': 0.1,
    }
    completion = requests.post(
        url=f"http://localhost:{port}/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        json=data_json,
        timeout=int(max_completion_timeout)
    )
    output_text = completion.json()['choices'][0]['message']['content'].strip()
    output_text = output_text.replace('<end_of_turn>', '').strip()
    output_text = output_text.replace('<think>', '').replace('</think>', '').strip()

    return output_text

def solve_math_question_using_code(
        system_prompt:str, user_prompt:str, 
        question: str, port:int, model_name:str,
        max_new_tokens:int=128, 
        max_completion_timeout:int=60, 
    ):
    """Main function to solve math question using code execution."""
    response_text = _solve_math_question_using_code(
        system_prompt, user_prompt, 
        question, port, max_new_tokens, 
        max_completion_timeout, model_name
    )
    python_executor = PythonREPL()
    answer_extractor = AnswerExtractor()
    answer, code_exec_error, python_code = _try_parse_code_answer(
        answer_extractor, python_executor, response_text, previous_code=None)
    return answer, code_exec_error, python_code


def test_code_execution(config: ExperimentConfig):
    questions = [
        "Could you explain why matrices help solve { x + y = 5 ; x - y = 1 }?",
        "What kind of function has a graph that is a straight line?",

        "Jane's quiz scores were 98, 97, 92, 85 and 93. What was her mean score?\nChoose from list below: \n\tA. 92\n\tB. 93\n\tC. 94.5\n\tD. 95",

        "A worker on an assembly line takes 7 hours to produce 22 parts. At that rate how many parts can she produce in 35 hours?\nChoose from list below: \n\tA. 220 parts\n\tB. 770 parts\n\tC. 4 parts\n\tD. 110 parts",

        "Simplify and write the result with a rational denominator: $$\\sqrt{\\sqrt[3]{\\sqrt{\\frac{1}{729}}}}$$\nChoose from list below: \n\tA. \\frac{3\\sqrt{3}}{3}\n\tB. \\frac{1}{3}\n\tC. \\sqrt{3}\n\tD. \\frac{\\sqrt{3}}{3}",

        "Maria spends $9 on lunch each day she is at work. To find how much money she spends on lunch during a 5-day work week she multiplies 5 \u00d7 9. How much money does Maria spend on lunch during a 5-day work week?\nChoose from list below: \n\tA. $40 \n\tB. $45 \n\tC. $50 \n\tD. $59 ",

        "An investment of $\\$$10,000 is made in a government bond that will pay 6$\\%$ interest compounded annually. At the end of five years, what is the total number of dollars in this investment? Express your answer to the nearest whole number.",

        "The range of the function $g(x) = \\frac{2}{2+4x^2}$ can be written as an interval $(a,b]$. What is $a+b$?",

        "In the polynomial $(ax^6+bx^8+cx^3+d)(x^5+ex^4+f)(x^2+gx+h)$, letters $a$ through $h$ are all nonzero constants. What is the degree of the polynomial?"
    ]

    def run_single_test(i):
        answer, code_exec_error, python_code = solve_math_question_using_code(
            system_prompt = config.Routers.Math.PYTHON_SYSTEM_PROMPT,
            user_prompt = config.Routers.Math.PYTHON_PROMPT,
            question = questions[i],
            port = config.Routers.Math.PORTS[0],
            model_name = config.PORT_TO_MODEL[config.Routers.Math.PORTS[0]],
            max_new_tokens = config.Routers.Math.MAX_NEW_TOKENS,
            max_completion_timeout = config.COMPLETION_REQUEST_TIMEOUT
        )
        print("\nExtracted Python Code:")
        print(python_code)
        print("\nExecution Error (if any):")
        print(code_exec_error)
        print("\nFinal Answer:")
        print(answer)

    run_single_test(0)
    
