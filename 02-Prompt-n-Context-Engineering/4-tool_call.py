# What is 2 + 2 - 5 * 9 / 3?
import json
import os
import re
from dotenv import load_dotenv
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, model_validator
from typing import Literal
from langchain_core.tools import tool

load_dotenv()

# model = ChatGoogleGenerativeAI(
#     model="gemini-3.8-flash",
#     api_key=os.getenv("GEMINI_API_KEY")
# )

model = ChatOllama(
    model="qwen3:4b",
    temperature=0
)


class InitializationResponseModel(BaseModel):
    state: Literal["REDUCE", "ERROR"]
    updated_expression: str | None
    error: str | None

    @model_validator(mode="after")
    def validate_response(self):
        if self.state == "REDUCE":
            if not self.updated_expression:
                raise ValueError("Invalid REDUCE response")
        elif self.state == "ERROR":
            if not self.error:
                raise ValueError("Invalid ERROR response")
        return self

@tool
def addition(a: float, b: float, selected_expression: str) -> float:
    """Add two numbers."""
    return a + b

@tool
def subtraction(a: float, b: float, selected_expression: str) -> float:
    """Subtract the second number from the first."""
    return a - b

@tool
def multiplication(a: float, b: float, selected_expression: str) -> float:
    """Multiply two numbers."""
    return a * b

@tool
def division(a: float, b: float, selected_expression: str) -> float:
    """Divide the first number by the second."""
    if b == 0:
        raise ValueError("Division by zero is not allowed.")
    return a / b

tools = [addition, subtraction, multiplication, division]

tools_dict = {tool.name: tool for tool in tools}

"""
{
    "addition": addition,
    "subtraction": subtraction,
    "multiplication": multiplication,
    "division": division
}
"""

intialization_client = model.with_structured_output(InitializationResponseModel)
reduction_client = model.bind_tools(tools)

INITIALIZATION_PROMPT = """
Your task is to prepare the user's mathematical expression
for step-by-step evaluation.


RULES:
1. Extract the mathematical expression from the user's input.
2. Normalize it if necessary.
3. DO NOT perform any calculations.
4. DO NOT simplify or evaluate any part of the expression.
5. Return the original mathematical expression in a normalized form.
6. Return the raw JSON object without any additional text or formatting.

Return ONLY valid JSON using this structure:


{
    "state": "REDUCE",
    "updated_expression": "normalized expression",
    "error": null
}


If the input is invalid, return:


{
    "state": "ERROR",
    "updated_expression": null,
    "error": "Explanation of the error"
}
"""

TOOL_CALLING_PROMPT = """
You are an expression-solving assistant.


Your responsibility is to identify the next operation
in a mathematical expression and delegate its execution
to the appropriate external tool.


IMPORTANT:
You MUST NOT calculate anything yourself.


AVAILABLE TOOLS:
- add
- subtract
- multiply
- divide


RULES:


1. Follow BODMAS.
2. Select exactly ONE binary operation at a time.
3. For multiplication and division, follow left-to-right
   order when they have equal precedence.
4. For addition and subtraction, follow left-to-right
   order when they have equal precedence.
5. Select the correct tool for the operation.
6. Provide the two operands as arguments a and b.
7. Provide the exact operation substring from the
   current expression as selected_expression.
8. Never calculate the result yourself.
9. Wait for the tool result before proceeding.
10. After receiving the result, use the updated expression
    supplied by the application to select the next operation.


When the expression contains no remaining operations,
provide the final answer in natural language.


Always make only ONE tool call per iteration.
"""

def format_number(number: float) -> str:
    """Avoid unnecessary .0 in integer results."""
    if number.is_integer():
        return str(int(number))
    return str(number)




def update_expression(expression, tool_name, args, result):
    """
    Validate the selected operation and replace it
    with the actual tool result.
    """


    selected = args["selected_expression"] # 45, kfjkdf


    pattern = (
        r"^\s*(-?\d+(?:\.\d+)?)"
        r"\s*([+\-*/])\s*"
        r"(-?\d+(?:\.\d+)?)\s*$"
    )


    match = re.fullmatch(pattern, selected)


    if not match:
        raise ValueError(
            f"Invalid operation expression: {selected}"
        )


    a = float(match.group(1))
    operator = match.group(2)
    b = float(match.group(3))


    expected_operators = {
        "addition": "+",
        "subtraction": "-",
        "multiplication": "*",
        "division": "/"
    }


    if operator != expected_operators[tool_name]:
        raise ValueError("Tool does not match selected operation.")


    if a != float(args["a"]) or b != float(args["b"]):
        raise ValueError("Tool arguments do not match the expression.")


    if selected not in expression:
        raise ValueError(
            "Selected operation does not exist in the current expression."
        )


    return expression.replace(
        selected,
        format_number(float(result)),
        1
    )


user_input = "What is 2 + 2 - 5 * 9 / 3?"


messages=[
    SystemMessage(content=INITIALIZATION_PROMPT),
    HumanMessage(content=user_input),
]

response = intialization_client.invoke(messages)
print(response)


state = response.state
expression = response.updated_expression

if state == "ERROR":
    print(response.error)
    exit()

messages=[
    SystemMessage(content=TOOL_CALLING_PROMPT),
    HumanMessage(content=expression),
]

MAX_ITERATIONS = 30
STEP_COUNT = 0

while True:
    if STEP_COUNT >= MAX_ITERATIONS:
        print("Maximum iterations reached. The expression may be too complex to evaluate.")
        break

    ai_response = reduction_client.invoke(messages)
    print(ai_response)

    messages.append(ai_response)

    if not ai_response.tool_calls:
        print("No tool calls detected. Final answer :", expression)

    if len(ai_response.tool_calls) > 1:
        print("Error: More than one tool call detected. Only one tool call is allowed per iteration.")
        break

    tool_call = ai_response.tool_calls[0]
    tool_name = tool_call.get("name")
    tool_args = tool_call.get("args", {})
    tool_id = tool_call.get("id")

    print(f"Tool Call Detected: {tool_name} with args {tool_args}")

    if tool_name not in tools_dict:
        print(f"Error: Tool '{tool_name}' is not recognized.")
        break

    tool_result = tools_dict[tool_name].invoke(tool_args)

    expression = update_expression(expression, tool_name, tool_args, tool_result)

    print(f"Updated Expression: {expression}")

    messages.append(ToolMessage(content=tool_result, tool_call_id=tool_id))

    messages.append(HumanMessage(content=                
                f"The tool successfully returned {tool_result}.\n"
                f"The application updated the expression to: "
                f"{expression}\n"
                f"Select the next operation, or provide the final "
                f"answer if no operations remain."
    ))

    STEP_COUNT += 1

if STEP_COUNT >= MAX_ITERATIONS:
    print("Maximum iterations reached. The expression may be too complex to evaluate.")
