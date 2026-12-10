# What is 2 + 2 - 5 * 9 / 3?
import json
import os
from dotenv import load_dotenv
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, model_validator
from typing import Literal

load_dotenv()

# model = ChatGoogleGenerativeAI(
#     model="gemini-3.8-flash",
#     api_key=os.getenv("GEMINI_API_KEY")
# )

model = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

class Operation(BaseModel):
    selected_expression: str
    result: float

class ReductionResponseModel(BaseModel):
    state: Literal["REDUCE", "OUTPUT", "ERROR"]
    operation: Operation | None
    updated_expression: str | None
    answer: float | None
    error: str | None

    @model_validator(mode="after")
    def validate_response(self):
        if self.state == "REDUCE":
            if not self.operation or not self.updated_expression:
                raise ValueError("Invalid REDUCE response")
        elif self.state == "OUTPUT":
            if not self.answer:
                raise ValueError("Invalid OUTPUT response")
        elif self.state == "ERROR":
            if not self.error:
                raise ValueError("Invalid ERROR response")
        return self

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

intialization_client = model.with_structured_output(InitializationResponseModel)
reduction_client = model.with_structured_output(ReductionResponseModel)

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
REDUCTION_PROMPT = """
You are a mathematical expression solver.


Your task is to solve a mathematical expression
one atomic operation at a time.


RULES:
1. Follow BODMAS order of operations.
2. Select ONLY ONE binary operation at a time.
3. The selected operation must be the next valid operation
   according to BODMAS.
4. Calculate that operation correctly.
5. Replace ONLY that operation with its result.
6. Preserve all other parts of the expression.


STATE TRANSITIONS:


- If the updated expression still contains mathematical
  operations, return state "REDUCE".


- If the updated expression has become a single number,
  return state "OUTPUT" immediately.
  Put that final number in the "answer" field.


- Never return "REDUCE" if the expression is already
  a single number.


- Never select an operation that has already been resolved.


Return ONLY valid JSON.


For REDUCE, use:


{
    "state": "REDUCE",
    "operation": {
        "selected_expression": "5 * 2",
        "result": 10
    },
    "updated_expression": "3 + 10",
    "answer": null,
    "error": null
}


For OUTPUT, use:


{
    "state": "OUTPUT",
    "operation": {
        "selected_expression": "4 - 15",
        "result": -11
    },
    "updated_expression": "-11",
    "answer": -11,
    "error": null
}


For ERROR, use:


{
    "state": "ERROR",
    "operation": null,
    "updated_expression": null,
    "answer": null,
    "error": "Explanation of the error"
}
"""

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

MAX_ITERATIONS = 30
STEP_COUNT = 0

while state == "REDUCE" and STEP_COUNT < MAX_ITERATIONS:
    messages=[
        SystemMessage(content=REDUCTION_PROMPT),
        HumanMessage(content=expression),
    ]
    response = reduction_client.invoke(messages)
    
    print(response) 
    state = response.state
    STEP_COUNT += 1



    if state == "REDUCE":
        print("Step", STEP_COUNT, ":", response.operation.selected_expression, "=", response.operation.result)
        expression = response.updated_expression
    if state == "ERROR":
        print(response.error)
        retry_count = 0
        while retry_count < 3:
            print("Retrying...")
            messages.append(HumanMessage(content=f"""
            {expression}
            Previous error: {response.error}
            Please fix the error and provide a valid response in the correct JSON format.
            """))
            response = reduction_client.invoke(messages)
            print(response)
            state = response.state
            if state != "ERROR":
                break
            retry_count += 1
        exit()
    elif state == "OUTPUT":
        print("Final Result:", response.answer)
        exit()

if STEP_COUNT >= MAX_ITERATIONS:
    print("Maximum iterations reached. The expression may be too complex to evaluate.")
