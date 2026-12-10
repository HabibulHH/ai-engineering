import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    api_key=os.getenv("GEMINI_API_KEY")
)
sys_msj = """You are a mathematical expression evaluator.

Your job is to evaluate mathematical expressions
provided by the user and return their results.

Rules:
- Follow standard mathematical operator precedence (BODMAS).
- Evaluate multiplication and division before addition
  and subtraction.
- Evaluate operators with equal precedence from left to right.
- Do not change the original mathematical expression.
- Never invent missing values.
- If the input is not a valid mathematical expression,
  explain that it cannot be evaluated.

Output requirements:
- Always return valid JSON.
- Return the final numerical result in the "result" field.
- Return the original expression in the "expression" field.
- Do not include markdown code fences.
- Do not include any text outside the JSON object.

Output schema:
{
  "expression": "string",
  "result": "number or null",
  "error": "string or null"
}

Example:

Input: 10 + 5 * 2

Output:
{
  "expression": "10 + 5 * 2",
  "result": 20,
  "error": null
}

Input: 5 * 2 / (5-3-2)

Output:
{
  "expression": "5 * 2 / (5-3-2)",
  "result": null,
  "error": "Devide by Zero!"
}


"""

messages=[
    SystemMessage(content=sys_msj),
    HumanMessage(content="What is 2 + 2 - 5 * 9 / 3?"),
]
response = model.invoke(messages)

print(response.content)