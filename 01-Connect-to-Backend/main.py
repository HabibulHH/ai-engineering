import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Load GEMINI_API_KEY from .env file
load_dotenv()

# Initialize FastAPI application
app = FastAPI(
    title="Minimal Gemini LLM Backend",
    description="A minimal and beginner-friendly FastAPI backend using LangChain and Gemini",
    version="1.0.0"
)

# 2. Define Request and Response schemas with validation
class ChatRequest(BaseModel):
    message: str = Field(..., description="The input message for the LLM")

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        trimmed = v.strip()
        if not trimmed:
            raise ValueError("Message cannot be empty or contain only whitespace.")
        return trimmed

class ChatResponse(BaseModel):
    reply: str

# Retrieve GEMINI_API_KEY
gemini_api_key = os.getenv("GEMINI_API_KEY")

# Model name configuration (defaults to gemini-3.6-flash as requested)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

# Helper function to get the LangChain LLM instance
def get_llm():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="GEMINI_API_KEY is not configured in .env or environment variables."
        )
    try:
        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=api_key,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to initialize Gemini model: {str(e)}"
        )

# 3. Create POST /chat endpoint
@app.post("/chat", response_model=ChatResponse, summary="Send message to Gemini LLM")
async def chat(request: ChatRequest):
    """
    Accepts JSON: {"message": "..."}
    Returns JSON: {"reply": "..."}
    """
    llm = get_llm()
    try:
        # Invoke LangChain model
        response = llm.invoke(request.message)

        # Normalize content to string (handles both string and multi-part content list)
        if isinstance(response.content, str):
            reply_text = response.content
        elif isinstance(response.content, list):
            reply_text = "".join(
                item["text"] if isinstance(item, dict) and "text" in item else str(item)
                for item in response.content
            )
        else:
            reply_text = str(response.content)

        return ChatResponse(reply=reply_text)
    except Exception as e:
        # Error handling for LLM API invocation
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error communicating with Gemini LLM: {str(e)}"
        )

@app.get("/health", summary="Health check endpoint")
async def health():
    return {"status": "ok", "model": GEMINI_MODEL}
