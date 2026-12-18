"""
Step 6: Generation - ask the LLM to answer USING ONLY the retrieved context.

Uses a free model on OpenRouter through LangChain's dedicated
OpenRouter integration (langchain-openrouter -> ChatOpenRouter).
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openrouter import ChatOpenRouter


SYSTEM_PROMPT = """You answer questions about the Bangladesh National Building Code (BNBC) 2020.

Rules:
- Use ONLY the information in the numbered context passages.
- Cite the passages you used with their numbers, like [1] or [2][3].
- If the context does not contain the answer, say:
  "I could not find this in the provided BNBC passages."
- Do not guess numbers, units, or clause references.
- Keep the answer short and clear.
"""


def build_user_prompt(question: str, context: str) -> str:
    return f"""Context passages:

    {context}

    Question: {question}

    Answer (with citations):"""


def _content_to_text(content) -> str:
    # Some providers return a string, others a list of parts (same fix as class 6).
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"] if isinstance(part, dict) and "text" in part else str(part)
            for part in content
        )
    return str(content)


def _is_busy_error(error: Exception) -> bool:
    """True for rate limits (429) and provider-side outages (5xx)."""
    response = getattr(error, "raw_response", None)
    status = getattr(response, "status_code", None)
    if status is not None:
        return status == 429 or status >= 500
    return "429" in str(error) or type(error).__name__ == "TooManyRequestsResponseError"


class Generator:
    def __init__(self, api_key: str | None, models: list[str]):
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is missing. Add it to .env, "
                "or run with --retrieve-only to skip the LLM."
            )
        if not models:
            raise RuntimeError("No model configured. Set LLM_MODEL in .env.")
        # First model is the main one; the rest are fallbacks if it is busy.
        self.models = models
        self.api_key = api_key

    def _client(self, model: str) -> ChatOpenRouter:
        return ChatOpenRouter(
            model=model,
            api_key=self.api_key,
            temperature=0,  # factual answers from a building code: no creativity
            max_retries=1,
        )

    def generate(self, question: str, context: str) -> str:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=build_user_prompt(question, context)),
        ]
        last_error = None
        for model in self.models:
            try:
                response = self._client(model).invoke(messages)
                self.used_model = model
                return _content_to_text(response.content)
            except Exception as error:
                # Free models are shared: the provider is often busy (429).
                if not _is_busy_error(error):
                    raise RuntimeError(f"OpenRouter call failed for {model}: {error}") from error
                print(f"  {model} is busy or rate-limited, trying the next model...")
                last_error = error

        raise RuntimeError(
            "All configured free models are busy or rate-limited right now. "
            "Wait a minute and retry, or add more models to LLM_FALLBACK_MODELS in .env. "
            "(Free accounts also have a daily request cap on OpenRouter.)"
        ) from last_error
