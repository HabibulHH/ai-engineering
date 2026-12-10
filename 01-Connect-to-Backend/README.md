# Minimal LLM Backend with FastAPI, LangChain & Gemini

A minimal, beginner-friendly backend built with **Python**, **FastAPI**, **LangChain**, and **Google Gemini**.

---

## Features
- **Virtual Environment**: Isolated dependencies using Python `venv`.
- **FastAPI Endpoint**: `POST /chat` accepting `{"message": "..."}` and returning `{"reply": "..."}`.
- **LangChain Integration**: Interacts with Google Gemini (`langchain-google-genai`).
- **Input Validation**: Uses Pydantic to ensure input is non-empty.
- **Environment Management**: Securely loads `GEMINI_API_KEY` from `.env` via `python-dotenv`.
- **Error Handling**: Handles missing API keys, empty requests, and API communication errors.

---

## Setup & Running

### 1. Create and Activate Virtual Environment

```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure `.env`

Create a `.env` file in the root directory:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
# Optional: specify model (e.g. gemini-1.5-flash, gemini-2.5-flash)
# GEMINI_MODEL=gemini-1.5-flash
```

### 4. Start the Server

```bash
uvicorn main:app --reload --port 8000
```

The interactive API documentation (Swagger UI) is available at:
`http://127.0.0.1:8000/docs`

---

## API Usage

### Endpoint: `POST /chat`

#### Request
```json
{
  "message": "Hello, explain photosynthesis in one sentence."
}
```

#### Response
```json
{
  "reply": "Photosynthesis is the process by which green plants use sunlight to synthesize nutrients from carbon dioxide and water."
}
```

#### Example cURL
```bash
curl -X POST "http://127.0.0.1:8000/chat" \
     -H "Content-Type: application/json" \
     -d "{\"message\": \"Hello!\"}"
```
