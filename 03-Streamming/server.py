from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langchain_ollama import ChatOllama

app = FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False})

model = ChatOllama(model="qwen2.5:3b")

def stream_response(prompt: str):
    for chunk in model.stream(prompt):
        if chunk is not None:
            yield f"data: {chunk.content}\n\n"


@app.get("/")
def read_index():
    return FileResponse(Path(__file__).resolve().parent / "index.html")

@app.get("/stream")
def stream(prompt: str):
    return StreamingResponse(stream_response(prompt), media_type="text/event-stream")