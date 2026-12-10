from langchain_ollama import ChatOllama

model = ChatOllama(model="qwen2.5:3b")

for chunk in model.stream("Write a short story about a robot learning to love."):
    if chunk is not None:
        print(chunk.content, end="", flush=True)