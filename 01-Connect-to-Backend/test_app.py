from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model"] == "gemini-3.6-flash"
    print("✓ Health check passed:", data)

def test_validation_empty_message():
    # Empty string should fail validation
    response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422
    print("✓ Validation passed for empty message (422 Unprocessable Entity)")

def test_validation_whitespace_message():
    # Whitespace only should fail validation
    response = client.post("/chat", json={"message": "   "})
    assert response.status_code == 422
    print("✓ Validation passed for whitespace-only message (422 Unprocessable Entity)")

def test_validation_missing_field():
    # Missing 'message' field
    response = client.post("/chat", json={})
    assert response.status_code == 422
    print("✓ Validation passed for missing field (422 Unprocessable Entity)")

def test_chat_success():
    # Valid request
    response = client.post("/chat", json={"message": "What is 2 + 2? Reply with just the number."})
    assert response.status_code == 200
    data = response.json()
    assert "reply" in data
    assert len(data["reply"]) > 0
    print("✓ Chat endpoint passed with Gemini 3.6 Flash!")
    print("  User message: What is 2 + 2?")
    print("  LLM Reply:", data["reply"])

if __name__ == "__main__":
    test_health()
    test_validation_empty_message()
    test_validation_whitespace_message()
    test_validation_missing_field()
    test_chat_success()
    print("\nAll tests passed successfully!")
