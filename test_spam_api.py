from fastapi.testclient import TestClient
from spam_api import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "spam Classifier API Running"


def test_prediction_endpoint():
    response = client.get("/predict/Win%20money%20now")

    assert response.status_code == 200

    data = response.json()

    assert data["message"] == "Win money now"
    assert data["prediction"] in ["Spam", "Not Spam"]


def test_prediction_response_structure():
    response = client.get("/predict/Hello%20friend")

    data = response.json()

    assert "message" in data
    assert "prediction" in data
