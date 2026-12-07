# Spam Classifier API

A Machine Learning based Spam Classification API built using FastAPI and Scikit-Learn.

## Overview

This project classifies text messages as:

- Spam
- Not Spam

The model uses TF-IDF Vectorization for text feature extraction and Logistic Regression for classification.

Users can send a message through the API and receive the prediction as a JSON response.

## Features

- Spam Detection
- TF-IDF Vectorization
- Logistic Regression Model
- FastAPI Backend
- Swagger UI Documentation
- JSON Response Output

## Technologies Used

- Python
- FastAPI
- Scikit-Learn
- NumPy
- Uvicorn

## Machine Learning Workflow

```text
Text Message
      ↓
TF-IDF Vectorizer
      ↓
Logistic Regression
      ↓
Spam / Not Spam
      ↓
JSON Response
```

## Project Structure

```text
SpamClassifierAPI/
│
├── spam_api.py
└── README.md
```

## Run the Project

Start the FastAPI server using:

```bash
uvicorn spam_api:app --reload
```

Server URL:

```text
http://127.0.0.1:8000
```

## API Documentation

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

ReDoc:

```text
http://127.0.0.1:8000/redoc
```

## Prediction Endpoint

```text
/predict/{message}
```

Example:

```text
/predict/win money now
```

## Example Response

```json
{
    "message": "win money now",
    "prediction": "Spam"
}
```

## Model Evaluation Metrics

The project evaluates the model using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Learning Outcomes

Through this project I learned:

- Text Preprocessing
- TF-IDF Vectorization
- Logistic Regression
- Model Evaluation
- FastAPI Development
- API Testing
- API Documentation
- Git and GitHub Integration

## Author

Vishnu Vardhan Reddy