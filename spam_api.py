from fastapi import FastAPI
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score

app = FastAPI()

X=[
    "Win money now!!!",
    "Hello friend, how are you?",
    "Claim your free prize today",
    "Meeting at 10 AM tomorrow",
    "Free entry in a contest",
    "Project deadline is next week",
    "Congratulations, you won a lottery",
    "Can we catch up later?",
    "Exclusive offer just for you",
    "Lunch at 1 PM?"
]
y=np.array([1,0,1,0,1,0,1,0,1,0])



vectorizer = TfidfVectorizer()
x = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=7)

model = LogisticRegression()
model.fit(X_train,y_train)
y_prediction = model.predict(X_test)

@app.get("/")
def home():
    return {"message":"spam Classifier API Running"}

print("Text:\n",X_test)
print("label:",y_test)
print("prediction:",y_prediction)
print("confusion matrix:\n",confusion_matrix(y_test,y_prediction))
print("accuracy:",accuracy_score(y_test,y_prediction))
print("precision:",precision_score(y_test,y_prediction))
print("recall:",recall_score(y_test,y_prediction))
print("f1:",f1_score(y_test,y_prediction))


@app.get("/predict/{message}")
def predict(message:str):
    message_vector = vectorizer.transform([message])

    prediction = model.predict(message_vector)

    if prediction[0] == 1:
        result = "Spam"
    else:
        result = "Not Spam"

    return {
        "message": message,
        "prediction": result
    }