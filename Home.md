```## # Tech Stack```
```🐍 Python (pandas, scikit-learn, FastAPI)```
```🐳 Docker```
```🔁 Makefile or Bash for automation```
```📁 Local data/ directory```
```🧪 MLflow (optional) for model tracking```

## 📁 Project Structure
/ml-devops-poc$ tree
.
├── app
│   ├── Dockerfile
│   ├── main.py
│   └── requirements.txt
├── data
│   └── housing.csv
├── EDA_and_train.ipynb
└── model
    └── model.pkl
3 directories, 6 files

## ✅ Prerequisites
1. Get the Dataset
📦 Download: [California Housing Dataset](https://www.kaggle.com/datasets/camnugent/california-housing-prices?utm_source=chatgpt.com) 📂 Save to: ml-devops-poc/data/housing.csv

## 2. Install Required Packages
pip install pandas scikit-learn joblib
pip install notebook
pip install -r requirements.txt
sudo apt install jupyter-core
3. Verify Jupyter Installation
which jupyter-notebook 
jupyter --version


## 4. Launch Jupyter Notebook
jupyter notebook           # Browser View
jupyter notebook EDA_and_train.ipynb   # Create model.pkl 
⚙️ Steps Overview
📁 Project Files
/ml-devops-poc$ ls
app  data  EDA_and_train.ipynb  model

## 🚀 Build a FastAPI Endpoint
app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("model.pkl")

class InputData(BaseModel):
    median_income: float

@app.post("/predict")
def predict(data: InputData):
    prediction = model.predict([[data.median_income]])
    return {"predicted_price": prediction[0]}

app/requirements.txt
fastapi
scikit-learn
pydantic
joblib
uvicorn

📦##  Containerize with Docker
app/Dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY model/model.pkl ./model.pkl
COPY app/main.py ./main.py
COPY app/requirements.txt ./requirements.txt

RUN pip install -r requirements.txt

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
🔨 Build the Docker Image
docker build -t housing-api -f app/Dockerfile . 
📊 Train a Simple Model (via Jupyter Notebook)
EDA_and_train.ipynb (code snippet)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Load and clean data
df = pd.read_csv('ml-devops-poc/data/housing.csv')
df.dropna(inplace=True)

# Prepare features and labels
X = df[['median_income']]
y = df['median_house_value']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, '../model/model.pkl')
🧪 Run the Docker Container
docker run -p 8000:8000 housing-api 
✅ FastAPI is running at: http://0.0.0.0:8000/
🧩 A 404 for / or /favicon.ico is normal — no root route defined.

## 🔍 Test the API
Using curl
curl -X POST http://localhost:8000/predict \ -H "Content-Type: application/json" \ -d '{"median_income": 5.0}'

## ✅ Expected Output
{"predicted_price": 253795.0180356056}