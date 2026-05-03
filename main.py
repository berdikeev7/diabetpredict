from fastapi import FastAPI
import uvicorn
import joblib
from pydantic import BaseModel

diabet_app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')


class DiabetSchema(BaseModel):
    Pregnancies: int
    Glucose: int
    BloodPressure: int
    SkinThickness: int
    Insulin: int
    BMI: float
    DiabetesPedigreeFunction: float
    Age: int



@diabet_app.post('/predict', response_model=dict)
async def predict_diabet(data: DiabetSchema):
    diabet_data = data.dict()

    data = list(diabet_data.values())
    scaled_data = scaler.transform([data])
    pred = model.predict(scaled_data)[0]
    new_data = 'diabetes' if pred == 1 else 'no'
    return {'Predict': new_data}


if __name__ == "__main__":
    uvicorn.run(diabet_app, host="127.0.0.1", port=8020)