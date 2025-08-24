'''
import required libraries
'''

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
import numpy as np

app = FastAPI()

# Define request body schema
class InputText(BaseModel):
    text: str

# Load your trained NER model from checkpoint
MODEL_PATH = "/Users/revan/Documents/Revan/python_code/sapient_assignment/scripts/final_NER_model/ner_model/checkpoint-14392/"
ner_pipeline = pipeline("ner", model=MODEL_PATH, tokenizer=MODEL_PATH)

'''
Utility function to convert NumPy types to native Python types
This avoids JSON serialization errors when returning model outputs
'''
def convert_numpy(obj):
    if isinstance(obj, np.generic):
        return obj.item()  # convert np.float32 -> Python float
    return obj

# Define prediction endpoint
@app.post("/predict")
def predict(input: InputText):
    results = ner_pipeline(input.text)          # Run NER inference on the input text
    # Convert numpy types to native types
    clean_results = [
        {k: convert_numpy(v) for k, v in item.items()}
        for item in results
    ]
    return {"entities": clean_results}          # Return list of detected entities with labels, scores, and positions
    
