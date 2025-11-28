from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import os
import tempfile
import shutil

from predict import MultiTaskPredictor
import config

app = FastAPI(title="Coconut Disease Predictor API")

predictor = None

@app.on_event("startup")
def load_model():
    global predictor
    if not os.path.exists(config.MODEL_SAVE_PATH):
        raise FileNotFoundError("Model file not found")
    predictor = MultiTaskPredictor(config.MODEL_SAVE_PATH)
    print("Model loaded successfully!")


@app.post("/predict")
async def predict_file(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        return JSONResponse({"error": "Only JPG/PNG files supported"}, status_code=400)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = predictor.predict(tmp_path)
        return JSONResponse(result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.remove(tmp_path)


if __name__ == "__main__":
    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=2004)
