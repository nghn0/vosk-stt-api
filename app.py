from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import vosk
import wave
import json
import tempfile

app = FastAPI()

# -------------------------------
# LOAD MODEL
# -------------------------------
MODEL_PATH = "vosk-model-small-en-us-0.15"
model = vosk.Model(MODEL_PATH)

@app.get("/")
def root():
    return {"message": "Vosk STT API is running!"}

@app.post("/stt")
async def speech_to_text(file: UploadFile = File(...)):
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(await file.read())
            tmp.flush()

            wf = wave.open(tmp.name, "rb")
            rec = vosk.KaldiRecognizer(model, wf.getframerate())
            result_text = ""

            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    result = json.loads(rec.Result())
                    result_text += result.get("text", "") + " "
            wf.close()

            final_result = json.loads(rec.FinalResult())
            result_text += final_result.get("text", "")

            return JSONResponse({"text": result_text.strip()})

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
