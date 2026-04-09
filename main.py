from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, FileResponse
import cv2
import numpy as np
import os

app = FastAPI()
OUTPUT_DIR = "processed_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def main_page():
    with open("templates/index.html", "r") as f:
        return f.read()

@app.post("/process")
async def process_image(
    file: UploadFile = File(...), 
    operation: str = Form(...), 
    intensity: int = Form(5)
):
    
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

   
    if operation == "grayscale":
        processed = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
    elif operation == "blur":
        # Ensure intensity is odd for GaussianBlur
        k_size = intensity if intensity % 2 != 0 else intensity + 1
        processed = cv2.GaussianBlur(img, (k_size, k_size), 0)
        
    elif operation == "edges":
        processed = cv2.Canny(img, 100, 200)
        
    elif operation == "invert":
        processed = cv2.bitwise_not(img)
        
    else:
        processed = img # No change

    file_name = f"{operation}_{file.filename}"
    file_path = os.path.join(OUTPUT_DIR, file_name)
    cv2.imwrite(file_path, processed)
    return FileResponse(file_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)