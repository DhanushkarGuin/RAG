from fastapi import FastAPI, UploadFile, File, Form
import os
import shutil
from typing import List

from database import generate_data_store
from query_data import ask_user_question

app = FastAPI()

BASE_DATA_PATH = "C:\Workspace\Projects\RAG\storage"

@app.post("/upload")
async def upload_file(
    user_id : str = Form(...),
    files : List[UploadFile] = File(...)
):  
    user_path = os.path.join(
        BASE_DATA_PATH, 
        user_id
    )
    
    os.makedirs(user_path, exist_ok=True)
    
    for file in files:   # ← loop is required
        file_path = os.path.join(user_path, file.filename)
    
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    generate_data_store(user_id)
    
    return {"status": f"{len(files)} files uploaded and indexed"}

@app.post("/ask")
def ask_question(
    user_id: str = Form(...),
    question: str = Form(...)
):
    answer = ask_user_question(user_id, question)
    return {"answer": answer}