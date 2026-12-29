import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from analyzer import ROLES, analyze

load_dotenv()
app = FastAPI(title=os.getenv("APP_TITLE", "Student Skill Gap Analyzer"))


class Request(BaseModel):
    role: str
    skills: dict[str, int]


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/roles")
def roles():
    return ROLES


@app.post("/api/analyze")
def run(req: Request):
    try:
        return analyze(req.skills, req.role)
    except ValueError as e:
        raise HTTPException(404, str(e))
