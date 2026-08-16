from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.rag_pipeline import ask

app = FastAPI(title="NP AI Assistant", description="RAG-based internal HR assistant")


class QuestionRequest(BaseModel):
    question: str


class SourceItem(BaseModel):
    employee_id: str
    score: float


class AnswerResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask(request.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Something went wrong while generating the answer: {str(e)}")


@app.get("/")
def root():
    return {"message": "NP AI Assistant is running. Send a POST request to /ask with a question."}