from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.assistant import ask

app = FastAPI(title="NP AI Assistant", description="RAG + SQL based internal HR assistant")


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list
    method: str


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    # basic input validation - rejecting empty or whitespace-only questions
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask(request.question)
        return result
    except Exception as e:
        # catching anything unexpected so the server never just crashes on a bad request
        raise HTTPException(status_code=500, detail=f"Something went wrong while generating the answer: {str(e)}")


@app.get("/")
def root():
    return {"message": "NP AI Assistant is running. Send a POST request to /ask with a question."}