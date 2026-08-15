from src.router import classify_question
from src.rag_pipeline import ask as ask_rag
from src.sql_pipeline import ask_sql


def ask(question):
    # this is the single function main.py calls - I figure out routing here
    # so the API layer doesn't need to know anything about RAG vs SQL internally
    question_type = classify_question(question)

    if question_type == "structured":
        result = ask_sql(question)
        return {
            "answer": result["answer"],
            "sources": result.get("results", []),
            "method": "sql"
        }
    else:
        result = ask_rag(question)
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "method": "rag"
        }