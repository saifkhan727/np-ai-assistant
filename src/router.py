import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def classify_question(question):
    # before answering anything, I need to figure out whether this question needs
    # an exact database query, or just a descriptive answer based on a few relevant records
    prompt = f"""Classify this question into exactly one category: STRUCTURED or DESCRIPTIVE.

STRUCTURED means the question needs an exact count, sum, average, maximum, minimum, or a complete list/filter of records - things that require scanning and computing across the full dataset.
Examples: "how many employees...", "what is the highest/lowest...", "average salary...", "list all employees who...", "total number of..."

DESCRIPTIVE means the question is asking to describe, explain, or summarize a small set of relevant records - things that don't need an exact number or complete list.
Examples: "tell me about...", "who are some...", "describe employees working in...", "what does X do"

Question: {question}

Respond with only one word: STRUCTURED or DESCRIPTIVE"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    label = response.choices[0].message.content.strip().upper()

    # defaulting to descriptive if I get something unexpected back, since RAG is the safer fallback
    if "STRUCTURED" in label:
        return "structured"
    return "descriptive"