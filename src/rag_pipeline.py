import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

INDEX_PATH = "vector_store/faiss_index.bin"
METADATA_PATH = "vector_store/metadata.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"

# how many records to retrieve per question
# set high enough to give the LLM decent coverage for descriptive questions,
# but not so high it blows past LLM's context length limit
TOP_K = 25

# loading the model and index once when this module is imported, not on every request
# this way the FastAPI app doesn't reload the model on every single question
embed_model = SentenceTransformer(MODEL_NAME)
index = faiss.read_index(INDEX_PATH)

with open(METADATA_PATH, "rb") as f:
    metadata = pickle.load(f)

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def retrieve_chunks(question, top_k=TOP_K):
    # embedding the question the exact same way the employee records were embedded
    # if this doesn't match, similarity search won't make sense
    query_vector = embed_model.encode([question], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(query_vector, top_k)

    results = []
    for rank, idx in enumerate(indices[0]):
        chunk = metadata[idx]
        score = float(distances[0][rank])
        results.append({
            "employee_id": chunk["employee_id"],
            "text": chunk["text"],
            "score": score
        })
    return results


def generate_answer(question, retrieved_chunks):
    # stitching all the retrieved employee records into one context block for the LLM
    context = "\n\n".join([chunk["text"] for chunk in retrieved_chunks])

    prompt = f"""You are an internal HR assistant. Answer the employee's question using only the information in the context below. If the context doesn't contain enough information to answer, say so clearly instead of guessing.

Context:
{context}

Question: {question}

Answer:"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2, # keeping this low so answers stay grounded rather than creative
        max_tokens=800
    )

    return response.choices[0].message.content


def ask(question):
    retrieved = retrieve_chunks(question)
    answer = generate_answer(question, retrieved)

    sources = [{"employee_id": c["employee_id"], "score": c["score"]} for c in retrieved]

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":
    # quick manual test without needing the API running
    test_question = "Which employees are working remotely in the IT department?"
    result = ask(test_question)
    print("ANSWER:\n", result["answer"])
    print("\nSOURCES:\n", result["sources"])