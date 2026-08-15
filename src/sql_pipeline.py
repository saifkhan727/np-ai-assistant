import os
import sqlite3
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

DB_PATH = "data/processed/employees.db"
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# giving the LLM the table structure upfront so it knows exactly what columns exist
# without this it would just be guessing at column names
TABLE_SCHEMA = """
Table: employees
Columns:
- Employee_ID (text)
- Full_Name (text)
- Department (text)
- Job_Title (text)
- Hire_Date (date)
- Location (text)
- Performance_Rating (float)
- Experience_Years (integer)
- Status (text)
- Work_Mode (text)
- Salary_INR (integer)
"""


def generate_sql(question):
    # asking the LLM to turn a plain english question into an actual SQL query
    prompt = f"""You are a SQL expert. Convert the question into a single valid SQLite query.

{TABLE_SCHEMA}

Rules:
- Return ONLY the SQL query, nothing else - no explanation, no markdown formatting.
- Use SELECT statements only, never modify data.
- Use LIKE with wildcards for text matching to handle case differences, e.g. Department LIKE '%IT%'.

Question: {question}

SQL:"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0  # keeping this at 0 since I want a precise query, not a creative one
    )

    sql = response.choices[0].message.content.strip()

    # the model sometimes wraps the query in markdown fences even when I tell it not to - stripping those out just in case
    sql = sql.replace("```sql", "").replace("```", "").strip()
    return sql


def run_sql(sql):
    # actually executing the generated query against my database
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # lets me access columns by name instead of index
    cursor = conn.cursor()

    try:
        cursor.execute(sql)
        rows = cursor.fetchall()
        results = [dict(row) for row in rows]
        return results, None
    except Exception as e:
        # if the LLM generated invalid SQL, I catch that here instead of letting the request crash
        return None, str(e)
    finally:
        conn.close()


def generate_natural_answer(question, sql, results):
    # taking the raw query results and turning them into something readable
    prompt = f"""You are an HR assistant. Answer the question in plain, natural language using the query results below. Be concise and direct.

Question: {question}
SQL used: {sql}
Results: {results}

Answer:"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content


def ask_sql(question):
    sql = generate_sql(question)
    results, error = run_sql(sql)

    if error:
        # if the query failed, I tell the user honestly instead of pretending it worked
        return {
            "answer": f"I couldn't process that as a structured query. Error: {error}",
            "sql": sql,
            "results": []
        }

    answer = generate_natural_answer(question, sql, results)

    return {
        "answer": answer,
        "sql": sql,
        "results": results[:20]  # just capping what I show back, the actual computation already ran on everything
    }


if __name__ == "__main__":
    test_question = "What is the highest salary in the IT department?"
    result = ask_sql(test_question)
    print("ANSWER:", result["answer"])