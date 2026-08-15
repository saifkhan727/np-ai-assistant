import pandas as pd
import sqlite3

RAW_PATH = "data/raw/employee_np.xlsx"
DB_PATH = "data/processed/employees.db"


def build_database():
    # loading the raw excel file and doing the same cleanup I did for the RAG side
    df = pd.read_excel(RAW_PATH)

    df = df.drop_duplicates(subset="Employee_ID")
    df = df.dropna(subset=["Employee_ID", "Full_Name"])
    df["Hire_Date"] = pd.to_datetime(df["Hire_Date"], errors="coerce")

    # dumping the cleaned dataframe into a sqlite table
    # this gives me a real queryable database instead of just text chunks
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("employees", conn, if_exists="replace", index=False)
    conn.close()

    print(f"Database built with {len(df)} employee records at {DB_PATH}")


if __name__ == "__main__":
    build_database()