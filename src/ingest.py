import pandas as pd
import json
import os

RAW_PATH = "data/raw/employee_np.xlsx"
OUT_PATH = "data/processed/chunks.json"


def load_data():
    # reading the raw excel file straight into a dataframe
    df = pd.read_excel(RAW_PATH)
    return df


def clean_data(df):
    # dropping duplicate employee records, keeping the first occurrence
    df = df.drop_duplicates(subset="Employee_ID")

     # these two fields are critical - if either is missing, the record isn't usable
    df = df.dropna(subset=["Employee_ID", "Full_Name"])

    # filling in missing values for the rest of the fields with sensible defaults
    # rather than dropping the whole row over one missing field
    df["Department"] = df["Department"].fillna("Unknown")
    df["Job_Title"] = df["Job_Title"].fillna("Unknown")
    df["Location"] = df["Location"].fillna("Unknown")
    df["Status"] = df["Status"].fillna("Unknown")
    df["Work_Mode"] = df["Work_Mode"].fillna("Unknown")
    df["Experience_Years"] = df["Experience_Years"].fillna(0)
    df["Performance_Rating"] = df["Performance_Rating"].fillna(0)
    df["Salary_INR"] = df["Salary_INR"].fillna(0)

    # converting hire date to an actual datetime type so I can format it properly later
    # invalid/unparseable dates just become NaT instead of crashing the whole load
    df["Hire_Date"] = pd.to_datetime(df["Hire_Date"], errors="coerce")

    return df


def row_to_text(row):
    # turning each employee row into a labeled, multi-line text block
    # this reads clearly and each field is easy for the embedding model to pick up on
    hire_date = row["Hire_Date"].strftime("%B %Y") if pd.notna(row["Hire_Date"]) else "Unknown"
    return (
        f"Employee ID: {row['Employee_ID']}.\n"
        f"Name: {row['Full_Name']}.\n"
        f"Department: {row['Department']}.\n"
        f"Job Title: {row['Job_Title']}.\n"
        f"Hire Date: {hire_date}.\n"
        f"Location: {row['Location']}.\n"
        f"Experience: {int(row['Experience_Years'])} years.\n"
        f"Status: {row['Status']}.\n"
        f"Work Mode: {row['Work_Mode']}.\n"
        f"Performance Rating: {row['Performance_Rating']}/5.\n"
        f"Salary: {int(row['Salary_INR'])} INR."
    )


def build_chunks():
    df = load_data()
    df = clean_data(df)

    # converting every row into a chunk dict - keeping employee_id separate
    # from the text itself so I can trace answers back to a specific employee later
    chunks = []
    for idx, row in df.iterrows():
        chunks.append({
            "id": idx,
            "employee_id": row["Employee_ID"],
            "text": row_to_text(row)
        })

    os.makedirs("data/processed", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)

    print(f"{len(df)} rows loaded, {len(chunks)} chunks written to {OUT_PATH}")


if __name__ == "__main__":
    build_chunks()