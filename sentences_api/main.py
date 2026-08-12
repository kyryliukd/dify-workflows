from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import psycopg2

app = FastAPI()

DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "dbname": "mydb",
    "user": "user",
    "password": "pass"
}


# =========================
# DATA MODEL
# =========================
class SentenceItem(BaseModel):
    sentence: str
    word: str
    directed_at_person: bool
    person_name: Optional[str] = None


class RequestBody(BaseModel):
    user_id: str
    data: List[SentenceItem]


# =========================
# DB CONNECTION
# =========================
def get_conn():
    return psycopg2.connect(**DB_CONFIG)


# =========================
# POST - INSERT DATA
# =========================
@app.post("/insert")
def insert_data(payload: RequestBody):
    conn = get_conn()
    cur = conn.cursor()

    for item in payload.data:
        cur.execute(
            """
            INSERT INTO sentences (sentence, word, directed_at_person, person_name, user_id)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                item.sentence,
                item.word,
                item.directed_at_person,
                item.person_name,
                payload.user_id
            )
        )

    conn.commit()
    cur.close()
    conn.close()

    return {"status": "ok", "inserted": len(payload.data)}


# =========================
# GET - RETURN ALL DATA
# =========================
@app.get("/all")
def get_all():
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("SELECT sentence, word, directed_at_person, person_name, user_id FROM sentences")
    rows = cur.fetchall()

    cur.close()
    conn.close()

    result = [
        {
            "sentence": r[0],
            "word": r[1],
            "directed_at_person": r[2],
            "person_name": r[3],
            "user_id": r[4],
        }
        for r in rows
    ]

    return {"data": result}