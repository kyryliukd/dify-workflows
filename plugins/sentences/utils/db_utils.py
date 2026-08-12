import psycopg2
from typing import Any

def get_db_connection(credentials: dict[str, Any]):
    """Створює з'єднання з PostgreSQL"""
    return psycopg2.connect(
        host=credentials.get('db_host'),
        port=int(credentials.get('db_port', 5433)),
        dbname=credentials.get('db_name'),
        user=credentials.get('db_user'),
        password=credentials.get('db_password')
    )

def save_sentences_batch(credentials: dict[str, Any], user_id: str, data: list[dict[str, Any]]) -> int:
    """
    Зберігає масив речень в базу даних за одну транзакцію
    Повертає кількість вставлених рядків
    """
    conn = get_db_connection(credentials)
    cur = conn.cursor()
    inserted_count = 0
   
    try:
        for item in data:
            cur.execute(
                """
                INSERT INTO sentences (sentence, word, directed_at_person, person_name, user_id)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (
                    item.get('sentence'),
                    item.get('word'),
                    item.get('directed_at_person', False),
                    item.get('person_name'),
                    user_id
                )
            )
            inserted_count += 1
       
        conn.commit()
        return inserted_count
       
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        cur.close()
        conn.close()

def validate_connection(credentials: dict[str, Any]) -> None:
    """
    Перевіряє підключення до бази даних та створює таблицю якщо треба
    """
    conn = get_db_connection(credentials)
    cur = conn.cursor()
    try:
        # Перевіряємо, чи існує таблиця
        cur.execute("""
            SELECT EXISTS (
                SELECT FROM information_schema.tables
                WHERE table_name = 'sentences'
            )
        """)
        exists = cur.fetchone()[0]
        if not exists:
            # Створюємо таблицю, якщо не існує
            cur.execute("""
                CREATE TABLE IF NOT EXISTS sentences (
                    id SERIAL PRIMARY KEY,
                    sentence TEXT NOT NULL,
                    word TEXT NOT NULL,
                    directed_at_person BOOLEAN NOT NULL,
                    person_name TEXT,
                    user_id TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()
    finally:
        cur.close()
        conn.close()

def execute_select(credentials: dict[str, Any], query: str) -> list[dict[str, Any]]:
    """
    Виконує SELECT запит і повертає список рядків як словники
    """
    conn = get_db_connection(credentials)
    cur = conn.cursor()
    
    try:
        cur.execute(query)
        columns = [desc[0] for desc in cur.description]
        rows = cur.fetchall()
        
        return [dict(zip(columns, row)) for row in rows]
        
    finally:
        cur.close()
        conn.close()


def execute_non_select(credentials: dict[str, Any], query: str) -> dict[str, Any]:
    """
    Виконує будь-який не-SELECT запит (INSERT/UPDATE/DELETE/CREATE/DROP/ALTER)
    Повертає:
        - для DML: {"type": "dml", "rowcount": number}
        - для DDL: {"type": "ddl", "message": "success"}
    """
    conn = get_db_connection(credentials)
    cur = conn.cursor()
    
    try:
        cur.execute(query)
        conn.commit()
        
        # Якщо це DML (INSERT/UPDATE/DELETE) - має rowcount >= 0
        # Якщо це DDL (CREATE/DROP/ALTER) - rowcount буде -1
        if cur.rowcount >= 0:
            return {
                "type": "dml",
                "rowcount": cur.rowcount
            }
        else:
            # Визначаємо тип DDL операції для кращого повідомлення
            query_lower = query.strip().lower()
            if query_lower.startswith('create'):
                operation = "created"
            elif query_lower.startswith('drop'):
                operation = "dropped"
            elif query_lower.startswith('alter'):
                operation = "altered"
            else:
                operation = "executed"
                
            return {
                "type": "ddl",
                "message": f"Query executed successfully (table {operation})"
            }
            
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        cur.close()
        conn.close()
