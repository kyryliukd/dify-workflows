CREATE TABLE IF NOT EXISTS sentences (
    id SERIAL PRIMARY KEY,
    sentence TEXT NOT NULL,
    word TEXT NOT NULL,
    directed_at_person BOOLEAN NOT NULL,
    person_name TEXT,
    user_id TEXT NOT NULL
);
