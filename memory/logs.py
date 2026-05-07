import os
import psycopg
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

DB_CONFIG = (
    f"postgresql://{os.getenv('POSTGRES_USER', 'user')}:"
    f"{os.getenv('POSTGRES_PASSWORD', 'password')}@"
    f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
    f"{os.getenv('POSTGRES_PORT', '5432')}/"
    f"{os.getenv('POSTGRES_DB', 'metacognitive_db')}"
)


def log_turn(query: str, routing_decision: str, composite_score: float) -> Optional[str]:
    insert_sql = """
        INSERT INTO ai_evaluations (query_text, routing_decision, composite_score)
        VALUES (%s, %s, %s)
        RETURNING id;
    """
    try:
        with psycopg.connect(DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute(insert_sql, (query, routing_decision, composite_score))
                row_id = cur.fetchone()[0]
                return str(row_id)
    except Exception as e:
        print(f"Error logging turn: {e}")
        return None


def update_correctness(row_id: str, is_correct: bool) -> bool:
    update_sql = """
        UPDATE ai_evaluations
        SET is_correct = %s
        WHERE id = %s;
    """
    try:
        with psycopg.connect(DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute(update_sql, (is_correct, row_id))
                if cur.rowcount == 0:
                    print(f"Warning: No record found with ID {row_id}")
                    return False
                return True
    except Exception as e:
        print(f"Error updating correctness: {e}")
        return False


def get_all_evaluations() -> list:
    sql = "SELECT composite_score, is_correct FROM ai_evaluations;"
    try:
        with psycopg.connect(DB_CONFIG) as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                return cur.fetchall()
    except Exception as e:
        print(f"Error fetching evaluations: {e}")
        return []
