import os
import json
import redis
from dotenv import load_dotenv

load_dotenv()

r = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    decode_responses=True,
    username=os.getenv("REDIS_USERNAME", "default"),
    password=os.getenv("REDIS_PASSWORD", ""),
)


def save_turn(query: str, response: str) -> None:
    jsonobj = json.dumps({"query": query, "response": response})
    r.rpush("conversation_history", jsonobj)


def get_history() -> list:
    history = r.lrange("conversation_history", 0, -1)
    return [json.loads(turn) for turn in history]
