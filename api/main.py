from fastapi import FastAPI
from pydantic import BaseModel
from graph.agent import graph_app


class QueryRequest(BaseModel):
    query: str


app = FastAPI(title="Metacognitive Agent API")


@app.post('/query')
def action(request: QueryRequest):
    result = graph_app.invoke({"query": request.query})
    return {"answer": result.get("answer")}
