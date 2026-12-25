from fastapi import FastAPI

from research_agent_api.config import settings

app = FastAPI(title="Research Agent API")


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": settings.groq_model,
    }
