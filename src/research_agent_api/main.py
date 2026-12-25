import logging

from fastapi import FastAPI

from research_agent_api.config import settings
from research_agent_api.routers.research import router as research_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(title="Research Agent API")
app.include_router(research_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": settings.groq_model,
    }
