import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from psycopg import OperationalError

from research_agent_api.config import settings
from research_agent_api.database import close_pool, init_checkpointer, pool
from research_agent_api.exceptions import (
    BaseDatosNoDisponibleError,
    register_exception_handlers,
)
from research_agent_api.routers.research import router as research_router
from research_agent_api.services.agent_service import init_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    checkpointer = await init_checkpointer()
    init_agent(checkpointer)
    try:
        yield
    finally:
        await close_pool()


app = FastAPI(title="Research Agent API", lifespan=lifespan)
register_exception_handlers(app)
app.include_router(research_router)


@app.get("/health")
async def health() -> dict[str, str]:
    try:
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT 1")
    except OperationalError as exc:
        raise BaseDatosNoDisponibleError(str(exc)) from exc

    return {
        "status": "ok",
        "database": "ok",
        "model": settings.groq_model,
    }
