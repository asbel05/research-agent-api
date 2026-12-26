from fastapi import APIRouter, Path

from research_agent_api.schemas.research import (
    ResearchRequest,
    ResearchResponse,
    ThreadHistoryResponse,
)
from research_agent_api.services.agent_service import (
    get_thread_history,
    run_research,
)

router = APIRouter(tags=["research"])


@router.post("/research", response_model=ResearchResponse)
async def investigar(payload: ResearchRequest) -> ResearchResponse:
    return await run_research(
        pregunta=payload.pregunta,
        thread_id=payload.thread_id,
    )


@router.get("/threads/{thread_id}/history", response_model=ThreadHistoryResponse)
async def obtener_historial(
    thread_id: str = Path(
        min_length=1,
        max_length=100,
        pattern=r"^[a-zA-Z0-9_-]+$",
    ),
) -> ThreadHistoryResponse:
    return await get_thread_history(thread_id=thread_id)
