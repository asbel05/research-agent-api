from fastapi import APIRouter

from research_agent_api.schemas.research import ResearchRequest, ResearchResponse
from research_agent_api.services.agent_service import run_research

router = APIRouter(tags=["research"])


@router.post("/research", response_model=ResearchResponse)
async def investigar(payload: ResearchRequest) -> ResearchResponse:
    return await run_research(
        pregunta=payload.pregunta,
        thread_id=payload.thread_id,
    )
