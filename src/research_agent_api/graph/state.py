from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class SupervisorDecision(BaseModel):
    siguiente: Literal["investigador", "redactor_revisor"]
    consulta_sugerida: str = Field(
        default="",
        description="Búsqueda concreta sugerida si se envía al investigador.",
    )


class ReviewResult(BaseModel):
    respuesta: str = Field(
        description="Respuesta clara en español para el usuario.")
    tiene_soporte: bool = Field(
        description="True solo si la respuesta tiene soporte en los hallazgos o el historial.",
    )
    aprobado: bool = Field(
        description="True si ya responde bien o no tiene sentido seguir buscando.",
    )
    motivo_revision: str = Field(
        default="",
        description="Si aprobado es False, qué dato concreto falta buscar.",
    )


class ResearchState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    pregunta: str
    instruccion_busqueda: str
    hallazgos: str
    fuentes: list[dict[str, str]]
    borrador: str
    tiene_soporte: bool
    aprobado: bool
    motivo_revision: str
    revisiones: int
    ya_reviso: bool
    siguiente_paso: Literal["investigador", "redactor_revisor", "finalizar"]
    estado_final: Literal["completado", "sin_suficiente_info"]
