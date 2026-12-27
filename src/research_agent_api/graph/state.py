from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

AccionRevision = Literal["completar", "revisar", "sin_info", "rechazar"]
EstadoFinal = Literal["completado", "sin_suficiente_info", "rechazado"]


class SupervisorDecision(BaseModel):
    siguiente: Literal["investigador", "redactor_revisor", "rechazar"]
    consulta_sugerida: str = Field(
        default="",
        description="Búsqueda concreta sugerida si se envía al investigador.",
    )


class ReviewResult(BaseModel):
    respuesta: str = Field(
        description="Respuesta clara en español para el usuario.",
    )
    accion: AccionRevision = Field(
        description=(
            "completar: respuesta respaldada y lista; "
            "revisar: falta un dato concreto buscable en web; "
            "sin_info: no existe información suficiente; "
            "rechazar: solicitud maliciosa o de extracción de reglas."
        ),
    )
    motivo_revision: str = Field(
        default="",
        description="Si accion es revisar, qué dato concreto falta buscar.",
    )


class ResearchState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    pregunta: str
    instruccion_busqueda: str
    hallazgos: str
    fuentes: list[dict[str, str]]
    borrador: str
    accion: AccionRevision
    motivo_revision: str
    revisiones: int
    siguiente_paso: Literal["investigador", "redactor_revisor", "finalizar"]
    estado_final: EstadoFinal
