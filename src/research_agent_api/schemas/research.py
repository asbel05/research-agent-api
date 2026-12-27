from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ResearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    pregunta: str = Field(min_length=3, max_length=2000)
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        pattern=r"^[a-zA-Z0-9_-]+$",
    )


class SourceItem(BaseModel):
    titulo: str
    url: str


class ResearchResponse(BaseModel):
    thread_id: str
    respuesta: str
    estado: Literal["completado", "sin_suficiente_info", "rechazado"]
    fuentes: list[SourceItem]
    revisiones: int = Field(ge=0)


class HistoryMessage(BaseModel):
    rol: Literal["user", "assistant"]
    contenido: str


class ThreadHistoryResponse(BaseModel):
    thread_id: str
    mensajes: list[HistoryMessage]
