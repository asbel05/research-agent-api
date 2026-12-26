import logging
from uuid import uuid4

from groq import APIError, APITimeoutError, RateLimitError
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from psycopg import OperationalError

from research_agent_api.exceptions import (
    BaseDatosNoDisponibleError,
    ProveedorLLMError,
    ProveedorLLMRateLimitError,
    ProveedorLLMTimeoutError,
)
from research_agent_api.graph.research_graph import build_research_graph
from research_agent_api.schemas.research import (
    HistoryMessage,
    ResearchResponse,
    SourceItem,
    ThreadHistoryResponse,
)

logger = logging.getLogger(__name__)

_grafo = None


def init_agent(checkpointer=None) -> None:
    global _grafo
    _grafo = build_research_graph(checkpointer=checkpointer)


def _obtener_grafo():
    global _grafo
    if _grafo is None:
        _grafo = build_research_graph()
    return _grafo


async def run_research(
    pregunta: str,
    thread_id: str | None = None,
) -> ResearchResponse:
    thread_id_final = thread_id or uuid4().hex
    grafo = _obtener_grafo()
    config = {
        "configurable": {"thread_id": thread_id_final},
        "recursion_limit": 15,
    }
    entrada = {
        "messages": [HumanMessage(content=pregunta)],
        "pregunta": pregunta,
        "instruccion_busqueda": "",
        "hallazgos": "",
        "fuentes": [],
        "borrador": "",
        "tiene_soporte": False,
        "aprobado": False,
        "motivo_revision": "",
        "revisiones": 0,
        "ya_reviso": False,
        "siguiente_paso": "investigador",
        "estado_final": "sin_suficiente_info",
    }

    try:
        resultado = await grafo.ainvoke(entrada, config=config)
    except GraphRecursionError:
        logger.warning(
            "Se alcanzó recursion_limit para thread_id=%s", thread_id_final
        )
        return ResearchResponse(
            thread_id=thread_id_final,
            respuesta="No se pudo completar la investigación dentro del límite de pasos.",
            estado="sin_suficiente_info",
            fuentes=[],
            revisiones=0,
        )
    except APITimeoutError as exc:
        raise ProveedorLLMTimeoutError(str(exc)) from exc
    except RateLimitError as exc:
        raise ProveedorLLMRateLimitError(str(exc)) from exc
    except APIError as exc:
        raise ProveedorLLMError(str(exc)) from exc
    except OperationalError as exc:
        raise BaseDatosNoDisponibleError(str(exc)) from exc

    fuentes = []
    for item in resultado.get("fuentes", []):
        fuentes.append(SourceItem(titulo=item["titulo"], url=item["url"]))

    respuesta = str(resultado.get("borrador", "")).strip()
    estado = resultado.get("estado_final", "sin_suficiente_info")

    return ResearchResponse(
        thread_id=thread_id_final,
        respuesta=respuesta or "No se pudo generar una respuesta con soporte.",
        estado=estado,
        fuentes=fuentes,
        revisiones=int(resultado.get("revisiones", 0)),
    )


async def get_thread_history(thread_id: str) -> ThreadHistoryResponse:
    grafo = _obtener_grafo()
    config = {"configurable": {"thread_id": thread_id}}
    try:
        snapshot = await grafo.aget_state(config)
    except OperationalError as exc:
        raise BaseDatosNoDisponibleError(str(exc)) from exc

    mensajes_raw = snapshot.values.get(
        "messages", []) if snapshot.values else []

    historial = []
    for mensaje in mensajes_raw:
        if isinstance(mensaje, HumanMessage):
            contenido = str(mensaje.content).strip()
            if contenido:
                historial.append(
                    HistoryMessage(rol="user", contenido=contenido)
                )
        elif isinstance(mensaje, AIMessage):
            contenido = str(mensaje.content).strip()
            if contenido:
                historial.append(
                    HistoryMessage(rol="assistant", contenido=contenido)
                )

    return ThreadHistoryResponse(thread_id=thread_id, mensajes=historial)
