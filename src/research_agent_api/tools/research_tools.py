import logging
from datetime import date

from langchain_core.tools import ToolException, tool
from langchain_tavily import TavilySearch

from research_agent_api.config import settings

logger = logging.getLogger(__name__)

MAX_SNIPPET_CHARS = 600


@tool
def get_current_date() -> str:
    """Devuelve la fecha actual en formato YYYY-MM-DD."""
    return date.today().isoformat()


@tool
def search_web(query: str) -> str:
    """Busca información actualizada en internet y devuelve título, URL y resumen.

    Úsala cuando necesites datos reales, recientes o verificables de la web.
    """
    consulta = query.strip()
    if not consulta:
        return "Debes enviar una consulta de búsqueda no vacía."

    try:
        buscador = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=settings.tavily_max_results,
            topic="general",
        )
        respuesta = buscador.invoke({"query": consulta})
    except ToolException:
        return f"No se encontraron resultados web para: {consulta}"
    except Exception:
        logger.exception("Error consultando Tavily")
        return "Error temporal al buscar en la web."

    if not isinstance(respuesta, dict):
        return "No se obtuvieron resultados válidos de la búsqueda web."

    if "error" in respuesta:
        logger.error("Error devuelto por Tavily: %s", respuesta["error"])
        return "Error temporal al buscar en la web."

    if not isinstance(respuesta, dict):
        return "No se obtuvieron resultados válidos de la búsqueda web."

    resultados = respuesta.get("results") or []
    if not resultados:
        return f"No se encontraron resultados web para: {consulta}"

    bloques = []
    for item in resultados:
        titulo = str(item.get("title", "Sin título")).strip()
        url = str(item.get("url", "")).strip()
        contenido = str(item.get("content", "")).strip()
        if len(contenido) > MAX_SNIPPET_CHARS:
            contenido = contenido[:MAX_SNIPPET_CHARS] + "..."
        bloques.append(f"Título: {titulo}\nURL: {url}\nResumen: {contenido}")

    return "\n\n---\n\n".join(bloques)
