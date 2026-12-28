# Research Agent API

API REST construida con **FastAPI**, **LangGraph**, **Groq** (`openai/gpt-oss-120b`), **Tavily** y **PostgreSQL** (`AsyncPostgresSaver`) para responder preguntas de investigación usando un flujo multiagente con revisión, fuentes reales, memoria persistente por `thread_id` y mitigaciones básicas de **OWASP LLM**.

## Stack
- Python 3.13 + `uv`
- FastAPI + Pydantic v2 + `pydantic-settings`
- LangChain + LangGraph (`StateGraph`, `create_agent`, `json_schema`)
- `langchain-groq` (`openai/gpt-oss-120b`, `reasoning_format="parsed"`)
- `langchain-tavily` (búsqueda web)
- PostgreSQL 17 en Docker Compose (puerto `5433`)
- `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`) + `psycopg` v3 (`AsyncConnectionPool`)
- `pytest` + `ruff`

## Flujo
- `supervisor`: enruta a `investigador`, a `redactor_revisor` (si basta con `<historial>`) o directo a `finalizar` con `estado="rechazado"` si detecta manipulación o intento de extraer instrucciones (sin ejecutar búsquedas web).
- `investigador`: agente ReAct con `search_web` y `get_current_date`; extrae las fuentes reales desde los `ToolMessage`.
- `redactor_revisor`: redacta apoyándose solo en `<hallazgos>` e `<historial>` y decide `accion` (`completar`, `revisar`, `sin_info` o `rechazar`); si es `revisar` dentro de `MAX_REVISIONS`, vuelve directo a `investigador`.
- `finalizar`: fija `estado` (`completado`, `sin_suficiente_info` o `rechazado`) y guarda la respuesta final en PostgreSQL.

## Estructura
```text
research-agent-api/
├── docker-compose.yml              # PostgreSQL 17 (puerto 5433)
├── src/research_agent_api/
│   ├── main.py                     # FastAPI, lifespan (pool/checkpointer), handlers y GET /health
│   ├── config.py                   # Configuración tipada desde .env
│   ├── database.py                 # AsyncConnectionPool + AsyncPostgresSaver (modo estricto)
│   ├── exceptions.py               # Excepciones de dominio y manejadores globales
│   ├── schemas/research.py         # DTOs Pydantic (request, response, historial)
│   ├── tools/research_tools.py     # Tools get_current_date y search_web (Tavily)
│   ├── graph/
│   │   ├── state.py                # ResearchState, SupervisorDecision y ReviewResult (`accion`)
│   │   └── research_graph.py       # Grafo multiagente, enrutamiento explícito y mitigaciones OWASP LLM
│   ├── services/agent_service.py   # Ejecución del grafo, historial y traducción de errores
│   └── routers/research.py         # Endpoints POST /research y GET /threads/{thread_id}/history
└── tests/
    ├── conftest.py                 # Variables de entorno de prueba para pytest
    └── test_research_agent.py      # 22 pruebas unitarias (sin Postgres, Groq ni Tavily)
```

## Cómo ejecutar en local

1. Instalar dependencias:
   ```cmd
   uv sync
   ```
2. Copiar `.env.example` a `.env` y colocar tus API keys de Groq y Tavily:
   ```env
   GROQ_API_KEY=tu_api_key_de_groq
   GROQ_MODEL=openai/gpt-oss-120b
   GROQ_MAX_TOKENS=4096
   MAX_REVISIONS=2
   HISTORY_WINDOW_MESSAGES=10
   TAVILY_API_KEY=tu_api_key_de_tavily
   TAVILY_MAX_RESULTS=3
   DATABASE_URL=postgresql://agent_user:agent_pass@localhost:5433/research_agent
   ```
3. Levantar PostgreSQL con Docker:
   ```cmd
   docker compose up -d
   docker compose ps
   ```
4. Levantar la API:
   ```cmd
   uv run fastapi dev src\research_agent_api\main.py
   ```
5. Abrir la documentación interactiva en `http://127.0.0.1:8000/docs`.

## Pruebas y linter

```cmd
uv run pytest
uv run ruff check src\ tests\
```

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Verifica estado de la API, modelo y conexión con PostgreSQL (`503` si falla) |
| `POST` | `/research` | Ejecuta el grafo multiagente (`pregunta` y `thread_id` opcional) y devuelve respuesta, `estado` (`completado`, `sin_suficiente_info` o `rechazado`), fuentes reales y revisiones |
| `GET` | `/threads/{thread_id}/history` | Devuelve los mensajes `user` y `assistant` guardados en PostgreSQL para ese `thread_id` |

## Nota
Proyecto de práctica enfocado en fundamentos de agentes con tools, LangGraph multiagente y memoria persistente con `AsyncPostgresSaver` en Python.
