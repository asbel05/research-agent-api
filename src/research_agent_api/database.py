from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from research_agent_api.config import settings

pool = AsyncConnectionPool(
    conninfo=settings.database_url,
    min_size=1,
    max_size=5,
    open=False,
    kwargs={
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
    },
)


async def init_checkpointer() -> AsyncPostgresSaver:
    await pool.open()
    await pool.wait()
    serde = JsonPlusSerializer(allowed_msgpack_modules=None)
    checkpointer = AsyncPostgresSaver(pool, serde=serde)
    await checkpointer.setup()
    return checkpointer


async def close_pool() -> None:
    await pool.close()
