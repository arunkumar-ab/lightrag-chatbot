import os
import asyncio
import logging
import logging.config
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import logger, set_verbose_debug, setup_logger
from dotenv import load_dotenv

load_dotenv()

WORKING_DIR = r"D:\RAG\openai_lightrag"
openai_key = os.getenv("OPENAI_API_KEY")

setup_logger("lightrag", level="INFO")

def configure_logging():
    log_file_path = os.path.abspath(os.path.join(WORKING_DIR, "lightrag_query.log"))
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {"default": {"format": "%(levelname)s: %(message)s"}},
            "handlers": {
                "console": {"formatter": "default", "class": "logging.StreamHandler"},
                "file": {
                    "formatter": "default",
                    "class": "logging.handlers.RotatingFileHandler",
                    "filename": log_file_path,
                    "maxBytes": 10485760,
                    "backupCount": 5,
                    "encoding": "utf-8",
                },
            },
            "loggers": {"lightrag": {"handlers": ["console", "file"], "level": "INFO"}},
        }
    )
    logger.setLevel(logging.INFO)
    set_verbose_debug(False)


async def initialize_rag():
    rag = LightRAG(
        working_dir=WORKING_DIR,
        embedding_func=openai_embed,
        llm_model_func=gpt_4o_mini_complete,
        graph_storage="Neo4JStorage",
        workspace="project_b",
        vector_storage="FaissVectorDBStorage",
        kv_storage="MongoKVStorage",
        vector_db_storage_cls_kwargs={
        "cosine_better_than_threshold": 0.3  # Your desired threshold
    }
    )
    await rag.initialize_storages()
    await initialize_pipeline_status()
    return rag


async def main():
    if not openai_key:
        print("Error: OPENAI_API_KEY not set in .env")
        return

    rag = None
    try:
        rag = await initialize_rag()

        print("\n=====================")
        print("Query mode: local")
        print("=====================")

        print(
            await rag.aquery(
                "Where did Arun complete his degree", param=QueryParam(mode="local")
            )
        )

    finally:
        if rag:
            await rag.finalize_storages()


if __name__ == "__main__":
    configure_logging()
    asyncio.run(main())
    print("✅ Querying complete")
