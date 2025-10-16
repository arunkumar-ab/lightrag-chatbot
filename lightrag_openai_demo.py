import os
import asyncio
import logging
import logging.config
import pdfplumber

from lightrag import LightRAG
from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.utils import logger, set_verbose_debug, setup_logger
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

# Config
WORKING_DIR = r"D:\RAG\openai_lightrag"
FOLDER_PATH = r"D:\RAG\openai_lightrag\files"
openai_key = os.getenv("OPENAI_API_KEY")

# Neo4j (used internally by LightRAG)
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# MongoDB
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB = os.getenv("MONGO_DB", "lightrag_db")

# Faiss
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", os.path.join(WORKING_DIR, "faiss_index.bin"))
setup_logger("lightrag", level="INFO")


def configure_logging():
    for logger_name in ["uvicorn", "uvicorn.access", "uvicorn.error", "lightrag"]:
        logger_instance = logging.getLogger(logger_name)
        logger_instance.handlers = []
        logger_instance.filters = []

    log_file_path = os.path.abspath(os.path.join(WORKING_DIR, "lightrag_preprocess.log"))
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
        # kv_storage="MongoKVStorage",
        vector_db_storage_cls_kwargs={
            "cosine_better_than_threshold": 0.3  # Your desired threshold
        }
    )
    await rag.initialize_storages()
    await initialize_pipeline_status()
    return rag


# ---------- Helper for Table Chunking ----------
def token_size(chunk):
    size = 0
    for row in chunk:
        size += sum(len(str(cell)) for cell in row if cell)  # count text length
    return size


def chunk_table(headers, rows, chunk_size=500):
    chunks = []
    current_chunk = [headers]
    current_len = token_size([headers])

    for row in rows:
        row_len = token_size([row])
        if current_len + row_len <= chunk_size:
            current_chunk.append(row)
            current_len += row_len
        else:
            chunks.append(current_chunk)
            current_chunk = [headers, row]
            current_len = token_size([headers, row])

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# ---------- File Processor ----------
def process_folder(folder_path):
    all_chunks = []
    loader_map = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".docx": UnstructuredWordDocumentLoader,
        ".doc": UnstructuredWordDocumentLoader,
    }

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        ext = os.path.splitext(filename)[1].lower()

        # 1. Process text normally
        if ext in loader_map:
            print(f"Loading file: {filename}")
            loader = loader_map[ext](file_path)
            docs = loader.load()
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_documents(docs)
            all_chunks.extend(chunks)

        # 2. Process tables from PDFs
        if ext == ".pdf":
            print(f"Extracting tables from: {filename}")
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    tables = page.extract_tables()
                    for table in tables:
                        if not table:
                            continue
                        header = table[0]
                        rows = table[1:]
                        table_chunks = chunk_table(header, rows, chunk_size=500)
                        for t_chunk in table_chunks:
                            all_chunks.append(list(t_chunk))
                            print(list(t_chunk))
        else:
            print(f"Skipping unsupported file: {filename}")

    print(f"Total chunks: {len(all_chunks)}")
    return all_chunks


async def main():
    if not openai_key:
        print("Error: OPENAI_API_KEY not set in .env")
        return

    rag = None
    try:
        rag = await initialize_rag()
        chunks = process_folder(FOLDER_PATH)

        for chunk in chunks:
            await rag.ainsert(
                chunk.page_content,
                file_paths=[chunk.metadata.get("source", "")]
            )
        print(f"Inserted {len(chunks)} chunks from {FOLDER_PATH}")
    finally:
        if rag:
            await rag.finalize_storages()


if __name__ == "__main__":
    configure_logging()
    asyncio.run(main())
    print("Preprocessing complete")
