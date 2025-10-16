import os
import re
import docx
from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """Normalize whitespace and remove non-breaking spaces."""
    if not text:
        return ""
    text = text.replace("\xa0", " ")
    # text = re.sub(r'\s+', ' ', text)
    return text.strip()


def chunk_table(headers: List[str], rows: List[List[str]], chunk_size: int = 500) -> List[List[List[str]]]:
    """Split table into size-aware chunks."""
    def token_size(chunk_rows: List[List[str]]) -> int:
        return sum(len(str(cell)) for row in chunk_rows for cell in row if cell)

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


def chunk_word_file(file_path: str, para_chunk_size=1000, para_chunk_overlap=200, table_chunk_size=500) -> List[Dict]:
    """Chunk a Word file into paragraphs + tables separately."""
    doc = docx.Document(file_path)
    chunks: List[Dict] = []

    # --- Paragraphs only ---
    paragraphs = [clean_text(p.text) for p in doc.paragraphs if p.text.strip()]
    if paragraphs:
        full_text = "\n\n".join(paragraphs)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=para_chunk_size,
            chunk_overlap=para_chunk_overlap
        )
        para_chunks = splitter.split_text(full_text)
        for chunk in para_chunks:
            chunks.append({
                "page_content": clean_text(chunk),
                "source": file_path,
                "type": "text"
            })

    # --- Tables separately ---
    for t_idx, table in enumerate(doc.tables):
        if not table.rows:
            continue
        headers = [clean_text(cell.text) for cell in table.rows[0].cells]
        rows = [[clean_text(cell.text) for cell in row.cells] for row in table.rows[1:]]
        table_chunks = chunk_table(headers, rows, chunk_size=table_chunk_size)
        for i, chunk in enumerate(table_chunks):
            chunks.append({
                "page_content": chunk,  # list of rows
                "source": file_path,
                "type": "table",
                "table_index": t_idx,
                "chunk_index": i
            })

    return chunks


def chunk_word_folder(folder_path: str, para_chunk_size=1000, para_chunk_overlap=200, table_chunk_size=500) -> List[Dict]:
    """Process all Word files in a folder, skipping temporary files."""
    all_chunks: List[Dict] = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".docx") and not filename.startswith("~$"):
            file_path = os.path.join(folder_path, filename)
            print(f"Processing: {file_path}")
            all_chunks.extend(
                chunk_word_file(file_path, para_chunk_size, para_chunk_overlap, table_chunk_size)
            )
    return all_chunks


if __name__ == "__main__":
    folder_path = r"D:\RAG\openai_lightrag\files"
    chunks = chunk_word_folder(folder_path, para_chunk_size=550, para_chunk_overlap=50, table_chunk_size=500)
    print(f"Total chunks processed: {len(chunks)}")
    # Optional: print first 5 chunks for verification
    for c in chunks[:5]:
        print(c)
