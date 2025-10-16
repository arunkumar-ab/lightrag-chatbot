import os
import re
from typing import List, Dict
import pdfplumber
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


def chunk_pdf_file(file_path: str, para_chunk_size=1000, para_chunk_overlap=300, table_chunk_size=500) -> List[Dict]:
    """Chunk a PDF file into paragraphs + tables separately."""
    chunks: List[Dict] = []
    paragraphs: List[str] = []

    with pdfplumber.open(file_path) as pdf:
        for page_idx, page in enumerate(pdf.pages):
            # --- Paragraphs only ---
            text = page.extract_text()
            if text:
                paragraphs.append(clean_text(text))

            # --- Tables separately ---
            tables = page.extract_tables()
            for t_idx, table in enumerate(tables):
                if not table:
                    continue
                headers = [clean_text(cell) for cell in table[0]]
                rows = [[clean_text(cell) for cell in row] for row in table[1:]]
                table_chunks = chunk_table(headers, rows, chunk_size=table_chunk_size)
                for i, chunk in enumerate(table_chunks):
                    chunks.append({
                        "page_content": chunk,  # list of rows
                        "source": file_path,
                        "type": "table",
                        "page_index": page_idx,
                        "table_index": t_idx,
                        "chunk_index": i
                    })

    # --- Recursive chunking of paragraphs ---
    if paragraphs:
        full_text = "\n\n".join(paragraphs)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=para_chunk_size,
            chunk_overlap=0
        )
        para_chunks = splitter.split_text(full_text)
        for chunk in para_chunks:
            chunks.append({
                "page_content": clean_text(chunk),
                "source": file_path,
                "type": "text"
            })

    return chunks


def chunk_pdf_folder(folder_path: str, para_chunk_size=1000, para_chunk_overlap=300, table_chunk_size=500) -> List[Dict]:
    """Process all PDF files in a folder, skipping unsupported files."""
    all_chunks: List[Dict] = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            file_path = os.path.join(folder_path, filename)
            print(f"Processing: {file_path}")
            all_chunks.extend(
                chunk_pdf_file(file_path, para_chunk_size, para_chunk_overlap, table_chunk_size)
            )
    return all_chunks


if __name__ == "__main__":
    folder_path = r"D:\RAG\openai_lightrag\files"
    chunks = chunk_pdf_folder(folder_path, para_chunk_size=650, para_chunk_overlap=100, table_chunk_size=600)
    print(f"Total chunks processed: {len(chunks)}")
    # Optional: print first 5 chunks for verification
    for c in chunks[:5]:
        print(c)
