# from neo4j import GraphDatabase

# uri = "neo4j://127.0.0.1:7687"
# driver = GraphDatabase.driver(uri, auth=("neo4j", "Arun9150159925"))

# with driver.session() as session:
#     result = session.run("RETURN 'Neo4j connection OK' AS msg")
#     for record in result:
#         print(record["msg"])
import pdfplumber

# with pdfplumber.open("example.pdf") as pdf:
#     for page in pdf.pages:
#         tables = page.extract_tables()
#         for table in tables:
#             headers = table[0]
#             rows = table[1:]
#             json_table = [dict(zip(headers, row)) for row in rows]
#             print(json_table)
from docx import Document

def extract_tables_from_docx(file_path):
    doc = Document(file_path)
    tables_json = []

    for table in doc.tables:
        # assume first row is header
        headers = [cell.text.strip() for cell in table.rows[0].cells]
        for row in table.rows[1:]:
            row_data = [cell.text.strip() for cell in row.cells]
            tables_json.append(dict(zip(headers, row_data)))

    return tables_json

# Usage
tables = extract_tables_from_docx("Name.docx")
print(tables)