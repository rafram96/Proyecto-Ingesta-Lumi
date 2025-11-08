"""
Documentos endpoints removed.

The document upload/processing endpoints relied on the old core/adapters
architecture (Ollama + heavy RAG flow) and were removed during the
repository simplification. Use the simplified Gemini-only API in
`infrastructure/api/fastapi_app.py` and implement document processing in
infrastructure if required.
"""

def _removed(*args, **kwargs):
    raise RuntimeError("Document endpoints removed — reimplement in infrastructure if needed")

upload_document = _removed
