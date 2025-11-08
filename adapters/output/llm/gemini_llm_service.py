"""
Gemini LLM service stub.

Se dejó un stub simple porque la app ahora expone un endpoint Gemini en
`infrastructure/api/fastapi_app.py`. Si necesitas usar Gemini desde código
en otras partes del proyecto, reimplementa este adaptador con la SDK
oficial `google.generativeai` y configura `GEMINI_API_KEY`.
"""

class GeminiLLMService:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "Gemini adapter is not implemented here; use infrastructure/api/fastapi_app.py or implement this adapter."
        )

    async def generate_text(self, *args, **kwargs):
        raise RuntimeError("Gemini adapter not implemented")

    async def generate_embeddings(self, *args, **kwargs):
        raise RuntimeError("Gemini adapter not implemented")