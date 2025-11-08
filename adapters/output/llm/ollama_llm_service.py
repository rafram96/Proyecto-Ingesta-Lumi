"""
Ollama LLM adapter removed.

Ollama support was removed in favor of Gemini-only. This module is
stubbed to avoid import errors. If you need Ollama again, reimplement
the adapter here.
"""

def _removed(*args, **kwargs):
    raise RuntimeError("Ollama adapter removed — use Gemini via infrastructure/api/fastapi_app.py")

class OllamaLLMService:
    def __init__(self, *args, **kwargs):
        _removed()

    async def generate_response(self, *args, **kwargs):
        _removed()