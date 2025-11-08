"""
LLM endpoints removed.

Los endpoints LLM anteriores (basados en Ollama) fueron removidos. La
aplicación ahora expone un endpoint Gemini en
`infrastructure/api/fastapi_app.py`. Este archivo es un stub para evitar
imports rotos mientras se limpia el repositorio.
"""

def _removed(*args, **kwargs):
    raise RuntimeError("LLM endpoints removed — use infrastructure/api/fastapi_app.py")

generate_text = _removed
llm_health = _removed
chat = _removed