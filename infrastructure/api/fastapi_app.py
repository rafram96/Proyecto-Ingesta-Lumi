import os
import logging
import asyncio
from typing import Optional

from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    import google.generativeai as genai
except Exception:
    genai = None

API_ROOT = os.getenv("API_ROOT_PATH", "")

app = FastAPI(title="RAG System API", version="1.0.0", root_path=API_ROOT)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter(prefix="/grupo3-rag")


class PromptRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 500


class LLMResponse(BaseModel):
    response: str
    model: str


def _get_gemini_client():
    if genai is None:
        raise RuntimeError("google.generativeai SDK not installed")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")

    # genai.Client exists in newer SDKs
    try:
        client = genai.Client()
    except Exception:
        # Fallback: configure global
        genai.configure(api_key=api_key)
        client = genai

    return client


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.post("/llm/generate", response_model=LLMResponse)
async def generate(request: PromptRequest):
    """Genera texto usando Google Gemini (genai)."""
    try:
        client = _get_gemini_client()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    # Call the client in a thread to avoid blocking the event loop
    def call_genai():
        try:
            # Some SDK versions expose client.models.generate_content
            if hasattr(client, "models"):
                resp = client.models.generate_content(
                    model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"),
                    contents=request.prompt,
                )
                # resp may be an object or dict
                if hasattr(resp, "text"):
                    return str(resp.text)
                if isinstance(resp, dict):
                    # Try common shapes
                    if "candidates" in resp and resp["candidates"]:
                        return resp["candidates"][0].get("content", str(resp))
                    return str(resp)
            # Last resort
            return str(resp)
        except Exception as e:
            raise

    try:
        text = await asyncio.to_thread(call_genai)
        return LLMResponse(response=text, model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error calling Gemini: {e}")


app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("API_PORT", 7001))
    host = os.getenv("API_HOST", "0.0.0.0")
    uvicorn.run("infrastructure.api.fastapi_app:app", host=host, port=port, reload=False)
