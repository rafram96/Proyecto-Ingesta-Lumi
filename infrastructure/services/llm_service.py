import os
import logging
import asyncio
from typing import List, Optional
from fastapi import HTTPException

logger = logging.getLogger("llm_service")

EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))

def _get_genai_client():
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("google.genai package not found") from exc

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")

    try:
        client = genai.Client(api_key=api_key)
        return client
    except Exception as exc:
        raise RuntimeError(f"Failed to create genai.Client: {exc}")

async def embed_text(text: str) -> List[float]:
    """Generates an embedding for a single text string."""
    if not text:
        return []
    
    return await asyncio.to_thread(_run_embed_text, text)

def _run_embed_text(text: str) -> List[float]:
    client = _get_genai_client()
    model_name = "gemini-embedding-001"
    
    try:
        # Try new SDK style
        if hasattr(client, "models") and hasattr(client.models, "embed_content"):
            from google.genai import types
            config = types.EmbedContentConfig(
                task_type="SEMANTIC_SIMILARITY",
                output_dimensionality=EMBEDDING_DIM
            )
            resp = client.models.embed_content(
                model=model_name,
                contents=text,
                config=config
            )
        else:
            # Fallback
            resp = client.models.embed_content(
                model=model_name,
                content=text
            )
            
        # Extract embedding
        # Handle various response formats (object with .embeddings, .embedding, or dict)
        embedding = None
        
        # Case 1: Response has 'embeddings' list (batch style)
        if hasattr(resp, "embeddings") and resp.embeddings:
            embedding = resp.embeddings[0]
        # Case 2: Response has 'embedding' (single style)
        elif hasattr(resp, "embedding") and resp.embedding:
            embedding = resp.embedding
        # Case 3: Dict access
        elif isinstance(resp, dict):
            embedding = resp.get("embedding") or (resp.get("embeddings")[0] if resp.get("embeddings") else None)
            
        # Extract values from the embedding object
        values = None
        if embedding:
            if hasattr(embedding, "values"):
                values = embedding.values
            elif hasattr(embedding, "embedding"): # Nested?
                values = embedding.embedding
            elif isinstance(embedding, list):
                values = embedding
            elif isinstance(embedding, dict):
                values = embedding.get("values") or embedding.get("embedding")
                
        if not values:
            # Direct values on response?
            values = getattr(resp, "values", None)
            
        if not values:
             raise RuntimeError(f"Could not extract embedding values from response: {resp}")

        return list(values)

    except Exception as exc:
        logger.error(f"Embedding failed: {exc}")
        raise RuntimeError(f"Embedding failed: {exc}")

async def generate_response(prompt: str, model: str = "gemini-2.5-flash") -> str:
    """Generates a text response from the LLM."""
    return await asyncio.to_thread(_run_generate, prompt, model)

def _run_generate(prompt: str, model_name: str) -> str:
    client = _get_genai_client()
    
    try:
        if hasattr(client, "models") and hasattr(client.models, "generate_content"):
            resp = client.models.generate_content(model=model_name, contents=prompt)
        else:
            resp = client.generate_content(model=model_name, contents=prompt)
            
        text = getattr(resp, "text", None)
        if text:
            return text
            
        if isinstance(resp, dict):
             candidates = resp.get("candidates", [])
             if candidates:
                 return candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                 
        return str(resp)
    except Exception as exc:
        logger.error(f"Generation failed: {exc}")
        raise RuntimeError(f"Generation failed: {exc}")
