from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from infrastructure.config import get_llm_service

router = APIRouter(prefix="/llm", tags=["LLM"])

class PromptRequest(BaseModel):
    prompt: str
    max_tokens: int = 500

class LLMResponse(BaseModel):
    response: str
    model: str

@router.post("/generate", response_model=LLMResponse)
async def generate_text(request: PromptRequest):
    """
    Genera texto usando el LLM configurado (LLaMA 3.2 vía Ollama)
    
    Example:
        ```json
        {
            "prompt": "Explica qué es un sistema RAG en 2 párrafos",
            "max_tokens": 300
        }
        ```
    """
    try:
        llm_service = get_llm_service()
        response = await llm_service.generate_response(request.prompt)
        
        return LLMResponse(
            response=response,
            model="llama3.2:latest"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al generar respuesta: {str(e)}")

@router.get("/health")
async def llm_health():
    """
    Verifica que el servicio LLM esté disponible
    """
    try:
        llm_service = get_llm_service()
        test_response = await llm_service.generate_response("Di 'OK' si funcionas correctamente")
        
        return {
            "status": "healthy",
            "model": "llama3.2:latest",
            "provider": "ollama",
            "test_response": test_response[:100]  # Primeros 100 chars
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"LLM no disponible: {str(e)}")

@router.post("/chat")
async def chat(request: PromptRequest):
    """
    Endpoint de chat simple con LLaMA 3.2
    
    Example:
        ```json
        {
            "prompt": "¿Qué es la inteligencia artificial?",
            "max_tokens": 200
        }
        ```
    """
    try:
        llm_service = get_llm_service()
        response = await llm_service.generate_response(request.prompt)
        
        return {
            "question": request.prompt,
            "answer": response,
            "model": "llama3.2:latest",
            "provider": "ollama"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en chat: {str(e)}")