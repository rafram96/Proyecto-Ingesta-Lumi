from langchain_ollama import ChatOllama
from infrastructure.config import settings
import logging

logger = logging.getLogger(__name__)

class OllamaLLMService:
    """Servicio LLM usando Ollama (LLaMA 3.2)"""
    
    def __init__(self):
        self.llm = ChatOllama(
            model=settings.RAG_LLM_MODEL,
            base_url=settings.OLLAMA_URL,
            temperature=0.7
        )
    
    async def generate_response(self, prompt: str) -> str:
        """
        Genera una respuesta usando el LLM
        
        Args:
            prompt: El texto de entrada para el LLM
            
        Returns:
            str: La respuesta generada
        """
        try:
            logger.info(f"Generando respuesta para prompt de {len(prompt)} caracteres")
            response = await self.llm.ainvoke(prompt)
            logger.info("Respuesta generada exitosamente")
            return response.content
        except Exception as e:
            logger.error(f"Error generando respuesta: {str(e)}")
            raise