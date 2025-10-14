import os
import io # Añadido para el archivo Minio
import logging
from typing import List
import google.generativeai as genai
from tenacity import retry, wait_random_exponential, stop_after_attempt, retry_if_exception_type

from core.ports.output.embedding_service import EmbeddingService
from core.ports.output.llm_service import LLMService
from infrastructure.config import settings

logger = logging.getLogger(__name__)

# Definir las excepciones que queremos reintentar
class GeminiAPIError(Exception):
    pass

class GeminiLLMService(EmbeddingService, LLMService):
    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.model_embedding = genai.GenerativeModel(settings.EMBEDDING_MODEL_NAME)
        self.model_llm = genai.GenerativeModel(settings.LLM_MODEL_NAME)

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(5), retry=retry_if_exception_type(GeminiAPIError))
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Genera embeddings para una lista de textos."""
        embeddings_list = []
        try:
            # La API de Gemini Embeddings tiene límites por llamada, procesar en lotes si es necesario.
            # Para una lista pequeña, un loop simple está bien.
            for text in texts:
                response = self.model_embedding.embed_content(
                    model=settings.EMBEDDING_MODEL_NAME,
                    content=text
                )
                embeddings_list.append(response['embedding'])
            return embeddings_list
        except Exception as e:
            logger.error(f"Error al generar embeddings con Gemini: {e}", exc_info=True)
            raise GeminiAPIError(f"Error al generar embeddings: {e}")

    @retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(5), retry=retry_if_exception_type(GeminiAPIError))
    async def generate_text(self, prompt: str, temperature: float = 0.7) -> str:
        """Genera texto usando el modelo Gemini Pro."""
        try:
            response = await self.model_llm.generate_content_async(prompt, generation_config={"temperature": temperature})
            return response.text
        except Exception as e:
            logger.error(f"Error al generar texto con Gemini: {e}", exc_info=True)
            raise GeminiAPIError(f"Error al generar texto: {e}")

    async def generate_questions(self, context: str, num_questions: int, question_type: str) -> List[str]:
        """Placeholder para generar preguntas."""
        # TODO: Implementar usando generate_text con un prompt adecuado para preguntas
        prompt = f"""Basado en el siguiente contexto:
        {context}

        Genera {num_questions} preguntas de tipo '{question_type}'.
        Asegúrate de que las preguntas sean relevantes y variadas."""
        
        generated_text = await self.generate_text(prompt)
        # Aquí podrías parsear el texto generado para extraer las preguntas
        # Por ahora, un placeholder simple
        return [f"Pregunta {i+1} generada sobre el contexto." for i in range(num_questions)]

    async def evaluate_answer(self, question: str, student_answer: str, correct_answer: str) -> str:
        """Placeholder para evaluar respuestas."""
        # TODO: Implementar usando generate_text con un prompt adecuado para evaluación
        prompt = f"""Pregunta: {question}
        Respuesta del estudiante: {student_answer}
        Respuesta esperada: {correct_answer}

        Evalúa la respuesta del estudiante y proporciona retroalimentación explicativa.
        Asigna un nivel de logro cualitativo (C-Inicio, B-Proceso, A-Logrado, AD-Logro Destacado)
        basado en la precisión y profundidad de la respuesta.
        """
        return await self.generate_text(prompt)