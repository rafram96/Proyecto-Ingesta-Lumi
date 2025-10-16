import logging
from typing import List
from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from core.ports.output.embedding_service import EmbeddingService
from core.ports.output.llm_service import LLMService
from infrastructure.config import settings

logger = logging.getLogger(__name__)

class LangChainOllamaService(EmbeddingService, LLMService):
    def __init__(self, ollama_url: str):
        self.embedding_model = "nomic-embed-text"
        self.llm_model = "llama3.2:latest"
        
        self.embeddings = OllamaEmbeddings(
            base_url=ollama_url.replace("/api", ""), # LangChain necesita la URL base sin /api
            model=self.embedding_model
        )
        self.llm = Ollama(
            base_url=ollama_url.replace("/api", ""),
            model=self.llm_model
        )
        self.output_parser = StrOutputParser()

    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Genera embeddings usando el wrapper de LangChain."""
        return self.embeddings.embed_documents(texts)

    async def generate_text(self, prompt: str, temperature: float = 0.7) -> str:
        """Genera texto usando el LLM de LangChain."""
        chain = self.llm | self.output_parser
        return await chain.ainvoke(prompt)
    
    async def generate_response(self, prompt: str) -> str:
        """Genera una respuesta simple del LLM (alias de generate_text)"""
        return await self.generate_text(prompt)
    
    # Los otros métodos se simplifican al construir prompts y cadenas
    async def generate_questions(self, context: str, num_questions: int, question_type: str) -> List[str]:
        prompt_template = ChatPromptTemplate.from_template(
            """Basado en el siguiente texto, genera {num_questions} preguntas de tipo '{question_type}'.
            Contexto:
            {context}
            ---
            Responde solo con la lista de preguntas, una por línea, sin numeración."""
        )
        chain = prompt_template | self.llm | self.output_parser
        result = await chain.ainvoke({
            "num_questions": num_questions,
            "question_type": question_type,
            "context": context
        })
        return [line.strip() for line in result.strip().split('\n') if line.strip()]

    async def evaluate_answer(self, question: str, student_answer: str, correct_answer: str) -> str:
        prompt_template = ChatPromptTemplate.from_template(
            """Evalúa la respuesta de un estudiante de forma constructiva.
            Pregunta: {question}
            Respuesta esperada/guía: {correct_answer}
            Respuesta del estudiante: {student_answer}
            ---
            Proporciona retroalimentación y asigna un nivel de logro (Inicio, Proceso, Logrado, Destacado)."""
        )
        chain = prompt_template | self.llm | self.output_parser
        return await chain.ainvoke({
            "question": question,
            "correct_answer": correct_answer,
            "student_answer": student_answer
        })