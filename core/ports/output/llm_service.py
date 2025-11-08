import abc
from typing import List

class LLMService(abc.ABC):
    @abc.abstractmethod
    async def generate_text(self, prompt: str, temperature: float = 0.7) -> str:
        """Genera texto dado un prompt."""
        pass

    @abc.abstractmethod
    async def generate_questions(self, context: str, num_questions: int, question_type: str) -> List[str]:
        """Genera preguntas basadas en un contexto."""
        pass

    @abc.abstractmethod
    async def evaluate_answer(self, question: str, student_answer: str, correct_answer: str) -> str:
        """Evalúa una respuesta de estudiante."""
        pass
    """
    LLM service interface removed.

    Use the Gemini FastAPI endpoint or implement a service in infrastructure.
    """

    def _removed(*args, **kwargs):
        raise RuntimeError("LLM service interface removed — use Gemini FastAPI or implement in infrastructure")

    generate_text = _removed
    generate_questions = _removed
    evaluate_answer = _removed