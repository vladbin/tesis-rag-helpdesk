from abc import ABC, abstractmethod
from typing import List, Any
from llama_index.core.schema import BaseNode
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM
from llama_index.core.vector_stores.types import VectorStore
from llama_index.core.postprocessor.types import BaseNodePostprocessor

from app.domain.models import Query, Answer, EvaluationResult, Document

class IEmbeddingService(ABC):
    """Interfaz para el modelo de embeddings."""
    @abstractmethod
    def get_model(self) -> BaseEmbedding:
        """Retorna la instancia del modelo de embedding."""
        pass

class IVectorStore(ABC):
    """Interfaz para la base de datos vectorial."""
    @abstractmethod
    def get_store(self) -> VectorStore:
        """Retorna la instancia del almacén vectorial."""
        pass
    
    @abstractmethod
    def add_nodes(self, nodes: List[BaseNode]) -> None:
        """Añade nodos (documentos embedidos) al almacén."""
        pass

class ILLMService(ABC):
    """Interfaz para el Modelo de Lenguaje (LLM)."""
    @abstractmethod
    def get_model(self, model_name: str = "default") -> LLM:
        """Retorna la instancia del LLM (Gemini, GPT, etc.)."""
        pass

class IDocumentLoader(ABC):
    """Interfaz para cargar documentos desde una fuente."""
    @abstractmethod
    def load_data(self, path: str) -> List[Document]:
        """Carga documentos desde una ruta o fuente."""
        pass

class IEvaluator(ABC):
    """Interfaz para el sistema de evaluación RAG."""
    @abstractmethod
    def evaluate(self, qa_dataset_path: str, query_use_case: Any) -> EvaluationResult:
        """Ejecuta la evaluación usando un dataset de Q&A."""
        pass

class IReranker(ABC):
    """Interfaz para un servicio de Re-ranking."""
    @abstractmethod
    def get_postprocessor(self) -> BaseNodePostprocessor:
        """Retorna la instancia del post-procesador de nodos (reranker)."""
        pass