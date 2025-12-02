from llama_index.core.embeddings import BaseEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from app.domain.interfaces import IEmbeddingService
import config

class SentenceTransformerEmbedding(IEmbeddingService):
    """Implementación concreta del servicio de embedding."""
    _model: BaseEmbedding = None

    def __init__(self, model_name: str = config.EMBED_MODEL_NAME):
        self.model_name = model_name
        self._load_model()

    def _load_model(self):
        """Carga el modelo de HuggingFace."""
        if self._model is None:
            self._model = HuggingFaceEmbedding(model_name=self.model_name)
    
    def get_model(self) -> BaseEmbedding:
        return self._model