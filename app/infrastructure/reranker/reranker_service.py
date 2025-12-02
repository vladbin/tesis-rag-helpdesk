from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.postprocessor.sbert_rerank import SentenceTransformerRerank

import config
from app.domain.interfaces import IReranker

class LocalReranker(IReranker):
    """Implementación de un Reranker local usando SentenceTransformers."""
    
    _reranker: BaseNodePostprocessor = None

    def __init__(self, 
                 model_name: str = config.RERANKER_MODEL, 
                 top_n: int = config.RERANKER_TOP_N):
        
        self.model_name = model_name
        self.top_n = top_n
        self._load_model()

    def _load_model(self):
        """Carga el modelo de reranking."""
        if self._reranker is None:
            # Esta clase de LlamaIndex descargará y usará el modelo local
            self._reranker = SentenceTransformerRerank(
                model=self.model_name,
                top_n=self.top_n
            )
            print(f"Reranker local cargado (Modelo: {self.model_name})")

    def get_postprocessor(self) -> BaseNodePostprocessor:
        return self._reranker