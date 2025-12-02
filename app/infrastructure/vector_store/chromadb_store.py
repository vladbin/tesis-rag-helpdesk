import chromadb
from llama_index.core.vector_stores.types import VectorStore
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.schema import BaseNode
from typing import List

from app.domain.interfaces import IVectorStore
import config

class ChromaDBStore(IVectorStore):
    """Implementación concreta del almacén vectorial con ChromaDB."""
    _store: VectorStore = None
    _client: chromadb.PersistentClient = None
    _collection: chromadb.Collection = None

    def __init__(self, path: str = config.CHROMA_PATH, collection_name: str = config.COLLECTION_NAME):
        self.path = path
        self.collection_name = collection_name
        self._initialize()

    def _initialize(self):
        """Inicializa el cliente y la colección de ChromaDB."""
        if self._client is None:
            self._client = chromadb.PersistentClient(path=self.path)
        
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(self.collection_name)
            
        if self._store is None:
            self._store = ChromaVectorStore(chroma_collection=self._collection)

    def get_store(self) -> VectorStore:
        return self._store

    def add_nodes(self, nodes: List[BaseNode]) -> None:
        """Añade nodos al almacén. LlamaIndex maneja la lógica interna."""
        # La adición se maneja a través del VectorStoreIndex en el caso de uso,
        # pero esta es la interfaz que expone el almacén.
        pass