import os
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.core.node_parser import SentenceSplitter

from app.domain.interfaces import IVectorStore, IEmbeddingService
import config

class IndexingUseCase:
    """Caso de uso para la indexación de documentos."""
    
    def __init__(self, vector_store: IVectorStore, embedding_service: IEmbeddingService):
        self.vector_store = vector_store.get_store()
        self.embedding_model = embedding_service.get_model()

    def execute(self, data_path: str = config.DATA_PATH) -> bool:
        """
        Carga documentos, genera embeddings y los almacena en ChromaDB.
        """
        try:
            # 1. Cargar documentos
            if not os.path.exists(data_path):
                os.makedirs(data_path)
            
            documents = SimpleDirectoryReader(data_path).load_data()
            if not documents:
                print("No se encontraron documentos para indexar.")
                return False
            
            # 2. DEFINE TU CONFIGURACIÓN DE CHUNKS
            chunk_config = SentenceSplitter(
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP
            )

            # 3. Configurar contexto de almacenamiento (StorageContext)
            storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
            
            # 4. Crear el índice (Fase 1: Preprocesa, Embedde, Almacena)
            VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
                embed_model=self.embedding_model,
                transformations=[chunk_config]
            )
            
            print(f"Indexación completada. {len(documents)} documentos procesados.")
            return True
            
        except Exception as e:
            print(f"Error durante la indexación: {e}")
            return False