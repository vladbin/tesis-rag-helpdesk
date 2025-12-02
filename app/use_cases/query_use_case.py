from llama_index.core import VectorStoreIndex
from llama_index.core.base.response.schema import Response
from llama_index.core.chat_engine import CondenseQuestionChatEngine
from llama_index.core.llms import ChatMessage, MessageRole
from typing import List, Dict

from app.core.prompts import CUSTOM_CONDENSE_PROMPT, CUSTOM_QA_PROMPT
from app.domain.interfaces import IVectorStore, IEmbeddingService, ILLMService, IReranker
from app.domain.models import Answer, Document
import config

class QueryUseCase:
    """
    Caso de uso para manejar la lógica de chat (RAG conversacional).
    """
    
    def __init__(self, 
                 vector_store: IVectorStore, 
                 embedding_service: IEmbeddingService, 
                 llm_service: ILLMService,
                 reranker_service: IReranker,
                 llm_model_name: str = config.DEFAULT_LLM):
        
        self.vector_store = vector_store.get_store()
        self.embedding_model = embedding_service.get_model()
        self.llm = llm_service.get_model(llm_model_name)
        self.reranker_postprocessor = reranker_service.get_postprocessor()
        
        self.index = VectorStoreIndex.from_vector_store(
            vector_store=self.vector_store,
            embed_model=self.embedding_model
        )
        
        # # 1. Primero, creamos el QueryEngine base
        # # Este motor se encargará de ejecutar el RAG (retrieve + synthesize)
        # base_query_engine = self.index.as_query_engine(
        #     llm=self.llm,
        #     similarity_top_k=config.TOP_K,
        #     text_qa_template=CUSTOM_QA_PROMPT
        # )

        # Creamos el QueryEngine base
        base_query_engine = self.index.as_query_engine(
            llm=self.llm,
            similarity_top_k=config.TOP_K,
            text_qa_template=CUSTOM_QA_PROMPT,
            node_postprocessors=[self.reranker_postprocessor] 
        )

        # 2. Luego, creamos el ChatEngine y le pasamos el QueryEngine base
        # Este motor se encargará de "condensar" la pregunta + historial
        # y luego le pasará la pregunta condensada al 'base_query_engine'.
        self.chat_engine = CondenseQuestionChatEngine.from_defaults(
            query_engine=base_query_engine,
            llm=self.llm, # El LLM para la tarea de condensación
            condense_question_prompt=CUSTOM_CONDENSE_PROMPT
            # verbose=True
        )

    def _convert_history_to_messages(self, chat_history: List[Dict[str, str]]) -> List[ChatMessage]:
        """Convierte el historial de session_state al formato de LlamaIndex."""
        messages = []
        for msg in chat_history:
            if msg["role"] == "user":
                messages.append(ChatMessage(role=MessageRole.USER, content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(ChatMessage(role=MessageRole.ASSISTANT, content=msg["content"]))
        return messages

    def chat(self, query_text: str, chat_history: List[Dict[str, str]]) -> Answer:
        """
        Ejecuta un turno de chat.
        1. Convierte el historial.
        2. Llama al chat_engine.
        3. Formatea la respuesta.
        """
        try:
            # 2. Convertir nuestro historial simple al formato de LlamaIndex
            converted_history = self._convert_history_to_messages(chat_history)
            
            # 3. Llamar al chat_engine
            response: Response = self.chat_engine.chat(
                message=query_text,
                chat_history=converted_history
            )
            
            source_nodes = []
            for node in response.source_nodes:
                source_nodes.append(Document(
                    id=node.node_id,
                    text=node.get_content(),
                    metadata=node.metadata or {}
                ))

            return Answer(
                response=str(response),
                source_nodes=source_nodes
            )
        except Exception as e:
            print(f"Error durante el chat: {e}")
            return Answer(response=f"Error al procesar la consulta: {e}", source_nodes=[])