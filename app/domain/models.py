from pydantic import BaseModel, Field
from typing import List, Dict, Any

class Document(BaseModel):
    """Representa un documento o fragmento de texto."""
    id: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

class Query(BaseModel):
    """Representa una pregunta del usuario."""
    text: str

class Answer(BaseModel):
    """Representa la respuesta generada."""
    response: str
    source_nodes: List[Document] = Field(default_factory=list)

class EvaluationMetrics(BaseModel):
    """Define las métricas de evaluación del RAG."""
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float
    
class EvaluationResult(BaseModel):
    """Contiene el resultado detallado de la evaluación."""
    metrics: EvaluationMetrics
    detailed_results: List[Dict[str, Any]] = Field(default_factory=list)