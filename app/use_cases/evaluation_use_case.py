from app.domain.interfaces import IEvaluator
from app.domain.models import EvaluationResult
from app.use_cases.query_use_case import QueryUseCase
import config

class EvaluationUseCase:
    """Caso de uso para ejecutar la evaluación del sistema RAG."""
    
    def __init__(self, evaluator: IEvaluator, query_use_case: QueryUseCase):
        self.evaluator = evaluator
        self.query_use_case = query_use_case # El evaluador necesita el RAG para funcionar

    def execute(self, qa_dataset_path: str = config.QA_DATASET_PATH) -> EvaluationResult:
        """Ejecuta la evaluación y retorna los resultados."""
        
        try:
            print("Iniciando evaluación...")
            # Pasa el 'query_use_case' al evaluador de infraestructura
            # para que pueda generar las respuestas a medir.
            evaluation_result = self.evaluator.evaluate(
                qa_dataset_path=qa_dataset_path,
                query_use_case=self.query_use_case
            )
            print("Evaluación completada.")
            return evaluation_result
            
        except FileNotFoundError as e:
            print(f"Error: {e}")
            raise
        except Exception as e:
            print(f"Error inesperado durante la evaluación: {e}")
            raise