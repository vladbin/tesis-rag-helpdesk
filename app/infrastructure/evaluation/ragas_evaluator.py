import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)
from ragas.llms import LlamaIndexLLMWrapper
from ragas.embeddings import LlamaIndexEmbeddingsWrapper
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from typing import Any
import time

from app.domain.interfaces import IEvaluator, ILLMService
from app.domain.models import EvaluationResult, EvaluationMetrics

class RagasEvaluator(IEvaluator):
    """
    Implementación de la evaluación Ragas con control estricto de cuota (Rate Limiting).
    """

    def __init__(self, llm_service: ILLMService, model_name: str = None):
        """Inicializa el evaluador con el servicio de LLM."""
        if model_name is None:
            import config
            model_name = config.DEFAULT_LLM
        
        llm = llm_service.get_model(model_name)
        self.ragas_llm = LlamaIndexLLMWrapper(llm)
        
        # Embeddings fijo: all-MiniLM-L6-v2
        llama_index_embeddings = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.ragas_embeddings = LlamaIndexEmbeddingsWrapper(llama_index_embeddings)

    def evaluate(self, qa_dataset_path: str, query_use_case: Any) -> EvaluationResult:
        """
        Ejecuta la evaluación RAG aplicando Rate Limiting en las llamadas a la API.
        """
        
        # 1. Cargar el dataset de ground truth (Q&A)
        try:
            if qa_dataset_path.endswith(".json"):
                df = pd.read_json(qa_dataset_path)
            elif qa_dataset_path.endswith(".csv"):
                df = pd.read_csv(qa_dataset_path)
            else:
                raise ValueError("Formato de dataset no soportado (usar .json o .csv)")
        except FileNotFoundError:
            raise FileNotFoundError(f"Dataset de evaluación no encontrado en: {qa_dataset_path}")

        # Configuración de Rate Limiting
        RATE_LIMIT_DELAY = 3.0
        
        # 2. Generar respuestas y contextos del sistema RAG con LÍMITE DE TASA
        results = []
        num_questions = len(df)
        print(f"Fase 1/2: Generando respuestas RAG para {num_questions} preguntas...")
        
        for index, row in df.iterrows():
            question = row['question']
            
            # --- Aplicar Pausa ANTES de la llamada al LLM ---
            if index > 0:
                print(f"   Pausa {RATE_LIMIT_DELAY:.1f}s (prevención de cuota) antes de la pregunta {index+1}/{num_questions}...")
                time.sleep(RATE_LIMIT_DELAY) 
            
            try:
                # Esta es una llamada que consume cuota
                rag_answer = query_use_case.chat(question, chat_history=[])
                
                results.append({
                    "question": question,
                    "answer": rag_answer.response,
                    "contexts": [node.text for node in rag_answer.source_nodes], 
                    "ground_truth": row['ground_truth']
                })

                print(f"Respuesta {index+1}/{num_questions} generada.")
            except Exception as e:
                # Detener si hay un error de cuota/API
                print(f"Error al procesar pregunta {index+1}. Se detiene la generación. Error: {e}")
                break
        
        rag_results_df = pd.DataFrame(results)
        
        if rag_results_df.empty:
             raise RuntimeError("No se generaron respuestas RAG para la evaluación.")

        # 3. Convertir a formato 'datasets' de Hugging Face
        dataset = Dataset.from_pandas(rag_results_df)

        # 4. Definir las métricas y ejecutar una por una
        llm_heavy_metrics = [context_precision, faithfulness, answer_relevancy]
        llm_lite_metrics = [context_recall]
        all_metric_dfs = []
        
        print("\nFase 2/2: Calculando Métricas Ragas (LLM-Heavy y LLM-Lite)...")

        # 5. Ejecutar Evaluación Métrica por Métrica (LLM-Heavy) con LÍMITE DE TASA
        for metric in llm_heavy_metrics:
            metric_name = metric.name
            print(f"   -> Calculando métrica LLM-Heavy: **{metric_name}**")
            
            # --- Aplicar Pausa ANTES de la llamada a Ragas ---
            print(f"   Pausa {RATE_LIMIT_DELAY:.1f}s (prevención de cuota) antes de iniciar el cálculo...")
            time.sleep(RATE_LIMIT_DELAY) 

            score = evaluate(
                dataset, 
                metrics=[metric], # Solo una métrica
                llm=self.ragas_llm,
                embeddings=self.ragas_embeddings
            )
            
            df_result = score.to_pandas()[[metric_name]]
            all_metric_dfs.append(df_result)
            print(f"   **{metric_name}** completada.")

        # 6. Calcular métrica LLM-Lite (context_recall)
        print("\n   -> Calculando métrica LLM-Lite: **context_recall** (Bajo consumo de LLM)")
        score_recall = evaluate(
             dataset, 
             metrics=llm_lite_metrics, 
             llm=self.ragas_llm,
             embeddings=self.ragas_embeddings
         )
        all_metric_dfs.append(score_recall.to_pandas()[['context_recall']])
        print("   **context_recall** completada.")
        
        # 7. Combinar los resultados y preparar el reporte
        detailed_df = rag_results_df.copy()
        
        # Fusionar secuencialmente las columnas de métricas
        for metric_df in all_metric_dfs:
            # Merge por índice (asumiendo que los índices se preservan después de evaluate)
            detailed_df = detailed_df.merge(metric_df, left_index=True, right_index=True, how='left')

        # Calcular promedios
        metrics_data = EvaluationMetrics(
            context_precision=detailed_df.get('context_precision', pd.Series([0.0])).mean(),
            context_recall=detailed_df.get('context_recall', pd.Series([0.0])).mean(),
            faithfulness=detailed_df.get('faithfulness', pd.Series([0.0])).mean(),
            answer_relevancy=detailed_df.get('answer_relevancy', pd.Series([0.0])).mean()
        )
        
        print("\nEvaluación RAG completada con Rate Limiting aplicado.")
        
        return EvaluationResult(
            metrics=metrics_data,
            detailed_results=detailed_df.to_dict('records')
        )