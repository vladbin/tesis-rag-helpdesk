import os
import traceback
from typing import Tuple
import streamlit as st
import pandas as pd
import plotly.express as px

import config
from app.infrastructure.embedding.embedding_service import SentenceTransformerEmbedding
from app.infrastructure.vector_store.chromadb_store import ChromaDBStore
from app.infrastructure.llm.llm_service import LLMService
from app.infrastructure.evaluation.ragas_evaluator import RagasEvaluator
from app.infrastructure.reranker.reranker_service import LocalReranker
from app.use_cases.indexing_use_case import IndexingUseCase
from app.use_cases.query_use_case import QueryUseCase
from app.use_cases.evaluation_use_case import EvaluationUseCase

# Configuración de Página
st.set_page_config(
    page_title="Help Desk RAG",
    page_icon="🤖",
    layout="wide"
)

# Inicialización de Servicios (Singleton Pattern)
@st.cache_resource
def initialize_services() -> Tuple[SentenceTransformerEmbedding, ChromaDBStore, LLMService, LocalReranker]:
    """
    Inicializa y cachea los servicios principales de la aplicación.
    Returns:
        Tupla con (embedding_service, vector_store, llm_service, reranker_service)
    """
    print("Inicializando servicios (Embeddings, VectorDB, LLM)...")
    return (
        SentenceTransformerEmbedding(),
        ChromaDBStore(),
        LLMService(),
        LocalReranker()
    )

embedding_service, vector_store, llm_service, reranker_service = initialize_services()

# Factory de Casos de Uso
def create_query_use_case(llm_choice: str) -> QueryUseCase:
    """
    Factory para crear instancias de QueryUseCase con diferentes LLMs.
    Args:
        llm_choice: Nombre del modelo LLM a utilizar
    Returns:
        Instancia configurada de QueryUseCase
    """
    return QueryUseCase(
        vector_store,
        embedding_service,
        llm_service,
        reranker_service=reranker_service,
        llm_model_name=llm_choice
    )


indexing_use_case = IndexingUseCase(vector_store, embedding_service)

# Constantes de UI
LLM_OPTIONS = ("ollama", "gemini", "openai", "openrouter")
SUCCESS_THRESHOLD = 0.7
MAX_TEXT_PREVIEW = 500

# Utilidades
def save_uploaded_files(uploaded_files) -> list[str]:
    """
    Guarda archivos subidos temporalmente en el directorio de datos.
    Args:
        uploaded_files: Lista de archivos subidos por Streamlit
    Returns:
        Lista de rutas de archivos guardados
    """
    os.makedirs(config.DATA_PATH, exist_ok=True)
    
    file_paths = []
    for f in uploaded_files:
        path = os.path.join(config.DATA_PATH, f.name)
        with open(path, "wb") as out_f:
            out_f.write(f.getvalue())
        file_paths.append(path)
    
    return file_paths

def save_qa_dataset(qa_dataset) -> str:
    """
    Guarda el dataset de evaluación en el path configurado.
    Args:
        qa_dataset: Archivo de dataset subido
    Returns:
        Ruta donde se guardó el dataset
    """
    qa_path = config.QA_DATASET_PATH
    os.makedirs(os.path.dirname(qa_path), exist_ok=True)
    with open(qa_path, "wb") as f:
        f.write(qa_dataset.getvalue())
    return qa_path

# Componentes de UI
def render_header():
    """Renderiza el encabezado principal de la aplicación."""
    st.title("🤖 Help Desk RAG")
    st.markdown(
        f"**Embedding Model:** `{config.EMBED_MODEL_NAME}` | "
        f"**Vector DB:** `ChromaDB`"
    )

def render_indexing_sidebar(uploaded_files):
    """
    Renderiza la sección de indexación en el sidebar.
    Args:
        uploaded_files: Archivos subidos por el usuario
    """
    st.sidebar.title("Fase 1: Indexación")
    
    if st.sidebar.button("Indexar Documentos"):
        if not uploaded_files:
            st.sidebar.warning("Por favor, carga al menos un documento.")
            return
        
        file_paths = save_uploaded_files(uploaded_files)
        
        with st.spinner("Indexando documentos... (Fase 1)"):
            try:
                indexing_use_case.execute(config.DATA_PATH)
                st.sidebar.success(
                    f"¡Indexación completada! {len(file_paths)} archivos procesados."
                )
                st.toast("Indexación exitosa.")
            except Exception as e:
                st.sidebar.error(f"Error al indexar: {e}")


def render_chat_configuration():
    """Renderiza la configuración del chat en el sidebar."""
    st.sidebar.title("Configuración de Chat")
    
    llm_option = st.sidebar.selectbox(
        "Elige el LLM para generar la respuesta:",
        LLM_OPTIONS,
        index=0,
        key="llm_choice"
    )
    
    if st.sidebar.button("Limpiar Historial de Chat"):
        st.session_state.messages = []
        st.rerun()
    
    return llm_option

def render_chat_interface(query_use_case, llm_option: str):
    """
    Renderiza la interfaz de chat principal.
    Args:
        query_use_case: Caso de uso para procesar queries
        llm_option: Modelo LLM seleccionado
    """
    st.header("Modo Chat")
    
    # Inicializar historial de chat
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Mostrar historial
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Input del usuario
    if prompt := st.chat_input("Haz una pregunta sobre tus documentos..."):
        # Añadir mensaje del usuario
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generar respuesta
        with st.chat_message("assistant"):
            with st.spinner(f"Pensando con {llm_option} y buscando en ChromaDB..."):
                history_for_rag = st.session_state.messages[:-1]
                answer = query_use_case.chat(prompt, history_for_rag)
                
                st.markdown(answer.response)
                
                # Mostrar fuentes
                render_source_nodes(answer.source_nodes)
        
        # Añadir respuesta al historial
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer.response
        })

def render_source_nodes(source_nodes):
    """
    Renderiza los nodos fuente recuperados.
    Args:
        source_nodes: Nodos fuente del contexto recuperado
    """
    with st.expander("Ver Contexto Utilizado (Fragmentos Recuperados)"):
        if not source_nodes:
            st.write("No se recuperó ningún contexto.")
            return
        
        for i, node in enumerate(source_nodes, 1):
            st.markdown(f"--- \n**Fragmento {i}** (ID: `{node.id}`)")
            preview_text = node.text[:MAX_TEXT_PREVIEW]
            if len(node.text) > MAX_TEXT_PREVIEW:
                preview_text += "..."
            st.text(preview_text)

def render_evaluation_panel():
    """Renderiza el panel de evaluación."""
    st.header("Fases 5 y 6: Evaluación")
    st.markdown("Carga un dataset (JSON/CSV) con `question` y `ground_truth`.")
    
    qa_dataset = st.file_uploader(
        "Cargar Dataset Q&A (Ground Truth)",
        type=["json", "csv"]
    )
    
    eval_llm_option = st.selectbox(
        "LLM para Evaluación:",
        LLM_OPTIONS,
        index=0,
        key="eval_llm_choice"
    )
    
    if st.button("Ejecutar Evaluación", use_container_width=True):
        handle_evaluation(qa_dataset, eval_llm_option)
    
    # Mostrar resultados si existen
    if "eval_result" in st.session_state and st.session_state.eval_result:
        render_evaluation_results()

def handle_evaluation(qa_dataset, eval_llm_option: str):
    """
    Maneja el proceso de evaluación.
    Args:
        qa_dataset: Dataset de preguntas y respuestas
        eval_llm_option: Modelo LLM para evaluación
    """
    if not qa_dataset:
        st.warning("Por favor, carga un dataset de Q&A.")
        return
    
    qa_path = save_qa_dataset(qa_dataset)
    
    with st.spinner(f"Ejecutando evaluación con Ragas usando {eval_llm_option}..."):
        try:
            ragas_evaluator = RagasEvaluator(
                llm_service=llm_service,
                model_name=eval_llm_option
            )
            
            current_query_uc = create_query_use_case(st.session_state.llm_choice)
            eval_use_case = EvaluationUseCase(
                evaluator=ragas_evaluator,
                query_use_case=current_query_uc
            )
            
            eval_result = eval_use_case.execute(qa_path)
            st.session_state.eval_result = eval_result
            st.toast("¡Evaluación completada!")
            
        except Exception as e:
            st.error(f"Error en la evaluación: {e}")
            with st.expander("Ver detalles del error"):
                st.code(traceback.format_exc())
            st.session_state.eval_result = None

def render_evaluation_results():
    """Renderiza los resultados de evaluación en pestañas."""
    st.divider()
    st.subheader("📊 Reporte de Evaluación (Ragas)")
    
    eval_result = st.session_state.eval_result
    metrics = eval_result.metrics
    df_results = pd.DataFrame(eval_result.detailed_results)
    
    tab_kpi, tab_graficos, tab_data = st.tabs([
        "📈 Métricas & Estadísticas",
        "📦 Distribución (Boxplot)",
        "📋 Datos Crudos"
    ])
    
    with tab_kpi:
        render_kpi_tab(metrics, df_results)
    
    with tab_graficos:
        render_charts_tab(df_results)
    
    with tab_data:
        render_data_tab(df_results)

def render_kpi_tab(metrics, df_results: pd.DataFrame):
    """
    Renderiza la pestaña de KPIs y estadísticas.
    Args:
        metrics: Objeto con métricas promedio
        df_results: DataFrame con resultados detallados
    """
    st.markdown("### Rendimiento Promedio (Media Aritmética)")
    
    # Métricas de Recuperación
    col_r1, col_r2 = st.columns(2)
    col_r1.metric(
        "Context Recall (Exhaustividad)",
        f"{metrics.context_recall:.3f}",
        delta_color="normal"
    )
    col_r2.metric(
        "Context Precision (Pureza)",
        f"{metrics.context_precision:.3f}",
        delta_color="normal"
    )
    
    # Métricas de Generación
    col_g1, col_g2 = st.columns(2)
    col_g1.metric(
        "Faithfulness (Seguridad)",
        f"{metrics.faithfulness:.3f}",
        delta_color="normal"
    )
    col_g2.metric(
        "Answer Relevancy (Calidad)",
        f"{metrics.answer_relevancy:.3f}",
        delta_color="normal"
    )
    
    st.markdown("---")
    render_statistical_analysis(df_results)

def render_statistical_analysis(df_results: pd.DataFrame):
    """
    Renderiza el análisis estadístico detallado.
    Args:
        df_results: DataFrame con resultados de evaluación
    """
    st.markdown("### 🧐 Análisis Estadístico (Answer Relevancy)")
    st.caption("Desglose para validación de consistencia del modelo generador.")
    
    relevancy_series = df_results['answer_relevancy']
    media = relevancy_series.mean()
    mediana = relevancy_series.median()
    std_dev = relevancy_series.std()
    
    # Métricas estadísticas
    st_col1, st_col2, st_col3 = st.columns(3)
    st_col1.metric(
        "Media",
        f"{media:.3f}",
        help="Promedio simple"
    )
    st_col2.metric(
        "Mediana",
        f"{mediana:.3f}",
        help="Valor central (menos sensible a outliers)",
        delta=f"{mediana-media:.3f} vs media"
    )
    st_col3.metric(
        "Desv. Estándar",
        f"{std_dev:.3f}",
        help="Estabilidad del modelo (menor es mejor)"
    )
    
    # Tasa de éxito
    tasa_exito = (relevancy_series >= SUCCESS_THRESHOLD).mean() * 100
    st.info(
        f"**Tasa de Éxito Operativo:** El **{tasa_exito:.1f}%** de las respuestas "
        f"superaron el umbral de calidad > {SUCCESS_THRESHOLD}."
    )

def render_charts_tab(df_results: pd.DataFrame):
    """
    Renderiza la pestaña de gráficos.
    Args:
        df_results: DataFrame con resultados de evaluación
    """
    st.markdown("##### Distribución de Puntajes por Métrica")
    st.caption(
        "El diagrama de caja permite identificar la dispersión "
        "y los valores atípicos (outliers)."
    )
    
    # Preparar datos
    df_melted = df_results.melt(
        value_vars=[
            'context_precision',
            'context_recall',
            'faithfulness',
            'answer_relevancy'
        ],
        var_name='Métrica',
        value_name='Puntaje'
    )
    
    # Crear gráfico
    fig = px.box(
        df_melted,
        x="Métrica",
        y="Puntaje",
        points="all",
        color="Métrica",
        title="Estabilidad del Sistema RAG"
    )
    fig.update_layout(yaxis_range=[0, 1.1])
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("""
    **Interpretación:**
    * **Caja compacta:** Alta consistencia.
    * **Caja alargada:** Alta volatilidad (el modelo a veces acierta, a veces no).
    * **Puntos fuera:** Outliers (casos anómalos).
    """)

def render_data_tab(df_results: pd.DataFrame):
    """
    Renderiza la pestaña de datos crudos.
    Args:
        df_results: DataFrame con resultados de evaluación
    """
    st.dataframe(df_results, use_container_width=True)
    
    # Botón de descarga
    csv = df_results.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="💾 Descargar Reporte CSV",
        data=csv,
        file_name='rag_evaluation_results.csv',
        mime='text/csv',
    )

def main():
    """Función principal que orquesta la aplicación."""
    render_header()
    
    # Sidebar: Indexación y Configuración
    uploaded_files = st.sidebar.file_uploader(
        "Carga tus documentos (txt, pdf, docx, md)",
        accept_multiple_files=True
    )
    
    render_indexing_sidebar(uploaded_files)
    llm_option = render_chat_configuration()
    
    # Obtener caso de uso de query
    query_use_case = create_query_use_case(llm_option)
    
    # Layout principal (columnas)
    col1, col2 = st.columns([2, 1])
    
    with col1:
        render_chat_interface(query_use_case, llm_option)
    
    with col2:
        render_evaluation_panel()

if __name__ == "__main__":
    main()