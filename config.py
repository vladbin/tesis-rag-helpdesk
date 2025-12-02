import os
from dotenv import load_dotenv

load_dotenv()

# --- Configuración General ---
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM = "ollama" # Opciones: "gemini", "openai", "local"
EVALUATION_LLM = "ollama"
TOP_K = 10 # Número de fragmentos a recuperar
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
RERANKER_MODEL = "BAAI/bge-reranker-base" # Un modelo de reranker popular
RERANKER_TOP_N = 3 # El número de chunks a pasar al LLM (después de re-clasificar)

# --- Rutas ---
DATA_PATH = "./data/documents"
QA_DATASET_PATH = "./data/qa_dataset/qa_dataset.json" # Ejemplo de ruta
CHROMA_PATH = "./persistence/chroma_db"
COLLECTION_NAME = "rag_collection"

# --- API Keys ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
DEEPSEEK_API_KEY=os.getenv("DEEPSEEK_API_KEY")