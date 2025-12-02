# Prototipo RAG Local para Mesa de Ayuda (Tesis UDEP)

Este repositorio contiene el código fuente, recursos y metodología implementada en el trabajo de investigación: **"Desarrollo de un prototipo de chatbot inteligente basado en arquitectura de generación aumentada por recuperación (RAG), para la automatización de consultas frecuentes en la mesa de ayuda de una empresa de servicios"**.

El sistema es un asistente conversacional diseñado para operar en entornos corporativos con **restricciones estrictas de privacidad**, utilizando un stack tecnológico 100% local y de código abierto.

---

## 🚀 Características Clave

* **Soberanía de Datos Total:** Ningún dato sale de la red local. No se utilizan APIs en la nube (como OpenAI o Azure).
* **Costo Operativo Nulo:** Ejecución basada en modelos cuantizados sobre hardware de consumo (GPU 8GB VRAM), eliminando costos por token.
* **Arquitectura Limpia:** Diseño modular desacoplado que separa la lógica de negocio (Casos de Uso) de la infraestructura.
* **Evaluación Rigurosa:** Incluye un pipeline de evaluación con **Ragas**.

## 🛠️ Pila Tecnológica

* **Lenguaje:** Python 3.12+
* **Orquestación:** [LlamaIndex](https://www.llamaindex.ai/)
* **LLM Local:** Gemma3:4b (vía [Ollama](https://ollama.com/))
* **Base Vectorial:** ChromaDB (Persistente)
* **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
* **Interfaz de Usuario:** Streamlit
* **Framework de Evaluación:** Ragas (Configurado con `n=1` y prompts localizados)

## 🏗️ Arquitectura del Software

El proyecto sigue los principios de **Clean Architecture** para garantizar escalabilidad y mantenibilidad:

1.  **Interface (`app/interface`):** Capa de presentación (Streamlit). Único punto de entrada para el usuario.
2.  **Use Cases (`app/use_cases`):** Lógica de negocio pura (Indexar documentos, Procesar consulta RAG, Ejecutar evaluación).
3.  **Domain (`app/domain`):** Reglas de negocio, entidades y definiciones de interfaces (Protocolos/Abstracciones).
4.  **Infrastructure (`app/infrastructure`):** Implementaciones concretas de las interfaces (Drivers de ChromaDB, Ollama Service, Ragas Evaluator).

## ⚙️ Prerrequisitos

Antes de instalar las dependencias de Python, asegúrate de tener **Ollama** instalado y el modelo descargado:

1.  Descarga e instala [Ollama](https://ollama.com/download).
2.  Descarga el modelo base (en tu terminal):
    ```bash
    ollama pull gemma3:4b
    # O el modelo que estés utilizando en config.py (ej. llama3, mistral)
    ```

## 📦 Instalación

1.  **Clonar el repositorio:**
    ```bash
    git clone https://github.com/vladbin/tesis-rag-helpdesk.git
    cd tesis-rag-helpdesk
    ```

2.  **Crear un entorno virtual (Recomendado):**
    ```bash
    python -m venv venv
    
    # En Windows:
    venv\Scripts\activate
    
    # En Mac/Linux:
    source venv/bin/activate
    ```

3.  **Instalar dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configuración de Entorno:**
    Copia el archivo de ejemplo y renómbralo a `.env` (si planeas usar modelos híbridos, sino, déjalo vacío para modo local puro):
    ```bash
    cp .env.example .env
    ```

## ▶️ Ejecución

Para iniciar la aplicación web (Panel de Administración + Chat):

```bash
py -m streamlit run app/interface/app_streamlit.py