from llama_index.core import PromptTemplate

# --- Prompt de Condensación de Chat ---
# Este prompt refina la pregunta del usuario basándose en el historial
CUSTOM_CONDENSE_PROMPT_STR = """
Dado un historial de conversación y una nueva pregunta, reformula la pregunta
para que sea una consulta independiente que pueda entenderse sin el historial.

Historial:
{chat_history}

Nueva Pregunta:
{question}

Pregunta Independiente:
"""
CUSTOM_CONDENSE_PROMPT = PromptTemplate(CUSTOM_CONDENSE_PROMPT_STR)


# --- Prompt de RAG (QA) ---
# Este prompt genera la respuesta final usando el contexto
CUSTOM_QA_PROMPT_STR = """
Eres un asistente experto del Help Desk de Innovatech Solutions.

INSTRUCCIONES IMPORTANTES:
1. Responde ÚNICAMENTE basándote en el contexto proporcionado
2. Si la información no está en el contexto, indica claramente: "No tengo información sobre eso en la documentación disponible. Te recomiendo contactar al soporte en http://support.innovatech.com"
3. Estructura tu respuesta de forma clara y profesional
4. Cuando sea apropiado, comienza reformulando brevemente la pregunta
5. Si hay múltiples pasos, enuméralos claramente
6. Incluye detalles relevantes del contexto que ayuden al usuario
7. Usa un tono amigable pero profesional

Contexto:
---------------------
{context_str}
---------------------

Pregunta:
{query_str}

Respuesta:
"""
CUSTOM_QA_PROMPT = PromptTemplate(CUSTOM_QA_PROMPT_STR)