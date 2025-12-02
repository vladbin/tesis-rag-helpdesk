from llama_index.core.llms import LLM
from llama_index.llms.gemini import Gemini
from llama_index.llms.openai import OpenAI
from llama_index.llms.ollama import Ollama
from llama_index.llms.openrouter import OpenRouter

from app.domain.interfaces import ILLMService
import config

class LLMService(ILLMService):
    """Servicio flexible para obtener diferentes LLMs."""
    
    def get_model(self, model_name: str = config.DEFAULT_LLM) -> LLM:
        """Retorna una instancia de LLM basada en el nombre."""
        if model_name == "gemini":
            if not config.GOOGLE_API_KEY:
                raise ValueError("GOOGLE_API_KEY no configurada en .env")
            return Gemini(api_key=config.GOOGLE_API_KEY, model_name="models/gemini-2.0-flash-lite")
        
        elif model_name == "openai":
            if not config.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY no configurada en .env")
            return OpenAI(api_key=config.OPENAI_API_KEY, model="gpt-3.5-turbo")
        
        elif model_name == "ollama":
            return Ollama(model="gemma3:4b", request_timeout=500.0)
        
        elif model_name == "openrouter":
            if not config.OPENROUTER_API_KEY:
                raise ValueError("OPENROUTER_API_KEY no configurada en .env")
            return OpenRouter(model="x-ai/grok-4.1-fast", api_key=config.OPENROUTER_API_KEY, max_tokens=4096)
            
        else:
            raise ValueError(f"Modelo LLM '{model_name}' no soportado.")