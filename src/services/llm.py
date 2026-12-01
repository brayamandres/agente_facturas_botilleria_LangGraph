from typing import Any, Dict
from langchain_openai import ChatOpenAI
from src.config import GROQ_API_KEY, OPENAI_API_KEY, DEFAULT_GROQ_MODEL


def get_reasoning_llm(temperature=0.0):
    """
    Retorna la instancia del modelo de lenguaje para razonamiento y toma de decisiones.
    Prioriza Groq por velocidad/costo o OpenAI si está disponible, conservando en metadata
    el proveedor y modelo realmente seleccionados.
    """
    if GROQ_API_KEY and not GROQ_API_KEY.startswith("YOUR_"):
        return ChatOpenAI(
            api_key=GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1",
            model=DEFAULT_GROQ_MODEL,
            temperature=temperature,
            metadata={"proveedor": "groq", "modelo": DEFAULT_GROQ_MODEL},
        )
    elif OPENAI_API_KEY and not OPENAI_API_KEY.startswith("YOUR_"):
        modelo_openai = "gpt-4o-mini"
        return ChatOpenAI(
            api_key=OPENAI_API_KEY,
            model=modelo_openai,
            temperature=temperature,
            metadata={"proveedor": "openai", "modelo": modelo_openai},
        )
    else:
        raise ValueError(
            "No se encontró GROQ_API_KEY ni OPENAI_API_KEY configurada en el archivo .env. "
            "Por favor proporciona al menos una de estas claves para el razonamiento del agente."
        )


def identificar_proveedor_y_modelo_llm(llm: Any) -> Dict[str, str]:
    """
    Extrae desde los metadatos o atributos del cliente LLM el proveedor y modelo seleccionados.
    """
    meta = getattr(llm, "metadata", None)
    proveedor = None
    modelo = None
    if isinstance(meta, dict):
        proveedor = meta.get("proveedor") or meta.get("provider")
        modelo = meta.get("modelo") or meta.get("model")

    if not modelo:
        modelo = getattr(llm, "model_name", None) or getattr(llm, "model", None) or "reasoning_llm"

    if not proveedor:
        base_url = str(getattr(llm, "openai_api_base", None) or getattr(llm, "base_url", None) or "").lower()
        if "groq.com" in base_url:
            proveedor = "groq"
        elif base_url or getattr(llm, "openai_api_key", None):
            proveedor = "openai"
        else:
            proveedor = "desconocido"

    return {
        "proveedor": str(proveedor),
        "modelo": str(modelo),
    }

