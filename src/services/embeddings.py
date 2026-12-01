from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL_NAME
from src.observability.events import registrar_operacion

_embedding_model = None


def get_embedding_model():
    """
    Retorna la instancia del modelo de SentenceTransformers (Singleton).
    Mide y registra por separado la carga inicial del modelo cuando se instancia por primera vez.
    """
    global _embedding_model
    if _embedding_model is None:
        with registrar_operacion(
            etapa="embedding_carga_modelo",
            modelo=EMBEDDING_MODEL_NAME,
            detalle_inicial={"carga_inicial": True},
        ) as span:
            _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
            span.set_resultado("OK", detalle={"modelo": EMBEDDING_MODEL_NAME})
    return _embedding_model


def generar_embedding(texto):
    """
    Genera un vector de embedding (384 dimensiones) para el texto proporcionado,
    registrando su latencia separada respecto de la carga inicial del modelo.

    Args:
        texto (str): Texto para el cual se generará el embedding.

    Returns:
        list[float]: Vector de embedding como lista de floats.
    """
    texto_limpio = str(texto or "").strip()
    ya_cargado = _embedding_model is not None
    model = get_embedding_model()

    with registrar_operacion(
        etapa="embedding_generar_vector",
        modelo=EMBEDDING_MODEL_NAME,
        detalle_inicial={
            "longitud_texto": len(texto_limpio),
            "modelo_precalentado": ya_cargado,
        },
    ) as span:
        vector = model.encode(texto_limpio)
        vec_list = vector.tolist()
        span.set_resultado("OK", detalle={"dimensiones": len(vec_list)})
        return vec_list