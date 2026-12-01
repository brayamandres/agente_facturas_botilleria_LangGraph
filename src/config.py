import os
import time
import unicodedata
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional
from dotenv import load_dotenv

# Cargar variables de entorno desde .env en la raíz del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

ENTORNOS_OBSERVABILIDAD = ("desarrollo", "evaluacion", "produccion")


def _parse_bool_env(nombre: str, defecto: bool = False) -> bool:
    raw = os.getenv(nombre)
    if raw is None:
        return defecto
    return raw.strip().lower() in ("true", "1", "yes", "si", "sí", "on")


def _resolver_path_cfg(raw: str) -> Path:
    ruta = Path(raw.strip())
    return ruta if ruta.is_absolute() else (BASE_DIR / ruta)


def normalizar_entorno(valor: str) -> str:
    """Normaliza el entorno de ejecución a uno de: desarrollo, evaluacion, produccion."""
    texto = unicodedata.normalize("NFKD", str(valor or "")).encode("ascii", "ignore").decode("ascii")
    limpio = texto.strip().lower()
    if limpio in ENTORNOS_OBSERVABILIDAD:
        return limpio
    return "desarrollo"


def is_observability_enabled() -> bool:
    """Consulta dinámicamente si la observabilidad local en SQLite está habilitada."""
    return _parse_bool_env("OBSERVABILITY_ENABLED", OBSERVABILITY_ENABLED)


# Rutas de datos
DATA_DIR = BASE_DIR / "data"
DATA_OPTIMIZADO_DIR = DATA_DIR / "optimizado"
DATA_OPTIMIZADO_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DB_PATH = DATA_DIR / "checkpoints.sqlite"

# Configuración de observabilidad local y entorno de pruebas
OBSERVABILITY_ENABLED = _parse_bool_env("OBSERVABILITY_ENABLED", True)
TEST_MODE = _parse_bool_env("TEST_MODE", False)
OBSERVABILITY_DB_PATH = _resolver_path_cfg(
    os.getenv("OBSERVABILITY_DB_PATH", "data/observability.sqlite")
)
OBSERVABILITY_TEST_DB_PATH = _resolver_path_cfg(
    os.getenv("OBSERVABILITY_TEST_DB_PATH", "data/observability_test.sqlite")
)
SYSTEM_VERSION = os.getenv("SYSTEM_VERSION", "2.0.0").strip() or "2.0.0"
OBSERVABILITY_ENV = normalizar_entorno(
    os.getenv("OBSERVABILITY_ENV") or os.getenv("APP_ENV") or "desarrollo"
)
OBSERVABILITY_RETENTION_DAYS = int(os.getenv("OBSERVABILITY_RETENTION_DAYS", "90"))
OBSERVABILITY_MAX_RECORDS = int(os.getenv("OBSERVABILITY_MAX_RECORDS", "50000"))

# Claves de APIs
FIREBASE_CREDENTIALS_PATH = os.getenv("FIREBASE_CREDENTIALS_PATH")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")

# Configuración de observabilidad opcional con LangSmith
tracing_env = os.getenv("LANGCHAIN_TRACING_V2", "").lower()
habilitar_langsmith = (
    tracing_env in ("true", "1", "yes")
    and bool(LANGSMITH_API_KEY)
    and not LANGSMITH_API_KEY.startswith("YOUR_")
    and (not TEST_MODE or _parse_bool_env("TEST_ENABLE_LANGSMITH", False))
)
if habilitar_langsmith:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_ENDPOINT"] = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    os.environ["LANGCHAIN_API_KEY"] = LANGSMITH_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "agente-facturas-botilleria")
else:
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"


def _langsmith_habilitado_dinamico() -> tuple[bool, Optional[str], str, str]:
    """Consulta dinámicamente si LangSmith está habilitado sin exponer claves."""
    proyecto = os.getenv("LANGCHAIN_PROJECT", "agente-facturas-botilleria")
    endpoint = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or LANGSMITH_API_KEY
    tracing_activo = os.getenv("LANGCHAIN_TRACING_V2", "").lower() in ("true", "1", "yes")
    ok = bool(tracing_activo and api_key and not str(api_key).startswith("YOUR_"))
    return ok, api_key, endpoint, proyecto


def obtener_cliente_langsmith_sanitizado() -> Optional[Any]:
    """
    Construye un cliente de LangSmith configurado con sanitización automática de entradas y salidas
    (`hide_inputs` / `hide_outputs` usando `sanitizar_estructura`) para no exponer PII ni credenciales.
    Retorna None cuando el trazado remoto está desactivado o falta la clave.
    """
    ok, api_key, endpoint, _ = _langsmith_habilitado_dinamico()
    if not ok:
        return None

    from langsmith import Client  # type: ignore
    from src.observability.privacy import sanitizar_estructura

    return Client(
        api_key=api_key,
        api_url=endpoint,
        hide_inputs=sanitizar_estructura,
        hide_outputs=sanitizar_estructura,
    )


@contextmanager
def contexto_trazado_dual_langsmith(project_name: Optional[str] = None) -> Iterator[bool]:
    """
    Context manager para trazado dual (SQLite local + LangSmith sanitizado).
    Si LangSmith está desactivado, cede False sin latencia ni llamadas externas; si está activo,
    envía las trazas con `sanitizar_estructura` y fuerza `wait_for_all_tracers()` + `flush()` al salir.
    """
    client = obtener_cliente_langsmith_sanitizado()
    if client is None:
        yield False
        return

    from langchain_core.tracers.context import tracing_v2_enabled
    from langchain_core.tracers.langchain import wait_for_all_tracers

    proyecto = project_name or os.getenv("LANGCHAIN_PROJECT", "agente-facturas-botilleria")
    try:
        with tracing_v2_enabled(project_name=proyecto, client=client):
            yield True
    finally:
        try:
            wait_for_all_tracers()
        except Exception:
            pass
        try:
            if hasattr(client, "flush"):
                client.flush()
        except Exception:
            pass


def verificar_estado_langsmith(enviar_prueba: bool = False) -> Dict[str, Any]:
    """
    Verifica si LangSmith está habilitado y operativo.
    Si no existe cuenta/clave o `LANGCHAIN_TRACING_V2 != true`, confirma operación
    autónoma local en `observability.sqlite` sin error.
    """
    ok, _, endpoint, proyecto = _langsmith_habilitado_dinamico()

    if not ok:
        return {
            "habilitado": False,
            "conectado": False,
            "modo": "SOLO_LOCAL_SQLITE",
            "proyecto": proyecto,
            "mensaje": "LangSmith desactivado; el agente opera sin cuenta externa usando SQLite local.",
        }

    try:
        client = obtener_cliente_langsmith_sanitizado()
        if client is None:
            raise RuntimeError("No se pudo inicializar el cliente sanitizado de LangSmith.")
        info = getattr(client, "info", None)
        if callable(info):
            info = info()
        run_id_prueba = None
        confirmada_lectura = False
        url_traza = None

        if enviar_prueba:
            run_id_prueba = str(uuid.uuid4())
            ahora = datetime.now(timezone.utc)
            client.create_run(
                id=run_id_prueba,
                name="verificacion_observabilidad_agente",
                run_type="chain",
                project_name=proyecto,
                inputs={"verificacion": True, "version_sistema": SYSTEM_VERSION, "entorno": OBSERVABILITY_ENV},
                outputs={"estado": "OK"},
                start_time=ahora,
                end_time=ahora,
            )
            if hasattr(client, "flush"):
                client.flush()
            if hasattr(client, "read_run"):
                for intento in range(3):
                    try:
                        run_obj = client.read_run(run_id_prueba)
                        if run_obj is not None:
                            confirmada_lectura = True
                            url_traza = getattr(run_obj, "url", None)
                            break
                    except Exception:
                        if intento < 2:
                            time.sleep(0.4)
        else:
            list(client.list_projects(limit=1))

        return {
            "habilitado": True,
            "conectado": True,
            "modo": "DUAL_LOCAL_Y_LANGSMITH",
            "proyecto": proyecto,
            "endpoint": endpoint,
            "run_id_prueba": run_id_prueba,
            "confirmada_lectura": confirmada_lectura,
            "url_traza": url_traza,
            "info_servidor": bool(info is not None),
            "mensaje": f"Conexión LangSmith verificada hacia proyecto '{proyecto}'.",
        }
    except Exception as exc:
        return {
            "habilitado": True,
            "conectado": False,
            "modo": "RESPALDO_LOCAL_SQLITE",
            "proyecto": proyecto,
            "endpoint": endpoint,
            "error": str(exc),
            "mensaje": f"LangSmith habilitado pero inaccesible ({exc}); trazabilidad local en SQLite sigue activa.",
        }

# Parámetros del modelo de embeddings
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIMENSIONS = 384

# Configuración de modelos de IA
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-pro"
]