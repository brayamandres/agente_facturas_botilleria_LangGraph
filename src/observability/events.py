"""
Registro de Eventos y Telemetría de Ejecución (IE1, IE2, IE3).

Registra inicio, fin, duración mediante `time.perf_counter()`, fecha/hora de reloj por separado,
resultado, errores tipificados, modelo, número de intento, versión del sistema, tokens y memoria.
"""
import os
import time
import tracemalloc
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.config import OBSERVABILITY_ENV, SYSTEM_VERSION
from src.observability.storage import (
    actualizar_ejecucion,
    guardar_evento,
    guardar_inicio_ejecucion,
    listar_eventos,
)

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None  # type: ignore

try:
    from langgraph.errors import GraphBubbleUp, GraphInterrupt  # type: ignore
    _INTERRUPT_EXCS = tuple(
        exc for exc in (GraphInterrupt, GraphBubbleUp) if isinstance(exc, type)
    )
except ImportError:
    _INTERRUPT_EXCS = ()


def _contexto_vacio() -> Dict[str, Any]:
    return {
        "run_id": None,
        "thread_id": None,
        "linea_id": None,
        "stack_eventos": [],
        "t0_run_perf": None,
        "db_path": None,
    }


_ctx_observabilidad: ContextVar[Dict[str, Any]] = ContextVar(
    "observability_context",
    default=_contexto_vacio(),
)


def medir_memoria_mb() -> Optional[float]:
    """
    Mide la memoria RSS del proceso actual en MiB usando `psutil`
    (o `tracemalloc` si está activo como respaldo).
    """
    if psutil is not None:
        try:
            rss_bytes = psutil.Process(os.getpid()).memory_info().rss
            return round(rss_bytes / (1024.0 * 1024.0), 3)
        except Exception:
            pass

    try:
        if tracemalloc.is_tracing():
            actual, _ = tracemalloc.get_traced_memory()
            return round(actual / (1024.0 * 1024.0), 3)
    except Exception:
        pass
    return None


def obtener_contexto_observabilidad() -> Dict[str, Any]:
    """Retorna una copia segura del contexto activo de observabilidad."""
    ctx = _ctx_observabilidad.get()
    copia = dict(ctx)
    copia["stack_eventos"] = list(ctx.get("stack_eventos") or [])
    return copia


@contextmanager
def contexto_ejecucion(
    run_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    linea_id: Optional[int] = None,
    version_sistema: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> Iterator[Dict[str, Any]]:
    """Propaga `run_id`, `thread_id`, `linea_id` y `version_sistema` a través de sub-operaciones y herramientas."""
    actual = obtener_contexto_observabilidad()
    nuevo = {
        "run_id": run_id if run_id is not None else actual.get("run_id"),
        "thread_id": thread_id if thread_id is not None else actual.get("thread_id"),
        "linea_id": linea_id if linea_id is not None else actual.get("linea_id"),
        "version_sistema": version_sistema if version_sistema is not None else actual.get("version_sistema"),
        "stack_eventos": list(actual.get("stack_eventos") or []),
        "t0_run_perf": actual.get("t0_run_perf") or time.perf_counter(),
        "db_path": db_path if db_path is not None else actual.get("db_path"),
    }
    token = _ctx_observabilidad.set(nuevo)
    try:
        yield nuevo
    finally:
        _ctx_observabilidad.reset(token)


class SpanOperacion:
    """Representa una operación instrumentada dentro de una ejecución del agente."""

    def __init__(
        self,
        event_id: str,
        run_id: str,
        thread_id: str,
        etapa: str,
        parent_event_id: Optional[str] = None,
        linea_id: Optional[int] = None,
        modelo: Optional[str] = None,
        numero_intento: int = 1,
        version_sistema: Optional[str] = None,
        detalle_inicial: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.event_id = event_id
        self.run_id = run_id
        self.thread_id = thread_id
        self.etapa = etapa
        self.parent_event_id = parent_event_id
        self.linea_id = linea_id
        self.modelo = modelo
        self.numero_intento = int(numero_intento or 1)
        self.version_sistema = version_sistema or SYSTEM_VERSION
        self.resultado = "OK"
        self.tipo_error: Optional[str] = None
        self.mensaje_error: Optional[str] = None
        self.tokens_entrada: Optional[int] = None
        self.tokens_salida: Optional[int] = None
        self.tokens_total: Optional[int] = None
        self.detalle: Dict[str, Any] = dict(detalle_inicial or {})

    def set_resultado(
        self,
        resultado: str,
        detalle: Optional[Dict[str, Any]] = None,
        tipo_error: Optional[str] = None,
        mensaje_error: Optional[str] = None,
    ) -> None:
        self.resultado = str(resultado)
        if detalle:
            self.detalle.update(detalle)
        if tipo_error is not None:
            self.tipo_error = tipo_error
        if mensaje_error is not None:
            self.mensaje_error = mensaje_error

    def set_tokens(
        self,
        entrada: Optional[int] = None,
        salida: Optional[int] = None,
        total: Optional[int] = None,
    ) -> None:
        if entrada is not None:
            self.tokens_entrada = int(entrada)
        if salida is not None:
            self.tokens_salida = int(salida)
        if total is not None:
            self.tokens_total = int(total)
        elif self.tokens_entrada is not None or self.tokens_salida is not None:
            self.tokens_total = int(self.tokens_entrada or 0) + int(self.tokens_salida or 0)

    def set_modelo(self, modelo: Optional[str]) -> None:
        self.modelo = modelo

    def set_intento(self, numero_intento: int) -> None:
        self.numero_intento = int(numero_intento or 1)

    def set_linea_id(self, linea_id: Optional[int]) -> None:
        self.linea_id = int(linea_id) if linea_id is not None else None

    def agregar_detalle(self, **kwargs: Any) -> None:
        self.detalle.update(kwargs)


@contextmanager
def registrar_operacion(
    etapa: str,
    run_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    linea_id: Optional[int] = None,
    modelo: Optional[str] = None,
    numero_intento: int = 1,
    version_sistema: Optional[str] = None,
    capturar_memoria: bool = True,
    detalle_inicial: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> Iterator[SpanOperacion]:
    """
    Context manager para medir duración con `time.perf_counter()`, registrar fechas de reloj
    por separado, capturar memoria y errores, y persistir el evento en SQLite.
    """
    ctx_prev = obtener_contexto_observabilidad()
    stack_prev: List[str] = list(ctx_prev.get("stack_eventos") or [])

    run_ef = str(run_id or ctx_prev.get("run_id") or f"run_aislado_{uuid.uuid4().hex[:8]}")
    thread_ef = str(thread_id or ctx_prev.get("thread_id") or "ejecucion-directa")
    linea_ef = linea_id if linea_id is not None else ctx_prev.get("linea_id")
    parent_ef = stack_prev[-1] if stack_prev else None
    db_ef = db_path if db_path is not None else ctx_prev.get("db_path")
    version_ef = version_sistema or ctx_prev.get("version_sistema") or SYSTEM_VERSION

    event_id = f"evt_{uuid.uuid4().hex[:16]}"
    fecha_inicio = datetime.now().astimezone().isoformat(timespec="milliseconds")
    t0 = time.perf_counter()
    mem_ini = medir_memoria_mb() if capturar_memoria else None

    span = SpanOperacion(
        event_id=event_id,
        run_id=run_ef,
        thread_id=thread_ef,
        etapa=etapa,
        parent_event_id=parent_ef,
        linea_id=linea_ef,
        modelo=modelo,
        numero_intento=numero_intento,
        version_sistema=version_ef,
        detalle_inicial=detalle_inicial,
    )

    nuevo_ctx = {
        "run_id": run_ef,
        "thread_id": thread_ef,
        "linea_id": linea_ef,
        "version_sistema": version_ef,
        "stack_eventos": stack_prev + [event_id],
        "t0_run_perf": ctx_prev.get("t0_run_perf") or t0,
        "db_path": db_ef,
    }
    token = _ctx_observabilidad.set(nuevo_ctx)

    es_interrupt = False
    try:
        yield span
    except Exception as exc:
        if _INTERRUPT_EXCS and isinstance(exc, _INTERRUPT_EXCS):
            es_interrupt = True
            span.set_resultado("ESPERANDO_INTERVENCION", tipo_error=None, mensaje_error=None)
        else:
            span.set_resultado(
                "ERROR",
                tipo_error=span.tipo_error or type(exc).__name__,
                mensaje_error=str(exc),
            )
        raise
    finally:
        duracion_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        fecha_fin = datetime.now().astimezone().isoformat(timespec="milliseconds")
        mem_fin = medir_memoria_mb() if capturar_memoria else None
        mem_delta = (
            round(mem_fin - mem_ini, 3)
            if (mem_fin is not None and mem_ini is not None)
            else None
        )

        _ctx_observabilidad.reset(token)

        evento_dict = {
            "event_id": span.event_id,
            "run_id": span.run_id,
            "parent_event_id": span.parent_event_id,
            "thread_id": span.thread_id,
            "linea_id": span.linea_id,
            "etapa": span.etapa,
            "fecha_hora": fecha_inicio,
            "fecha_hora_fin": fecha_fin,
            "duracion_ms": duracion_ms,
            "resultado": span.resultado,
            "tipo_error": span.tipo_error,
            "mensaje_error": span.mensaje_error,
            "modelo": span.modelo,
            "numero_intento": span.numero_intento,
            "version_sistema": span.version_sistema,
            "entorno": OBSERVABILITY_ENV,
            "tokens_entrada": span.tokens_entrada,
            "tokens_salida": span.tokens_salida,
            "tokens_total": span.tokens_total,
            "memoria_rss_mb": mem_fin,
            "memoria_delta_mb": mem_delta,
            "detalle": span.detalle or None,
        }
        guardar_evento(evento_dict, db_path=db_ef)
        if es_interrupt:
            actualizar_ejecucion(
                run_id=span.run_id,
                estado_final="ESPERANDO_INTERVENCION",
                db_path=db_ef,
            )


def inspeccionar_error_diccionario(resultado: Any) -> tuple[Optional[str], Optional[str]]:
    """
    Detecta errores retornados dentro de un diccionario por herramientas o nodos
    sin haber lanzado excepción Python (`exito=False`, `ERROR_CONSULTA`, `ERROR_EXTRACCION`, etc.).
    """
    if not isinstance(resultado, dict):
        return None, None
    if resultado.get("estado_extraccion") == "ERROR_EXTRACCION":
        return "ERROR_EXTRACCION", str(resultado.get("motivo_sin_items") or "Error de extracción")
    if resultado.get("estado_verificacion") == "ERROR_CONSULTA":
        return "ERROR_CONSULTA", str(resultado.get("error") or resultado.get("mensaje") or "Error de consulta")
    if resultado.get("error_transaccional") is True:
        return "ERROR_TRANSACCIONAL", str(resultado.get("error") or resultado.get("mensaje") or "Error transaccional")
    if resultado.get("exito") is False:
        return "OPERACION_FALLIDA", str(resultado.get("error") or resultado.get("mensaje") or "Operación fallida")
    return None, None


def iniciar_traza_ejecucion(
    thread_id: Optional[str],
    ruta_imagen: Optional[str] = None,
    run_id: Optional[str] = None,
    version_sistema: Optional[str] = None,
    parent_run_id: Optional[str] = None,
    escenario: Optional[str] = None,
    entorno: Optional[str] = None,
    origen_intento: str = "NUEVA_EJECUCION",
    db_path: Optional[Path] = None,
) -> str:
    """Inicia el registro formal de una ejecución en `observability.sqlite` y retorna `run_id`."""
    rid = str(run_id or f"run_{uuid.uuid4().hex[:14]}")
    tid = str(thread_id or "ejecucion-directa")
    archivo = Path(ruta_imagen).name if ruta_imagen else None
    guardar_inicio_ejecucion(
        run_id=rid,
        thread_id=tid,
        archivo_factura=archivo,
        version_sistema=version_sistema or SYSTEM_VERSION,
        fecha_hora_inicio=datetime.now().astimezone().isoformat(timespec="milliseconds"),
        parent_run_id=parent_run_id,
        entorno=entorno or OBSERVABILITY_ENV,
        escenario=escenario or "interactivo",
        origen_intento=origen_intento,
        db_path=db_path,
    )
    return rid


def registrar_pausa_espera_intervencion(
    run_id: str,
    thread_id: str,
    motivo: str = "Pausa solicitada por operador",
    db_path: Optional[Path] = None,
) -> None:
    """Marca un intento de ejecución en estado `ESPERANDO_INTERVENCION` (nunca error ni completado)."""
    actualizar_ejecucion(
        run_id=run_id,
        estado_final="ESPERANDO_INTERVENCION",
        resumen={"motivo_pausa": motivo, "thread_id": thread_id},
        db_path=db_path,
    )


def registrar_interaccion_humana(
    run_id: str,
    thread_id: str,
    linea_id: Optional[int],
    payload_solicitud: Dict[str, Any],
    decision_humana: Dict[str, Any],
    espera_humana_ms: float,
    version_sistema: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> tuple[str, str]:
    """
    Registra la solicitud de revisión humana y la respuesta del operador en SQLite,
    contabilizando `espera_humana_ms` por separado con `duracion_ms=0.0`.
    """
    ahora = datetime.now().astimezone().isoformat(timespec="milliseconds")
    ver = version_sistema or SYSTEM_VERSION
    tipo_interv = str((payload_solicitud or {}).get("tipo_intervencion") or "REVISION_HUMANA")
    prio = ((payload_solicitud or {}).get("politica_planificacion") or {}).get("prioridad")

    ev_sol = guardar_evento(
        {
            "run_id": run_id,
            "thread_id": thread_id,
            "linea_id": linea_id,
            "etapa": "solicitud_revision_humana",
            "fecha_hora": ahora,
            "fecha_hora_fin": ahora,
            "duracion_ms": 0.0,
            "es_espera_humana": 0,
            "resultado": tipo_interv,
            "version_sistema": ver,
            "entorno": OBSERVABILITY_ENV,
            "detalle": {
                "glosa": (payload_solicitud or {}).get("glosa"),
                "confianza": (payload_solicitud or {}).get("confianza"),
                "prioridad_planificacion": prio,
                "campos_ilegibles": (payload_solicitud or {}).get("campos_ilegibles"),
                "num_candidatos": len((payload_solicitud or {}).get("candidatos") or []),
            },
        },
        db_path=db_path,
    )

    accion = str((decision_humana or {}).get("tipo_accion") or "RESPUESTA")
    resultado_resp = "ESPERANDO_INTERVENCION" if accion == "PAUSAR_SESION" else accion
    ev_resp = guardar_evento(
        {
            "run_id": run_id,
            "parent_event_id": ev_sol,
            "thread_id": thread_id,
            "linea_id": linea_id,
            "etapa": "respuesta_revision_humana",
            "fecha_hora": ahora,
            "fecha_hora_fin": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "duracion_ms": 0.0,
            "es_espera_humana": 1,
            "espera_humana_ms": round(float(espera_humana_ms or 0.0), 3),
            "resultado": resultado_resp,
            "version_sistema": ver,
            "entorno": OBSERVABILITY_ENV,
            "detalle": {
                "tipo_accion": accion,
                "sku": (decision_humana or {}).get("sku"),
            },
        },
        db_path=db_path,
    )
    return ev_sol, ev_resp


def finalizar_traza_ejecucion(
    run_id: str,
    estado_final: str,
    datos_estado: Optional[Dict[str, Any]] = None,
    duracion_total_ms: Optional[float] = None,
    db_path: Optional[Path] = None,
) -> None:
    """Consolida métricas y estado final al terminar una ejecución del grafo (sin incluir espera humana)."""
    datos = datos_estado or {}
    datos_fact = datos.get("datos_factura") or {}
    procesados = list(datos.get("items_procesados") or [])

    estados_err = {"ERROR_ESCRITURA", "ERROR_TRANSACCIONAL"}
    items_error = sum(1 for it in procesados if isinstance(it, dict) and it.get("estado") in estados_err)
    items_ok = len(procesados) - items_error

    dur_ef = duracion_total_ms
    if dur_ef is None:
        eventos_run = listar_eventos(run_id=run_id, db_path=db_path)
        dur_ef = round(
            sum(
                float(ev.get("duracion_ms") or 0.0)
                for ev in eventos_run
                if ev.get("parent_event_id") is None and not ev.get("es_espera_humana")
            ),
            3,
        )

    actualizar_ejecucion(
        run_id=run_id,
        estado_final=estado_final,
        proveedor=datos_fact.get("proveedor"),
        folio_factura=datos_fact.get("numero_factura"),
        fecha_hora_fin=datetime.now().astimezone().isoformat(timespec="milliseconds"),
        duracion_total_ms=dur_ef,
        total_items=len(procesados),
        items_exitosos=items_ok,
        items_con_error=items_error,
        resumen={
            "auditoria_id": datos.get("auditoria_id"),
            "politica_planificacion": (datos.get("politica_planificacion") or {}).get("prioridad"),
        },
        db_path=db_path,
    )
