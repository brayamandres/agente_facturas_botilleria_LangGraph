"""
Almacenamiento Analítico de Observabilidad en SQLite (`data/observability.sqlite`).

Mantiene una base de datos independiente de `data/checkpoints.sqlite`:
- `checkpoints.sqlite`: estado operacional mutable de LangGraph (interrupt / Command resume).
- `observability.sqlite`: telemetría append-only de ejecuciones, eventos por etapa/línea y evaluaciones.

Todos los registros se sanitizan mediante `privacy.inspeccionar_y_sanitizar` antes de guardarse.
"""
import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import src.config as app_config
from src.observability.privacy import inspeccionar_y_sanitizar

_DB_LOCK = threading.RLock()
_db_path_ctx: ContextVar[Optional[Path]] = ContextVar("observability_db_path", default=None)
_obs_enabled_ctx: ContextVar[Optional[bool]] = ContextVar("observability_enabled_override", default=None)


def observabilidad_activa(db_path: Optional[Path] = None) -> bool:
    """
    Determina si la observabilidad local está activa.
    Respeta override explícito en contexto, o `OBSERVABILITY_ENABLED` en configuración/entorno.
    """
    override = _obs_enabled_ctx.get()
    if override is not None:
        return bool(override)
    if db_path is not None or _db_path_ctx.get() is not None:
        return True
    return app_config.is_observability_enabled()


@contextmanager
def configurar_observabilidad_activa(activa: bool) -> Iterator[bool]:
    """Permite activar o desactivar temporalmente el registro de observabilidad (útil en pruebas)."""
    token = _obs_enabled_ctx.set(bool(activa))
    try:
        yield bool(activa)
    finally:
        _obs_enabled_ctx.reset(token)


def resolver_ruta_db(db_path: Optional[Path] = None) -> Path:
    """
    Resuelve la ruta efectiva de la base SQLite de observabilidad:
    parámetro explícito -> ContextVar (`usar_db_observabilidad`) -> `TEST_MODE` -> `OBSERVABILITY_DB_PATH`.
    """
    if db_path is not None:
        return Path(db_path)
    ctx_path = _db_path_ctx.get()
    if ctx_path is not None:
        return Path(ctx_path)

    env_db_raw = os.getenv("OBSERVABILITY_DB_PATH")
    test_mode_raw = os.getenv("TEST_MODE")
    en_test_mode = (
        test_mode_raw.strip().lower() in ("true", "1", "yes", "on")
        if test_mode_raw is not None
        else bool(app_config.TEST_MODE)
    )
    if en_test_mode and not env_db_raw:
        test_db_raw = os.getenv("OBSERVABILITY_TEST_DB_PATH")
        return app_config._resolver_path_cfg(test_db_raw) if test_db_raw else Path(app_config.OBSERVABILITY_TEST_DB_PATH)

    if env_db_raw:
        return app_config._resolver_path_cfg(env_db_raw)
    return Path(app_config.OBSERVABILITY_DB_PATH)


@contextmanager
def usar_db_observabilidad(db_path: Path) -> Iterator[Path]:
    """Context manager para aislar pruebas o sesiones sobre una base SQLite específica."""
    ruta = Path(db_path)
    token = _db_path_ctx.set(ruta)
    try:
        inicializar_esquema_observabilidad(db_path=ruta)
        yield ruta
    finally:
        _db_path_ctx.reset(token)


@contextmanager
def _conectar(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """
    Abre y cierra explícitamente la conexión SQLite con `journal_mode=DELETE`
    para evitar bloqueos de archivos temporales en Windows (WinError 32).
    """
    ruta = resolver_ruta_db(db_path)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with _DB_LOCK:
        conn = sqlite3.connect(str(ruta), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=DELETE;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def _migrar_columnas_faltantes(conn: sqlite3.Connection) -> None:
    """Agrega columnas nuevas mediante ALTER TABLE si la base SQLite ya existía de una versión previa."""
    columnas_ejecuciones = {
        "parent_run_id": "TEXT",
        "entorno": "TEXT NOT NULL DEFAULT 'desarrollo'",
        "escenario": "TEXT DEFAULT 'interactivo'",
        "origen_intento": "TEXT DEFAULT 'NUEVA_EJECUCION'",
        "espera_humana_ms": "REAL DEFAULT 0.0",
    }
    columnas_eventos = {
        "entorno": "TEXT",
        "es_espera_humana": "INTEGER NOT NULL DEFAULT 0",
        "espera_humana_ms": "REAL",
    }

    exist_ej = {row[1] for row in conn.execute("PRAGMA table_info(ejecuciones)").fetchall()}
    for col, tipo in columnas_ejecuciones.items():
        if col not in exist_ej:
            conn.execute(f"ALTER TABLE ejecuciones ADD COLUMN {col} {tipo}")

    exist_ev = {row[1] for row in conn.execute("PRAGMA table_info(eventos)").fetchall()}
    for col, tipo in columnas_eventos.items():
        if col not in exist_ev:
            conn.execute(f"ALTER TABLE eventos ADD COLUMN {col} {tipo}")


def _asegurar_tablas(conn: sqlite3.Connection) -> None:
    """Crea las tablas e índices analíticos de observabilidad si no existen."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ejecuciones (
            run_id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL,
            parent_run_id TEXT,
            archivo_factura TEXT,
            proveedor TEXT,
            folio_factura TEXT,
            fecha_hora_inicio TEXT NOT NULL,
            fecha_hora_fin TEXT,
            duracion_total_ms REAL,
            espera_humana_ms REAL DEFAULT 0.0,
            estado_final TEXT NOT NULL,
            total_items INTEGER DEFAULT 0,
            items_exitosos INTEGER DEFAULT 0,
            items_con_error INTEGER DEFAULT 0,
            intervenciones_humanas INTEGER DEFAULT 0,
            tokens_total INTEGER DEFAULT 0,
            memoria_max_mb REAL,
            datos_sensibles_filtrados INTEGER DEFAULT 0,
            version_sistema TEXT NOT NULL,
            entorno TEXT NOT NULL DEFAULT 'desarrollo',
            escenario TEXT DEFAULT 'interactivo',
            origen_intento TEXT DEFAULT 'NUEVA_EJECUCION',
            resumen_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS eventos (
            event_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            parent_event_id TEXT,
            secuencia INTEGER NOT NULL,
            thread_id TEXT,
            linea_id INTEGER,
            etapa TEXT NOT NULL,
            fecha_hora TEXT NOT NULL,
            fecha_hora_fin TEXT,
            duracion_ms REAL NOT NULL,
            resultado TEXT NOT NULL,
            tipo_error TEXT,
            mensaje_error TEXT,
            modelo TEXT,
            numero_intento INTEGER NOT NULL DEFAULT 1,
            version_sistema TEXT NOT NULL,
            entorno TEXT,
            es_espera_humana INTEGER NOT NULL DEFAULT 0,
            espera_humana_ms REAL,
            tokens_entrada INTEGER,
            tokens_salida INTEGER,
            tokens_total INTEGER,
            memoria_rss_mb REAL,
            memoria_delta_mb REAL,
            datos_sensibles_filtrados INTEGER DEFAULT 0,
            detalle_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS evaluaciones (
            eval_id TEXT PRIMARY KEY,
            run_id TEXT,
            thread_id TEXT,
            linea_id INTEGER,
            fecha_hora TEXT NOT NULL,
            escenario TEXT NOT NULL DEFAULT 'produccion',
            glosa_evaluada TEXT,
            sku_predicho TEXT,
            sku_esperado TEXT,
            es_correcto INTEGER NOT NULL,
            confianza_heuristica REAL,
            requirio_hitl INTEGER NOT NULL DEFAULT 0,
            origen_verdad TEXT NOT NULL DEFAULT 'BENCHMARK',
            notas TEXT,
            version_sistema TEXT NOT NULL,
            detalle_json TEXT
        )
        """
    )
    _migrar_columnas_faltantes(conn)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_eventos_run_sec ON eventos(run_id, secuencia)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_eventos_thread_fecha ON eventos(thread_id, fecha_hora)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_eventos_etapa ON eventos(etapa)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_eventos_tipo_error ON eventos(tipo_error)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ej_thread ON ejecuciones(thread_id, fecha_hora_inicio)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_eval_run ON evaluaciones(run_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_eval_escenario ON evaluaciones(escenario)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_eval_version ON evaluaciones(version_sistema)")


def inicializar_esquema_observabilidad(db_path: Optional[Path] = None) -> Path:
    """Inicializa el esquema completo en la base SQLite de observabilidad."""
    ruta = resolver_ruta_db(db_path)
    with _conectar(ruta) as conn:
        _asegurar_tablas(conn)
    return ruta


def _ahora_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _serializar_json(dato: Any) -> Optional[str]:
    if dato is None:
        return None
    return json.dumps(dato, ensure_ascii=False, default=str)


def _deserializar_json(texto: Optional[str]) -> Any:
    if not texto:
        return None
    try:
        return json.loads(texto)
    except Exception:
        return {"raw": texto}


def guardar_inicio_ejecucion(
    run_id: str,
    thread_id: str,
    archivo_factura: Optional[str] = None,
    version_sistema: Optional[str] = None,
    fecha_hora_inicio: Optional[str] = None,
    resumen: Optional[Dict[str, Any]] = None,
    parent_run_id: Optional[str] = None,
    entorno: Optional[str] = None,
    escenario: Optional[str] = None,
    origen_intento: str = "NUEVA_EJECUCION",
    db_path: Optional[Path] = None,
) -> str:
    """Registra el inicio de una ejecución del agente en la tabla `ejecuciones`."""
    if not observabilidad_activa(db_path):
        return run_id

    datos_limpios, conteos = inspeccionar_y_sanitizar(
        {
            "archivo_factura": archivo_factura,
            "resumen": resumen,
        }
    )
    fecha_ini = fecha_hora_inicio or _ahora_iso()
    ver = version_sistema or app_config.SYSTEM_VERSION
    ent = app_config.normalizar_entorno(entorno) if entorno else app_config.OBSERVABILITY_ENV
    esc = escenario or "interactivo"
    filtrados = int(conteos.get("total_filtrados", 0))

    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        conn.execute(
            """
            INSERT INTO ejecuciones (
                run_id, thread_id, parent_run_id, archivo_factura, fecha_hora_inicio,
                estado_final, datos_sensibles_filtrados, version_sistema,
                entorno, escenario, origen_intento, resumen_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                thread_id = COALESCE(excluded.thread_id, ejecuciones.thread_id),
                parent_run_id = COALESCE(excluded.parent_run_id, ejecuciones.parent_run_id),
                archivo_factura = COALESCE(excluded.archivo_factura, ejecuciones.archivo_factura),
                escenario = COALESCE(excluded.escenario, ejecuciones.escenario),
                origen_intento = COALESCE(excluded.origen_intento, ejecuciones.origen_intento),
                datos_sensibles_filtrados = ejecuciones.datos_sensibles_filtrados + excluded.datos_sensibles_filtrados
            """,
            (
                run_id,
                thread_id or "ejecucion-directa",
                parent_run_id,
                datos_limpios.get("archivo_factura"),
                fecha_ini,
                "EN_PROCESO",
                filtrados,
                ver,
                ent,
                esc,
                origen_intento,
                _serializar_json(datos_limpios.get("resumen")),
            ),
        )
    return run_id


def actualizar_ejecucion(
    run_id: str,
    estado_final: Optional[str] = None,
    proveedor: Optional[str] = None,
    folio_factura: Optional[str] = None,
    fecha_hora_fin: Optional[str] = None,
    duracion_total_ms: Optional[float] = None,
    total_items: Optional[int] = None,
    items_exitosos: Optional[int] = None,
    items_con_error: Optional[int] = None,
    intervenciones_humanas: Optional[int] = None,
    espera_humana_ms: Optional[float] = None,
    resumen: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> None:
    """Actualiza métricas y estado consolidado de una ejecución existente."""
    if not observabilidad_activa(db_path):
        return

    datos_limpios, conteos = inspeccionar_y_sanitizar(
        {
            "proveedor": proveedor,
            "folio_factura": folio_factura,
            "resumen": resumen,
        }
    )
    filtrados = int(conteos.get("total_filtrados", 0))

    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        conn.execute(
            """
            INSERT OR IGNORE INTO ejecuciones (
                run_id, thread_id, fecha_hora_inicio, estado_final, version_sistema, entorno
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                "ejecucion-directa",
                _ahora_iso(),
                estado_final or "EN_PROCESO",
                app_config.SYSTEM_VERSION,
                app_config.OBSERVABILITY_ENV,
            ),
        )
        conn.execute(
            """
            UPDATE ejecuciones SET
                estado_final = COALESCE(?, estado_final),
                proveedor = COALESCE(?, proveedor),
                folio_factura = COALESCE(?, folio_factura),
                fecha_hora_fin = COALESCE(?, fecha_hora_fin),
                duracion_total_ms = COALESCE(?, duracion_total_ms),
                total_items = COALESCE(?, total_items),
                items_exitosos = COALESCE(?, items_exitosos),
                items_con_error = COALESCE(?, items_con_error),
                intervenciones_humanas = COALESCE(?, intervenciones_humanas),
                espera_humana_ms = COALESCE(?, espera_humana_ms),
                resumen_json = COALESCE(?, resumen_json),
                datos_sensibles_filtrados = datos_sensibles_filtrados + ?
            WHERE run_id = ?
            """,
            (
                estado_final,
                datos_limpios.get("proveedor"),
                datos_limpios.get("folio_factura"),
                fecha_hora_fin,
                duracion_total_ms,
                total_items,
                items_exitosos,
                items_con_error,
                intervenciones_humanas,
                espera_humana_ms,
                _serializar_json(datos_limpios.get("resumen")) if resumen is not None else None,
                filtrados,
                run_id,
            ),
        )


def guardar_evento(evento: Dict[str, Any], db_path: Optional[Path] = None) -> str:
    """
    Sanitiza y persiste un evento de observabilidad en SQLite.
    Si `es_espera_humana` está activo, `duracion_ms` se fija en 0.0 y la espera se acumula
    por separado en `espera_humana_ms` sin contaminar la latencia de procesamiento.
    """
    event_id = str(evento.get("event_id") or f"evt_{uuid.uuid4().hex[:16]}")
    if not observabilidad_activa(db_path):
        return event_id

    run_id = str(evento.get("run_id") or f"run_aislado_{uuid.uuid4().hex[:8]}")
    thread_id = evento.get("thread_id") or "ejecucion-directa"
    fecha_hora = str(evento.get("fecha_hora") or _ahora_iso())
    version_sistema = str(evento.get("version_sistema") or app_config.SYSTEM_VERSION)
    entorno = str(evento.get("entorno") or app_config.OBSERVABILITY_ENV)

    es_espera = 1 if evento.get("es_espera_humana") else 0
    espera_ms = float(evento.get("espera_humana_ms") or 0.0) if es_espera else (
        float(evento["espera_humana_ms"]) if evento.get("espera_humana_ms") is not None else None
    )
    duracion_ms = 0.0 if es_espera else float(evento.get("duracion_ms") or 0.0)

    carga_sensible = {
        "mensaje_error": evento.get("mensaje_error"),
        "detalle": evento.get("detalle"),
    }
    limpio, conteos = inspeccionar_y_sanitizar(carga_sensible)
    filtrados_evt = int(conteos.get("total_filtrados", 0))

    tokens_in = evento.get("tokens_entrada")
    tokens_out = evento.get("tokens_salida")
    tokens_tot = evento.get("tokens_total")
    if tokens_tot is None and (tokens_in is not None or tokens_out is not None):
        tokens_tot = int(tokens_in or 0) + int(tokens_out or 0)

    mem_rss = evento.get("memoria_rss_mb")
    mem_delta = evento.get("memoria_delta_mb")

    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        conn.execute(
            """
            INSERT OR IGNORE INTO ejecuciones (
                run_id, thread_id, fecha_hora_inicio, estado_final, version_sistema, entorno
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (run_id, thread_id, fecha_hora, "EN_PROCESO", version_sistema, entorno),
        )

        secuencia = evento.get("secuencia")
        if secuencia is None:
            fila_sec = conn.execute(
                "SELECT COALESCE(MAX(secuencia), 0) + 1 AS sig FROM eventos WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            secuencia = int(fila_sec["sig"]) if fila_sec else 1

        conn.execute(
            """
            INSERT INTO eventos (
                event_id, run_id, parent_event_id, secuencia, thread_id, linea_id,
                etapa, fecha_hora, fecha_hora_fin, duracion_ms, resultado,
                tipo_error, mensaje_error, modelo, numero_intento, version_sistema,
                entorno, es_espera_humana, espera_humana_ms,
                tokens_entrada, tokens_salida, tokens_total,
                memoria_rss_mb, memoria_delta_mb, datos_sensibles_filtrados, detalle_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                run_id,
                evento.get("parent_event_id"),
                int(secuencia),
                thread_id,
                evento.get("linea_id"),
                str(evento.get("etapa") or "desconocida"),
                fecha_hora,
                evento.get("fecha_hora_fin"),
                duracion_ms,
                str(evento.get("resultado") or "OK"),
                evento.get("tipo_error"),
                limpio.get("mensaje_error"),
                evento.get("modelo"),
                int(evento.get("numero_intento") or 1),
                version_sistema,
                entorno,
                es_espera,
                espera_ms,
                int(tokens_in) if tokens_in is not None else None,
                int(tokens_out) if tokens_out is not None else None,
                int(tokens_tot) if tokens_tot is not None else None,
                float(mem_rss) if mem_rss is not None else None,
                float(mem_delta) if mem_delta is not None else None,
                filtrados_evt,
                _serializar_json(limpio.get("detalle")),
            ),
        )

        inc_espera = float(espera_ms or 0.0) if es_espera else 0.0
        inc_hitl = 1 if (es_espera or str(evento.get("etapa")) == "respuesta_revision_humana") else 0
        conn.execute(
            """
            UPDATE ejecuciones SET
                tokens_total = COALESCE(tokens_total, 0) + ?,
                espera_humana_ms = COALESCE(espera_humana_ms, 0.0) + ?,
                intervenciones_humanas = COALESCE(intervenciones_humanas, 0) + ?,
                memoria_max_mb = CASE
                    WHEN ? IS NULL THEN memoria_max_mb
                    WHEN memoria_max_mb IS NULL THEN ?
                    WHEN ? > memoria_max_mb THEN ?
                    ELSE memoria_max_mb
                END,
                datos_sensibles_filtrados = COALESCE(datos_sensibles_filtrados, 0) + ?
            WHERE run_id = ?
            """,
            (
                int(tokens_tot or 0) if evento.get("_es_hoja_tokens", True) else 0,
                inc_espera,
                inc_hitl,
                mem_rss,
                mem_rss,
                mem_rss,
                mem_rss,
                filtrados_evt,
                run_id,
            ),
        )
    return event_id


def guardar_evaluacion(
    glosa_evaluada: Optional[str],
    sku_predicho: Optional[str],
    sku_esperado: Optional[str],
    es_correcto: bool,
    run_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    linea_id: Optional[int] = None,
    escenario: str = "produccion",
    confianza_heuristica: Optional[float] = None,
    requirio_hitl: bool = False,
    origen_verdad: str = "BENCHMARK",
    notas: Optional[str] = None,
    version_sistema: Optional[str] = None,
    detalle: Optional[Dict[str, Any]] = None,
    eval_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> str:
    """Registra una evaluación de precisión/consistencia para análisis comparativo (IE1)."""
    eid = eval_id or f"eval_{uuid.uuid4().hex[:14]}"
    if not observabilidad_activa(db_path):
        return eid
    fecha = _ahora_iso()
    ver = version_sistema or app_config.SYSTEM_VERSION

    limpio, _ = inspeccionar_y_sanitizar(
        {
            "glosa_evaluada": glosa_evaluada,
            "notas": notas,
            "detalle": detalle,
        }
    )

    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        conn.execute(
            """
            INSERT INTO evaluaciones (
                eval_id, run_id, thread_id, linea_id, fecha_hora, escenario,
                glosa_evaluada, sku_predicho, sku_esperado, es_correcto,
                confianza_heuristica, requirio_hitl, origen_verdad, notas,
                version_sistema, detalle_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eid,
                run_id,
                thread_id,
                linea_id,
                fecha,
                escenario or "produccion",
                limpio.get("glosa_evaluada"),
                sku_predicho,
                sku_esperado,
                1 if es_correcto else 0,
                float(confianza_heuristica) if confianza_heuristica is not None else None,
                1 if requirio_hitl else 0,
                origen_verdad or "BENCHMARK",
                limpio.get("notas"),
                ver,
                _serializar_json(limpio.get("detalle")),
            ),
        )
    return eid


def _row_to_ejecucion(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["resumen"] = _deserializar_json(d.get("resumen_json"))
    return d


def _row_to_evento(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["detalle"] = _deserializar_json(d.get("detalle_json"))
    return d


def _row_to_evaluacion(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["es_correcto"] = bool(d.get("es_correcto"))
    d["requirio_hitl"] = bool(d.get("requirio_hitl"))
    d["detalle"] = _deserializar_json(d.get("detalle_json"))
    return d


def obtener_ejecucion(run_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Obtiene la cabecera de una ejecución por `run_id`."""
    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        fila = conn.execute("SELECT * FROM ejecuciones WHERE run_id = ?", (run_id,)).fetchone()
        return _row_to_ejecucion(fila) if fila else None


def listar_ejecuciones(
    limit: int = 50,
    version_sistema: Optional[str] = None,
    estado_final: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Lista ejecuciones ordenadas desde la más reciente."""
    filtros = []
    params: List[Any] = []
    if version_sistema:
        filtros.append("version_sistema = ?")
        params.append(version_sistema)
    if estado_final:
        filtros.append("estado_final = ?")
        params.append(estado_final)

    where_sql = f"WHERE {' AND '.join(filtros)}" if filtros else ""
    params.append(int(limit))

    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        filas = conn.execute(
            f"SELECT * FROM ejecuciones {where_sql} ORDER BY fecha_hora_inicio DESC LIMIT ?",
            params,
        ).fetchall()
        return [_row_to_ejecucion(f) for f in filas]


def listar_eventos(
    run_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    etapa: Optional[str] = None,
    limit: Optional[int] = None,
    version_sistema: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Lista eventos filtrables ordenados por secuencia y fecha/hora."""
    filtros = []
    params: List[Any] = []
    if run_id:
        filtros.append("run_id = ?")
        params.append(run_id)
    if thread_id:
        filtros.append("thread_id = ?")
        params.append(thread_id)
    if etapa:
        filtros.append("etapa = ?")
        params.append(etapa)
    if version_sistema:
        filtros.append("version_sistema = ?")
        params.append(version_sistema)

    where_sql = f"WHERE {' AND '.join(filtros)}" if filtros else ""
    limit_sql = ""
    if limit is not None:
        limit_sql = " LIMIT ?"
        params.append(int(limit))

    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        filas = conn.execute(
            f"SELECT * FROM eventos {where_sql} ORDER BY fecha_hora ASC, secuencia ASC{limit_sql}",
            params,
        ).fetchall()
        return [_row_to_evento(f) for f in filas]


def listar_evaluaciones(
    run_id: Optional[str] = None,
    escenario: Optional[str] = None,
    version_sistema: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Lista evaluaciones registradas filtrables por ejecución, escenario o versión."""
    filtros = []
    params: List[Any] = []
    if run_id:
        filtros.append("run_id = ?")
        params.append(run_id)
    if escenario:
        filtros.append("escenario = ?")
        params.append(escenario)
    if version_sistema:
        filtros.append("version_sistema = ?")
        params.append(version_sistema)

    where_sql = f"WHERE {' AND '.join(filtros)}" if filtros else ""
    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        filas = conn.execute(
            f"SELECT * FROM evaluaciones {where_sql} ORDER BY fecha_hora ASC",
            params,
        ).fetchall()
        return [_row_to_evaluacion(f) for f in filas]


def reconstruir_ejecucion(run_id: str, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Reconstruye determinísticamente una ejecución completa ordenando sus eventos
    por secuencia y relacionándolos mediante `run_id`, `thread_id`, `event_id`,
    `parent_event_id` y `linea_id`.
    """
    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        fila_ej = conn.execute("SELECT * FROM ejecuciones WHERE run_id = ?", (run_id,)).fetchone()
        filas_ev = conn.execute(
            "SELECT * FROM eventos WHERE run_id = ? ORDER BY secuencia ASC, fecha_hora ASC",
            (run_id,),
        ).fetchall()
        filas_eval = conn.execute(
            "SELECT * FROM evaluaciones WHERE run_id = ? ORDER BY fecha_hora ASC",
            (run_id,),
        ).fetchall()

    ejecucion = _row_to_ejecucion(fila_ej) if fila_ej else None
    eventos = [_row_to_evento(f) for f in filas_ev]
    evaluaciones = [_row_to_evaluacion(f) for f in filas_eval]

    etapas_cabecera: List[Dict[str, Any]] = []
    eventos_por_linea: Dict[int, List[Dict[str, Any]]] = {}
    suboperaciones_por_padre: Dict[str, List[Dict[str, Any]]] = {}
    ids_eventos = {ev["event_id"] for ev in eventos}

    for ev in eventos:
        lid = ev.get("linea_id")
        if lid is None:
            etapas_cabecera.append(ev)
        else:
            eventos_por_linea.setdefault(int(lid), []).append(ev)

        pid = ev.get("parent_event_id")
        if pid:
            suboperaciones_por_padre.setdefault(str(pid), []).append(ev)

    secuencias = [int(ev["secuencia"]) for ev in eventos]
    secuencia_estricta = (
        secuencias == list(range(1, len(secuencias) + 1))
        if secuencias
        else True
    )
    run_id_consistente = all(ev.get("run_id") == run_id for ev in eventos)
    thread_ej = ejecucion.get("thread_id") if ejecucion else None
    thread_id_consistente = (
        all(ev.get("thread_id") == thread_ej for ev in eventos)
        if thread_ej and eventos
        else True
    )
    sin_huerfanos_padre = all(
        (ev.get("parent_event_id") is None or ev.get("parent_event_id") in ids_eventos)
        for ev in eventos
    )

    return {
        "ejecucion": ejecucion,
        "eventos": eventos,
        "etapas_cabecera": etapas_cabecera,
        "eventos_por_linea": eventos_por_linea,
        "suboperaciones_por_padre": suboperaciones_por_padre,
        "evaluaciones": evaluaciones,
        "integridad_traza": {
            "encontrada": ejecucion is not None,
            "total_eventos": len(eventos),
            "run_id_consistente": run_id_consistente,
            "thread_id_consistente": thread_id_consistente,
            "secuencia_estricta": secuencia_estricta,
            "sin_huerfanos_padre": sin_huerfanos_padre,
        },
    }


def reconstruir_hilo(thread_id: str, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Reconstruye todas las ejecuciones y eventos vinculados a un mismo `thread_id`
    (por ejemplo: ejecución inicial + pausa HITL + reanudación posterior),
    separando estrictamente el tiempo de espera humana de la latencia de cómputo.
    """
    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)
        filas_ej = conn.execute(
            "SELECT * FROM ejecuciones WHERE thread_id = ? ORDER BY fecha_hora_inicio ASC",
            (thread_id,),
        ).fetchall()
        filas_ev = conn.execute(
            "SELECT * FROM eventos WHERE thread_id = ? ORDER BY fecha_hora ASC, secuencia ASC",
            (thread_id,),
        ).fetchall()

    ejecuciones = [_row_to_ejecucion(f) for f in filas_ej]
    eventos = [_row_to_evento(f) for f in filas_ev]

    dur_procesamiento_ms = round(
        sum(
            float(ev.get("duracion_ms") or 0.0)
            for ev in eventos
            if ev.get("parent_event_id") is None and not ev.get("es_espera_humana")
        ),
        3,
    )
    espera_humana_total_ms = round(
        sum(float(ev.get("espera_humana_ms") or 0.0) for ev in eventos if ev.get("es_espera_humana")),
        3,
    )
    ids_ejec = {ej["run_id"] for ej in ejecuciones}
    continuidad_vinculada = all(
        (ej.get("parent_run_id") is None or ej.get("parent_run_id") in ids_ejec)
        for ej in ejecuciones
    )
    espera_excluida = all(
        float(ev.get("duracion_ms") or 0.0) == 0.0
        for ev in eventos
        if ev.get("es_espera_humana")
    )

    return {
        "thread_id": thread_id,
        "total_ejecuciones": len(ejecuciones),
        "total_eventos": len(eventos),
        "ejecuciones": ejecuciones,
        "eventos": eventos,
        "duracion_procesamiento_total_ms": dur_procesamiento_ms,
        "espera_humana_total_ms": espera_humana_total_ms,
        "integridad_sesion": {
            "continuidad_vinculada": continuidad_vinculada,
            "espera_excluida_de_latencia": espera_excluida,
        },
    }


def aplicar_politica_retencion(
    dias_retencion: Optional[int] = None,
    max_registros: Optional[int] = None,
    db_path: Optional[Path] = None,
) -> Dict[str, int]:
    """
    Aplica la política de retención sobre `observability.sqlite`, depurando ejecuciones,
    eventos y evaluaciones que excedan `OBSERVABILITY_RETENTION_DAYS` o `OBSERVABILITY_MAX_RECORDS`.
    """
    dias = app_config.OBSERVABILITY_RETENTION_DAYS if dias_retencion is None else int(dias_retencion)
    max_reg = app_config.OBSERVABILITY_MAX_RECORDS if max_registros is None else int(max_registros)

    eliminados_ej = 0
    eliminados_ev = 0
    eliminados_eval = 0

    with _conectar(db_path) as conn:
        _asegurar_tablas(conn)

        if dias > 0:
            corte = (datetime.now().astimezone() - timedelta(days=dias)).isoformat(timespec="milliseconds")
            runs_viejos = [
                row[0]
                for row in conn.execute(
                    "SELECT run_id FROM ejecuciones WHERE fecha_hora_inicio < ?",
                    (corte,),
                ).fetchall()
            ]
            if runs_viejos:
                placeholders = ",".join("?" for _ in runs_viejos)
                eliminados_ev += conn.execute(
                    f"DELETE FROM eventos WHERE run_id IN ({placeholders})", runs_viejos
                ).rowcount
                eliminados_eval += conn.execute(
                    f"DELETE FROM evaluaciones WHERE run_id IN ({placeholders})", runs_viejos
                ).rowcount
                eliminados_ej += conn.execute(
                    f"DELETE FROM ejecuciones WHERE run_id IN ({placeholders})", runs_viejos
                ).rowcount

            eliminados_ev += conn.execute("DELETE FROM eventos WHERE fecha_hora < ?", (corte,)).rowcount
            eliminados_eval += conn.execute("DELETE FROM evaluaciones WHERE fecha_hora < ?", (corte,)).rowcount

        if max_reg > 0:
            total_ev = int(conn.execute("SELECT COUNT(*) FROM eventos").fetchone()[0])
            if total_ev > max_reg:
                exceso = total_ev - max_reg
                eliminados_ev += conn.execute(
                    """
                    DELETE FROM eventos WHERE event_id IN (
                        SELECT event_id FROM eventos ORDER BY fecha_hora ASC, secuencia ASC LIMIT ?
                    )
                    """,
                    (exceso,),
                ).rowcount

            total_ej = int(conn.execute("SELECT COUNT(*) FROM ejecuciones").fetchone()[0])
            if total_ej > max_reg:
                exceso_ej = total_ej - max_reg
                runs_exceso = [
                    row[0]
                    for row in conn.execute(
                        "SELECT run_id FROM ejecuciones ORDER BY fecha_hora_inicio ASC LIMIT ?",
                        (exceso_ej,),
                    ).fetchall()
                ]
                if runs_exceso:
                    placeholders = ",".join("?" for _ in runs_exceso)
                    eliminados_ev += conn.execute(
                        f"DELETE FROM eventos WHERE run_id IN ({placeholders})", runs_exceso
                    ).rowcount
                    eliminados_eval += conn.execute(
                        f"DELETE FROM evaluaciones WHERE run_id IN ({placeholders})", runs_exceso
                    ).rowcount
                    eliminados_ej += conn.execute(
                        f"DELETE FROM ejecuciones WHERE run_id IN ({placeholders})", runs_exceso
                    ).rowcount

    return {
        "ejecuciones_eliminadas": eliminados_ej,
        "eventos_eliminados": eliminados_ev,
        "evaluaciones_eliminadas": eliminados_eval,
    }
