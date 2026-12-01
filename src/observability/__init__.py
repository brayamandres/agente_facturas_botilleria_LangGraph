"""
Módulo de Observabilidad, Trazabilidad, Métricas y Privacidad (`src/observability/`).

Separa analíticamente la telemetría en `data/observability.sqlite` respecto del
checkpointer operacional en `data/checkpoints.sqlite`.
"""
from src.observability.events import (
    SpanOperacion,
    contexto_ejecucion,
    finalizar_traza_ejecucion,
    iniciar_traza_ejecucion,
    inspeccionar_error_diccionario,
    medir_memoria_mb,
    obtener_contexto_observabilidad,
    registrar_interaccion_humana,
    registrar_operacion,
    registrar_pausa_espera_intervencion,
)
from src.observability.metrics import (
    calcular_metricas_consistencia,
    calcular_metricas_errores,
    calcular_metricas_escrituras,
    calcular_metricas_latencia,
    calcular_metricas_precision,
    calcular_metricas_privacidad,
    calcular_metricas_recursos,
    calcular_tabla_metricas,
    diagnosticar_origen_fallo_homologacion,
    formatear_resumen_metricas,
    generar_reporte_observabilidad,
)
from src.observability.privacy import (
    generar_hash_identificador,
    inspeccionar_y_sanitizar,
    sanitizar_estructura,
    sanitizar_texto,
)
from src.observability.storage import (
    actualizar_ejecucion,
    aplicar_politica_retencion,
    configurar_observabilidad_activa,
    guardar_evaluacion,
    guardar_evento,
    guardar_inicio_ejecucion,
    inicializar_esquema_observabilidad,
    listar_ejecuciones,
    listar_evaluaciones,
    listar_eventos,
    observabilidad_activa,
    obtener_ejecucion,
    reconstruir_ejecucion,
    reconstruir_hilo,
    resolver_ruta_db,
    usar_db_observabilidad,
)

__all__ = [
    # events
    "SpanOperacion",
    "contexto_ejecucion",
    "obtener_contexto_observabilidad",
    "registrar_operacion",
    "medir_memoria_mb",
    "iniciar_traza_ejecucion",
    "finalizar_traza_ejecucion",
    "registrar_pausa_espera_intervencion",
    "registrar_interaccion_humana",
    "inspeccionar_error_diccionario",
    # storage
    "resolver_ruta_db",
    "usar_db_observabilidad",
    "observabilidad_activa",
    "configurar_observabilidad_activa",
    "aplicar_politica_retencion",
    "inicializar_esquema_observabilidad",
    "guardar_inicio_ejecucion",
    "actualizar_ejecucion",
    "guardar_evento",
    "guardar_evaluacion",
    "obtener_ejecucion",
    "listar_ejecuciones",
    "listar_eventos",
    "listar_evaluaciones",
    "reconstruir_ejecucion",
    "reconstruir_hilo",
    # metrics
    "calcular_metricas_precision",
    "calcular_metricas_consistencia",
    "calcular_metricas_errores",
    "calcular_metricas_escrituras",
    "calcular_metricas_latencia",
    "calcular_metricas_recursos",
    "calcular_metricas_privacidad",
    "calcular_tabla_metricas",
    "diagnosticar_origen_fallo_homologacion",
    "formatear_resumen_metricas",
    "generar_reporte_observabilidad",
    # privacy
    "sanitizar_texto",
    "sanitizar_estructura",
    "inspeccionar_y_sanitizar",
    "generar_hash_identificador",
]
