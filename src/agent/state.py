"""
Definición del Estado del Agente (AgentState) para LangGraph.

El estado actúa como la memoria de trabajo compartida a lo largo de todos los nodos
del grafo, manteniendo trazabilidad completa de la factura, ítems pendientes,
decisiones de homologación y eventos de auditoría.
"""
from typing import TypedDict, Optional, List, Dict, Any


class AgentState(TypedDict, total=False):
    """
    Estado global del flujo de trabajo del agente de facturas.
    
    Args:
        TypedDict
        
    Returns:
        AgentState: Diccionario tipado que representa el estado del agente.
    """
    # 1. Datos de entrada e identificadores de correlación de sesión (eventos extensos en observability.sqlite)
    ruta_imagen: str
    thread_id: Optional[str]
    run_id: Optional[str]
    parent_run_id: Optional[str]
    version_sistema: Optional[str]
    escenario_ejecucion: Optional[str]

    # 2. Percepción y extracción multimodal (Gemini)
    datos_factura: Dict[str, Any]  # {'proveedor': str, 'numero_factura': str, 'items': list}
    
    # 3. Control de duplicados (Condición adaptativa de negocio)
    es_duplicada: bool
    info_duplicada: Optional[Dict[str, Any]]

    # 4. Planificación y control de iteración de ítems
    items_pendientes: List[Dict[str, Any]]
    item_actual: Optional[Dict[str, Any]]           # Ítem que se encuentra en evaluación en el ciclo actual del grafo.
    candidatos_actuales: List[Dict[str, Any]]       # top 3 candidatos

    # 5. Razonamiento asistido por LLM y análisis de precios
    decision_actual: Optional[Dict[str, Any]]       # Resultado del LLM: {'sku_seleccionado', 'confianza', 'justificacion', 'requiere_revision'}
    alerta_precio: Optional[Dict[str, Any]]         # Resultado del análisis de costo: {'alerta': bool, 'variacion_porcentual': float, 'mensaje': str}
    
    # 6. Resultados acumulados y control de Human-in-the-Loop
    items_procesados: List[Dict[str, Any]]          # Historial actualizados o creados en Firestore
    requiere_intervencion: bool                     # Bandera booleana que indica si el flujo requiere pausa para decisión humana.
    datos_intervencion_humana: Optional[Dict[str, Any]]  # Datos proporcionados por el usuario durante la revisión

    # 7. Memoria de largo plazo y auditoría
    auditoria_id: Optional[str]                     # ID del documento creado en la colección 'historial_facturas' de Firestore.
    politica_planificacion: Optional[Dict[str, Any]]  # Política explícita de planificación activa (Prioridad 1 a 5)
    mensajes_bitacora: List[str]                    # Bitácora secuencial de pensamientos, acciones y decisiones tomadas por el agente.
    estado_final: str                               # Estado final del proceso: 'EN_PROCESO', 'COMPLETADO', 'DUPLICADO_IGNORADO', 'ERROR', etc.
