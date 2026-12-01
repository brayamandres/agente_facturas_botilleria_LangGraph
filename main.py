"""
Punto de Entrada Principal (CLI) - Agente de Facturas para Botillería
Permite interactuar con el agente basado en LangGraph con persistencia real en SQLite:
- Procesar facturas nuevas y pausar en cualquier intervención humana (interrupt).
- Reanudar facturas pendientes tras cerrar y volver a abrir el programa (Command(resume=...)).
- Probar control de duplicados, inspeccionar inventario y consultar auditoría en Firestore.
"""
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

# Asegurar que el directorio raíz esté en el PYTHONPATH
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from langgraph.types import Command
from colorist import BgColor, Color

from src.config import (
    CHECKPOINT_DB_PATH,
    DATA_DIR,
    OBSERVABILITY_DB_PATH,
    OBSERVABILITY_ENV,
    SYSTEM_VERSION,
    contexto_trazado_dual_langsmith,
    verificar_estado_langsmith,
)
from src.agent import (
    obtener_grafo_agente,
    construir_payload_intervencion,
    solicitar_decision_humana_consola,
)
from src.observability import (
    aplicar_politica_retencion,
    finalizar_traza_ejecucion,
    generar_reporte_observabilidad,
    iniciar_traza_ejecucion,
    listar_ejecuciones,
    reconstruir_ejecucion,
    registrar_interaccion_humana,
    registrar_pausa_espera_intervencion,
)
from src.services.checkpointer import (
    registrar_sesion,
    sincronizar_sesion_con_estado,
    listar_sesiones_pendientes,
)
from src.services.firebase import get_productos_collection, get_historial_collection
from src.services.seed import sembrar_catalogo_inicial


def imprimir_banner():
    """Muestra el banner de presentación del agente."""
    tracing_on = os.getenv("LANGCHAIN_TRACING_V2", "").lower() in ("true", "1", "yes") and bool(
        os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    )
    proyecto_ls = os.getenv("LANGCHAIN_PROJECT", "agente-facturas-botilleria")
    modo_traza = (
        f"DUAL (SQLite local + LangSmith [{proyecto_ls}])"
        if tracing_on
        else "SOLO LOCAL (data/observability.sqlite)"
    )
    print("=" * 75)
    print("      SISTEMA AGÉNTICO DE HOMOLOGACIÓN DE FACTURAS E INVENTARIO")
    print("             Botillería - LangGraph, SQLite & Firebase")
    print(f"             Observabilidad: {modo_traza}")
    print("=" * 75)


def listar_facturas_disponibles():
    """Lista las imágenes de facturas existentes en la carpeta data/."""
    if not DATA_DIR.exists():
        return []
    extensiones = (".png", ".jpg", ".jpeg")
    return sorted(
        f for f in os.listdir(DATA_DIR)
        if f.lower().endswith(extensiones) and os.path.isfile(DATA_DIR / f)
    )


def _extraer_payload_interrupt(snapshot: Any) -> Dict[str, Any]:
    """
    Extrae el payload estructurado enviado por interrupt() desde el StateSnapshot de LangGraph.
    Incluye respaldo directo desde snapshot.values para máxima compatibilidad entre versiones.
    """
    interrupts_top = getattr(snapshot, "interrupts", None)
    if interrupts_top:
        val = getattr(interrupts_top[0], "value", None)
        if isinstance(val, dict):
            return val

    for tarea in getattr(snapshot, "tasks", ()) or ():
        intr_tarea = getattr(tarea, "interrupts", None)
        if intr_tarea:
            val = getattr(intr_tarea[0], "value", None)
            if isinstance(val, dict):
                return val

    return construir_payload_intervencion(snapshot.values or {})


def _tiene_interrupt_activo(snapshot: Any) -> bool:
    """Determina si el grafo está detenido específicamente esperando un Command(resume=...)."""
    if getattr(snapshot, "interrupts", None):
        return True
    for tarea in getattr(snapshot, "tasks", ()) or ():
        if getattr(tarea, "interrupts", None):
            return True
    siguientes = tuple(getattr(snapshot, "next", ()) or ())
    return "intervencion_humana" in siguientes


def _imprimir_aviso_pausa(thread_id: str, valores: Dict[str, Any]) -> None:
    """Muestra confirmación detallada cuando el operador pausa una factura para retomarla después."""
    procesados = list(valores.get("items_procesados") or [])
    pendientes_cola = list(valores.get("items_pendientes") or [])
    item_actual = valores.get("item_actual")
    pendientes_totales = len(pendientes_cola) + (1 if item_actual else 0)

    print("\n" + "*" * 75)
    print(" ⏸️  FACTURA PAUSADA Y PERSISTIDA EN CHECKPOINTER SQLITE")
    print("*" * 75)
    print(f"  • Thread ID de sesión:   {thread_id}")
    print(f"  • Archivo SQLite:        {CHECKPOINT_DB_PATH}")
    print(f"  • Ítems ya aplicados:    {len(procesados)} (guardados en Firestore, no se repetirán)")
    print(f"  • Ítems pendientes:      {pendientes_totales} (1 en revisión actual + {len(pendientes_cola)} en cola)")
    print("-" * 75)
    print("  Puedes cerrar completamente el programa (Opción 8) y retomarla más tarde")
    print("  seleccionando la Opción 2: 'Reanudar factura pendiente'.")
    print("*" * 75 + "\n")


def _construir_config_langgraph(
    thread_id: str,
    run_id: Optional[str] = None,
    escenario: Optional[str] = None,
    parent_run_id: Optional[str] = None,
    nombre_traza: Optional[str] = None,
) -> Dict[str, Any]:
    """Construye el RunnableConfig con correlación local (SQLite) y remota (LangSmith)."""
    cfg_extra = {"run_id": run_id} if run_id else {}
    return {
        "configurable": {"thread_id": thread_id, **cfg_extra},
        "run_name": nombre_traza or f"factura_agente_{escenario or 'cli'}",
        "tags": [
            f"env:{OBSERVABILITY_ENV}",
            f"ver:{SYSTEM_VERSION}",
            f"escenario:{escenario or 'cli'}",
        ],
        "metadata": {
            "run_id_local": run_id,
            "thread_id": thread_id,
            "parent_run_id": parent_run_id,
            "version_sistema": SYSTEM_VERSION,
            "entorno": OBSERVABILITY_ENV,
            "escenario": escenario or "interactivo_cli",
        },
    }


def _conducir_ejecucion_interactiva(
    grafo: Any,
    thread_id: str,
    run_id: Optional[str] = None,
    escenario: Optional[str] = None,
    parent_run_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Gestiona el ciclo de pausa/reanudación de LangGraph sobre un thread_id activo.
    Mide exclusivamente la espera humana al solicitar y recibir decisión del operador,
    separándola de la latencia de procesamiento del agente.
    """
    config = _construir_config_langgraph(
        thread_id=thread_id,
        run_id=run_id,
        escenario=escenario,
        parent_run_id=parent_run_id,
    )

    while True:
        snapshot = grafo.get_state(config)
        valores = snapshot.values or {}
        nodos_siguientes = tuple(snapshot.next or ())
        run_id_activo = str(run_id or valores.get("run_id") or f"run_{uuid.uuid4().hex[:10]}")

        # Si no quedan nodos siguientes, la ejecución del grafo finalizó por completo
        if not nodos_siguientes:
            sincronizar_sesion_con_estado(thread_id, valores, pausada=False)
            finalizar_traza_ejecucion(
                run_id=run_id_activo,
                estado_final=str(valores.get("estado_final") or "COMPLETADO"),
                datos_estado=valores,
            )
            imprimir_resumen_final(valores, thread_id=thread_id)
            return valores

        # Si hay nodos pendientes pero no es un interrupt() (ej. corte abrupto entre nodos), continuar desde checkpoint
        if not _tiene_interrupt_activo(snapshot):
            sincronizar_sesion_con_estado(thread_id, valores, pausada=False)
            grafo.invoke(None, config=config)
            continue

        # El grafo se encuentra pausado en interrupt() dentro de node_intervencion_humana
        sincronizar_sesion_con_estado(thread_id, valores, pausada=True)
        payload = _extraer_payload_interrupt(snapshot)
        linea_id = (valores.get("item_actual") or {}).get("linea_id")

        t0_espera = time.perf_counter()
        decision_humana = solicitar_decision_humana_consola(payload, permitir_pausa=True)
        espera_humana_ms = round((time.perf_counter() - t0_espera) * 1000.0, 3)

        registrar_interaccion_humana(
            run_id=run_id_activo,
            thread_id=thread_id,
            linea_id=linea_id,
            payload_solicitud=payload,
            decision_humana=decision_humana,
            espera_humana_ms=espera_humana_ms,
        )

        if decision_humana.get("tipo_accion") == "PAUSAR_SESION":
            sincronizar_sesion_con_estado(thread_id, valores, pausada=True)
            registrar_pausa_espera_intervencion(
                run_id=run_id_activo,
                thread_id=thread_id,
                motivo="Sesión pausada por el operador",
            )
            _imprimir_aviso_pausa(thread_id, valores)
            return None

        # Reanudar ejecución nativa de LangGraph desde el checkpoint SQLite
        grafo.invoke(Command(resume=decision_humana), config=config)


def ejecutar_agente_factura(
    ruta_imagen: Path,
    grafo: Optional[Any] = None,
    escenario: str = "interactivo_cli",
) -> Optional[Dict[str, Any]]:
    """
    Inicia una nueva sesión de procesamiento de factura (`thread_id`) con un intento
    concreto de ejecución (`run_id`), registrando inicio, versión, escenario y resultado.
    """
    grafo_activo = grafo or obtener_grafo_agente()
    thread_id = f"sesion-factura-{uuid.uuid4().hex[:8]}"
    run_id = iniciar_traza_ejecucion(
        thread_id=thread_id,
        ruta_imagen=str(ruta_imagen),
        version_sistema=SYSTEM_VERSION,
        entorno=OBSERVABILITY_ENV,
        escenario=escenario,
        origen_intento="NUEVA_EJECUCION",
    )
    config = _construir_config_langgraph(
        thread_id=thread_id,
        run_id=run_id,
        escenario=escenario,
        parent_run_id=None,
        nombre_traza=f"ejecucion_factura:{ruta_imagen.name}",
    )

    print("\n" + "#" * 75)
    print(" INICIANDO FLUJO DEL AGENTE CON LANGGRAPH (PERSISTENCIA SQLITE)")
    print(f" Archivo a procesar: {ruta_imagen.name}")
    print(f" Thread ID (sesión): {thread_id}")
    print(f" Run ID (intento):   {run_id} | Escenario: {escenario} | Versión: {SYSTEM_VERSION}")
    print("#" * 75)

    estado_inicial = {
        "ruta_imagen": str(ruta_imagen),
        "thread_id": thread_id,
        "run_id": run_id,
        "parent_run_id": None,
        "version_sistema": SYSTEM_VERSION,
        "escenario_ejecucion": escenario,
        "datos_factura": {},
        "es_duplicada": False,
        "info_duplicada": None,
        "items_pendientes": [],
        "item_actual": None,
        "candidatos_actuales": [],
        "decision_actual": None,
        "alerta_precio": None,
        "items_procesados": [],
        "requiere_intervencion": False,
        "datos_intervencion_humana": None,
        "auditoria_id": None,
        "mensajes_bitacora": [f"Sesión iniciada con thread_id: '{thread_id}' (run_id: '{run_id}')."],
        "estado_final": "INICIADO",
    }

    try:
        registrar_sesion(thread_id, ruta_imagen)
        with contexto_trazado_dual_langsmith():
            grafo_activo.invoke(estado_inicial, config=config)
            return _conducir_ejecucion_interactiva(
                grafo_activo,
                thread_id,
                run_id=run_id,
                escenario=escenario,
            )
    except KeyboardInterrupt:
        snapshot = grafo_activo.get_state(config)
        registrar_pausa_espera_intervencion(
            run_id=run_id,
            thread_id=thread_id,
            motivo="Interrupción por teclado (Ctrl+C)",
        )
        if snapshot and snapshot.values:
            sincronizar_sesion_con_estado(thread_id, snapshot.values, pausada=True)
            _imprimir_aviso_pausa(thread_id, snapshot.values)
        else:
            print(f"\n⏸️ Ejecución interrumpida (ESPERANDO_INTERVENCION). Sesión '{thread_id}' registrada en SQLite.")
        return None
    except Exception as e:
        finalizar_traza_ejecucion(
            run_id=run_id,
            estado_final="ERROR",
            datos_estado={"mensajes_bitacora": [str(e)]},
        )
        print(f"\n❌ Error durante la ejecución del agente: {e}")
        print("Verifica que las credenciales en .env y los servicios de Firebase/Gemini estén correctamente configurados.")
        return None


def mostrar_contexto_recuperado(thread_id: str, valores: Dict[str, Any]) -> None:
    """
    Despliega en detalle el estado recuperado desde el checkpointer SQLite antes de reanudar:
    ítems ya procesados, decisiones previas tomadas por el agente e ítems pendientes.
    """
    datos = valores.get("datos_factura") or {}
    procesados = list(valores.get("items_procesados") or [])
    pendientes_cola = list(valores.get("items_pendientes") or [])
    item_actual = valores.get("item_actual")
    bitacora = list(valores.get("mensajes_bitacora") or [])

    print("\n" + "=" * 75)
    print("         ESTADO RECUPERADO DESDE CHECKPOINTER PERSISTENTE (SQLITE)")
    print("=" * 75)
    print(f" Thread ID:          {thread_id}")
    print(f" Archivo Factura:    {Path(valores.get('ruta_imagen', 'N/A')).name}")
    print(f" Proveedor:          {datos.get('proveedor') or 'N/A'}")
    print(f" Folio Factura:      {datos.get('numero_factura') or 'N/A'}")
    print("-" * 75)

    # 1. Ítems ya procesados previamente (NO se volverán a ejecutar)
    print(f" [1] ÍTEMS YA PROCESADOS PREVIAMENTE ({len(procesados)}) — No se repetirán:")
    if procesados:
        for idx, it in enumerate(procesados, start=1):
            glosa = (it.get("glosa_original") or "N/A")[:28]
            sku = (it.get("sku_homologado") or "SIN_SKU")[:15]
            cant = it.get("cantidad", 0)
            est = it.get("estado", "N/A")
            print(f"     {idx:>2}. {glosa:<28} | SKU: {sku:<15} | Cant: {cant:<4} | {est}")
    else:
        print("     (Ningún ítem aplicado aún; la pausa ocurrió en el primer ítem requerido)")

    # 2. Decisiones previas registradas en la bitácora del agente
    print("-" * 75)
    ultimos_eventos = bitacora[-5:]
    print(f" [2] ÚLTIMAS DECISIONES REGISTRADAS EN BITÁCORA ({len(ultimos_eventos)} de {len(bitacora)}):")
    for ev in ultimos_eventos:
        print(f"     • {ev}")

    # 3. Ítems pendientes por procesar
    print("-" * 75)
    total_pendientes = len(pendientes_cola) + (1 if item_actual else 0)
    print(f" [3] ÍTEMS PENDIENTES POR PROCESAR ({total_pendientes}):")
    if isinstance(item_actual, dict):
        print(
            f"     -> [EN PAUSA HITL] '{item_actual.get('nombre_glosa') or 'ILEGIBLE'}' "
            f"(Cant: {item_actual.get('cantidad')}, Precio: ${item_actual.get('precio_unitario')})"
        )
    for idx_p, pend in enumerate(pendientes_cola[:5], start=1):
        print(f"     -> [En cola +{idx_p}]   '{pend.get('nombre_glosa') or 'ILEGIBLE'}'")
    if len(pendientes_cola) > 5:
        print(f"     ... y {len(pendientes_cola) - 5} ítem(s) adicional(es) en cola.")
    print("=" * 75)


def reanudar_factura_pendiente(
    grafo: Optional[Any] = None,
    escenario: str = "reanudacion_cli",
) -> Optional[Path]:
    """
    Lista las sesiones con facturas pausadas en SQLite, recupera su estado completo,
    crea un nuevo `run_id` vinculado al intento previo (`parent_run_id`) y retoma
    la ejecución con Command(resume=...) sin repetir OCR ni actualizaciones previas.
    """
    grafo_activo = grafo or obtener_grafo_agente()
    sesiones = listar_sesiones_pendientes()

    if not sesiones:
        print("\n✅ No existen facturas pendientes o pausadas en el checkpointer SQLite.")
        return None

    print("\n" + "=" * 75)
    print("            SESIONES PENDIENTES EN CHECKPOINTER SQLITE")
    print("=" * 75)
    for idx, ses in enumerate(sesiones, start=1):
        tid = ses["thread_id"]
        arch = ses["nombre_archivo"]
        folio = ses.get("folio") or "S/F"
        prov = (ses.get("proveedor") or "Desconocido")[:18]
        proc = ses.get("items_procesados", 0)
        tot = ses.get("total_items", 0)
        pausa_en = (ses.get("item_en_pausa") or "-")[:22]
        fecha_act = ses.get("actualizado_en", "")
        print(
            f"  [{idx}] {tid} | Archivo: {arch} | Folio: {folio} | Prov: {prov}\n"
            f"      Progreso: {proc}/{tot} ítems aplicados | En pausa: '{pausa_en}' | Últ. act: {fecha_act}"
        )
    print("-" * 75)

    seleccion = input(
        f"Selecciona una sesión (1-{len(sesiones)}), escribe el thread_id, "
        f"Enter para [1] o 'c' para cancelar: "
    ).strip()

    if seleccion.lower() in ["c", "cancelar"]:
        return None

    thread_id_elegido = sesiones[0]["thread_id"]
    ruta_factura = Path(sesiones[0]["ruta_imagen"])

    if seleccion.isdigit() and 1 <= int(seleccion) <= len(sesiones):
        elegida = sesiones[int(seleccion) - 1]
        thread_id_elegido = elegida["thread_id"]
        ruta_factura = Path(elegida["ruta_imagen"])
    elif seleccion:
        coincidencia = next((s for s in sesiones if s["thread_id"] == seleccion), None)
        thread_id_elegido = seleccion
        if coincidencia:
            ruta_factura = Path(coincidencia["ruta_imagen"])

    config = {"configurable": {"thread_id": thread_id_elegido}}
    snapshot = grafo_activo.get_state(config)

    if not snapshot or not snapshot.values:
        print(f"\n⚠️ No se encontró un checkpoint válido en SQLite para thread_id='{thread_id_elegido}'.")
        return None

    mostrar_contexto_recuperado(thread_id_elegido, snapshot.values)

    run_id_anterior = snapshot.values.get("run_id")
    if not run_id_anterior:
        previas = [
            ej for ej in listar_ejecuciones(limit=50)
            if ej.get("thread_id") == thread_id_elegido
        ]
        if previas:
            run_id_anterior = previas[0].get("run_id")

    escenario_previo = snapshot.values.get("escenario_ejecucion") or escenario
    nuevo_run_id = iniciar_traza_ejecucion(
        thread_id=thread_id_elegido,
        ruta_imagen=str(ruta_factura),
        parent_run_id=run_id_anterior,
        version_sistema=SYSTEM_VERSION,
        entorno=OBSERVABILITY_ENV,
        escenario=escenario_previo,
        origen_intento="REANUDACION",
    )
    print(f" Continuando sesión '{thread_id_elegido}' | Nuevo Run ID: {nuevo_run_id} (previo: {run_id_anterior or 'N/A'})")

    try:
        with contexto_trazado_dual_langsmith():
            _conducir_ejecucion_interactiva(
                grafo_activo,
                thread_id_elegido,
                run_id=nuevo_run_id,
                escenario=escenario_previo,
                parent_run_id=run_id_anterior,
            )
        return ruta_factura
    except KeyboardInterrupt:
        snap_post = grafo_activo.get_state(config)
        registrar_pausa_espera_intervencion(
            run_id=nuevo_run_id,
            thread_id=thread_id_elegido,
            motivo="Interrupción por teclado durante reanudación",
        )
        if snap_post and snap_post.values:
            sincronizar_sesion_con_estado(thread_id_elegido, snap_post.values, pausada=True)
            _imprimir_aviso_pausa(thread_id_elegido, snap_post.values)
        return ruta_factura
    except Exception as e:
        finalizar_traza_ejecucion(
            run_id=nuevo_run_id,
            estado_final="ERROR",
            datos_estado={"mensajes_bitacora": [str(e)]},
        )
        print(f"\n❌ Error al reanudar la sesión '{thread_id_elegido}': {e}")
        return None


def imprimir_resumen_final(estado, thread_id: Optional[str] = None):
    """Muestra un resumen estructurado al finalizar el procesamiento."""
    print("\n" + "=" * 75)
    print("                    REPORTE CONSOLIDADO DEL AGENTE")
    print("=" * 75)

    datos = estado.get("datos_factura") or {}
    if thread_id:
        print(f" Thread ID:          {thread_id}")
    if estado.get("run_id"):
        print(f" Run ID (Trazas):    {estado.get('run_id')}")
    print(f" Proveedor:          {datos.get('proveedor') or 'N/A'}")
    print(f" Folio Factura:      {datos.get('numero_factura') or 'N/A'}")
    print(f" Estado Final:       {estado.get('estado_final')}")
    print(f" Auditoría ID:       {estado.get('auditoria_id') or 'No generado'}")

    items = estado.get("items_procesados", [])
    print(f" Ítems procesados:   {len(items)}")
    print("-" * 75)

    if items:
        print(f"{'GLOSA FACTURA':<32} | {'SKU ASIGNADO':<16} | {'CANT':<5} | {'ESTADO'}")
        print("-" * 75)
        for item in items:
            glosa = (item.get("glosa_original") or "N/A")[:30]
            sku = (item.get("sku_homologado") or "SIN_SKU")[:15]
            cant = item.get("cantidad", 0)
            est = item.get("estado", "N/A")
            print(f"{glosa:<32} | {sku:<16} | {cant:<5} | {est}")
    elif estado.get("es_duplicada"):
        print(" (No se aplicaron cambios en inventario debido a control de duplicidad)")
    else:
        print(" (No se procesaron ítems)")

    print("=" * 75 + "\n")


def ver_catalogo_firestore():
    """Consulta y lista los primeros productos registrados en Firestore."""
    try:
        coleccion = get_productos_collection()
        docs = list(coleccion.limit(15).stream())

        print("\n" + "=" * 75)
        print(f" CATÁLOGO ACTUAL EN FIRESTORE (Primeros {len(docs)} productos)")
        print("=" * 75)
        print(f"{'SKU':<18} | {'NOMBRE':<32} | {'STOCK':<6} | {'COSTO':<8} | {'VENTA'}")
        print("-" * 75)

        for doc in docs:
            d = doc.to_dict()
            sku = doc.id[:17]
            nom = (d.get("nombre") or "S/N")[:30]
            stock = d.get("stock_actual", 0)
            costo = f"${d.get('precio_costo', 0):,.0f}"
            venta = f"${d.get('precio_venta', 0):,.0f}"
            print(f"{sku:<18} | {nom:<32} | {stock:<6} | {costo:<8} | {venta}")

        print("=" * 75 + "\n")
    except Exception as e:
        print(f"\n❌ Error al consultar Firestore: {e}")


def ver_historial_auditoria():
    """Consulta los registros de la colección historial_facturas (Memoria a largo plazo)."""
    try:
        coleccion = get_historial_collection()
        docs = list(coleccion.order_by("fecha_procesamiento", direction="DESCENDING").limit(10).stream())

        print("\n" + "=" * 75)
        print(" MEMORIA DE LARGO PLAZO - HISTORIAL DE FACTURAS PROCESADAS")
        print("=" * 75)

        if not docs:
            print(" No hay registros de facturas procesadas en el historial.")
        else:
            print(f"{'ID AUDITORÍA':<18} | {'FOLIO':<10} | {'PROVEEDOR':<18} | {'ITEMS':<5} | {'ESTADO'}")
            print("-" * 75)
            for doc in docs:
                d = doc.to_dict()
                aud_id = doc.id[:17]
                folio = str(d.get("folio", "N/A"))[:9]
                prov = str(d.get("proveedor", "N/A"))[:17]
                total = d.get("total_items", 0)
                estado_doc = str(d.get("estado", "COMPLETADO"))
                print(f"{aud_id:<18} | {folio:<10} | {prov:<18} | {total:<5} | {estado_doc}")

        print("=" * 75 + "\n")
    except Exception as e:
        print(f"\n❌ Error al consultar historial de auditoría: {e}")


def ver_panel_observabilidad():
    """Despliega métricas consolidadas y la reconstrucción de trazas desde `data/observability.sqlite`."""
    try:
        reporte = generar_reporte_observabilidad()
        prec = reporte["precision"]
        cons = reporte["consistencia"]
        err = reporte["errores"]
        lat = reporte["latencia"]
        rec = reporte["recursos"]
        priv = reporte["privacidad"]

        print("\n" + "=" * 75)
        print(f" {BgColor.CYAN}[OBSERVABILIDAD Y TRAZABILIDAD - SQLITE]{BgColor.OFF} {OBSERVABILITY_DB_PATH}")
        print("=" * 75)
        estado_ls = verificar_estado_langsmith(enviar_prueba=False)
        print(f" Versión: {reporte['version_sistema']} | Entorno: {OBSERVABILITY_ENV} | Modo trazas: {estado_ls['modo']}")
        print(f" Proyecto LangSmith: {estado_ls.get('proyecto')} | Estado: {estado_ls.get('mensaje')}")
        print(f" Generado: {reporte['generado_en']}")

        ind = reporte.get("indicadores") or {}
        prec_auto_txt = (ind.get("precision_automatica") or {}).get("texto", "no disponible")
        cob_auto_txt = (ind.get("cobertura_automatica") or {}).get("texto", "no disponible")
        cons_txt = (ind.get("consistencia") or {}).get("texto", "no disponible")
        hitl_txt = (ind.get("intervencion_humana") or {}).get("texto", "no disponible")
        err_txt = (ind.get("frecuencia_errores") or {}).get("texto", "no disponible")

        print("-" * 75)
        print(f" {Color.CYAN}[1] PRECISIÓN, COBERTURA Y CONSISTENCIA (IE1){Color.OFF}")
        print(f"   • Precisión automática:      {prec_auto_txt}")
        print(f"   • Cobertura automática:      {cob_auto_txt}")
        print(f"   • Intervención humana:       {hitl_txt}")
        print(f"   • Consistencia casos:        {cons_txt} | Integridad trazas: {cons['tasa_integridad_trazas'] if cons['tasa_integridad_trazas'] is not None else 0.0:.1%}")

        print("-" * 75)
        print(f" {Color.CYAN}[2] LATENCIA Y CUELLOS DE BOTELLA (IE2 / IE3){Color.OFF}")
        ej_lat = lat["ejecuciones"]
        esp_lat = lat.get("espera_humana") or {}
        lat_txt = (ind.get("latencia") or {}).get("texto", "no disponible")
        print(f"   • Procesamiento agente:      {lat_txt}")
        print(f"   • Espera humana (separada):  {esp_lat.get('eventos_espera', 0)} respuestas | Total: {esp_lat.get('total_espera_ms', 0.0):.1f} ms")
        if lat["cuellos_de_botella"]:
            top_b = lat["cuellos_de_botella"][0]
            print(f"   • Principal cuello botella:  '{top_b['etapa']}' (acumulado: {top_b['tiempo_acumulado_ms']:.1f} ms, p95: {top_b['p95_ms']:.1f} ms)")

        print("-" * 75)
        print(f" {Color.CYAN}[3] ERRORES, RECURSOS Y PRIVACIDAD (IE2 / IE3 / IE8){Color.OFF}")
        print(f"   • Frecuencia de errores:     {err_txt}")
        rec_txt = (ind.get("recursos") or {}).get("texto", "no disponible")
        print(f"   • Recursos:                  {rec_txt}")
        print(f"   • Datos sensibles filtrados: {priv['datos_sensibles_filtrados']} (PII/credenciales protegidas)")

        ultimas = listar_ejecuciones(limit=1)
        if ultimas:
            run_id = ultimas[0]["run_id"]
            traza = reconstruir_ejecucion(run_id)
            integ = traza["integridad_traza"]
            print("-" * 75)
            print(f" {Color.CYAN}[4] RECONSTRUCCIÓN ÚLTIMA EJECUCIÓN: {run_id}{Color.OFF}")
            print(f"   • Thread: {ultimas[0]['thread_id']} | Estado: {ultimas[0]['estado_final']} | Secuencia íntegra: {integ['secuencia_estricta']}")
            for ev in traza["eventos"][:12]:
                lid_txt = f"L{ev['linea_id']}" if ev.get("linea_id") is not None else "CAB"
                mod_txt = f" [{ev['modelo']}]" if ev.get("modelo") else ""
                print(f"     #{ev['secuencia']:02d} [{lid_txt}] {ev['etapa']:<24} | {ev['resultado']:<16} | {ev['duracion_ms']:>7.2f} ms{mod_txt}")
            if len(traza["eventos"]) > 12:
                print(f"     ... y {len(traza['eventos']) - 12} evento(s) adicional(es).")
        print("=" * 75 + "\n")
        if estado_ls.get("habilitado") and sys.stdin and sys.stdin.isatty():
            enviar_ping = input("¿Enviar traza de verificación en vivo a LangSmith ahora? (s/N): ").strip().lower()
            if enviar_ping in ("s", "si", "sí", "y", "yes"):
                res_ping = verificar_estado_langsmith(enviar_prueba=True)
                if res_ping.get("conectado"):
                    confirm_txt = "lectura confirmada" if res_ping.get("confirmada_lectura") else "encolada vía flush"
                    print(f" ✅ Traza de prueba enviada ({confirm_txt}) | run_id_prueba: {res_ping.get('run_id_prueba')}")
                    if res_ping.get("url_traza"):
                        print(f" 🔗 URL LangSmith: {res_ping['url_traza']}")
                else:
                    print(f" ⚠️ {res_ping.get('mensaje')}")
    except Exception as e:
        print(f"\n❌ Error al consultar observabilidad: {e}")


def menu_principal():
    """Despliega el menú interactivo reutilizando una única instancia compilada del grafo con SQLite."""
    try:
        aplicar_politica_retencion()
    except Exception:
        pass
    grafo = obtener_grafo_agente()
    ultima_factura_procesada: Optional[Path] = None

    while True:
        imprimir_banner()
        sesiones_pendientes = listar_sesiones_pendientes()
        aviso_pendientes = (
            f"{len(sesiones_pendientes)} sesión(es) pausada(s) en SQLite"
            if sesiones_pendientes
            else "Sin facturas pausadas"
        )
        etiqueta_dup = (
            f"Re-procesar última factura: '{ultima_factura_procesada.name}'"
            if ultima_factura_procesada
            else "Re-procesar misma factura"
        )

        print("Selecciona una opción:")
        print("  1. Procesar una factura nueva (Ejecutar Agente LangGraph)")
        print(f"  2. Reanudar factura pendiente ({aviso_pendientes})")
        print(f"  3. Probar control de duplicados ({etiqueta_dup})")
        print("  4. Visualizar inventario en Firestore")
        print("  5. Consultar historial de auditoría (Memoria de largo plazo)")
        print("  6. Sembrar / Indexar catálogo inicial con Embeddings en Firestore")
        print("  7. Consultar métricas y trazabilidad de observabilidad (SQLite)")
        print("  8. Salir")
        print("-" * 75)

        opcion = input("Ingresa tu opción (1-8): ").strip()

        if opcion == "1":
            facturas = listar_facturas_disponibles()
            if not facturas:
                print(f"\n⚠️ No se encontraron facturas en '{DATA_DIR}'. Agrega una imagen en formato .png o .jpg.")
                input("\nPresiona Enter para continuar...")
                continue

            print("\nFacturas disponibles en /data:")
            for idx, f in enumerate(facturas, start=1):
                print(f"  [{idx}] {f}")

            seleccion = input(f"\nSelecciona una factura (1-{len(facturas)}) o presiona Enter para usar '{facturas[0]}': ").strip()

            if seleccion.isdigit() and 1 <= int(seleccion) <= len(facturas):
                ruta_seleccionada = DATA_DIR / facturas[int(seleccion) - 1]
            else:
                ruta_seleccionada = DATA_DIR / facturas[0]

            ultima_factura_procesada = ruta_seleccionada
            ejecutar_agente_factura(ruta_seleccionada, grafo=grafo)
            input("\nPresiona Enter para volver al menú...")

        elif opcion == "2":
            ruta_reanudada = reanudar_factura_pendiente(grafo=grafo)
            if ruta_reanudada and ruta_reanudada.exists():
                ultima_factura_procesada = ruta_reanudada
            input("\nPresiona Enter para volver al menú...")

        elif opcion == "3":
            facturas = listar_facturas_disponibles()
            if not facturas:
                print(f"\n⚠️ No hay facturas en '{DATA_DIR}'.")
            elif ultima_factura_procesada and ultima_factura_procesada.exists():
                print(f"\nRe-procesando última factura procesada ('{ultima_factura_procesada.name}') para demostrar el bloqueo adaptativo ante duplicados...")
                ejecutar_agente_factura(ultima_factura_procesada, grafo=grafo, escenario="control_duplicados")
            else:
                print("\nNo se ha procesado ninguna factura en esta sesión aún. Selecciona cuál deseas probar:")
                for idx, f in enumerate(facturas, start=1):
                    print(f"  [{idx}] {f}")
                seleccion = input(f"\nSelecciona una factura (1-{len(facturas)}) o presiona Enter para usar '{facturas[0]}': ").strip()
                if seleccion.isdigit() and 1 <= int(seleccion) <= len(facturas):
                    ruta_seleccionada = DATA_DIR / facturas[int(seleccion) - 1]
                else:
                    ruta_seleccionada = DATA_DIR / facturas[0]

                ultima_factura_procesada = ruta_seleccionada
                print(f"\nRe-procesando '{ruta_seleccionada.name}' para demostrar el bloqueo adaptativo ante duplicados...")
                ejecutar_agente_factura(ruta_seleccionada, grafo=grafo, escenario="control_duplicados")

            input("\nPresiona Enter para volver al menú...")

        elif opcion == "4":
            ver_catalogo_firestore()
            input("Presiona Enter para volver al menú...")

        elif opcion == "5":
            ver_historial_auditoria()
            input("Presiona Enter para volver al menú...")

        elif opcion == "6":
            try:
                sembrar_catalogo_inicial()
            except Exception as e:
                print(f"\n❌ Error al sembrar catálogo: {e}")
            input("Presiona Enter para volver al menú...")

        elif opcion == "7":
            ver_panel_observabilidad()
            input("Presiona Enter para volver al menú...")

        elif opcion == "8":
            print("\n¡Gracias por utilizar el Agente de Facturas para Botillería! Hasta luego.\n")
            break
        else:
            print("\nOpción no válida. Intenta de nuevo.")
            input("Presiona Enter para continuar...")


if __name__ == "__main__":
    menu_principal()
