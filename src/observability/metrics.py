"""
Cálculo de Métricas de Observabilidad y Desempeño (IE1, IE2, IE3, IE8).

Calcula indicadores agregados sobre `data/observability.sqlite`:
- Precisión (global, autónoma, asistida por HITL y por escenario de variabilidad).
- Consistencia (estabilidad de SKU y confianza ante glosas repetidas + integridad de trazas).
- Errores y resiliencia (tasa por etapa/tipo de error y recuperación tras reintentos).
- Latencia (promedio, p50, p95, p99 por ejecución, etapa y modelo + cuellos de botella).
- Recursos (consumo de tokens entrada/salida/total y memoria RSS/delta en MiB).
- Privacidad (conteo auditable de datos sensibles filtrados).
"""
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import SYSTEM_VERSION
from src.observability.storage import (
    listar_ejecuciones,
    listar_evaluaciones,
    listar_eventos,
    reconstruir_ejecucion,
)


def _percentil(valores: List[float], p: float) -> float:
    """Calcula el percentil `p` (0-100) usando interpolación lineal."""
    if not valores:
        return 0.0
    ordenados = sorted(valores)
    if len(ordenados) == 1:
        return round(float(ordenados[0]), 3)
    k = (len(ordenados) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(float(ordenados[int(k)]), 3)
    d0 = ordenados[f] * (c - k)
    d1 = ordenados[c] * (k - f)
    return round(float(d0 + d1), 3)


def _normalizar_glosa_metrica(texto: Optional[str]) -> str:
    if not texto:
        return ""
    return " ".join(str(texto).upper().split())


def _normalizar_sku_eval(valor: Any) -> Optional[str]:
    if valor is None:
        return None
    texto = str(valor).strip()
    if not texto or texto.lower() in ("none", "null", "n/a", "ninguno", "-"):
        return None
    return texto


def diagnosticar_origen_fallo_homologacion(
    sku_esperado: Optional[str],
    sku_predicho: Optional[str],
    skus_candidatos: Optional[List[str]],
    es_correcto: Optional[bool] = None,
) -> str:
    """
    Distingue si un resultado incorrecto ocurrió porque el producto no fue recuperado
    (`FALLO_RECUPERACION`) o porque el modelo eligió mal entre candidatos disponibles
    (`FALLO_SELECCION_MODELO`), además de falsos positivos y decisiones de revisión erróneas.
    """
    sku_esp = _normalizar_sku_eval(sku_esperado)
    sku_pred = _normalizar_sku_eval(sku_predicho)

    if es_correcto is True or (es_correcto is None and sku_esp == sku_pred):
        return "ACIERTO"

    if sku_esp is None and sku_pred is not None:
        return "FALSO_POSITIVO_SELECCION"

    cands_set = {
        c_norm
        for c_norm in (_normalizar_sku_eval(c) for c in (skus_candidatos or []))
        if c_norm is not None
    }
    if sku_esp is not None:
        if sku_esp not in cands_set:
            return "FALLO_RECUPERACION"
        if sku_pred != sku_esp:
            return "FALLO_SELECCION_MODELO"

    return "DECISION_REVISION_INCORRECTA"


_RESULTADOS_EVENTO_ERROR = {
    "ERROR",
    "ESCRITURA_FALLIDA",
    "ERROR_INTERPRETACION",
    "ERROR_VALIDACION",
    "ERROR_EXTRACCION",
}


def _es_evento_error(ev: Dict[str, Any]) -> bool:
    resultado = str(ev.get("resultado") or "")
    if resultado == "MOVIMIENTO_YA_APLICADO":
        return False
    return resultado in _RESULTADOS_EVENTO_ERROR or ev.get("tipo_error") is not None


def calcular_metricas_precision(
    db_path: Optional[Path] = None,
    escenario: Optional[str] = None,
    version_sistema: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Calcula métricas de precisión (IE1), cobertura automática, escalamiento HITL y
    atribución de fallos (`FALLO_RECUPERACION` vs `FALLO_SELECCION_MODELO`).
    """
    evaluaciones = listar_evaluaciones(
        escenario=escenario,
        version_sistema=version_sistema,
        db_path=db_path,
    )
    total = len(evaluaciones)
    aciertos = sum(1 for e in evaluaciones if e.get("es_correcto"))
    desaciertos = total - aciertos

    autonomas = [e for e in evaluaciones if not e.get("requirio_hitl")]
    con_hitl = [e for e in evaluaciones if e.get("requirio_hitl")]

    aciertos_auto = sum(1 for e in autonomas if e.get("es_correcto"))
    aciertos_hitl = sum(1 for e in con_hitl if e.get("es_correcto"))

    confs_ok = [
        float(e["confianza_heuristica"])
        for e in evaluaciones
        if e.get("es_correcto") and e.get("confianza_heuristica") is not None
    ]
    confs_err = [
        float(e["confianza_heuristica"])
        for e in evaluaciones
        if not e.get("es_correcto") and e.get("confianza_heuristica") is not None
    ]

    por_escenario: Dict[str, Dict[str, Any]] = {}
    atribucion = {
        "fallo_recuperacion": 0,
        "fallo_seleccion_modelo": 0,
        "falso_positivo_seleccion": 0,
        "decision_revision_incorrecta": 0,
        "total_fallos": 0,
    }
    for e in evaluaciones:
        esc = str(e.get("escenario") or "produccion")
        bucket = por_escenario.setdefault(esc, {"total": 0, "aciertos": 0, "precision": 0.0})
        bucket["total"] += 1
        if e.get("es_correcto"):
            bucket["aciertos"] += 1
        else:
            det = e.get("detalle") if isinstance(e.get("detalle"), dict) else {}
            origen = det.get("origen_fallo")
            if not origen:
                origen = diagnosticar_origen_fallo_homologacion(
                    sku_esperado=e.get("sku_esperado"),
                    sku_predicho=e.get("sku_predicho"),
                    skus_candidatos=det.get("skus_candidatos") or [],
                    es_correcto=False,
                )
            atribucion["total_fallos"] += 1
            clave_atrib = str(origen).lower()
            if clave_atrib in atribucion:
                atribucion[clave_atrib] += 1
            else:
                atribucion["decision_revision_incorrecta"] += 1

    for bucket in por_escenario.values():
        bucket["precision"] = round(bucket["aciertos"] / bucket["total"], 4) if bucket["total"] else 0.0

    # Tasas operativas de autonomía vs HITL en eventos reales (soporta 'planificar_item' y 'planificacion_item')
    eventos_plan = (
        listar_eventos(etapa="planificar_item", version_sistema=version_sistema, db_path=db_path)
        + listar_eventos(etapa="planificacion_item", version_sistema=version_sistema, db_path=db_path)
    )
    total_items_plan = len(eventos_plan)
    items_hitl = sum(
        1 for ev in eventos_plan
        if str(ev.get("resultado")) in ("PAUSADO_HITL", "REQUIERE_HITL", "HITL", "ESPERANDO_INTERVENCION")
        or (isinstance(ev.get("detalle"), dict) and ev["detalle"].get("ruta_grafo") == "intervencion_humana")
    )
    items_auto = total_items_plan - items_hitl

    return {
        "total_evaluaciones": total,
        "aciertos": aciertos,
        "desaciertos": desaciertos,
        "precision_global": round(aciertos / total, 4) if total else None,
        "precision_autonoma": round(aciertos_auto / len(autonomas), 4) if autonomas else None,
        "aciertos_automaticos": aciertos_auto,
        "total_propuestas_automaticas": len(autonomas),
        "cobertura_automatica": round(len(autonomas) / total, 4) if total else None,
        "tasa_intervencion_humana": round(len(con_hitl) / total, 4) if total else None,
        "total_intervenciones_evaluadas": len(con_hitl),
        "precision_con_hitl": round(aciertos_hitl / len(con_hitl), 4) if con_hitl else None,
        "confianza_promedio_aciertos": round(sum(confs_ok) / len(confs_ok), 4) if confs_ok else None,
        "confianza_promedio_errores": round(sum(confs_err) / len(confs_err), 4) if confs_err else None,
        "desglose_por_escenario": por_escenario,
        "atribucion_fallos": atribucion,
        "operacion_autonoma": {
            "items_evaluados": total_items_plan,
            "auto_homologados": items_auto,
            "escalados_hitl": items_hitl,
            "tasa_autonomia": round(items_auto / total_items_plan, 4) if total_items_plan else None,
            "tasa_escalamiento_hitl": round(items_hitl / total_items_plan, 4) if total_items_plan else None,
        },
    }


def calcular_metricas_consistencia(
    db_path: Optional[Path] = None,
    version_sistema: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Mide consistencia entre repeticiones del mismo caso o glosa e integridad estructural
    de las trazas reconstruidas (IE1, IE3).
    """
    grupos: Dict[str, List[Dict[str, Any]]] = {}

    evaluaciones = listar_evaluaciones(version_sistema=version_sistema, db_path=db_path)
    for ev in evaluaciones:
        det = ev.get("detalle") if isinstance(ev.get("detalle"), dict) else {}
        case_id = det.get("case_id")
        if case_id:
            clave = f"{case_id}::L{ev.get('linea_id') or 0}"
            valor_decision = f"{ev.get('sku_predicho') or 'NONE'}::{'HITL' if ev.get('requirio_hitl') else 'AUTO'}"
        else:
            glosa = _normalizar_glosa_metrica(ev.get("glosa_evaluada"))
            if not glosa:
                continue
            clave = glosa
            valor_decision = str(ev.get("sku_predicho") or "NONE")

        grupos.setdefault(clave, []).append({
            "sku": valor_decision,
            "confianza": ev.get("confianza_heuristica"),
        })

    # Si no hubo suficientes evaluaciones repetidas, complementar con eventos de razonar_homologacion
    if not any(len(v) >= 2 for v in grupos.values()):
        eventos_raz = listar_eventos(etapa="razonar_homologacion", version_sistema=version_sistema, db_path=db_path)
        for ev in eventos_raz:
            det = ev.get("detalle") or {}
            if not isinstance(det, dict):
                continue
            glosa = _normalizar_glosa_metrica(det.get("glosa_normalizada") or det.get("glosa"))
            if glosa:
                grupos.setdefault(glosa, []).append({
                    "sku": det.get("sku_seleccionado") or "NONE",
                    "confianza": det.get("confianza"),
                })

    grupos_repetidos = {g: obs for g, obs in grupos.items() if len(obs) >= 2}
    acuerdos: List[float] = []
    desviaciones_conf: List[float] = []
    total_obs_rep = 0
    obs_coincidentes = 0

    for obs in grupos_repetidos.values():
        total_obs_rep += len(obs)
        conteo_skus: Dict[str, int] = {}
        for item in obs:
            sku_k = str(item.get("sku") or "NONE")
            conteo_skus[sku_k] = conteo_skus.get(sku_k, 0) + 1
        max_frec = max(conteo_skus.values())
        obs_coincidentes += max_frec
        acuerdos.append(max_frec / len(obs))

        confs = [float(item["confianza"]) for item in obs if item.get("confianza") is not None]
        if len(confs) >= 2:
            desviaciones_conf.append(statistics.pstdev(confs))

    # Integridad estructural de ejecuciones reconstruidas
    ejecuciones = listar_ejecuciones(limit=500, version_sistema=version_sistema, db_path=db_path)
    integras = 0
    for ej in ejecuciones:
        rec = reconstruir_ejecucion(ej["run_id"], db_path=db_path)
        integ = rec.get("integridad_traza") or {}
        if integ.get("secuencia_estricta") and integ.get("run_id_consistente"):
            integras += 1

    return {
        "grupos_evaluados": len(grupos_repetidos),
        "total_observaciones_repetidas": total_obs_rep,
        "observaciones_coincidentes": obs_coincidentes,
        "indice_consistencia_sku": round(sum(acuerdos) / len(acuerdos), 4) if acuerdos else None,
        "desviacion_estandar_confianza_media": (
            round(sum(desviaciones_conf) / len(desviaciones_conf), 4)
            if desviaciones_conf
            else None
        ),
        "ejecuciones_auditadas": len(ejecuciones),
        "tasa_integridad_trazas": round(integras / len(ejecuciones), 4) if ejecuciones else None,
    }


def calcular_metricas_errores(
    db_path: Optional[Path] = None,
    version_sistema: Optional[str] = None,
) -> Dict[str, Any]:
    """Calcula frecuencia, distribución por tipo/etapa y tasas de recuperación tras reintentos."""
    eventos = listar_eventos(version_sistema=version_sistema, db_path=db_path)
    ejecuciones = listar_ejecuciones(limit=1000, version_sistema=version_sistema, db_path=db_path)

    total_ev = len(eventos)
    eventos_err = [ev for ev in eventos if _es_evento_error(ev)]
    n_err = len(eventos_err)

    por_tipo: Dict[str, Dict[str, Any]] = {}
    for ev in eventos_err:
        t_err = str(ev.get("tipo_error") or ev.get("resultado") or "ERROR_DESCONOCIDO")
        bucket = por_tipo.setdefault(t_err, {"conteo": 0, "porcentaje": 0.0})
        bucket["conteo"] += 1
    for bucket in por_tipo.values():
        bucket["porcentaje"] = round((bucket["conteo"] / n_err) * 100.0, 2) if n_err else 0.0

    por_etapa: Dict[str, Dict[str, Any]] = {}
    for ev in eventos:
        et = str(ev.get("etapa") or "desconocida")
        b = por_etapa.setdefault(et, {"total_eventos": 0, "errores": 0, "tasa_error": 0.0})
        b["total_eventos"] += 1
        if _es_evento_error(ev):
            b["errores"] += 1
    for b in por_etapa.values():
        tot_et = b["total_eventos"]
        tasa_et = round(b["errores"] / tot_et, 4) if tot_et else None
        b["tasa_error"] = tasa_et if tasa_et is not None else 0.0
        b["numerador"] = b["errores"]
        b["denominador"] = tot_et
        b["texto"] = f"{tasa_et:.2%} ({b['errores']}/{tot_et})" if tot_et else "no disponible"

    reintentados = [ev for ev in eventos if int(ev.get("numero_intento") or 1) > 1]
    max_intento = max((int(ev.get("numero_intento") or 1) for ev in eventos), default=0)
    recuperados = sum(1 for ev in reintentados if not _es_evento_error(ev))

    estados_fallidos_ej = {"ERROR", "ERROR_EXTRACCION", "COMPLETADO_CON_ERRORES"}
    ej_fallidas = sum(1 for ej in ejecuciones if ej.get("estado_final") in estados_fallidos_ej)

    return {
        "total_eventos": total_ev,
        "eventos_con_error": n_err,
        "tasa_error_eventos": round(n_err / total_ev, 4) if total_ev else None,
        "total_ejecuciones": len(ejecuciones),
        "ejecuciones_con_error": ej_fallidas,
        "tasa_fallo_ejecuciones": round(ej_fallidas / len(ejecuciones), 4) if ejecuciones else None,
        "frecuencia_por_tipo_error": por_tipo,
        "errores_por_etapa": por_etapa,
        "reintentos": {
            "eventos_reintentados": len(reintentados),
            "max_intentos_observado": max_intento,
            "recuperados_tras_reintento": recuperados,
        },
    }


_ETAPAS_ESCRITURA = (
    "tool_actualizar_stock",
    "tool_registrar_producto",
    "tool_guardar_equivalencia",
    "tool_registrar_auditoria",
)


def calcular_metricas_escrituras(
    db_path: Optional[Path] = None,
    version_sistema: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resume los eventos de herramientas de escritura diferenciando:
    MOVIMIENTO_APLICADO, MOVIMIENTO_YA_APLICADO, ESCRITURA_FALLIDA y REINTENTO_EXITOSO.
    Garantiza que los movimientos ya aplicados sumen 0 unidades al inventario.
    """
    eventos = listar_eventos(version_sistema=version_sistema, db_path=db_path)
    evs_escritura = [ev for ev in eventos if ev.get("etapa") in _ETAPAS_ESCRITURA]

    aplicados = 0
    ya_aplicados = 0
    fallidos = 0
    reintentos_exitosos = 0
    unidades_ingresadas = 0
    por_etapa: Dict[str, Dict[str, int]] = {}

    for ev in evs_escritura:
        et = str(ev.get("etapa"))
        res = str(ev.get("resultado") or "")
        det = ev.get("detalle") if isinstance(ev.get("detalle"), dict) else {}
        bucket = por_etapa.setdefault(
            et,
            {"aplicados": 0, "ya_aplicados": 0, "fallidos": 0, "reintentos_exitosos": 0},
        )
        if res == "MOVIMIENTO_YA_APLICADO":
            ya_aplicados += 1
            bucket["ya_aplicados"] += 1
        elif res == "REINTENTO_EXITOSO":
            reintentos_exitosos += 1
            bucket["reintentos_exitosos"] += 1
            unidades_ingresadas += int(det.get("incremento_inventario") or 0)
        elif res in ("ESCRITURA_FALLIDA", "ERROR") or ev.get("tipo_error") is not None:
            fallidos += 1
            bucket["fallidos"] += 1
        else:
            aplicados += 1
            bucket["aplicados"] += 1
            unidades_ingresadas += int(det.get("incremento_inventario") or 0)

    return {
        "total_operaciones_escritura": len(evs_escritura),
        "movimientos_aplicados": aplicados,
        "movimientos_ya_aplicados": ya_aplicados,
        "escrituras_fallidas": fallidos,
        "reintentos_exitosos": reintentos_exitosos,
        "unidades_inventario_ingresadas": unidades_ingresadas,
        "por_herramienta": por_etapa,
    }


def calcular_metricas_latencia(
    db_path: Optional[Path] = None,
    version_sistema: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Calcula métricas estadísticas de latencia (promedio, p50, p95, p99) por ejecución,
    etapa y modelo, identificando los principales cuellos de botella (IE2, IE3).
    """
    ejecuciones = listar_ejecuciones(limit=1000, version_sistema=version_sistema, db_path=db_path)
    eventos = listar_eventos(version_sistema=version_sistema, db_path=db_path)

    dur_ej = [
        float(ej["duracion_total_ms"])
        for ej in ejecuciones
        if ej.get("duracion_total_ms") is not None
    ]
    resumen_ej = {
        "conteo": len(dur_ej),
        "promedio_ms": round(sum(dur_ej) / len(dur_ej), 3) if dur_ej else 0.0,
        "p50_ms": _percentil(dur_ej, 50),
        "p95_ms": _percentil(dur_ej, 95),
        "p99_ms": _percentil(dur_ej, 99),
        "min_ms": round(min(dur_ej), 3) if dur_ej else 0.0,
        "max_ms": round(max(dur_ej), 3) if dur_ej else 0.0,
    }

    # Calcular tiempo base total sobre etapas de primer nivel excluyendo espera humana
    eventos_computo = [ev for ev in eventos if not ev.get("es_espera_humana")]
    eventos_espera = [ev for ev in eventos if ev.get("es_espera_humana")]

    tiempo_total_raiz = sum(
        float(ev.get("duracion_ms") or 0.0)
        for ev in eventos_computo
        if ev.get("parent_event_id") is None
    )

    agrupado_etapa: Dict[str, List[float]] = {}
    es_raiz_etapa: Dict[str, bool] = {}
    agrupado_modelo: Dict[str, List[float]] = {}

    for ev in eventos_computo:
        et = str(ev.get("etapa") or "desconocida")
        dur = float(ev.get("duracion_ms") or 0.0)
        agrupado_etapa.setdefault(et, []).append(dur)
        if ev.get("parent_event_id") is None:
            es_raiz_etapa[et] = True

        mod = ev.get("modelo")
        if mod:
            agrupado_modelo.setdefault(str(mod), []).append(dur)

    esperas_ms = [float(ev.get("espera_humana_ms") or 0.0) for ev in eventos_espera]
    resumen_espera = {
        "eventos_espera": len(esperas_ms),
        "total_espera_ms": round(sum(esperas_ms), 3),
        "promedio_espera_ms": round(sum(esperas_ms) / len(esperas_ms), 3) if esperas_ms else 0.0,
    }

    por_etapa: Dict[str, Dict[str, Any]] = {}
    for et, durs in agrupado_etapa.items():
        acum = round(sum(durs), 3)
        pct = round((acum / tiempo_total_raiz) * 100.0, 2) if (tiempo_total_raiz > 0 and es_raiz_etapa.get(et)) else None
        por_etapa[et] = {
            "conteo": len(durs),
            "promedio_ms": round(acum / len(durs), 3),
            "p50_ms": _percentil(durs, 50),
            "p95_ms": _percentil(durs, 95),
            "max_ms": round(max(durs), 3),
            "tiempo_acumulado_ms": acum,
            "porcentaje_tiempo_raiz": pct,
        }

    por_modelo: Dict[str, Dict[str, Any]] = {}
    for mod, durs in agrupado_modelo.items():
        acum = round(sum(durs), 3)
        por_modelo[mod] = {
            "llamadas": len(durs),
            "promedio_ms": round(acum / len(durs), 3),
            "p95_ms": _percentil(durs, 95),
            "tiempo_acumulado_ms": acum,
        }

    etapas_ordenadas = sorted(
        (
            {
                "etapa": et,
                "tiempo_acumulado_ms": info["tiempo_acumulado_ms"],
                "promedio_ms": info["promedio_ms"],
                "p95_ms": info["p95_ms"],
                "porcentaje_tiempo_raiz": info["porcentaje_tiempo_raiz"],
            }
            for et, info in por_etapa.items()
        ),
        key=lambda x: (x["tiempo_acumulado_ms"], x["p95_ms"]),
        reverse=True,
    )

    return {
        "ejecuciones": resumen_ej,
        "por_etapa": por_etapa,
        "por_modelo": por_modelo,
        "cuellos_de_botella": etapas_ordenadas[:3],
        "espera_humana": resumen_espera,
    }


def calcular_metricas_recursos(
    db_path: Optional[Path] = None,
    version_sistema: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Calcula uso de recursos computacionales y de IA (IE2):
    tokens de entrada/salida/total, llamadas a modelos y memoria RSS/delta en MiB.
    """
    eventos = listar_eventos(version_sistema=version_sistema, db_path=db_path)
    ejecuciones = listar_ejecuciones(limit=1000, version_sistema=version_sistema, db_path=db_path)

    # Identificar eventos padre que tienen hijos con tokens para evitar doble conteo
    padres_con_hijos_tokens = {
        str(ev["parent_event_id"])
        for ev in eventos
        if ev.get("parent_event_id") and ev.get("tokens_total") is not None
    }

    tok_in_total = 0
    tok_out_total = 0
    tok_total = 0
    eventos_con_tokens = 0
    tokens_por_modelo: Dict[str, Dict[str, int]] = {}
    llamadas_modelos = 0
    memorias_rss: List[float] = []
    mayor_delta = None
    etapa_mayor_delta = None

    for ev in eventos:
        if ev.get("modelo"):
            llamadas_modelos += 1

        ev_id = str(ev.get("event_id"))
        if ev.get("tokens_total") is not None and ev_id not in padres_con_hijos_tokens:
            eventos_con_tokens += 1
            ti = int(ev.get("tokens_entrada") or 0)
            to = int(ev.get("tokens_salida") or 0)
            tt = int(ev.get("tokens_total") or (ti + to))
            tok_in_total += ti
            tok_out_total += to
            tok_total += tt

            mod = str(ev.get("modelo") or "desconocido")
            bm = tokens_por_modelo.setdefault(mod, {"entrada": 0, "salida": 0, "total": 0, "llamadas": 0})
            bm["entrada"] += ti
            bm["salida"] += to
            bm["total"] += tt
            bm["llamadas"] += 1

        if ev.get("memoria_rss_mb") is not None:
            memorias_rss.append(float(ev["memoria_rss_mb"]))

        delta = ev.get("memoria_delta_mb")
        if delta is not None:
            delta_f = float(delta)
            if mayor_delta is None or delta_f > mayor_delta:
                mayor_delta = delta_f
                etapa_mayor_delta = ev.get("etapa")

    n_ej = len(ejecuciones)
    return {
        "tokens": {
            "tokens_entrada": tok_in_total,
            "tokens_salida": tok_out_total,
            "tokens_total": tok_total,
            "eventos_con_tokens": eventos_con_tokens,
            "promedio_por_ejecucion": round(tok_total / n_ej, 2) if n_ej else None,
            "por_modelo": tokens_por_modelo,
        },
        "memoria_mb": {
            "muestras_memoria": len(memorias_rss),
            "rss_promedio_mb": round(sum(memorias_rss) / len(memorias_rss), 3) if memorias_rss else None,
            "rss_pico_mb": round(max(memorias_rss), 3) if memorias_rss else None,
            "mayor_delta_mb": round(mayor_delta, 3) if mayor_delta is not None else None,
            "etapa_mayor_delta": etapa_mayor_delta,
        },
        "llamadas_modelos_ia": llamadas_modelos,
        "total_eventos": len(eventos),
    }


def calcular_metricas_privacidad(
    db_path: Optional[Path] = None,
    version_sistema: Optional[str] = None,
) -> Dict[str, Any]:
    """Resume los datos sensibles filtrados antes de guardar o trazar (IE8)."""
    eventos = listar_eventos(version_sistema=version_sistema, db_path=db_path)
    ejecuciones = listar_ejecuciones(limit=1000, version_sistema=version_sistema, db_path=db_path)
    total_filtrados_ev = sum(int(ev.get("datos_sensibles_filtrados") or 0) for ev in eventos)
    total_filtrados_ej = sum(int(ej.get("datos_sensibles_filtrados") or 0) for ej in ejecuciones)
    return {
        "eventos_auditados": len(eventos),
        "ejecuciones_auditadas": len(ejecuciones),
        "datos_sensibles_filtrados": max(total_filtrados_ev, total_filtrados_ej),
    }


def calcular_tabla_metricas(
    db_path: Optional[Path] = None,
    version_sistema: Optional[str] = None,
    escenario: Optional[str] = None,
    precision: Optional[Dict[str, Any]] = None,
    consistencia: Optional[Dict[str, Any]] = None,
    errores: Optional[Dict[str, Any]] = None,
    latencia: Optional[Dict[str, Any]] = None,
    recursos: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Construye la tabla estandarizada de los 7 indicadores de evaluación solicitados:
    1. precision_automatica (SKU correctos / propuestas automáticas evaluadas)
    2. cobertura_automatica (líneas resueltas automáticamente / líneas evaluadas)
    3. consistencia (acuerdo entre repeticiones del mismo caso)
    4. frecuencia_errores (fallos respecto de los intentos de cada etapa)
    5. latencia (duración por etapa y procesamiento total)
    6. recursos (tokens reportados, número de llamadas y memoria del proceso)
    7. intervencion_humana (líneas que requieren revisión / total)

    Expone explícitamente los denominadores y devuelve `'no disponible'` cuando faltan datos.
    """
    prec = precision if precision is not None else calcular_metricas_precision(
        db_path=db_path, escenario=escenario, version_sistema=version_sistema
    )
    cons = consistencia if consistencia is not None else calcular_metricas_consistencia(
        db_path=db_path, version_sistema=version_sistema
    )
    err = errores if errores is not None else calcular_metricas_errores(
        db_path=db_path, version_sistema=version_sistema
    )
    lat = latencia if latencia is not None else calcular_metricas_latencia(
        db_path=db_path, version_sistema=version_sistema
    )
    rec = recursos if recursos is not None else calcular_metricas_recursos(
        db_path=db_path, version_sistema=version_sistema
    )

    den_auto = int(prec.get("total_propuestas_automaticas") or 0)
    num_auto = int(prec.get("aciertos_automaticos") or 0)
    val_prec_auto = prec.get("precision_autonoma")
    ind_precision_auto = {
        "criterio": "SKU correctos entre propuestas automáticas evaluadas",
        "numerador": num_auto,
        "denominador": den_auto,
        "valor": val_prec_auto,
        "disponible": den_auto > 0,
        "texto": f"{val_prec_auto:.1%} ({num_auto}/{den_auto})" if den_auto > 0 and val_prec_auto is not None else "no disponible",
    }

    den_eval = int(prec.get("total_evaluaciones") or 0)
    val_cob = prec.get("cobertura_automatica")
    ind_cobertura_auto = {
        "criterio": "Líneas resueltas automáticamente entre líneas evaluadas",
        "numerador": den_auto,
        "denominador": den_eval,
        "valor": val_cob,
        "disponible": den_eval > 0,
        "texto": f"{val_cob:.1%} ({den_auto}/{den_eval})" if den_eval > 0 and val_cob is not None else "no disponible",
    }

    grupos_rep = int(cons.get("grupos_evaluados") or 0)
    obs_rep = int(cons.get("total_observaciones_repetidas") or 0)
    obs_coinc = int(cons.get("observaciones_coincidentes") or 0)
    val_cons = cons.get("indice_consistencia_sku")
    ind_consistencia = {
        "criterio": "Acuerdo entre repeticiones del mismo caso",
        "numerador": obs_coinc,
        "denominador": obs_rep,
        "grupos_repetidos": grupos_rep,
        "valor": val_cons,
        "disponible": grupos_rep > 0 and obs_rep > 0,
        "texto": (
            f"{val_cons:.1%} ({obs_coinc}/{obs_rep} obs en {grupos_rep} grupos)"
            if grupos_rep > 0 and obs_rep > 0 and val_cons is not None
            else "no disponible"
        ),
    }

    den_err = int(err.get("total_eventos") or 0)
    num_err = int(err.get("eventos_con_error") or 0)
    val_err = round(num_err / den_err, 4) if den_err > 0 else None
    ind_errores = {
        "criterio": "Fallos respecto de los intentos de cada etapa",
        "numerador": num_err,
        "denominador": den_err,
        "valor": val_err,
        "disponible": den_err > 0,
        "texto": f"{val_err:.2%} ({num_err}/{den_err})" if den_err > 0 and val_err is not None else "no disponible",
        "por_etapa": err.get("errores_por_etapa") or {},
    }

    ej_lat = lat.get("ejecuciones") or {}
    den_lat = int(ej_lat.get("conteo") or 0)
    por_etapa_lat = lat.get("por_etapa") or {}
    ind_latencia = {
        "criterio": "Duración por etapa y procesamiento total",
        "numerador": ej_lat.get("promedio_ms") if den_lat > 0 else None,
        "denominador": den_lat,
        "valor": ej_lat.get("promedio_ms") if den_lat > 0 else None,
        "p50_ms": ej_lat.get("p50_ms") if den_lat > 0 else None,
        "p95_ms": ej_lat.get("p95_ms") if den_lat > 0 else None,
        "etapas": {
            et: {
                "promedio_ms": info["promedio_ms"],
                "p95_ms": info["p95_ms"],
                "denominador": info["conteo"],
                "texto": f"{info['promedio_ms']:.1f} ms prom (n={info['conteo']})",
            }
            for et, info in por_etapa_lat.items()
        },
        "disponible": den_lat > 0,
        "texto": (
            f"{ej_lat['promedio_ms']:.1f} ms prom | p95={ej_lat['p95_ms']:.1f} ms (n={den_lat})"
            if den_lat > 0
            else "no disponible"
        ),
    }

    tok_info = rec.get("tokens") or {}
    mem_info = rec.get("memoria_mb") or {}
    ev_tok = int(tok_info.get("eventos_con_tokens") or 0)
    muestras_mem = int(mem_info.get("muestras_memoria") or 0)
    llamadas_ia = int(rec.get("llamadas_modelos_ia") or 0)
    total_ev_rec = int(rec.get("total_eventos") or 0)
    tokens_tot = int(tok_info.get("tokens_total") or 0)
    mem_pico = mem_info.get("rss_pico_mb")

    tok_txt = f"{tokens_tot} tokens ({ev_tok} llamadas con uso)" if ev_tok > 0 else "no disponible"
    mem_txt = f"{mem_pico:.2f} MiB pico (n={muestras_mem})" if muestras_mem > 0 and mem_pico is not None else "no disponible"
    rec_disponible = total_ev_rec > 0 and (ev_tok > 0 or llamadas_ia > 0 or muestras_mem > 0)
    ind_recursos = {
        "criterio": "Tokens reportados, número de llamadas y memoria del proceso",
        "tokens_total": tokens_tot if ev_tok > 0 else None,
        "eventos_con_tokens": ev_tok,
        "llamadas_modelos_ia": llamadas_ia,
        "memoria_rss_pico_mb": mem_pico if muestras_mem > 0 else None,
        "muestras_memoria": muestras_mem,
        "denominador_eventos": total_ev_rec,
        "disponible": rec_disponible,
        "texto": (
            f"tokens={tok_txt} | llamadas_ia={llamadas_ia}/{total_ev_rec} | mem={mem_txt}"
            if rec_disponible
            else "no disponible"
        ),
    }

    op_auto = prec.get("operacion_autonoma") or {}
    if den_eval > 0:
        num_hitl = int(prec.get("total_intervenciones_evaluadas") or 0)
        den_hitl = den_eval
        val_hitl = prec.get("tasa_intervencion_humana")
        fuente_hitl = "evaluaciones"
    elif int(op_auto.get("items_evaluados") or 0) > 0:
        num_hitl = int(op_auto.get("escalados_hitl") or 0)
        den_hitl = int(op_auto.get("items_evaluados") or 0)
        val_hitl = op_auto.get("tasa_escalamiento_hitl")
        fuente_hitl = "planificar_item"
    else:
        num_hitl = 0
        den_hitl = 0
        val_hitl = None
        fuente_hitl = "sin_datos"

    ind_hitl = {
        "criterio": "Líneas que requieren revisión respecto del total",
        "numerador": num_hitl,
        "denominador": den_hitl,
        "fuente": fuente_hitl,
        "valor": val_hitl,
        "disponible": den_hitl > 0,
        "texto": f"{val_hitl:.1%} ({num_hitl}/{den_hitl})" if den_hitl > 0 and val_hitl is not None else "no disponible",
    }

    return {
        "precision_automatica": ind_precision_auto,
        "cobertura_automatica": ind_cobertura_auto,
        "consistencia": ind_consistencia,
        "frecuencia_errores": ind_errores,
        "latencia": ind_latencia,
        "recursos": ind_recursos,
        "intervencion_humana": ind_hitl,
    }


def formatear_resumen_metricas(reporte: Dict[str, Any]) -> str:
    """Formatea un resumen legible con denominadores explícitos y 'no disponible' cuando faltan datos."""
    indicadores = reporte.get("indicadores") or calcular_tabla_metricas(
        precision=reporte.get("precision"),
        consistencia=reporte.get("consistencia"),
        errores=reporte.get("errores"),
        latencia=reporte.get("latencia"),
        recursos=reporte.get("recursos"),
    )
    etiquetas = [
        ("precision_automatica", "Precisión automática"),
        ("cobertura_automatica", "Cobertura automática"),
        ("consistencia", "Consistencia"),
        ("frecuencia_errores", "Frecuencia de errores"),
        ("latencia", "Latencia"),
        ("recursos", "Recursos"),
        ("intervencion_humana", "Intervención humana"),
    ]
    lineas = [f"Versión: {reporte.get('version_sistema', 'N/A')} | Generado: {reporte.get('generado_en', 'N/A')}"]
    for clave, nombre in etiquetas:
        item = indicadores.get(clave) or {}
        lineas.append(f"  - {nombre:<23}: {item.get('texto', 'no disponible')}")
    return "\n".join(lineas)


def generar_reporte_observabilidad(
    db_path: Optional[Path] = None,
    version_sistema: Optional[str] = None,
    escenario: Optional[str] = None,
) -> Dict[str, Any]:
    """Consolida el reporte completo de métricas de observabilidad y privacidad."""
    prec = calcular_metricas_precision(
        db_path=db_path, escenario=escenario, version_sistema=version_sistema
    )
    cons = calcular_metricas_consistencia(
        db_path=db_path, version_sistema=version_sistema
    )
    err = calcular_metricas_errores(
        db_path=db_path, version_sistema=version_sistema
    )
    lat = calcular_metricas_latencia(
        db_path=db_path, version_sistema=version_sistema
    )
    rec = calcular_metricas_recursos(
        db_path=db_path, version_sistema=version_sistema
    )
    priv = calcular_metricas_privacidad(
        db_path=db_path, version_sistema=version_sistema
    )
    escrituras = calcular_metricas_escrituras(
        db_path=db_path, version_sistema=version_sistema
    )
    indicadores = calcular_tabla_metricas(
        precision=prec,
        consistencia=cons,
        errores=err,
        latencia=lat,
        recursos=rec,
    )
    return {
        "generado_en": datetime.now().astimezone().isoformat(timespec="seconds"),
        "version_sistema": version_sistema or SYSTEM_VERSION,
        "precision": prec,
        "consistencia": cons,
        "errores": err,
        "latencia": lat,
        "recursos": rec,
        "privacidad": priv,
        "escrituras": escrituras,
        "indicadores": indicadores,
    }
