"""
Dashboard de Observabilidad y Trazabilidad - Agente de Facturas para Botillería (IE4).

Visualiza métricas, cuellos de botella, recursos, privacidad, comparación de versiones
y reconstrucción de trazas leyendo directamente las bases SQLite de observabilidad
(`data/observability_eval.sqlite` y `data/observability.sqlite`).

Ejecución:
    .venv\\Scripts\\streamlit.exe run dashboard.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evaluation.compare_runs import comparar_versiones
from src.config import DATA_DIR, OBSERVABILITY_ENV, verificar_estado_langsmith
from src.observability import (
    generar_reporte_observabilidad,
    listar_ejecuciones,
    listar_evaluaciones,
    reconstruir_ejecucion,
    reconstruir_hilo,
)

st.set_page_config(
    page_title="Observabilidad - Agente de Facturas",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _es_db_observabilidad(ruta: Path) -> bool:
    """Comprueba en modo solo lectura si un archivo SQLite contiene las tablas de observabilidad."""
    if not ruta.exists() or not ruta.is_file() or ruta.stat().st_size == 0:
        return False
    if ruta.name.lower() == "checkpoints.sqlite":
        return False
    conn = None
    try:
        conn = sqlite3.connect(f"file:{ruta.as_posix()}?mode=ro", uri=True)
        tablas = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        return {"ejecuciones", "eventos"}.issubset(tablas)
    except Exception:
        return False
    finally:
        if conn is not None:
            conn.close()


def _descubrir_bases_observabilidad() -> List[Path]:
    """Descubre todas las bases SQLite de observabilidad disponibles en `data/`."""
    if not DATA_DIR.exists():
        return []
    candidatas = sorted(DATA_DIR.glob("*.sqlite"))
    validas = [p for p in candidatas if _es_db_observabilidad(p)]
    # Priorizar observability_eval.sqlite u observability.sqlite al principio
    prioridad = {"observability_eval.sqlite": 0, "observability.sqlite": 1}
    validas.sort(key=lambda p: (prioridad.get(p.name, 99), p.name))
    return validas


def _obtener_versiones_disponibles(db_path: Path) -> List[str]:
    ejs = listar_ejecuciones(limit=1000, db_path=db_path)
    versiones: List[str] = []
    for ej in sorted(ejs, key=lambda x: x.get("fecha_hora_inicio") or ""):
        ver = ej.get("version_sistema")
        if ver and ver not in versiones:
            versiones.append(str(ver))
    return versiones


def _obtener_escenarios_disponibles(db_path: Path, version_sistema: Optional[str]) -> List[str]:
    evals = listar_evaluaciones(version_sistema=version_sistema, db_path=db_path)
    escenarios = sorted({str(e.get("escenario")) for e in evals if e.get("escenario")})
    return escenarios


def _fmt_pct(valor: Optional[float], decimales: int = 1) -> str:
    if valor is None:
        return "no disponible"
    return f"{valor * 100:.{decimales}f}%"


def _fmt_ms(valor: Optional[float]) -> str:
    if valor is None:
        return "no disponible"
    return f"{valor:.1f} ms"


def _render_sidebar(bases: List[Path]) -> tuple[Optional[Path], Optional[str], Optional[str]]:
    st.sidebar.title("Filtros de Observabilidad")

    if not bases:
        st.sidebar.warning("No se encontraron bases SQLite de observabilidad en `data/`.")
        return None, None, None

    nombres_db = [p.name for p in bases]
    idx_db = st.sidebar.selectbox(
        "Base SQLite",
        options=list(range(len(bases))),
        format_func=lambda i: nombres_db[i],
    )
    db_path = bases[idx_db]

    versiones = _obtener_versiones_disponibles(db_path)
    opciones_ver = ["Todas"] + list(reversed(versiones))
    ver_sel = st.sidebar.selectbox("Versión del sistema", options=opciones_ver)
    version_filtro = None if ver_sel == "Todas" else ver_sel

    escenarios = _obtener_escenarios_disponibles(db_path, version_filtro)
    opciones_esc = ["Todos"] + escenarios
    esc_sel = st.sidebar.selectbox("Escenario de evaluación", options=opciones_esc)
    escenario_filtro = None if esc_sel == "Todos" else esc_sel

    if st.sidebar.button("Recargar datos", width="stretch"):
        st.rerun()

    st.sidebar.divider()
    estado_ls = verificar_estado_langsmith(enviar_prueba=False)
    st.sidebar.caption(f"**Entorno:** `{OBSERVABILITY_ENV}`")
    st.sidebar.caption(f"**Modo trazas:** `{estado_ls.get('modo')}`")
    st.sidebar.caption(f"**Archivo:** `data/{db_path.name}`")
    return db_path, version_filtro, escenario_filtro


def _render_kpis(reporte: Dict[str, Any]) -> None:
    ind = reporte.get("indicadores") or {}
    prec = reporte.get("precision") or {}
    lat = reporte.get("latencia") or {}
    rec = reporte.get("recursos") or {}
    priv = reporte.get("privacidad") or {}

    c1, c2, c3, c4 = st.columns(4)
    p_auto = ind.get("precision_automatica") or {}
    c1.metric(
        "Precisión automática (IE1)",
        _fmt_pct(p_auto.get("valor")) if p_auto.get("disponible") else "N/D",
        f"{p_auto.get('numerador', 0)}/{p_auto.get('denominador', 0)} propuestas",
        delta_color="off",
    )

    cob = ind.get("cobertura_automatica") or {}
    c2.metric(
        "Cobertura automática (IE1)",
        _fmt_pct(cob.get("valor")) if cob.get("disponible") else "N/D",
        f"{cob.get('numerador', 0)}/{cob.get('denominador', 0)} líneas",
        delta_color="off",
    )

    cons = ind.get("consistencia") or {}
    c3.metric(
        "Consistencia intra-caso (IE1)",
        _fmt_pct(cons.get("valor")) if cons.get("disponible") else "N/D",
        f"{cons.get('grupos_repetidos', 0)} grupos repetidos",
        delta_color="off",
    )

    hitl = ind.get("intervencion_humana") or {}
    c4.metric(
        "Intervención humana (HITL)",
        _fmt_pct(hitl.get("valor")) if hitl.get("disponible") else "N/D",
        f"{hitl.get('numerador', 0)}/{hitl.get('denominador', 0)} líneas",
        delta_color="off",
    )

    c5, c6, c7, c8 = st.columns(4)
    err = ind.get("frecuencia_errores") or {}
    c5.metric(
        "Frecuencia de errores (IE1/IE3)",
        _fmt_pct(err.get("valor"), decimales=2) if err.get("disponible") else "N/D",
        f"{err.get('numerador', 0)}/{err.get('denominador', 0)} eventos",
        delta_color="off",
    )

    ej_lat = lat.get("ejecuciones") or {}
    c6.metric(
        "Latencia promedio (IE2)",
        _fmt_ms(ej_lat.get("promedio_ms")) if ej_lat.get("conteo") else "N/D",
        f"p95 = {_fmt_ms(ej_lat.get('p95_ms'))} (n={ej_lat.get('conteo', 0)})",
        delta_color="off",
    )

    tok = rec.get("tokens") or {}
    mem = rec.get("memoria_mb") or {}
    c7.metric(
        "Tokens totales / Mem. pico (IE2)",
        f"{int(tok.get('tokens_total') or 0):,} tok",
        f"RSS pico: {mem.get('rss_pico_mb') or 0:.1f} MiB",
        delta_color="off",
    )

    c8.metric(
        "Privacidad: datos filtrados",
        f"{int(priv.get('datos_sensibles_filtrados') or 0)}",
        f"Evaluaciones: {int(prec.get('total_evaluaciones') or 0)}",
        delta_color="off",
    )


def _render_tab_precision_errores(reporte: Dict[str, Any]) -> None:
    prec = reporte.get("precision") or {}
    err = reporte.get("errores") or {}
    esc = reporte.get("escrituras") or {}

    col_izq, col_der = st.columns([3, 2])

    with col_izq:
        st.subheader("Precisión por escenario de variabilidad")
        desglose = prec.get("desglose_por_escenario") or {}
        if desglose:
            df_esc = pd.DataFrame(
                [
                    {
                        "Escenario": k,
                        "Aciertos": v["aciertos"],
                        "Total": v["total"],
                        "Precisión (%)": round(v["precision"] * 100.0, 2),
                    }
                    for k, v in sorted(desglose.items())
                ]
            )
            fig_esc = px.bar(
                df_esc,
                x="Escenario",
                y="Precisión (%)",
                text="Precisión (%)",
                color="Precisión (%)",
                color_continuous_scale="Tealgrn",
                range_y=[0, 110],
                hover_data=["Aciertos", "Total"],
            )
            fig_esc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_esc.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=40))
            st.plotly_chart(fig_esc, width="stretch")
            st.dataframe(df_esc, width="stretch", hide_index=True)
        else:
            st.info("No hay evaluaciones registradas para los filtros seleccionados.")

    with col_der:
        st.subheader("Atribución de fallos de homologación")
        atrib = prec.get("atribucion_fallos") or {}
        df_atrib = pd.DataFrame(
            [
                {"Causa": "Fallo de recuperación (vectorial)", "Conteo": atrib.get("fallo_recuperacion", 0)},
                {"Causa": "Fallo de selección (LLM)", "Conteo": atrib.get("fallo_seleccion_modelo", 0)},
                {"Causa": "Falso positivo de selección", "Conteo": atrib.get("falso_positivo_seleccion", 0)},
                {"Causa": "Decisión de revisión incorrecta", "Conteo": atrib.get("decision_revision_incorrecta", 0)},
            ]
        )
        if int(atrib.get("total_fallos") or 0) > 0:
            fig_atrib = px.pie(
                df_atrib[df_atrib["Conteo"] > 0],
                names="Causa",
                values="Conteo",
                hole=0.45,
            )
            fig_atrib.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_atrib, width="stretch")
        else:
            st.success("Sin fallos de homologación en el conjunto filtrado (0 desaciertos).")
        st.dataframe(df_atrib, width="stretch", hide_index=True)

        conf_ok = prec.get("confianza_promedio_aciertos")
        conf_err = prec.get("confianza_promedio_errores")
        st.caption(
            f"**Confianza heurística promedio** — Aciertos: `{conf_ok if conf_ok is not None else 'N/D'}` | "
            f"Errores: `{conf_err if conf_err is not None else 'N/D'}`"
        )

    st.divider()
    col_e1, col_e2 = st.columns(2)

    with col_e1:
        st.subheader("Errores por etapa del flujo")
        por_etapa = err.get("errores_por_etapa") or {}
        filas_et = [
            {
                "Etapa": et,
                "Errores": info["errores"],
                "Total eventos": info["total_eventos"],
                "Tasa error (%)": round(info["tasa_error"] * 100.0, 2),
            }
            for et, info in por_etapa.items()
            if info.get("errores", 0) > 0
        ]
        if filas_et:
            df_err_et = pd.DataFrame(filas_et).sort_values("Errores", ascending=False)
            fig_err = px.bar(
                df_err_et,
                x="Etapa",
                y="Errores",
                text="Tasa error (%)",
                color="Tasa error (%)",
                color_continuous_scale="OrRd",
                hover_data=["Total eventos"],
            )
            fig_err.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_err.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=30))
            st.plotly_chart(fig_err, width="stretch")
        else:
            st.success("No se registraron errores en ninguna etapa.")

    with col_e2:
        st.subheader("Distribución por tipo de error y escrituras")
        por_tipo = err.get("frecuencia_por_tipo_error") or {}
        if por_tipo:
            df_tipo = pd.DataFrame(
                [
                    {"Tipo de error": k, "Conteo": v["conteo"], "% sobre errores": v["porcentaje"]}
                    for k, v in sorted(por_tipo.items(), key=lambda x: x[1]["conteo"], reverse=True)
                ]
            )
            st.dataframe(df_tipo, width="stretch", hide_index=True)
        else:
            st.info("Sin tipos de error registrados.")

        reint = err.get("reintentos") or {}
        st.markdown(
            f"- **Eventos reintentados:** `{reint.get('eventos_reintentados', 0)}` "
            f"(recuperados: `{reint.get('recuperados_tras_reintento', 0)}`, máx. intento: `{reint.get('max_intentos_observado', 0)}`)\n"
            f"- **Operaciones de escritura:** `{esc.get('total_operaciones_escritura', 0)}` "
            f"(aplicadas: `{esc.get('movimientos_aplicados', 0)}`, ya aplicadas idempotentes: `{esc.get('movimientos_ya_aplicados', 0)}`, "
            f"fallidas: `{esc.get('escrituras_fallidas', 0)}`)"
        )


def _render_tab_latencia(reporte: Dict[str, Any]) -> None:
    lat = reporte.get("latencia") or {}
    ej = lat.get("ejecuciones") or {}
    esp = lat.get("espera_humana") or {}
    cuellos = lat.get("cuellos_de_botella") or []
    por_etapa = lat.get("por_etapa") or {}
    por_modelo = lat.get("por_modelo") or {}

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Mínima", _fmt_ms(ej.get("min_ms")) if ej.get("conteo") else "N/D")
    c2.metric("Mediana (p50)", _fmt_ms(ej.get("p50_ms")) if ej.get("conteo") else "N/D")
    c3.metric("Promedio", _fmt_ms(ej.get("promedio_ms")) if ej.get("conteo") else "N/D")
    c4.metric("Percentil 95 (p95)", _fmt_ms(ej.get("p95_ms")) if ej.get("conteo") else "N/D")
    c5.metric("Máxima (p99)", _fmt_ms(ej.get("p99_ms")) if ej.get("conteo") else "N/D")

    if cuellos:
        top = cuellos[0]
        st.warning(
            f"**Principal cuello de botella detectado:** etapa **`{top['etapa']}`** — "
            f"tiempo acumulado `{top['tiempo_acumulado_ms']:.1f} ms`, promedio `{top['promedio_ms']:.1f} ms`, "
            f"`p95 = {top['p95_ms']:.1f} ms`."
        )

    col_izq, col_der = st.columns([3, 2])
    with col_izq:
        st.subheader("Latencia acumulada y p95 por etapa")
        if por_etapa:
            df_lat = pd.DataFrame(
                [
                    {
                        "Etapa": et,
                        "Conteo": info["conteo"],
                        "Promedio (ms)": info["promedio_ms"],
                        "p50 (ms)": info["p50_ms"],
                        "p95 (ms)": info["p95_ms"],
                        "Máx (ms)": info["max_ms"],
                        "Acumulado (ms)": info["tiempo_acumulado_ms"],
                    }
                    for et, info in por_etapa.items()
                ]
            ).sort_values("Acumulado (ms)", ascending=True)

            fig_lat = px.bar(
                df_lat,
                x="Acumulado (ms)",
                y="Etapa",
                orientation="h",
                color="p95 (ms)",
                color_continuous_scale="Sunsetdark",
                hover_data=["Conteo", "Promedio (ms)", "p50 (ms)", "p95 (ms)", "Máx (ms)"],
            )
            fig_lat.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_lat, width="stretch")
        else:
            st.info("Sin eventos de latencia registrados.")

    with col_der:
        st.subheader("Top 3 cuellos de botella")
        if cuellos:
            st.dataframe(pd.DataFrame(cuellos), width="stretch", hide_index=True)

        st.subheader("Latencia por modelo de IA")
        if por_modelo:
            df_mod = pd.DataFrame(
                [
                    {
                        "Modelo": m,
                        "Llamadas": info["llamadas"],
                        "Promedio (ms)": info["promedio_ms"],
                        "p95 (ms)": info["p95_ms"],
                        "Acumulado (ms)": info["tiempo_acumulado_ms"],
                    }
                    for m, info in por_modelo.items()
                ]
            ).sort_values("Acumulado (ms)", ascending=False)
            st.dataframe(df_mod, width="stretch", hide_index=True)
        else:
            st.info("Sin llamadas a modelos registradas.")

        st.subheader("Separación de espera humana (HITL)")
        st.info(
            f"Respuestas humanas registradas: **{esp.get('eventos_espera', 0)}** | "
            f"Espera total: **{esp.get('total_espera_ms', 0.0):.1f} ms** | "
            f"Promedio: **{esp.get('promedio_espera_ms', 0.0):.1f} ms** "
            "(excluida de la latencia de cómputo del agente)."
        )


def _render_tab_recursos_privacidad(reporte: Dict[str, Any]) -> None:
    rec = reporte.get("recursos") or {}
    tok = rec.get("tokens") or {}
    mem = rec.get("memoria_mb") or {}
    priv = reporte.get("privacidad") or {}

    col_izq, col_der = st.columns(2)

    with col_izq:
        st.subheader("Consumo de tokens por modelo")
        por_mod = tok.get("por_modelo") or {}
        if por_mod:
            filas_tok = []
            for mod, info in por_mod.items():
                filas_tok.append({"Modelo": mod, "Tipo": "Entrada", "Tokens": info["entrada"]})
                filas_tok.append({"Modelo": mod, "Tipo": "Salida", "Tokens": info["salida"]})
            df_tok_chart = pd.DataFrame(filas_tok)
            fig_tok = px.bar(
                df_tok_chart,
                x="Modelo",
                y="Tokens",
                color="Tipo",
                barmode="group",
                text="Tokens",
            )
            fig_tok.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_tok, width="stretch")

            df_tok_tab = pd.DataFrame(
                [
                    {
                        "Modelo": mod,
                        "Llamadas con uso": info["llamadas"],
                        "Entrada": info["entrada"],
                        "Salida": info["salida"],
                        "Total": info["total"],
                    }
                    for mod, info in por_mod.items()
                ]
            )
            st.dataframe(df_tok_tab, width="stretch", hide_index=True)
        else:
            st.info("No hay consumo de tokens reportado en los eventos seleccionados.")

        st.caption(
            f"**Promedio tokens por ejecución:** `{tok.get('promedio_por_ejecucion')}` | "
            f"**Llamadas totales a modelos IA:** `{rec.get('llamadas_modelos_ia', 0)}` "
            f"sobre `{rec.get('total_eventos', 0)}` eventos."
        )

    with col_der:
        st.subheader("Uso de memoria del proceso (RSS)")
        m1, m2, m3 = st.columns(3)
        m1.metric("RSS promedio", f"{mem.get('rss_promedio_mb') or 0:.1f} MiB")
        m2.metric("RSS pico", f"{mem.get('rss_pico_mb') or 0:.1f} MiB")
        m3.metric("Mayor delta", f"{mem.get('mayor_delta_mb') or 0:+.2f} MiB")
        st.caption(
            f"Etapa con mayor delta de memoria: **`{mem.get('etapa_mayor_delta') or 'N/D'}`** "
            f"(muestras capturadas: `{mem.get('muestras_memoria', 0)}`)."
        )

        st.divider()
        st.subheader("Privacidad y uso responsable (sanitización de logs)")
        p1, p2, p3 = st.columns(3)
        p1.metric("Datos sensibles filtrados", int(priv.get("datos_sensibles_filtrados") or 0))
        p2.metric("Ejecuciones auditadas", int(priv.get("ejecuciones_auditadas") or 0))
        p3.metric("Eventos auditados", int(priv.get("eventos_auditados") or 0))
        st.markdown(
            "Todos los registros pasan automáticamente por `src/observability/privacy.py` antes de "
            "guardarse en SQLite o enviarse a LangSmith: se enmascaran **RUTs chilenos, correos, "
            "teléfonos, tarjetas (Luhn), rutas locales de usuario y credenciales/API keys**, "
            "preservando SKUs y conteos de tokens."
        )


def _render_tab_comparacion(db_path: Path) -> None:
    versiones = _obtener_versiones_disponibles(db_path)
    if len(versiones) < 2:
        st.info(
            f"Se necesitan al menos 2 versiones registradas en `{db_path.name}` para comparar. "
            f"Versiones actuales: `{versiones}`."
        )
        return

    c1, c2 = st.columns(2)
    v_base = c1.selectbox("Versión Base", options=versiones, index=0)
    v_mod = c2.selectbox("Versión Modificada", options=versiones, index=len(versiones) - 1)

    if v_base == v_mod:
        st.warning("Selecciona dos versiones distintas para ver el contraste.")
        return

    comp = comparar_versiones(db_path, v_base, v_mod)
    ind_comp = comp.get("comparacion_indicadores") or {}

    filas = []
    datos_graf_pct = []
    for clave, fila in ind_comp.items():
        delta = fila.get("delta")
        if delta is None:
            delta_txt = "no disponible"
        elif clave == "latencia":
            delta_txt = f"{delta:+.1f} ms"
        else:
            delta_txt = f"{delta:+.2%}"

        filas.append(
            {
                "Indicador": fila["nombre"],
                f"Base ({v_base})": fila["base"].get("texto", "no disponible"),
                f"Modificada ({v_mod})": fila["modificada"].get("texto", "no disponible"),
                "Delta": delta_txt,
            }
        )

        if clave in ("precision_automatica", "cobertura_automatica", "consistencia", "intervencion_humana"):
            vb_val = fila["base"].get("valor")
            vm_val = fila["modificada"].get("valor")
            if vb_val is not None:
                datos_graf_pct.append({"Indicador": fila["nombre"], "Versión": v_base, "Valor (%)": round(vb_val * 100, 2)})
            if vm_val is not None:
                datos_graf_pct.append({"Indicador": fila["nombre"], "Versión": v_mod, "Valor (%)": round(vm_val * 100, 2)})

    st.subheader(f"Tabla comparativa: `{v_base}` vs `{v_mod}`")
    st.dataframe(pd.DataFrame(filas), width="stretch", hide_index=True)

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        if datos_graf_pct:
            st.subheader("Comparación porcentual clave")
            fig_comp = px.bar(
                pd.DataFrame(datos_graf_pct),
                x="Indicador",
                y="Valor (%)",
                color="Versión",
                barmode="group",
                text="Valor (%)",
                range_y=[0, 112],
            )
            fig_comp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_comp.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=30))
            st.plotly_chart(fig_comp, width="stretch")

    with col_g2:
        st.subheader("Atribución de fallos por versión")
        at_b = (comp.get("atribucion_fallos") or {}).get("base") or {}
        at_m = (comp.get("atribucion_fallos") or {}).get("modificada") or {}
        df_at_comp = pd.DataFrame(
            [
                {"Tipo": "Fallo recuperación", v_base: at_b.get("fallo_recuperacion", 0), v_mod: at_m.get("fallo_recuperacion", 0)},
                {"Tipo": "Fallo selección LLM", v_base: at_b.get("fallo_seleccion_modelo", 0), v_mod: at_m.get("fallo_seleccion_modelo", 0)},
                {"Tipo": "Falso positivo", v_base: at_b.get("falso_positivo_seleccion", 0), v_mod: at_m.get("falso_positivo_seleccion", 0)},
                {"Tipo": "Total fallos", v_base: at_b.get("total_fallos", 0), v_mod: at_m.get("total_fallos", 0)},
            ]
        )
        st.dataframe(df_at_comp, width="stretch", hide_index=True)

        st.subheader("Acierto por caso (CASE_01..CASE_07)")
        pc_b = (comp.get("por_caso") or {}).get("base") or {}
        pc_m = (comp.get("por_caso") or {}).get("modificada") or {}
        todos_casos = sorted(set(pc_b.keys()) | set(pc_m.keys()))
        if todos_casos:
            df_pc = pd.DataFrame(
                [
                    {
                        "Caso": cid,
                        f"{v_base}": f"{pc_b[cid]['aciertos']}/{pc_b[cid]['total']} ({pc_b[cid]['tasa']:.0%})" if cid in pc_b else "N/D",
                        f"{v_mod}": f"{pc_m[cid]['aciertos']}/{pc_m[cid]['total']} ({pc_m[cid]['tasa']:.0%})" if cid in pc_m else "N/D",
                    }
                    for cid in todos_casos
                ]
            )
            st.dataframe(df_pc, width="stretch", hide_index=True)


def _render_tab_trazas(db_path: Path, version_filtro: Optional[str]) -> None:
    ejecuciones = listar_ejecuciones(limit=200, version_sistema=version_filtro, db_path=db_path)
    if not ejecuciones:
        st.info("No hay ejecuciones registradas para los filtros actuales.")
        return

    etiquetas = [
        f"{ej['run_id']} | {ej.get('escenario') or '-'} | {ej.get('estado_final')} | "
        f"{(ej.get('duracion_total_ms') or 0):.1f} ms | v{ej.get('version_sistema')}"
        for ej in ejecuciones
    ]
    idx = st.selectbox(
        "Selecciona una ejecución (`run_id`) para reconstruir su traza completa",
        options=list(range(len(ejecuciones))),
        format_func=lambda i: etiquetas[i],
    )
    ej_sel = ejecuciones[idx]
    traza = reconstruir_ejecucion(ej_sel["run_id"], db_path=db_path)
    integ = traza.get("integridad_traza") or {}
    eventos = traza.get("eventos") or []

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estado final", str(ej_sel.get("estado_final") or "N/D"))
    c2.metric("Duración cómputo", _fmt_ms(ej_sel.get("duracion_total_ms")))
    c3.metric("Eventos en traza", int(integ.get("total_eventos") or 0))
    c4.metric(
        "Integridad de traza",
        "Íntegra" if (integ.get("secuencia_estricta") and integ.get("run_id_consistente") and integ.get("sin_huerfanos_padre")) else "Con alertas",
    )

    st.caption(
        f"**Thread ID:** `{ej_sel.get('thread_id')}` | **Proveedor:** `{ej_sel.get('proveedor') or 'N/A'}` | "
        f"**Folio:** `{ej_sel.get('folio_factura') or 'N/A'}` | **Archivo:** `{ej_sel.get('archivo_factura') or 'N/A'}` | "
        f"**Inicio:** `{ej_sel.get('fecha_hora_inicio')}`"
    )

    if eventos:
        df_ev = pd.DataFrame(
            [
                {
                    "Seq": ev.get("secuencia"),
                    "Línea": f"L{ev['linea_id']}" if ev.get("linea_id") is not None else "CAB",
                    "Etapa": ev.get("etapa"),
                    "Resultado": ev.get("resultado"),
                    "Duración (ms)": round(float(ev.get("duracion_ms") or 0.0), 3),
                    "Modelo": ev.get("modelo") or "-",
                    "Intento": ev.get("numero_intento"),
                    "Tokens": int(ev["tokens_total"]) if ev.get("tokens_total") is not None else None,
                    "RSS (MiB)": round(float(ev["memoria_rss_mb"]), 2) if ev.get("memoria_rss_mb") is not None else None,
                    "Tipo error": ev.get("tipo_error") or "-",
                    "Parent ID": ev.get("parent_event_id") or "RAÍZ",
                }
                for ev in eventos
            ]
        )

        # Gráfico de duración por paso (solo eventos de cómputo > 0 ms o top)
        df_ev_chart = df_ev.copy()
        df_ev_chart["Paso"] = df_ev_chart.apply(lambda r: f"#{r['Seq']:02d} [{r['Línea']}] {r['Etapa']}", axis=1)
        fig_traza = go.Figure(
            data=[
                go.Bar(
                    x=df_ev_chart["Duración (ms)"],
                    y=df_ev_chart["Paso"],
                    orientation="h",
                    marker_color=[
                        "#d9534f" if err_t != "-" else ("#f0ad4e" if pid != "RAÍZ" else "#2c7be5")
                        for err_t, pid in zip(df_ev_chart["Tipo error"], df_ev_chart["Parent ID"])
                    ],
                    text=df_ev_chart["Duración (ms)"].map(lambda v: f"{v:.1f} ms"),
                    textposition="outside",
                )
            ]
        )
        fig_traza.update_layout(
            title="Duración por evento de la traza (azul=nodo raíz, naranja=sub-operación, rojo=error)",
            yaxis=dict(autorange="reversed"),
            height=max(340, min(750, 26 * len(df_ev_chart) + 80)),
            margin=dict(l=10, r=40, t=40, b=20),
        )
        st.plotly_chart(fig_traza, width="stretch")

        st.subheader("Tabla cronológica completa de eventos")
        st.dataframe(df_ev, width="stretch", hide_index=True)

        with st.expander("Ver continuidad de sesión completa (`reconstruir_hilo`) y detalles JSON"):
            hilo = reconstruir_hilo(str(ej_sel["thread_id"]), db_path=db_path)
            st.write(
                f"Ejecuciones en hilo `{hilo['thread_id']}`: **{hilo['total_ejecuciones']}** | "
                f"Cómputo total: **{hilo['duracion_procesamiento_total_ms']:.1f} ms** | "
                f"Espera humana total: **{hilo['espera_humana_total_ms']:.1f} ms** | "
                f"Continuidad vinculada: `{hilo['integridad_sesion']['continuidad_vinculada']}`"
            )
            st.code(
                json.dumps(
                    [
                        {
                            "seq": ev.get("secuencia"),
                            "etapa": ev.get("etapa"),
                            "resultado": ev.get("resultado"),
                            "tipo_error": ev.get("tipo_error"),
                            "mensaje_error": ev.get("mensaje_error"),
                            "detalle": ev.get("detalle"),
                        }
                        for ev in eventos
                    ],
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
                language="json",
            )


def main() -> None:
    st.title("Dashboard de Observabilidad — Agente de Facturas (LangGraph)")
    st.caption(
        "Monitoreo de precisión, consistencia, frecuencia de errores, latencia, recursos, "
        "privacidad y trazabilidad de ejecuciones (EP3 — ISY1010)."
    )

    bases = _descubrir_bases_observabilidad()
    db_path, version_filtro, escenario_filtro = _render_sidebar(bases)

    if db_path is None:
        st.info(
            "Aún no existen datos de observabilidad en `data/`. Ejecuta primero la suite de evaluación:\n\n"
            "```powershell\n"
            ".\\.venv\\Scripts\\python.exe evaluation\\run_evaluation.py --version 1.0.0-base --perfil base --repeticiones 2\n"
            ".\\.venv\\Scripts\\python.exe evaluation\\run_evaluation.py --version 2.0.0 --perfil actual --repeticiones 2\n"
            "```"
        )
        return

    reporte = generar_reporte_observabilidad(
        db_path=db_path,
        version_sistema=version_filtro,
        escenario=escenario_filtro,
    )

    _render_kpis(reporte)
    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Precisión y Errores (IE1/IE3)",
            "Latencia y Cuellos de Botella (IE2/IE3)",
            "Recursos y Privacidad (IE2)",
            "Comparación de Versiones",
            "Inspector de Trazas (IE3)",
        ]
    )

    with tab1:
        _render_tab_precision_errores(reporte)
    with tab2:
        _render_tab_latencia(reporte)
    with tab3:
        _render_tab_recursos_privacidad(reporte)
    with tab4:
        _render_tab_comparacion(db_path)
    with tab5:
        _render_tab_trazas(db_path, version_filtro)


if __name__ == "__main__":
    main()
