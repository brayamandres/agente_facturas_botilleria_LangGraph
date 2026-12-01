"""
Comparador de Versiones de Evaluación (`evaluation/compare_runs.py`).

Compara una versión base contra una versión modificada sobre `observability_eval.sqlite`,
mostrando las 7 métricas con sus denominadores explícitos (o 'no disponible'), atribución de
fallos (recuperación vs selección del modelo) y resumen de operaciones de escritura.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.observability import (
    generar_reporte_observabilidad,
    listar_ejecuciones,
    listar_evaluaciones,
)

DEFAULT_EVAL_DB_PATH = PROJECT_ROOT / "data" / "observability_eval.sqlite"


def _calcular_delta_numerico(ind_base: Dict[str, Any], ind_mod: Dict[str, Any]) -> Optional[float]:
    v_b = ind_base.get("valor")
    v_m = ind_mod.get("valor")
    if not ind_base.get("disponible") or not ind_mod.get("disponible"):
        return None
    if v_b is None or v_m is None:
        return None
    return round(float(v_m) - float(v_b), 4)


def _resumir_por_caso(evaluaciones: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    resumen: Dict[str, Dict[str, Any]] = {}
    for ev in evaluaciones:
        det = ev.get("detalle") if isinstance(ev.get("detalle"), dict) else {}
        cid = str(det.get("case_id") or ev.get("escenario") or "DESCONOCIDO")
        b = resumen.setdefault(cid, {"total": 0, "aciertos": 0, "tasa": 0.0})
        b["total"] += 1
        if ev.get("es_correcto"):
            b["aciertos"] += 1
    for b in resumen.values():
        b["tasa"] = round(b["aciertos"] / b["total"], 4) if b["total"] else 0.0
    return resumen


def comparar_versiones(
    db_path: Path,
    version_base: str,
    version_modificada: str,
) -> Dict[str, Any]:
    """Compara dos versiones registradas en la base SQLite de observabilidad."""
    rep_base = generar_reporte_observabilidad(db_path=db_path, version_sistema=version_base)
    rep_mod = generar_reporte_observabilidad(db_path=db_path, version_sistema=version_modificada)

    ind_base = rep_base.get("indicadores") or {}
    ind_mod = rep_mod.get("indicadores") or {}

    claves = [
        ("precision_automatica", "Precisión automática"),
        ("cobertura_automatica", "Cobertura automática"),
        ("consistencia", "Consistencia"),
        ("frecuencia_errores", "Frecuencia de errores"),
        ("latencia", "Latencia"),
        ("recursos", "Recursos"),
        ("intervencion_humana", "Intervención humana"),
    ]

    tabla_comparativa: Dict[str, Dict[str, Any]] = {}
    for clave, nombre in claves:
        ib = ind_base.get(clave) or {}
        im = ind_mod.get(clave) or {}
        delta = _calcular_delta_numerico(ib, im)
        tabla_comparativa[clave] = {
            "nombre": nombre,
            "base": ib,
            "modificada": im,
            "delta": delta,
        }

    evals_base = listar_evaluaciones(version_sistema=version_base, db_path=db_path)
    evals_mod = listar_evaluaciones(version_sistema=version_modificada, db_path=db_path)

    return {
        "db_path": str(db_path),
        "version_base": version_base,
        "version_modificada": version_modificada,
        "reporte_base": rep_base,
        "reporte_modificada": rep_mod,
        "comparacion_indicadores": tabla_comparativa,
        "atribucion_fallos": {
            "base": (rep_base.get("precision") or {}).get("atribucion_fallos") or {},
            "modificada": (rep_mod.get("precision") or {}).get("atribucion_fallos") or {},
        },
        "escrituras": {
            "base": rep_base.get("escrituras") or {},
            "modificada": rep_mod.get("escrituras") or {},
        },
        "por_caso": {
            "base": _resumir_por_caso(evals_base),
            "modificada": _resumir_por_caso(evals_mod),
        },
    }


def formatear_comparacion(comp: Dict[str, Any]) -> str:
    vb = comp["version_base"]
    vm = comp["version_modificada"]
    lineas = [
        "=" * 92,
        f" COMPARACIÓN DE EVALUACIONES: Base='{vb}' vs Modificada='{vm}'",
        "=" * 92,
        f"{'INDICADOR':<24} | {'BASE':<28} | {'MODIFICADA':<28} | DELTA",
        "-" * 92,
    ]
    for clave, fila in comp["comparacion_indicadores"].items():
        nombre = fila["nombre"]
        txt_b = fila["base"].get("texto", "no disponible")
        txt_m = fila["modificada"].get("texto", "no disponible")
        delta = fila["delta"]
        if delta is None:
            delta_txt = "no disponible"
        elif clave == "latencia":
            delta_txt = f"{delta:+.1f} ms"
        else:
            delta_txt = f"{delta:+.2%}"
        lineas.append(f"{nombre:<24} | {txt_b:<28} | {txt_m:<28} | {delta_txt}")

    at_b = comp["atribucion_fallos"]["base"]
    at_m = comp["atribucion_fallos"]["modificada"]
    lineas.extend([
        "-" * 92,
        f"Atribución de fallos (Base):       recup={at_b.get('fallo_recuperacion', 0)}, "
        f"modelo={at_b.get('fallo_seleccion_modelo', 0)}, total={at_b.get('total_fallos', 0)}",
        f"Atribución de fallos (Modificada): recup={at_m.get('fallo_recuperacion', 0)}, "
        f"modelo={at_m.get('fallo_seleccion_modelo', 0)}, total={at_m.get('total_fallos', 0)}",
        "=" * 92,
    ])
    return "\n".join(lineas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara versión base vs versión modificada en SQLite.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_EVAL_DB_PATH)
    parser.add_argument("--base", type=str, default=None)
    parser.add_argument("--modificada", type=str, default=None)
    parser.add_argument("--salida-json", type=Path, default=None)
    args = parser.parse_args()

    v_base = args.base
    v_mod = args.modificada
    if not v_base or not v_mod:
        ejs = listar_ejecuciones(limit=500, db_path=args.db_path)
        versiones = []
        for ej in sorted(ejs, key=lambda x: x.get("fecha_hora_inicio") or ""):
            ver = ej.get("version_sistema")
            if ver and ver not in versiones:
                versiones.append(ver)
        if len(versiones) < 2 and (not v_base or not v_mod):
            raise SystemExit(
                f"Se requieren al menos dos versiones registradas en {args.db_path}; "
                f"encontradas: {versiones}. Especifica --base y --modificada."
            )
        v_base = v_base or versiones[0]
        v_mod = v_mod or versiones[-1]

    comp = comparar_versiones(args.db_path, v_base, v_mod)
    print(formatear_comparacion(comp))

    if args.salida_json:
        args.salida_json.parent.mkdir(parents=True, exist_ok=True)
        args.salida_json.write_text(json.dumps(comp, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
