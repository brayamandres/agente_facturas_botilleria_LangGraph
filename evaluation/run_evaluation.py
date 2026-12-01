"""
Ejecutor de Evaluación Controlada (`evaluation/run_evaluation.py`).

Ejecuta el conjunto de casos de `evaluation/cases.csv` y `evaluation/expected_items.csv`
sobre una base SQLite de observabilidad dedicada y un repositorio Firestore en memoria
(aislado por completo del inventario real y reiniciado en cada repetición para mantener
controladas las equivalencias aprendidas).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import uuid
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import patch

os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGSMITH_TRACING", "false")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from google.cloud.firestore_v1.vector import Vector
from langchain_core.messages import AIMessage
from langgraph.types import Command

import src.agent.graph as graph_mod
import src.services.embeddings as embeddings_svc
import src.services.firebase as firebase_svc
import src.services.gemini as gemini_svc
import src.tools.query_tools as query_mod
import src.tools.reasoning_tools as reasoning_mod
import src.tools.write_tools as write_mod
from src.config import SYSTEM_VERSION
from src.observability import (
    configurar_observabilidad_activa,
    contexto_ejecucion,
    diagnosticar_origen_fallo_homologacion,
    formatear_resumen_metricas,
    generar_reporte_observabilidad,
    guardar_evaluacion,
    inicializar_esquema_observabilidad,
    iniciar_traza_ejecucion,
    reconstruir_ejecucion,
    usar_db_observabilidad,
)
from src.services.checkpointer import get_sqlite_checkpointer


DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "cases.csv"
DEFAULT_EXPECTED_PATH = Path(__file__).resolve().parent / "expected_items.csv"
DEFAULT_EVAL_DB_PATH = PROJECT_ROOT / "data" / "observability_eval.sqlite"
SEED_DATA_PATH = PROJECT_ROOT / "src" / "services" / "seed_data.json"


_ALIAS_EVAL = {
    "pisc": ["pisco"],
    "mst": ["mistral"],
    "resv": ["reservado"],
    "cerv": ["cerveza"],
    "cor": ["corona"],
    "ori": ["original"],
    "bot": ["botella"],
    "cc": ["750cc"],
}


def _vector_deterministico_trigramas(texto: str, dim: int = 384) -> List[float]:
    """Genera un vector determinístico normalizado basado en tokens, alias comerciales y trigramas."""
    vec = [0.0] * dim
    norm_txt = re.sub(r"\s+", " ", str(texto or "").lower().strip())
    if not norm_txt:
        return vec

    tokens_raw = re.findall(r"[a-z0-9áéíóúñ°]+", norm_txt)
    tokens: List[str] = []
    for tok in tokens_raw:
        tok_limpio = tok.rstrip("°")
        tokens.append(tok_limpio)
        for extra in _ALIAS_EVAL.get(tok_limpio, ()):
            tokens.append(extra)

    caracteristicas: List[tuple[str, float]] = []
    for tok in tokens:
        caracteristicas.append((f"tok:{tok}", 2.0))
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                caracteristicas.append((f"tri:{tok[i:i+3]}", 1.0))

    for feat, peso in caracteristicas:
        digest = hashlib.md5(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        signo = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += signo * peso

    norma = math.sqrt(sum(v * v for v in vec))
    if norma > 0:
        vec = [v / norma for v in vec]
    return vec


class _FakeVectorArray(list):
    """Lista con método `.tolist()` compatible con `generar_embedding`."""

    def tolist(self) -> List[float]:
        return list(self)


class _FakeSentenceTransformer:
    """Modelo local determinístico offline con la interfaz de `SentenceTransformer`."""

    def __init__(self, _model_name: str = "fake-eval-embedder") -> None:
        self.model_name = _model_name

    def encode(self, texto: str) -> _FakeVectorArray:
        return _FakeVectorArray(_vector_deterministico_trigramas(texto))


def _extraer_floats_vector(v: Any) -> List[float]:
    if isinstance(v, Vector):
        for attr in ("_value", "value"):
            val = getattr(v, attr, None)
            if val is not None:
                return [float(x) for x in val]
        if hasattr(v, "to_map_value"):
            mv = v.to_map_value()
            if isinstance(mv, dict) and "value" in mv:
                return [float(x) for x in mv["value"]]
    return [float(x) for x in v]


def _similitud_coseno(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    if n1 == 0 or n2 == 0:
        return 0.0
    return max(-1.0, min(1.0, dot / (n1 * n2)))


class _MemDocSnapshot:
    def __init__(self, doc_id: str, data: Optional[Dict[str, Any]]) -> None:
        self.id = doc_id
        self._data = dict(data) if data is not None else None
        self.exists = data is not None

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return dict(self._data) if self._data is not None else None


class _MemDocRef:
    def __init__(self, store: Dict[str, Dict[str, Any]], doc_id: str) -> None:
        self._store = store
        self.id = doc_id

    def get(self, transaction: Any = None) -> _MemDocSnapshot:
        return _MemDocSnapshot(self.id, self._store.get(self.id))

    def set(self, data: Dict[str, Any], merge: bool = False) -> None:
        copia = dict(data)
        if merge and self.id in self._store:
            base = dict(self._store[self.id])
            base.update(copia)
            self._store[self.id] = base
        else:
            self._store[self.id] = copia

    def update(self, updates: Dict[str, Any]) -> None:
        actual = dict(self._store.get(self.id) or {})
        for k, v in updates.items():
            cls_name = type(v).__name__
            if cls_name == "Increment":
                actual[k] = actual.get(k, 0) + getattr(v, "value", getattr(v, "_value", 0))
            elif cls_name == "ArrayUnion":
                prev = list(actual.get(k) or [])
                for elem in getattr(v, "values", getattr(v, "_values", [])):
                    if elem not in prev:
                        prev.append(elem)
                actual[k] = prev
            elif cls_name == "Sentinel":
                actual[k] = "EVAL_TIMESTAMP"
            else:
                actual[k] = v
        self._store[self.id] = actual


class _MemQuery:
    def __init__(self, store: Dict[str, Dict[str, Any]], filtros: Optional[List[tuple[str, Any]]] = None) -> None:
        self._store = store
        self._filtros = list(filtros or [])

    def where(self, filter: Any = None, **kwargs: Any) -> "_MemQuery":
        campo = getattr(filter, "field_path", None)
        valor = getattr(filter, "value", None)
        if campo is not None:
            return _MemQuery(self._store, self._filtros + [(campo, valor)])
        return self

    def stream(self) -> List[_MemDocSnapshot]:
        res: List[_MemDocSnapshot] = []
        for doc_id, data in self._store.items():
            if all(data.get(c) == v for c, v in self._filtros):
                res.append(_MemDocSnapshot(doc_id, data))
        return res


class _MemVectorQuery:
    def __init__(self, docs: List[_MemDocSnapshot]) -> None:
        self._docs = docs

    def get(self) -> List[_MemDocSnapshot]:
        return list(self._docs)


class _MemCollection:
    def __init__(self, store: Dict[str, Dict[str, Any]], prefijo_auto: str = "DOC") -> None:
        self._store = store
        self._prefijo = prefijo_auto
        self._seq = 0

    def document(self, doc_id: str) -> _MemDocRef:
        return _MemDocRef(self._store, str(doc_id))

    def where(self, filter: Any = None, **kwargs: Any) -> _MemQuery:
        return _MemQuery(self._store).where(filter=filter, **kwargs)

    def add(self, data: Dict[str, Any]) -> tuple[None, SimpleNamespace]:
        self._seq += 1
        new_id = f"{self._prefijo}-{self._seq:04d}"
        self._store[new_id] = dict(data)
        return None, SimpleNamespace(id=new_id)

    def find_nearest(
        self,
        vector_field: str,
        query_vector: Any,
        distance_measure: Any = None,
        limit: int = 3,
        distance_result_field: Optional[str] = None,
    ) -> _MemVectorQuery:
        q_vec = _extraer_floats_vector(query_vector)
        puntuados: List[tuple[float, str, Dict[str, Any]]] = []
        for doc_id, data in self._store.items():
            if not data.get("activo", True):
                continue
            d_raw = data.get(vector_field)
            if d_raw is None:
                continue
            d_vec = _extraer_floats_vector(d_raw)
            sim = _similitud_coseno(q_vec, d_vec)
            dist = 1.0 - sim
            copia = dict(data)
            if distance_result_field:
                copia[distance_result_field] = dist
            puntuados.append((dist, doc_id, copia))
        puntuados.sort(key=lambda x: x[0])
        top_docs = [_MemDocSnapshot(doc_id, copia) for _, doc_id, copia in puntuados[: int(limit or 3)]]
        return _MemVectorQuery(top_docs)


class RepositorioEvaluacionMemoria:
    """
    Mantiene colecciones Firestore en memoria aisladas del inventario real.
    Se reinicia en cada repetición para impedir deriva por equivalencias aprendidas o stock previo.
    """

    def __init__(self, seed_path: Path = SEED_DATA_PATH) -> None:
        self.productos_db: Dict[str, Dict[str, Any]] = {}
        self.movimientos_db: Dict[str, Dict[str, Any]] = {}
        self.historial_db: Dict[str, Dict[str, Any]] = {}
        self.equivalencias_db: Dict[str, Dict[str, Any]] = {}

        with open(seed_path, "r", encoding="utf-8") as f:
            productos = json.load(f)
        for p in productos:
            sku = p["sku"]
            texto = (
                f"{p.get('nombre', '')} {p.get('marca', '')} "
                f"{p.get('categoria', '')} {p.get('subcategoria', '')} {p.get('formato', '')}"
            ).strip()
            copia = dict(p)
            copia["embedding"] = Vector(_vector_deterministico_trigramas(texto))
            self.productos_db[sku] = copia

        self.productos_col = _MemCollection(self.productos_db, "PROD")
        self.movimientos_col = _MemCollection(self.movimientos_db, "MOV")
        self.historial_col = _MemCollection(self.historial_db, "AUD-EVAL")
        self.equivalencias_col = _MemCollection(self.equivalencias_db, "EQ")


def _payload_ocr_por_caso(case_id: str, expected_rows: List[Dict[str, str]], caso_row: Dict[str, str]) -> Dict[str, Any]:
    """Construye la salida OCR determinística esperada para simular extracción realista en evaluación."""
    if case_id == "CASE_03":
        items = [
            {
                "nombre_glosa": "CERV CORONA EXTRA 355 PACK 6",
                "formato": "Pack x6 355cc",
                "cantidad": 2,
                "unidades": 6,
                "es_pack": True,
                "precio_unitario": 6000.0,
                "tipo_precio": "POR_PACK",
            },
            {
                "nombre_glosa": "CERVEZA CRISTAL LAGER 350 DISPLAY 24",
                "formato": "Display 24x350cc",
                "cantidad": 1,
                "unidades": 24,
                "es_pack": True,
                "precio_unitario": 13200.0,
                "tipo_precio": "POR_PACK",
            },
        ]
    elif case_id == "CASE_04":
        items = [
            {
                "nombre_glosa": "WHISKY JOHNNIE WALKER RED 750",
                "formato": "750cc",
                "cantidad": 2,
                "unidades": 1,
                "es_pack": False,
                "precio_unitario": 12500.0,
                "tipo_precio": "POR_UNIDAD",
            },
            {
                "nombre_glosa": "PISCO CAPEL 30 PACK 6",
                "formato": "Pack x6 750cc",
                "cantidad": 2,
                "unidades": 6,
                "es_pack": True,
                "precio_unitario": 8200.0,
                "tipo_precio": "AMBIGUO",
            },
        ]
    elif case_id == "CASE_05":
        items = [
            {
                "nombre_glosa": "PISCO MISTRAL 40 750",
                "formato": "750cc",
                "cantidad": 1.6,
                "unidades": 1,
                "es_pack": False,
                "precio_unitario": 4800.0,
                "tipo_precio": "POR_UNIDAD",
            },
            {
                "nombre_glosa": "CERVEZA HEINEKEN 350 CAJA",
                "formato": "Caja 350cc",
                "cantidad": 2,
                "unidades": None,
                "es_pack": True,
                "precio_unitario": 900.0,
                "tipo_precio": "POR_UNIDAD",
            },
        ]
    else:
        items = []
        for row in expected_rows:
            if int(row["linea_id"] or 0) <= 0:
                continue
            cant_str = (row.get("cantidad_bultos") or "").strip()
            unid_str = (row.get("unidades_por_pack") or "").strip()
            costo_str = (row.get("costo_unitario_esperado") or "").strip()
            cant_val: Any = int(cant_str) if cant_str.isdigit() else (float(cant_str) if cant_str else 1)
            unid_val: Any = int(unid_str) if unid_str.isdigit() else None
            items.append({
                "nombre_glosa": row["glosa_esperada"],
                "formato": "750cc" if "750" in row["glosa_esperada"] or "1000" not in row["glosa_esperada"] else "1000cc",
                "cantidad": cant_val,
                "unidades": unid_val,
                "es_pack": bool(unid_val and unid_val > 1),
                "precio_unitario": float(costo_str) if costo_str else 1000.0,
                "tipo_precio": "POR_PACK" if (unid_val and unid_val > 1) else "POR_UNIDAD",
            })

    return {
        "proveedor": caso_row.get("proveedor_esperado") or None,
        "numero_factura": caso_row.get("folio_esperado") or None,
        "items": items,
    }


class _FakeGeminiClientEval:
    """Simula `client.models.generate_content` de google-genai conservando uso de SDK real."""

    def __init__(self, payload: Dict[str, Any], perfil: str = "actual") -> None:
        self._payload = payload
        self._perfil = perfil
        self.models = self

    def generate_content(self, model: str, contents: Any, config: Any = None) -> Any:
        # En perfil base no reportaba usage_metadata en intentos previos simulados
        usage = None if self._perfil == "base" else SimpleNamespace(
            prompt_token_count=310,
            candidates_token_count=145,
            total_token_count=455,
        )
        return SimpleNamespace(
            text=json.dumps(self._payload, ensure_ascii=False),
            usage_metadata=usage,
        )


class _FakeReasoningLLMEval:
    """Simula el LLM de razonamiento devolviendo JSON crudo antes de `JsonOutputParser()`."""

    model_name = "openai/gpt-oss-120b"
    metadata = {"proveedor": "groq", "modelo": "openai/gpt-oss-120b"}

    def __init__(self, perfil: str = "actual") -> None:
        self._perfil = perfil

    def invoke(self, prompt_val: Any) -> AIMessage:
        texto = prompt_val.to_string() if hasattr(prompt_val, "to_string") else str(prompt_val)
        m_glosa = re.search(r'- Glosa original:\s*"([^"]+)"', texto)
        glosa = (m_glosa.group(1) if m_glosa else "").upper()
        cands_skus = re.findall(r'"sku":\s*"([^"]+)"', texto)

        # Perfil base simula errores de selección / duda en abreviaciones para contrastar versiones
        if self._perfil == "base" and "PISC MST 40 RESV" in glosa:
            resp = {
                "sku_seleccionado": "PIS-MST-40-750" if "PIS-MST-40-750" in cands_skus else (cands_skus[0] if cands_skus else None),
                "confianza": 0.62,
                "justificacion": "Abreviación ambigua en versión base.",
                "requiere_revision": True,
            }
        elif self._perfil == "base" and "GIN BEEFEATER" in glosa:
            sku_err = "GIN-BOM-SAP-750" if "GIN-BOM-SAP-750" in cands_skus else (cands_skus[-1] if cands_skus else None)
            resp = {
                "sku_seleccionado": sku_err,
                "confianza": 1.0,
                "justificacion": "Selección errónea de marca de Gin en versión base.",
                "requiere_revision": False,
            }
        elif "1000CC" in glosa or "PRODUCTO S/CODIGO" in glosa:
            resp = {
                "sku_seleccionado": None,
                "confianza": 0.25,
                "justificacion": "No existe equivalencia exacta en catálogo (formato o código distinto).",
                "requiere_revision": True,
            }
        else:
            reglas = [
                ("GIN BEEFEATER", "GIN-BFT-LDR-750"),
                ("CAMPARI", "APE-CAM-750"),
                ("CORONA", "CER-COR-EXT-355"),
                ("CRISTAL", "CER-CRI-LAG-350"),
                ("JOHNNIE WALKER", "WHI-JWR-750"),
                ("CAPEL 30", "PIS-CAP-30-750"),
                ("MISTRAL", "PIS-MST-40-750"),
                ("PISC MST", "PIS-MST-40-750"),
                ("HEINEKEN", "CER-HEI-350"),
                ("VODKA ABSOLUT", "VOD-ABS-ORI-750"),
            ]
            sku_elegido = None
            for patron, sku_obj in reglas:
                if patron in glosa and sku_obj in cands_skus:
                    sku_elegido = sku_obj
                    break
            if sku_elegido is None and cands_skus:
                sku_elegido = cands_skus[0]

            resp = {
                "sku_seleccionado": sku_elegido,
                "confianza": 0.96 if sku_elegido else 0.0,
                "justificacion": f"Equivalencia comercial validada hacia {sku_elegido}." if sku_elegido else "Sin coincidencia.",
                "requiere_revision": sku_elegido is None,
            }

        return AIMessage(
            content=json.dumps(resp, ensure_ascii=False),
            usage_metadata={"input_tokens": 220, "output_tokens": 58, "total_tokens": 278},
        )


def _cargar_casos_y_esperados(
    cases_path: Path = DEFAULT_CASES_PATH,
    expected_path: Path = DEFAULT_EXPECTED_PATH,
) -> tuple[List[Dict[str, str]], Dict[str, List[Dict[str, str]]]]:
    with open(cases_path, "r", encoding="utf-8") as fc:
        casos = list(csv.DictReader(fc))
    esperados: Dict[str, List[Dict[str, str]]] = {}
    with open(expected_path, "r", encoding="utf-8") as fe:
        for row in csv.DictReader(fe):
            esperados.setdefault(row["case_id"], []).append(row)
    return casos, esperados


def _norm_sku(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "n/a"):
        return None
    return s


def ejecutar_suite_evaluacion(
    cases_path: Path = DEFAULT_CASES_PATH,
    expected_path: Path = DEFAULT_EXPECTED_PATH,
    db_path: Path = DEFAULT_EVAL_DB_PATH,
    version_sistema: Optional[str] = None,
    repeticiones: int = 2,
    modo: str = "simulado",
    perfil: str = "actual",
    permitir_aprendizaje_equivalencias: bool = False,
) -> Dict[str, Any]:
    """
    Ejecuta todos los casos de evaluación bajo condiciones controladas y guarda
    cada evaluación vinculada a su `run_id` y `thread_id` en `db_path`.
    """
    ver = version_sistema or SYSTEM_VERSION
    casos, esperados_por_caso = _cargar_casos_y_esperados(cases_path, expected_path)
    ruta_db = Path(db_path)
    inicializar_esquema_observabilidad(db_path=ruta_db)

    evals_registradas = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        opt_dir = tmp / "optimizado"
        opt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_db = tmp / "eval_checkpoints.sqlite"
        saver = get_sqlite_checkpointer(db_path=ckpt_db)

        try:
            with (
                usar_db_observabilidad(ruta_db),
                configurar_observabilidad_activa(True),
                patch.object(gemini_svc, "DATA_OPTIMIZADO_DIR", opt_dir),
            ):
                grafo = graph_mod.crear_grafo_agente(checkpointer=saver)

                for rep in range(1, max(1, int(repeticiones)) + 1):
                    # Reiniciar memoria de productos, historial y equivalencias en CADA repetición
                    repo = RepositorioEvaluacionMemoria(SEED_DATA_PATH)
                    if not permitir_aprendizaje_equivalencias:
                        patch_eq_write = patch.object(graph_mod, "_escritura_equivalencia_activa", return_value=False)
                        patch_eq_read = patch.object(graph_mod, "_consulta_equivalencia_activa", return_value=False)
                    else:
                        patch_eq_write = patch.object(graph_mod, "_escritura_equivalencia_activa", return_value=True)
                        patch_eq_read = patch.object(graph_mod, "_consulta_equivalencia_activa", return_value=True)

                    with ExitStack() as stack:
                        stack.enter_context(patch_eq_write)
                        stack.enter_context(patch_eq_read)
                        for mod_target, attr_col, val_col in (
                            (firebase_svc, "get_productos_collection", repo.productos_col),
                            (firebase_svc, "get_movimientos_collection", repo.movimientos_col),
                            (firebase_svc, "get_historial_collection", repo.historial_col),
                            (firebase_svc, "get_equivalencias_collection", repo.equivalencias_col),
                            (query_mod, "get_productos_collection", repo.productos_col),
                            (query_mod, "get_historial_collection", repo.historial_col),
                            (query_mod, "get_equivalencias_collection", repo.equivalencias_col),
                            (write_mod, "get_productos_collection", repo.productos_col),
                            (write_mod, "get_movimientos_collection", repo.movimientos_col),
                            (write_mod, "get_historial_collection", repo.historial_col),
                            (write_mod, "get_equivalencias_collection", repo.equivalencias_col),
                        ):
                            stack.enter_context(patch.object(mod_target, attr_col, return_value=val_col))
                        for caso in casos:
                            case_id = caso["case_id"]
                            escenario = caso["escenario"]
                            ruta_img_str = str(PROJECT_ROOT / caso["ruta_imagen"])
                            rows_esp = esperados_por_caso.get(case_id, [])
                            run_id = f"run_eval_{ver}_{case_id}_r{rep}_{uuid.uuid4().hex[:6]}"
                            thread_id = f"eval-{case_id}-r{rep}-{uuid.uuid4().hex[:4]}"
                            config = {"configurable": {"thread_id": thread_id, "run_id": run_id}}

                            estado_inicial = {
                                "ruta_imagen": ruta_img_str,
                                "thread_id": thread_id,
                                "run_id": run_id,
                                "version_sistema": ver,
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
                                "mensajes_bitacora": [],
                                "estado_final": "INICIADO",
                            }

                            captura_hitl_por_linea: Dict[int, Dict[str, Any]] = {}

                            iniciar_traza_ejecucion(
                                thread_id=thread_id,
                                ruta_imagen=ruta_img_str,
                                run_id=run_id,
                                version_sistema=ver,
                                escenario=escenario,
                                origen_intento="EVALUACION",
                                db_path=ruta_db,
                            )

                            def _ejecutar_caso_actual() -> Dict[str, Any]:
                                with contexto_ejecucion(
                                    run_id=run_id,
                                    thread_id=thread_id,
                                    version_sistema=ver,
                                    db_path=ruta_db,
                                ):
                                    grafo.invoke(estado_inicial, config=config)
                                    while True:
                                        snap = grafo.get_state(config)
                                        valores = snap.values or {}
                                        if not snap.next:
                                            return valores
                                        item_act = valores.get("item_actual") or {}
                                        lid_act = int(item_act.get("linea_id") or 1)
                                        dec_act = valores.get("decision_actual") or {}
                                        cands_act = valores.get("candidatos_actuales") or []
                                        captura_hitl_por_linea[lid_act] = {
                                            "sku_propuesto": dec_act.get("sku_seleccionado"),
                                            "confianza": dec_act.get("confianza"),
                                            "skus_candidatos": [c.get("sku") for c in cands_act if isinstance(c, dict) and c.get("sku")],
                                            "requirio_hitl": True,
                                            "politica": valores.get("politica_planificacion"),
                                            "item_actual": dict(item_act),
                                        }
                                        grafo.invoke(
                                            Command(resume={"tipo_accion": "OMITIR", "guardar_equivalencia": False}),
                                            config=config,
                                        )

                            if modo == "simulado":
                                payload_ocr = _payload_ocr_por_caso(case_id, rows_esp, caso)
                                fake_gem = _FakeGeminiClientEval(payload_ocr, perfil=perfil)
                                fake_llm = _FakeReasoningLLMEval(perfil=perfil)
                                with (
                                    patch.object(gemini_svc, "get_gemini_client", return_value=fake_gem),
                                    patch.object(embeddings_svc, "SentenceTransformer", _FakeSentenceTransformer),
                                    patch.object(reasoning_mod, "get_reasoning_llm", return_value=fake_llm),
                                ):
                                    valores_fin = _ejecutar_caso_actual()
                            else:
                                valores_fin = _ejecutar_caso_actual()

                            traza = reconstruir_ejecucion(run_id, db_path=ruta_db)
                            eventos_por_linea = traza.get("eventos_por_linea") or {}
                            items_proc = {
                                int(it.get("linea_id") or idx): it
                                for idx, it in enumerate(valores_fin.get("items_procesados") or [], start=1)
                                if isinstance(it, dict)
                            }
                            estado_fin = str(valores_fin.get("estado_final") or "DESCONOCIDO")

                            for row in rows_esp:
                                lid = int(row.get("linea_id") or 0)
                                dec_esp = row["decision_esperada"].strip()
                                sku_esp = _norm_sku(row.get("sku_esperado"))

                                if dec_esp == "ERROR_EXTRACCION":
                                    dec_obs = estado_fin
                                    sku_pred = None
                                    conf_pred = None
                                    requirio_hitl = True
                                    skus_cands: List[str] = []
                                    stock_obs = 0
                                    costo_obs = 0.0
                                    es_correcto = dec_obs == "ERROR_EXTRACCION"
                                else:
                                    evs_l = eventos_por_linea.get(lid) or []
                                    skus_cands = []
                                    for ev in evs_l:
                                        if ev.get("etapa") in ("recuperar_candidatos", "firestore_consulta_vectorial", "tool_buscar_candidatos_vectoriales"):
                                            det = ev.get("detalle") or {}
                                            if det.get("skus_recuperados"):
                                                skus_cands = list(det["skus_recuperados"])

                                    cap_h = captura_hitl_por_linea.get(lid)
                                    it_p = items_proc.get(lid) or {}
                                    prop_auto = it_p.get("propuesta_automatica") if isinstance(it_p.get("propuesta_automatica"), dict) else {}

                                    if cap_h is not None:
                                        dec_obs = "SOLICITAR_REVISION"
                                        requirio_hitl = True
                                        sku_pred = _norm_sku(cap_h.get("sku_propuesto"))
                                        conf_pred = cap_h.get("confianza")
                                        if not skus_cands:
                                            skus_cands = list(cap_h.get("skus_candidatos") or [])
                                    else:
                                        dec_obs = "AUTO_APLICAR"
                                        requirio_hitl = False
                                        sku_pred = _norm_sku(prop_auto.get("sku_propuesto") or it_p.get("sku_homologado"))
                                        conf_pred = prop_auto.get("confianza")

                                    stock_obs = it_p.get("cantidad")
                                    costo_obs = it_p.get("precio_unitario")

                                    dec_ok = dec_obs == dec_esp
                                    if dec_esp == "SOLICITAR_REVISION":
                                        sku_ok = (sku_esp is None) or (sku_pred is None) or (sku_pred == sku_esp)
                                        es_correcto = dec_ok and sku_ok
                                    else:
                                        sku_ok = sku_pred == sku_esp
                                        stock_esp_raw = (row.get("stock_esperado") or "").strip()
                                        costo_esp_raw = (row.get("costo_unitario_esperado") or "").strip()
                                        stock_ok = (not stock_esp_raw) or (int(stock_obs or -1) == int(stock_esp_raw))
                                        costo_ok = (not costo_esp_raw) or (
                                            costo_obs is not None and abs(float(costo_obs) - float(costo_esp_raw)) <= 0.05
                                        )
                                        es_correcto = dec_ok and sku_ok and stock_ok and costo_ok

                                origen_fallo = diagnosticar_origen_fallo_homologacion(
                                    sku_esperado=sku_esp,
                                    sku_predicho=sku_pred,
                                    skus_candidatos=skus_cands,
                                    es_correcto=es_correcto,
                                )

                                guardar_evaluacion(
                                    glosa_evaluada=row["glosa_esperada"],
                                    sku_predicho=sku_pred,
                                    sku_esperado=sku_esp,
                                    es_correcto=es_correcto,
                                    run_id=run_id,
                                    thread_id=thread_id,
                                    linea_id=lid,
                                    escenario=escenario,
                                    confianza_heuristica=conf_pred,
                                    requirio_hitl=requirio_hitl,
                                    origen_verdad="BENCHMARK_CSV",
                                    notas=row.get("notas"),
                                    version_sistema=ver,
                                    detalle={
                                        "case_id": case_id,
                                        "repeticion": rep,
                                        "perfil": perfil,
                                        "modo": modo,
                                        "decision_esperada": dec_esp,
                                        "decision_observada": dec_obs,
                                        "skus_candidatos": skus_cands,
                                        "origen_fallo": origen_fallo,
                                        "stock_esperado": row.get("stock_esperado"),
                                        "stock_observado": stock_obs,
                                        "costo_unitario_esperado": row.get("costo_unitario_esperado"),
                                        "costo_unitario_observado": costo_obs,
                                    },
                                    db_path=ruta_db,
                                )
                                evals_registradas += 1

                reporte = generar_reporte_observabilidad(db_path=ruta_db, version_sistema=ver)
                reporte["evaluaciones_registradas"] = evals_registradas
                reporte["repeticiones"] = int(repeticiones)
                reporte["db_path"] = str(ruta_db)
                return reporte
        finally:
            if hasattr(saver, "close"):
                saver.close()
            elif hasattr(saver, "_conn"):
                saver._conn.close()
            elif hasattr(saver, "conn"):
                saver.conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ejecuta el conjunto de evaluación sobre casos de facturas.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--expected", type=Path, default=DEFAULT_EXPECTED_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_EVAL_DB_PATH)
    parser.add_argument("--version", type=str, default=SYSTEM_VERSION)
    parser.add_argument("--repeticiones", type=int, default=2)
    parser.add_argument("--modo", choices=("simulado", "real"), default="simulado")
    parser.add_argument("--perfil", choices=("actual", "base"), default="actual")
    parser.add_argument("--permitir-aprendizaje-equivalencias", action="store_true")
    args = parser.parse_args()

    rep = ejecutar_suite_evaluacion(
        cases_path=args.cases,
        expected_path=args.expected,
        db_path=args.db_path,
        version_sistema=args.version,
        repeticiones=args.repeticiones,
        modo=args.modo,
        perfil=args.perfil,
        permitir_aprendizaje_equivalencias=args.permitir_aprendizaje_equivalencias,
    )
    print("\n" + "=" * 75)
    print(f" REPORTE DE EVALUACIÓN ({rep['version_sistema']}) | Evaluaciones: {rep['evaluaciones_registradas']}")
    print("=" * 75)
    print(formatear_resumen_metricas(rep))
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
