import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Desactivar trazado remoto en entorno de pruebas offline antes de cargar módulos
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage
from langgraph.types import Command

import main as main_mod
import src.agent.graph as graph_mod
import src.config as config_mod
import src.services.checkpointer as checkpointer_mod
import src.tools.reasoning_tools as reasoning_mod
from src.services.checkpointer import get_sqlite_checkpointer
from src.observability import (
    aplicar_politica_retencion,
    calcular_metricas_consistencia,
    calcular_metricas_errores,
    calcular_metricas_latencia,
    calcular_metricas_precision,
    calcular_metricas_privacidad,
    calcular_metricas_recursos,
    configurar_observabilidad_activa,
    generar_reporte_observabilidad,
    guardar_evaluacion,
    guardar_evento,
    iniciar_traza_ejecucion,
    inspeccionar_y_sanitizar,
    listar_ejecuciones,
    listar_eventos,
    reconstruir_ejecucion,
    reconstruir_hilo,
    registrar_operacion,
    sanitizar_texto,
    usar_db_observabilidad,
)


def _cerrar_saver(saver):
    if saver is None:
        return
    if hasattr(saver, "close"):
        saver.close()
    elif hasattr(saver, "_conn"):
        saver._conn.close()
    elif hasattr(saver, "conn"):
        saver.conn.close()


def test_1_separacion_sqlite_y_esquema_eventos():
    """Verifica separación física de checkpoints.sqlite y observability.sqlite y todos los campos exigidos."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_db = tmp / "checkpoints.sqlite"
        obs_db = tmp / "observability.sqlite"

        saver = get_sqlite_checkpointer(db_path=ckpt_db)
        try:
            with usar_db_observabilidad(obs_db):
                run_id = iniciar_traza_ejecucion(thread_id="tid-sep-01", ruta_imagen="data/factura1.png")
                with registrar_operacion(
                    etapa="extraer",
                    run_id=run_id,
                    thread_id="tid-sep-01",
                    linea_id=None,
                    modelo="gemini-3.5-flash",
                    numero_intento=1,
                    version_sistema="2.0.0",
                ) as span:
                    time.sleep(0.015)
                    span.set_tokens(entrada=120, salida=45)
                    span.set_resultado("OK", detalle={"folio": "7700"})

                assert ckpt_db.exists()
                assert obs_db.exists()
                assert ckpt_db.resolve() != obs_db.resolve()

                eventos = listar_eventos(run_id=run_id)
                assert len(eventos) == 1
                ev = eventos[0]
                campos_obligatorios = [
                    "event_id",
                    "run_id",
                    "thread_id",
                    "linea_id",
                    "etapa",
                    "fecha_hora",
                    "duracion_ms",
                    "resultado",
                    "tipo_error",
                    "modelo",
                    "numero_intento",
                    "version_sistema",
                ]
                for campo in campos_obligatorios:
                    assert campo in ev, f"Falta campo '{campo}' en evento"

                assert ev["run_id"] == run_id
                assert ev["thread_id"] == "tid-sep-01"
                assert ev["etapa"] == "extraer"
                assert ev["duracion_ms"] >= 10.0
                assert ev["fecha_hora"] != ev["fecha_hora_fin"] or isinstance(ev["fecha_hora"], str)
                assert ev["tokens_entrada"] == 120
                assert ev["tokens_salida"] == 45
                assert ev["tokens_total"] == 165
                assert ev["memoria_rss_mb"] is not None
                assert ev["version_sistema"] == "2.0.0"

                # Verificar tablas independientes en ambas bases SQLite
                conn_obs = sqlite3.connect(str(obs_db))
                try:
                    tablas_obs = {
                        r[0]
                        for r in conn_obs.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                finally:
                    conn_obs.close()
                assert {"ejecuciones", "eventos", "evaluaciones"}.issubset(tablas_obs)
                assert "sesiones_facturas" not in tablas_obs
        finally:
            _cerrar_saver(saver)


def test_2_privacidad_y_filtrado_datos_sensibles():
    """Verifica que PII, rutas locales y credenciales sean enmascaradas sin alterar SKUs ni métricas de tokens."""
    with tempfile.TemporaryDirectory() as tmpdir:
        obs_db = Path(tmpdir) / "observability.sqlite"
        with usar_db_observabilidad(obs_db):
            texto_crudo = (
                "Cliente RUT 12.345.678-9 y 76543210-K, email juan.perez@botilleria.cl, "
                "tel +56 9 8765 4321, archivo C:\\Users\\Seba\\Desktop\\factura.png, "
                "key AIzaSyDummyKey1234567890ABCDEFG, groq gsk_1234567890abcdefghijklmnop. "
                "Producto SKU PIS-CAP-35 folio 7700."
            )
            limpio_txt = sanitizar_texto(texto_crudo)
            assert "12.345.678-9" not in limpio_txt
            assert "76543210-K" not in limpio_txt
            assert "juan.perez@botilleria.cl" not in limpio_txt
            assert "8765 4321" not in limpio_txt
            assert "\\Seba\\" not in limpio_txt
            assert "AIzaSyDummy" not in limpio_txt
            assert "gsk_123456" not in limpio_txt
            assert "PIS-CAP-35" in limpio_txt
            assert "7700" in limpio_txt

            carga_limpia, conteos = inspeccionar_y_sanitizar({
                "api_key": "sk-secret12345678901234567890",
                "tokens_entrada": 250,
                "tokens_total": 300,
                "ruta_unix": "/home/operador/docs/f1.png",
            })
            assert carga_limpia["api_key"] == "[CREDENCIAL_PROTEGIDA]"
            assert carga_limpia["tokens_entrada"] == 250
            assert carga_limpia["tokens_total"] == 300
            assert "/[USUARIO]" in carga_limpia["ruta_unix"]
            assert conteos["total_filtrados"] >= 2

            run_id = iniciar_traza_ejecucion(thread_id="tid-priv-01", ruta_imagen=r"C:\Users\Seba\facturas\f1.png")
            guardar_evento(
                {
                    "run_id": run_id,
                    "thread_id": "tid-priv-01",
                    "etapa": "extraer",
                    "duracion_ms": 12.5,
                    "resultado": "ERROR",
                    "tipo_error": "AuthError",
                    "mensaje_error": "Fallo con Bearer abcdefghijklmnopqrstuvwxyz1234 para RUT 11.222.333-4",
                    "detalle": {
                        "rut_cliente": "11.222.333-4",
                        "sku": "PIS-CAP-35",
                        "tokens_entrada": 100,
                    },
                }
            )

            ev = listar_eventos(run_id=run_id)[0]
            assert "11.222.333-4" not in (ev["mensaje_error"] or "")
            assert "abcdefghijklmnopqrstuvwxyz1234" not in (ev["mensaje_error"] or "")
            assert ev["detalle"]["rut_cliente"] == "[DATO_SENSIBLE_PROTEGIDO]"
            assert ev["detalle"]["sku"] == "PIS-CAP-35"
            assert ev["detalle"]["tokens_entrada"] == 100
            assert ev["datos_sensibles_filtrados"] >= 3

            priv = calcular_metricas_privacidad()
            assert priv["datos_sensibles_filtrados"] >= 3


def test_3_reconstruccion_completa_ejecucion_e2e_langgraph():
    """
    Comprobación obligatoria: ejecuta una factura multi-ítem con pausa HITL y reanudación,
    y verifica que la ejecución completa se reconstruye ordenando sus eventos y relacionándolos
    mediante run_id, thread_id, parent_event_id, event_id y linea_id.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_db = tmp / "checkpoints.sqlite"
        obs_db = tmp / "observability.sqlite"
        saver = get_sqlite_checkpointer(db_path=ckpt_db)

        fake_ocr = lambda args: {
            "proveedor": "CCU CHILE",
            "numero_factura": "9001",
            "items": [
                {"nombre_glosa": "PISCO CAPEL 35 750", "formato": "750cc", "cantidad": 2, "unidades": 6, "precio_unitario": 3500},
                {"nombre_glosa": "LICOR MISTERIOSO 700", "formato": "700cc", "cantidad": 1, "unidades": 1, "precio_unitario": 7900},
            ],
        }
        fake_dup = lambda args: {"es_duplicada": False, "estado_verificacion": "VERIFICADA_NUEVA", "mensaje": "OK"}
        fake_cand = lambda args: [
            {"sku": "PIS-CAP-35", "nombre": "Pisco Capel 35", "formato": "750cc", "precio_costo_actual": 3500, "similitud_vectorial": 0.94},
        ]

        class FakeLLM:
            model_name = "openai/gpt-oss-120b"

            def invoke(self, _messages):
                return AIMessage(
                    content='{"sku_seleccionado": "PIS-CAP-35", "confianza": 0.96, "justificacion": "Exacto", "requiere_revision": false}',
                    usage_metadata={"input_tokens": 180, "output_tokens": 40, "total_tokens": 220},
                )

        def fake_razonar_dispatch(args):
            if "MISTERIOSO" in args["glosa_factura"]:
                return {"sku_seleccionado": None, "confianza": 0.25, "justificacion": "Sin match", "requiere_revision": True}
            return reasoning_mod.razonar_homologacion.func(
                glosa_factura=args["glosa_factura"],
                formato_factura=args.get("formato_factura"),
                candidatos=args.get("candidatos"),
            )

        try:
            with usar_db_observabilidad(obs_db):
                grafo = graph_mod.crear_grafo_agente(checkpointer=saver)
                thread_id = "tid-e2e-reconstruccion"
                config = {"configurable": {"thread_id": thread_id}}

                with (
                    patch.object(graph_mod, "extraer_factura_desde_imagen", SimpleNamespace(invoke=fake_ocr)),
                    patch.object(graph_mod, "consultar_duplicidad_factura", SimpleNamespace(invoke=fake_dup)),
                    patch.object(graph_mod, "consultar_equivalencia_proveedor", SimpleNamespace(invoke=lambda a: {"encontrada": False})),
                    patch.object(graph_mod, "buscar_candidatos_vectoriales", SimpleNamespace(invoke=fake_cand)),
                    patch.object(reasoning_mod, "get_reasoning_llm", return_value=FakeLLM()),
                    patch.object(graph_mod, "razonar_homologacion", SimpleNamespace(invoke=fake_razonar_dispatch)),
                    patch.object(graph_mod, "consultar_producto_por_sku", SimpleNamespace(invoke=lambda a: {"encontrado": True, "producto": {"sku": a["sku"], "precio_costo": 3500}})),
                    patch.object(graph_mod, "evaluar_variacion_costo", SimpleNamespace(invoke=lambda a: {"alerta": False, "variacion_porcentual": 0.0})),
                    patch.object(graph_mod, "actualizar_stock_y_costo", SimpleNamespace(invoke=lambda a: {"exito": True, "mensaje": "OK"})),
                    patch.object(graph_mod, "registrar_auditoria_factura", SimpleNamespace(invoke=lambda a: {"exito": True, "id_auditoria": "AUD-9001"})),
                ):
                    estado_inicial = {
                        "ruta_imagen": "data/factura1.png",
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
                    # Se detiene en HITL en la línea 2
                    grafo.invoke(estado_inicial, config=config)
                    snap = grafo.get_state(config)
                    assert len(snap.next) > 0
                    run_id = snap.values.get("run_id")
                    assert run_id

                    # Reanudar con decisión humana (confirmando SKU para línea 2)
                    res_final = grafo.invoke(
                        Command(resume={
                            "tipo_accion": "ACTUALIZAR_EXISTENTE",
                            "sku": "PIS-CAP-35",
                            "cantidad": 1,
                            "precio_costo": 7900.0,
                            "unidades_incluidas": True,
                        }),
                        config=config,
                    )
                    assert res_final["estado_final"] == "COMPLETADO"

                # Reconstrucción completa desde SQLite
                traza = reconstruir_ejecucion(run_id)
                integ = traza["integridad_traza"]
                assert integ["encontrada"] is True
                assert integ["run_id_consistente"] is True
                assert integ["thread_id_consistente"] is True
                assert integ["secuencia_estricta"] is True
                assert integ["sin_huerfanos_padre"] is True

                # Verificar orden de etapas reconstruido
                etapas = [ev["etapa"] for ev in traza["eventos"]]
                assert etapas[0] == "extraer"
                assert etapas[1] == "verificar_duplicidad"
                assert "llm_homologacion" in etapas
                assert "intervencion_humana" in etapas
                assert etapas[-1] == "registrar_auditoria"

                # Verificar relación padre -> hijo (`razonar_homologacion` -> `llm_homologacion`)
                evs_razonar_l1 = [
                    ev for ev in traza["eventos_por_linea"][1] if ev["etapa"] == "razonar_homologacion"
                ]
                assert len(evs_razonar_l1) == 1
                hijos_raz = traza["suboperaciones_por_padre"].get(evs_razonar_l1[0]["event_id"]) or []
                assert any(h["etapa"] == "llm_homologacion" and h["tokens_total"] == 220 for h in hijos_raz)

                # Verificar vínculo en reconstrucción por thread_id y evaluación HITL generada
                hilo = reconstruir_hilo(thread_id)
                assert hilo["total_ejecuciones"] == 1
                assert len(traza["evaluaciones"]) == 1
                assert traza["evaluaciones"][0]["origen_verdad"] == "OPERADOR_HITL"

                # Reporte consolidado sobre la ejecución real
                rep = generar_reporte_observabilidad()
                assert rep["recursos"]["tokens"]["tokens_total"] == 220
                assert rep["latencia"]["ejecuciones"]["conteo"] == 1
                assert rep["precision"]["operacion_autonoma"]["items_evaluados"] == 2
        finally:
            _cerrar_saver(saver)


def test_4_metricas_precision_consistencia_errores_latencia_y_recursos():
    """Verifica el cálculo exacto de métricas con variabilidad de datos, errores, reintentos y cuellos de botella."""
    with tempfile.TemporaryDirectory() as tmpdir:
        obs_db = Path(tmpdir) / "observability.sqlite"
        with usar_db_observabilidad(obs_db):
            r1 = iniciar_traza_ejecucion("t-m-1", "f1.png", version_sistema="2.0.0")
            # Eventos de latencia y error con reintento recuperado
            guardar_evento({
                "event_id": "e1",
                "run_id": r1,
                "thread_id": "t-m-1",
                "etapa": "extraer",
                "duracion_ms": 400.0,
                "resultado": "OK",
                "modelo": "gemini-3.5-flash",
                "tokens_entrada": 500,
                "tokens_salida": 100,
                "memoria_rss_mb": 180.5,
                "memoria_delta_mb": 12.0,
                "version_sistema": "2.0.0",
            })
            guardar_evento({
                "event_id": "e2",
                "run_id": r1,
                "thread_id": "t-m-1",
                "linea_id": 1,
                "etapa": "transaccion_firestore",
                "duracion_ms": 30.0,
                "resultado": "ERROR",
                "tipo_error": "RuntimeError",
                "numero_intento": 1,
                "memoria_rss_mb": 181.0,
                "memoria_delta_mb": 0.5,
                "version_sistema": "2.0.0",
            })
            guardar_evento({
                "event_id": "e3",
                "run_id": r1,
                "thread_id": "t-m-1",
                "linea_id": 1,
                "etapa": "transaccion_firestore",
                "duracion_ms": 20.0,
                "resultado": "OK",
                "numero_intento": 2,
                "memoria_rss_mb": 181.2,
                "memoria_delta_mb": 0.2,
                "version_sistema": "2.0.0",
            })

            # Evaluaciones con escenarios de variabilidad y glosa repetida para consistencia
            guardar_evaluacion("PISCO CAPEL 35", "PIS-CAP-35", "PIS-CAP-35", True, run_id=r1, escenario="nitida", confianza_heuristica=0.95, requirio_hitl=False)
            guardar_evaluacion("PISCO CAPEL 35", "PIS-CAP-35", "PIS-CAP-35", True, run_id=r1, escenario="nitida", confianza_heuristica=0.93, requirio_hitl=False)
            guardar_evaluacion("MST 35 BORROSO", "PIS-CAP-35", "PIS-MIS-35", False, run_id=r1, escenario="borrosa", confianza_heuristica=0.55, requirio_hitl=True)

            prec = calcular_metricas_precision()
            assert prec["total_evaluaciones"] == 3
            assert prec["aciertos"] == 2
            assert prec["precision_global"] == 0.6667
            assert prec["precision_autonoma"] == 1.0
            assert prec["precision_con_hitl"] == 0.0
            assert prec["desglose_por_escenario"]["nitida"]["precision"] == 1.0
            assert prec["desglose_por_escenario"]["borrosa"]["precision"] == 0.0

            cons = calcular_metricas_consistencia()
            assert cons["grupos_evaluados"] == 1
            assert cons["indice_consistencia_sku"] == 1.0
            assert cons["desviacion_estandar_confianza_media"] == 0.01

            errs = calcular_metricas_errores()
            assert errs["eventos_con_error"] == 1
            assert errs["frecuencia_por_tipo_error"]["RuntimeError"]["conteo"] == 1
            assert errs["reintentos"]["eventos_reintentados"] == 1
            assert errs["reintentos"]["recuperados_tras_reintento"] == 1

            lat = calcular_metricas_latencia()
            assert lat["cuellos_de_botella"][0]["etapa"] == "extraer"
            assert lat["por_modelo"]["gemini-3.5-flash"]["llamadas"] == 1

            rec = calcular_metricas_recursos()
            assert rec["tokens"]["tokens_total"] == 600
            assert rec["memoria_mb"]["rss_pico_mb"] == 181.2
            assert rec["memoria_mb"]["etapa_mayor_delta"] == "extraer"


def test_5_configuracion_retencion_y_langsmith():
    """Verifica toggles de observabilidad, modo de pruebas, retención y verificación opcional de LangSmith."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        obs_db = tmp / "observability_cfg.sqlite"

        # 1. Sin cuenta/clave de LangSmith debe operar localmente sin errores
        with patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "false", "LANGSMITH_API_KEY": ""}, clear=False):
            est_sin = config_mod.verificar_estado_langsmith(enviar_prueba=False)
            assert est_sin["habilitado"] is False
            assert est_sin["conectado"] is False
            assert est_sin["modo"] == "SOLO_LOCAL_SQLITE"

        # 2. Cuando LangSmith está habilitado, verifica envío de traza de prueba y sanitización en contexto dual
        llamadas_ls = {"created": 0, "flushed": 0, "read": 0, "hide_ok": False}

        class FakeLangSmithClient:
            def __init__(self, api_key=None, api_url=None, hide_inputs=None, hide_outputs=None, **kwargs):
                self.api_key = api_key
                self.api_url = api_url
                self.hide_inputs = hide_inputs
                self.hide_outputs = hide_outputs
                self.info = lambda: {"version": "fake-ls"}
                if callable(hide_inputs) and callable(hide_outputs):
                    muestra = hide_inputs({"rut_cliente": "11.222.333-4", "sku": "PIS-CAP-35"})
                    llamadas_ls["hide_ok"] = (
                        muestra.get("rut_cliente") == "[DATO_SENSIBLE_PROTEGIDO]"
                        and muestra.get("sku") == "PIS-CAP-35"
                    )

            def create_run(self, **kwargs):
                llamadas_ls["created"] += 1

            def flush(self):
                llamadas_ls["flushed"] += 1

            def read_run(self, run_id):
                llamadas_ls["read"] += 1
                return SimpleNamespace(id=run_id, url=f"https://smith.langchain.com/r/{run_id}")

            def list_projects(self, limit=1):
                return []

        fake_ls_mod = SimpleNamespace(Client=FakeLangSmithClient)
        with (
            patch.dict(os.environ, {"LANGCHAIN_TRACING_V2": "true", "LANGSMITH_API_KEY": "ls-key-test"}, clear=False),
            patch.dict(sys.modules, {"langsmith": fake_ls_mod}),
        ):
            est_con = config_mod.verificar_estado_langsmith(enviar_prueba=True)
            assert est_con["habilitado"] is True
            assert est_con["conectado"] is True
            assert est_con["modo"] == "DUAL_LOCAL_Y_LANGSMITH"
            assert est_con["run_id_prueba"]
            assert est_con["confirmada_lectura"] is True
            assert str(est_con["url_traza"]).startswith("https://smith.langchain.com/r/")
            assert llamadas_ls["created"] == 1
            assert llamadas_ls["read"] == 1
            assert llamadas_ls["hide_ok"] is True

            with config_mod.contexto_trazado_dual_langsmith() as activo:
                assert activo is True
            assert llamadas_ls["flushed"] == 2

        # 3. Activar/desactivar observabilidad local + TEST_MODE + política de retención
        test_db_env = tmp / "obs_test_mode.sqlite"
        with patch.dict(
            os.environ,
            {
                "TEST_MODE": "true",
                "OBSERVABILITY_DB_PATH": "",
                "OBSERVABILITY_TEST_DB_PATH": str(test_db_env),
            },
            clear=False,
        ):
            from src.observability import resolver_ruta_db
            assert resolver_ruta_db().resolve() == test_db_env.resolve()

        with usar_db_observabilidad(obs_db):
            with configurar_observabilidad_activa(False):
                rid_off = iniciar_traza_ejecucion("tid-off", "data/f1.png")
                with registrar_operacion("extraer", run_id=rid_off, thread_id="tid-off") as sp:
                    sp.set_resultado("OK")
                assert len(listar_ejecuciones()) == 0
                assert len(listar_eventos()) == 0

            # Registrar 4 ejecuciones y aplicar retención máx = 2
            runs = []
            for idx in range(4):
                rid = iniciar_traza_ejecucion(f"tid-ret-{idx}", f"data/f{idx}.png", escenario="retencion")
                with registrar_operacion("extraer", run_id=rid, thread_id=f"tid-ret-{idx}") as sp:
                    sp.set_resultado("OK")
                guardar_evaluacion(
                    f"GLOSA {idx}",
                    "SKU-1",
                    "SKU-1",
                    True,
                    run_id=rid,
                    thread_id=f"tid-ret-{idx}",
                )
                runs.append(rid)
                time.sleep(0.005)

            assert len(listar_ejecuciones()) == 4
            assert len(listar_eventos()) == 4

            dep = aplicar_politica_retencion(dias_retencion=0, max_registros=2)
            assert dep["ejecuciones_eliminadas"] >= 2
            restantes_ej = listar_ejecuciones()
            assert len(restantes_ej) == 2
            ids_restantes = {ej["run_id"] for ej in restantes_ej}
            assert runs[-1] in ids_restantes
            assert all(ev["run_id"] in ids_restantes for ev in listar_eventos())


def test_6_sesiones_pausa_esperando_intervencion_y_espera_humana():
    """
    Verifica Item 3:
    - Distinción thread_id (sesión) vs run_id (intento).
    - Pausa registra ESPERANDO_INTERVENCION (nunca ERROR ni COMPLETADO).
    - Reanudación vincula parent_run_id sin duplicar auditoría/ítems ni sumar espera humana a latencia.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_db = tmp / "checkpoints_sesiones.sqlite"
        obs_db = tmp / "observability_sesiones.sqlite"
        saver = get_sqlite_checkpointer(db_path=ckpt_db)
        try:
            grafo = graph_mod.crear_grafo_agente(checkpointer=saver)
            with (
                usar_db_observabilidad(obs_db),
                patch.object(checkpointer_mod, "CHECKPOINT_DB_PATH", ckpt_db),
                patch.object(graph_mod, "extraer_factura_desde_imagen", SimpleNamespace(invoke=lambda a: {
                    "proveedor": "Distribuidora Sesion SPA",
                    "numero_factura": "91001",
                    "items": [
                        {
                            "linea_id": 1,
                            "nombre_glosa": "PISCO CAPEL 35 GRAD",
                            "formato": "BOTELLA 750CC",
                            "cantidad": 2,
                            "unidades": 1,
                            "precio_unitario": 4100.0,
                        },
                    ],
                })),
                patch.object(graph_mod, "consultar_duplicidad_factura", SimpleNamespace(invoke=lambda a: {
                    "es_duplicada": False,
                    "estado_verificacion": "NUEVA",
                    "mensaje": "Factura nueva.",
                })),
                patch.object(graph_mod, "consultar_equivalencia_proveedor", SimpleNamespace(invoke=lambda a: {"encontrada": False})),
                patch.object(graph_mod, "buscar_candidatos_vectoriales", SimpleNamespace(invoke=lambda a: [
                    {"sku": "PIS-CAP-35", "nombre": "Pisco Capel 35 750cc", "precio_costo_actual": 3900, "similitud_vectorial": 0.88}
                ])),
                patch.object(graph_mod, "razonar_homologacion", SimpleNamespace(invoke=lambda a: {
                    "sku_seleccionado": "PIS-CAP-35",
                    "confianza": 0.62,
                    "justificacion": "Confianza moderada, requiere revisión.",
                    "requiere_revision": True,
                })),
                patch.object(graph_mod, "consultar_producto_por_sku", SimpleNamespace(invoke=lambda a: {
                    "encontrado": True,
                    "producto": {"sku": a["sku"], "precio_costo": 3900},
                })),
                patch.object(graph_mod, "evaluar_variacion_costo", SimpleNamespace(invoke=lambda a: {
                    "alerta": False,
                    "variacion_porcentual": 0.05,
                })),
                patch.object(graph_mod, "actualizar_stock_y_costo", SimpleNamespace(invoke=lambda a: {
                    "exito": True,
                    "mensaje": "Stock actualizado OK",
                })),
                patch.object(graph_mod, "guardar_equivalencia_proveedor", SimpleNamespace(invoke=lambda a: {"exito": False})),
                patch.object(graph_mod, "registrar_auditoria_factura", SimpleNamespace(invoke=lambda a: {
                    "exito": True,
                    "id_auditoria": "AUD-SES-01",
                })),
            ):
                # 1. Inicio de sesión que se pausa tras esperar ~35 ms en consola
                def fake_prompt_pausar(payload, permitir_pausa=True):
                    time.sleep(0.035)
                    return {"tipo_accion": "PAUSAR_SESION"}

                with patch.object(main_mod, "solicitar_decision_humana_consola", side_effect=fake_prompt_pausar):
                    res_pausa = main_mod.ejecutar_agente_factura(
                        Path("data/factura_hitl.png"),
                        grafo=grafo,
                        escenario="prueba_pausa_hitl",
                    )
                assert res_pausa is None

                ejecuciones_pausa = listar_ejecuciones()
                assert len(ejecuciones_pausa) == 1
                ej_1 = ejecuciones_pausa[0]
                thread_id = ej_1["thread_id"]
                run_1 = ej_1["run_id"]
                assert ej_1["estado_final"] == "ESPERANDO_INTERVENCION"
                assert ej_1["escenario"] == "prueba_pausa_hitl"

                # 2. Reanudación vinculada tras esperar ~35 ms en consola
                def fake_prompt_aprobar(payload, permitir_pausa=True):
                    time.sleep(0.035)
                    return {
                        "tipo_accion": "ACTUALIZAR_EXISTENTE",
                        "sku": "PIS-CAP-35",
                        "cantidad": 2,
                        "precio_costo": 4100.0,
                        "unidades_incluidas": True,
                    }

                with (
                    patch("builtins.input", return_value="1"),
                    patch.object(main_mod, "solicitar_decision_humana_consola", side_effect=fake_prompt_aprobar),
                ):
                    main_mod.reanudar_factura_pendiente(grafo=grafo, escenario="prueba_pausa_hitl")

                hilo = reconstruir_hilo(thread_id)
                assert hilo["total_ejecuciones"] == 2
                ej_inicial, ej_reanudacion = hilo["ejecuciones"][0], hilo["ejecuciones"][1]
                assert ej_inicial["run_id"] == run_1
                assert ej_inicial["estado_final"] == "ESPERANDO_INTERVENCION"
                assert ej_reanudacion["parent_run_id"] == run_1
                assert ej_reanudacion["estado_final"] == "COMPLETADO"
                assert ej_reanudacion["origen_intento"] == "REANUDACION"
                assert hilo["integridad_sesion"]["continuidad_vinculada"] is True
                assert hilo["integridad_sesion"]["espera_excluida_de_latencia"] is True
                assert hilo["espera_humana_total_ms"] >= 50.0

                # Verificar que NO se duplicaron auditoría ni extracción en el run de reanudación
                traza_2 = reconstruir_ejecucion(ej_reanudacion["run_id"])
                etapas_r2 = [ev["etapa"] for ev in traza_2["eventos"]]
                assert "extraer" not in etapas_r2
                assert etapas_r2.count("registrar_auditoria") == 1
                assert sum(1 for ev in hilo["eventos"] if ev["etapa"] == "registrar_auditoria") == 1

                # Verificar que la espera humana no contamina las latencias de procesamiento
                lat = calcular_metricas_latencia()
                assert lat["espera_humana"]["eventos_espera"] == 2
                assert lat["espera_humana"]["total_espera_ms"] >= 50.0
                for et_bad in ("respuesta_revision_humana", "espera_humana"):
                    assert et_bad not in lat["por_etapa"]
                assert lat["por_etapa"]["solicitud_revision_humana"]["tiempo_acumulado_ms"] == 0.0
        finally:
            _cerrar_saver(saver)


def test_7_errores_diccionario_wrapper_y_persistencia_prioridad_checkpoint():
    """
    Verifica Item 4:
    - Nodos envueltos registran errores devueltos en diccionarios sin excepción (`ERROR_EXTRACCION`, `ERROR_CONSULTA`, `exito=False`).
    - La prioridad de planificación se calcula en `node_planificar_item` y persiste tras reabrir el checkpoint SQLite.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_db = tmp / "checkpoints_p4.sqlite"
        obs_db = tmp / "observability_p4.sqlite"

        with usar_db_observabilidad(obs_db):
            # A. Errores en diccionarios sin excepción Python
            wrapped_extraer = graph_mod.envolver_nodo_observabilidad("extraer", graph_mod.node_extraer)
            with patch.object(
                graph_mod,
                "extraer_factura_desde_imagen",
                SimpleNamespace(invoke=lambda a: {"estado_extraccion": "ERROR_EXTRACCION", "error": "Imagen borrosa"}),
            ):
                res_ext = wrapped_extraer(
                    {"ruta_imagen": "data/ilegible.png", "mensajes_bitacora": []},
                    config={"configurable": {"thread_id": "t-err-dict", "run_id": "run-err-ext"}},
                )
                assert res_ext["estado_final"] == "ERROR_EXTRACCION"
            evs_ext = listar_eventos(run_id="run-err-ext", etapa="extraer")
            assert evs_ext[0]["resultado"] == "ERROR_EXTRACCION"
            assert evs_ext[0]["tipo_error"] == "ERROR_EXTRACCION"

            wrapped_dup = graph_mod.envolver_nodo_observabilidad("verificar_duplicidad", graph_mod.node_verificar_duplicidad)
            with patch.object(
                graph_mod,
                "consultar_duplicidad_factura",
                SimpleNamespace(invoke=lambda a: {
                    "es_duplicada": None,
                    "estado_verificacion": "ERROR_CONSULTA",
                    "error": "Timeout Firestore",
                    "mensaje": "Timeout Firestore",
                }),
            ):
                res_dup = wrapped_dup(
                    {"datos_factura": {"proveedor": "X", "numero_factura": "1"}, "mensajes_bitacora": []},
                    config={"configurable": {"thread_id": "t-err-dict", "run_id": "run-err-dup"}},
                )
                assert res_dup["estado_final"] == "ERROR"
            evs_dup = listar_eventos(run_id="run-err-dup", etapa="verificar_duplicidad")
            assert evs_dup[0]["resultado"] == "ERROR"
            assert evs_dup[0]["tipo_error"] == "ERROR_CONSULTA"

            wrapped_apl = graph_mod.envolver_nodo_observabilidad("aplicar_cambios", graph_mod.node_aplicar_cambios)
            with patch.object(
                graph_mod,
                "actualizar_stock_y_costo",
                SimpleNamespace(invoke=lambda a: {
                    "exito": False,
                    "error_transaccional": True,
                    "mensaje": "Contención transaccional simulada",
                }),
            ):
                wrapped_apl(
                    {
                        "datos_factura": {"proveedor": "X", "numero_factura": "1"},
                        "item_actual": {"linea_id": 1, "nombre_glosa": "A", "cantidad": 1, "unidades": 1, "precio_unitario": 1000},
                        "decision_actual": {"sku_seleccionado": "SKU-1", "confianza": 0.99},
                        "items_procesados": [],
                        "mensajes_bitacora": [],
                    },
                    config={"configurable": {"thread_id": "t-err-dict", "run_id": "run-err-apl"}},
                )
            evs_apl = listar_eventos(run_id="run-err-apl", etapa="aplicar_cambios")
            assert evs_apl[0]["resultado"] == "ERROR"
            assert evs_apl[0]["tipo_error"] == "ERROR_TRANSACCIONAL"

            # Nodo genérico devolviendo exito=False en diccionario
            wrapped_custom = graph_mod.envolver_nodo_observabilidad(
                "nodo_custom_test",
                lambda st, config=None: {"exito": False, "mensaje": "Fallo dict genérico"},
            )
            wrapped_custom({}, config={"configurable": {"thread_id": "t-err-dict", "run_id": "run-err-gen"}})
            evs_gen = listar_eventos(run_id="run-err-gen", etapa="nodo_custom_test")
            assert evs_gen[0]["resultado"] == "ERROR"
            assert evs_gen[0]["tipo_error"] == "OPERACION_FALLIDA"

            # B. Persistencia de `politica_planificacion` tras cerrar y reabrir checkpoint SQLite
            thread_ckpt = "t-plan-ckpt-01"
            cfg_ckpt = {"configurable": {"thread_id": thread_ckpt, "run_id": "run-plan-1"}}

            saver1 = get_sqlite_checkpointer(db_path=ckpt_db)
            try:
                grafo1 = graph_mod.crear_grafo_agente(checkpointer=saver1)
                with (
                    patch.object(graph_mod, "extraer_factura_desde_imagen", SimpleNamespace(invoke=lambda a: {
                        "proveedor": "Prov Plan SPA",
                        "numero_factura": "5500",
                        "items": [
                            {
                                "linea_id": 1,
                                "nombre_glosa": "VINO RESERVA 750",
                                "formato": "BOTELLA 750CC",
                                "cantidad": 2,
                                "unidades": 1,
                                "precio_unitario": 6000.0,
                            },
                        ],
                    })),
                    patch.object(graph_mod, "consultar_duplicidad_factura", SimpleNamespace(invoke=lambda a: {
                        "es_duplicada": False,
                        "estado_verificacion": "NUEVA",
                        "mensaje": "Nueva.",
                    })),
                    patch.object(graph_mod, "consultar_equivalencia_proveedor", SimpleNamespace(invoke=lambda a: {"encontrada": False})),
                    patch.object(graph_mod, "buscar_candidatos_vectoriales", SimpleNamespace(invoke=lambda a: [
                        {"sku": "VIN-RES-75", "nombre": "Vino Reserva 750cc", "precio_costo_actual": 3000, "similitud_vectorial": 0.96}
                    ])),
                    patch.object(graph_mod, "razonar_homologacion", SimpleNamespace(invoke=lambda a: {
                        "sku_seleccionado": "VIN-RES-75",
                        "confianza": 0.96,
                        "justificacion": "Coincidencia alta pero costo subió 100%.",
                        "requiere_revision": False,
                    })),
                    patch.object(graph_mod, "consultar_producto_por_sku", SimpleNamespace(invoke=lambda a: {
                        "encontrado": True,
                        "producto": {"sku": "VIN-RES-75", "precio_costo": 3000},
                    })),
                    patch.object(graph_mod, "evaluar_variacion_costo", SimpleNamespace(invoke=lambda a: {
                        "alerta": True,
                        "variacion_porcentual": 100.0,
                        "mensaje": "Aumento 100% en costo.",
                    })),
                ):
                    grafo1.invoke(
                        {
                            "ruta_imagen": "data/factura_plan.png",
                            "thread_id": thread_ckpt,
                            "run_id": "run-plan-1",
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
                        },
                        config=cfg_ckpt,
                    )
            finally:
                _cerrar_saver(saver1)

            # Reabrir desde un checkpointer nuevo sobre el mismo SQLite y comprobar la prioridad persistida
            saver2 = get_sqlite_checkpointer(db_path=ckpt_db)
            try:
                grafo2 = graph_mod.crear_grafo_agente(checkpointer=saver2)
                snap2 = grafo2.get_state({"configurable": {"thread_id": thread_ckpt}})
                pol = snap2.values.get("politica_planificacion")
                assert isinstance(pol, dict)
                assert pol.get("prioridad") == 4
                assert pol.get("ruta_grafo") == "intervencion_humana"
                assert any("[Planificación]" in m and "Prioridad 4" in m for m in snap2.values.get("mensajes_bitacora") or [])

                # Borde condicional de solo lectura debe mantener intacto el estado
                snapshot_previo = dict(pol)
                assert graph_mod.decidir_ruta_evaluacion(snap2.values) == "intervencion_humana"
                assert snap2.values["politica_planificacion"] == snapshot_previo
            finally:
                _cerrar_saver(saver2)


def test_8_gemini_groq_y_recuperacion_separada():
    """
    Verifica Item 5:
    - Gemini: preprocesamiento (dimensiones originales/finales), errores clasificados, intentos y uso SDK.
    - Groq/LLM: metadatos proveedor/modelo, captura cruda antes de JsonOutputParser, fallo JSON/validación y separación automática vs humana.
    - Recuperación semántica: carga inicial del modelo, generación embedding, consulta vectorial, SKUs y atribución de fallo.
    """
    import json
    from unittest.mock import MagicMock
    from PIL import Image
    import src.services.embeddings as emb_svc
    import src.services.gemini as gemini_svc
    import src.services.llm as llm_svc
    import src.tools.query_tools as query_mod
    from src.observability import (
        calcular_metricas_precision,
        contexto_ejecucion,
        diagnosticar_origen_fallo_homologacion,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        obs_db = tmp / "obs_item5.sqlite"
        opt_dir = tmp / "optimizado"
        opt_dir.mkdir(parents=True, exist_ok=True)
        img_grande = tmp / "factura_hd.png"
        Image.new("RGB", (2000, 1000), color="white").save(img_grande)

        with usar_db_observabilidad(obs_db):
            # 1. Gemini preprocesamiento + reintentos con fallback + usage SDK
            with contexto_ejecucion(thread_id="t-gem", run_id="run-gem-1"):
                class FakeGenModels:
                    def __init__(self):
                        self.llamadas = 0

                    def generate_content(self, model, contents, config=None):
                        self.llamadas += 1
                        if self.llamadas == 1:
                            return SimpleNamespace(text="{json_corrupto", usage_metadata=None)
                        return SimpleNamespace(
                            text=json.dumps({
                                "proveedor": "CCU CHILE",
                                "numero_factura": "9876",
                                "items": [{"nombre_glosa": "PISCO CAPEL", "cantidad": 2, "unidades": 1, "precio_unitario": 3500}],
                            }),
                            usage_metadata=SimpleNamespace(
                                prompt_token_count=410,
                                candidates_token_count=95,
                                total_token_count=505,
                            ),
                        )

                fake_client = SimpleNamespace(models=FakeGenModels())
                with (
                    patch.object(gemini_svc, "DATA_OPTIMIZADO_DIR", opt_dir),
                    patch.object(gemini_svc, "get_gemini_client", return_value=fake_client),
                ):
                    res_ext = gemini_svc.extraer_datos_factura(img_grande)
                    assert res_ext["estado_extraccion"] == "OK"

                evs_prep = listar_eventos(run_id="run-gem-1", etapa="gemini_preprocesar_imagen")
                assert len(evs_prep) == 1
                det_prep = evs_prep[0]["detalle"]
                assert det_prep["dimensiones_originales"] == {"ancho": 2000, "alto": 1000}
                assert det_prep["dimensiones_finales"]["ancho"] <= 1280
                assert det_prep["dimensiones_finales"]["alto"] <= 720
                assert det_prep["redimensionada"] is True

                evs_ocr = listar_eventos(run_id="run-gem-1", etapa="gemini_vision_ocr")
                assert len(evs_ocr) == 2
                assert evs_ocr[0]["numero_intento"] == 1
                assert evs_ocr[0]["tipo_error"] == "JSON_INVALIDO"
                assert evs_ocr[0]["detalle"]["exito"] is False
                assert evs_ocr[1]["numero_intento"] == 2
                assert evs_ocr[1]["tokens_total"] == 505
                assert evs_ocr[1]["detalle"]["exito"] is True

            # Imagen corrupta 0-bytes (data/a.jpg)
            with contexto_ejecucion(thread_id="t-gem-bad", run_id="run-gem-bad"):
                try:
                    gemini_svc.preprocesar_imagen_factura(PROJECT_ROOT / "data" / "a.jpg")
                    assert False, "Debió fallar con imagen de 0 bytes"
                except Exception:
                    pass
                evs_bad = listar_eventos(run_id="run-gem-bad", etapa="gemini_preprocesar_imagen")
                assert evs_bad[0]["tipo_error"] == "IMAGEN_CORRUPTA_O_ILEGIBLE"

            # 2. LLM Groq metadata + captura previa a JsonOutputParser
            with patch.object(llm_svc, "GROQ_API_KEY", "gsk_test_key"):
                llm_real = llm_svc.get_reasoning_llm(temperature=0.0)
                info = llm_svc.identificar_proveedor_y_modelo_llm(llm_real)
                assert info["proveedor"] == "groq"
                assert info["modelo"] == llm_svc.DEFAULT_GROQ_MODEL

            with contexto_ejecucion(thread_id="t-llm", run_id="run-llm-1"):
                cands = [{"sku": "SKU-A", "nombre": "Prod A", "similitud_vectorial": 0.9}]

                class FakeLLMJsonMal:
                    model_name = "openai/gpt-oss-120b"
                    metadata = {"proveedor": "groq", "modelo": "openai/gpt-oss-120b"}

                    def invoke(self, _m):
                        return AIMessage(content="no es json válido", usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60})

                with patch.object(reasoning_mod, "get_reasoning_llm", return_value=FakeLLMJsonMal()):
                    r_mal = reasoning_mod.razonar_homologacion.invoke({
                        "glosa_factura": "PROD A",
                        "candidatos": cands,
                    })
                    assert r_mal["sku_seleccionado"] is None
                    assert r_mal["requiere_revision"] is True

                evs_llm_mal = listar_eventos(run_id="run-llm-1", etapa="llm_homologacion")
                assert evs_llm_mal[0]["resultado"] == "ERROR_INTERPRETACION"
                assert evs_llm_mal[0]["tipo_error"] == "ERROR_INTERPRETACION_JSON"
                assert evs_llm_mal[0]["tokens_total"] == 60
                assert evs_llm_mal[0]["detalle"]["proveedor_llm"] == "groq"

                class FakeLLMSkuAlucinado:
                    model_name = "openai/gpt-oss-120b"
                    metadata = {"proveedor": "groq", "modelo": "openai/gpt-oss-120b"}

                    def invoke(self, _m):
                        return AIMessage(
                            content='{"sku_seleccionado": "SKU-INVENTADO", "confianza": 0.92, "justificacion": "Match", "requiere_revision": false}',
                            usage_metadata={"input_tokens": 80, "output_tokens": 20, "total_tokens": 100},
                        )

                with patch.object(reasoning_mod, "get_reasoning_llm", return_value=FakeLLMSkuAlucinado()):
                    r_aluc = reasoning_mod.razonar_homologacion.invoke({
                        "glosa_factura": "PROD A",
                        "candidatos": cands,
                    })
                    assert r_aluc["sku_seleccionado"] is None
                    assert r_aluc["requiere_revision"] is True

                evs_llm = listar_eventos(run_id="run-llm-1", etapa="llm_homologacion")
                assert evs_llm[1]["resultado"] == "ERROR_VALIDACION"
                assert evs_llm[1]["tipo_error"] == "SKU_FUERA_DE_CANDIDATOS"
                assert evs_llm[1]["detalle"]["sku_propuesto_crudo"] == "SKU-INVENTADO"
                assert evs_llm[1]["detalle"]["solicitud_revision"] is True

            # 3. Recuperación semántica medida en etapas separadas + diagnóstico de atribución de fallo
            prev_emb = emb_svc._embedding_model
            emb_svc._embedding_model = None
            try:
                class FakeSentTrans:
                    def __init__(self, name):
                        self.name = name

                    def encode(self, _txt):
                        return SimpleNamespace(tolist=lambda: [0.25] * 384)

                doc_mock = SimpleNamespace(
                    id="PIS-CAP-30-750",
                    to_dict=lambda: {"nombre": "Pisco Capel", "marca": "Capel", "formato": "750cc", "precio_costo": 3200, "precio_venta": 5490, "stock_actual": 10, "distancia_coseno": 0.12},
                )
                col_mock = MagicMock()
                col_mock.find_nearest.return_value.get.return_value = [doc_mock]

                with (
                    contexto_ejecucion(thread_id="t-vec", run_id="run-vec-1"),
                    patch.object(emb_svc, "SentenceTransformer", FakeSentTrans),
                    patch.object(query_mod, "get_productos_collection", return_value=col_mock),
                ):
                    res_1 = query_mod.buscar_candidatos_vectoriales.invoke({"glosa": "PISCO CAPEL", "formato": "750cc", "top_k": 3})
                    res_2 = query_mod.buscar_candidatos_vectoriales.invoke({"glosa": "PISCO CAPEL 30", "formato": "750cc", "top_k": 3})
                    assert len(res_1) == 1 and res_1[0]["sku"] == "PIS-CAP-30-750"
                    assert len(res_2) == 1

                evs_carga = listar_eventos(run_id="run-vec-1", etapa="embedding_carga_modelo")
                evs_emb = listar_eventos(run_id="run-vec-1", etapa="embedding_generar_vector")
                evs_fvec = listar_eventos(run_id="run-vec-1", etapa="firestore_consulta_vectorial")
                assert len(evs_carga) == 1  # Carga inicial solo una vez
                assert len(evs_emb) == 2    # Generación medida en ambas llamadas
                assert len(evs_fvec) == 2   # Consulta vectorial medida por separado
                assert evs_fvec[0]["detalle"]["cantidad_candidatos"] == 1
                assert evs_fvec[0]["detalle"]["skus_recuperados"] == ["PIS-CAP-30-750"]
            finally:
                emb_svc._embedding_model = prev_emb

            # Atribución de fallo: recuperación vs elección del modelo
            assert diagnosticar_origen_fallo_homologacion("SKU-NO-REC", "SKU-OTRO", ["SKU-OTRO"], False) == "FALLO_RECUPERACION"
            assert diagnosticar_origen_fallo_homologacion("SKU-BIEN", "SKU-OTRO", ["SKU-OTRO", "SKU-BIEN"], False) == "FALLO_SELECCION_MODELO"
            guardar_evaluacion("G1", "SKU-OTRO", "SKU-NO-REC", False, detalle={"skus_candidatos": ["SKU-OTRO"]})
            guardar_evaluacion("G2", "SKU-OTRO", "SKU-BIEN", False, detalle={"skus_candidatos": ["SKU-OTRO", "SKU-BIEN"]})
            prec_atrib = calcular_metricas_precision()
            assert prec_atrib["atribucion_fallos"]["fallo_recuperacion"] == 1
            assert prec_atrib["atribucion_fallos"]["fallo_seleccion_modelo"] == 1


def test_9_escrituras_reintentos_e_idempotencia_observabilidad():
    """
    Verifica Item 6:
    - Instrumentación de actualizar_stock_y_costo, registrar_nuevo_producto,
      guardar_equivalencia_proveedor y registrar_auditoria_factura.
    - Diferenciación entre MOVIMIENTO_APLICADO, MOVIMIENTO_YA_APLICADO, ESCRITURA_FALLIDA y REINTENTO_EXITOSO.
    - Un movimiento ya aplicado NO suma inventario ni se contabiliza como error.
    """
    from unittest.mock import MagicMock
    from google.cloud.firestore_v1.transaction import Transaction
    import src.tools.write_tools as write_mod
    from src.observability import calcular_metricas_escrituras, contexto_ejecucion

    with tempfile.TemporaryDirectory() as tmpdir:
        obs_db = Path(tmpdir) / "obs_item6.sqlite"
        with usar_db_observabilidad(obs_db), contexto_ejecucion(thread_id="t-w", run_id="run-w-1"):
            productos_db = {
                "SKU-W-1": {"nombre": "Pisco Test", "stock_actual": 10, "precio_costo": 3000}
            }
            movimientos_db = {}
            equivalencias_db = {}
            historial_docs = []

            class FakeSnap:
                def __init__(self, doc_id, data):
                    self.id = doc_id
                    self._d = dict(data) if data is not None else None
                    self.exists = data is not None

                def to_dict(self):
                    return dict(self._d) if self._d is not None else None

            class FakeDocRef:
                def __init__(self, store, did):
                    self._s = store
                    self.id = did

                def get(self, transaction=None):
                    return FakeSnap(self.id, self._s.get(self.id))

                def set(self, data):
                    self._s[self.id] = dict(data)

                def update(self, upd):
                    cur = dict(self._s[self.id])
                    for k, v in upd.items():
                        cn = type(v).__name__
                        if cn == "Increment":
                            cur[k] = cur.get(k, 0) + getattr(v, "value", getattr(v, "_value", 0))
                        elif cn == "ArrayUnion":
                            arr = list(cur.get(k) or [])
                            for e in getattr(v, "values", getattr(v, "_values", [])):
                                if e not in arr:
                                    arr.append(e)
                            cur[k] = arr
                        elif cn != "Sentinel":
                            cur[k] = v
                    self._s[self.id] = cur

            class FakeCol:
                def __init__(self, store):
                    self._s = store

                def document(self, did):
                    return FakeDocRef(self._s, str(did))

            col_prod = FakeCol(productos_db)
            col_mov = FakeCol(movimientos_db)
            col_eq = FakeCol(equivalencias_db)

            # A. Movimiento aplicado + movimiento ya aplicado (idempotente sin sumar stock ni error)
            with (
                patch.object(write_mod, "get_productos_collection", return_value=col_prod),
                patch.object(write_mod, "get_movimientos_collection", return_value=col_mov),
                patch.object(write_mod, "get_equivalencias_collection", return_value=col_eq),
                patch.object(write_mod, "generar_embedding", return_value=[0.1] * 384),
            ):
                r_ap = write_mod.actualizar_stock_y_costo.invoke({
                    "sku": "SKU-W-1",
                    "cantidad": 12,
                    "nuevo_costo": 3100,
                    "proveedor": "PROV1",
                    "folio_factura": "100",
                    "linea_id": 1,
                })
                assert r_ap["exito"] is True and r_ap["ya_aplicado"] is False
                assert productos_db["SKU-W-1"]["stock_actual"] == 22

                r_dup = write_mod.actualizar_stock_y_costo.invoke({
                    "sku": "SKU-W-1",
                    "cantidad": 12,
                    "nuevo_costo": 3100,
                    "proveedor": "PROV1",
                    "folio_factura": "100",
                    "linea_id": 1,
                })
                assert r_dup["exito"] is True and r_dup["ya_aplicado"] is True
                assert productos_db["SKU-W-1"]["stock_actual"] == 22

                # Producto nuevo + equivalencia (nueva y repetida)
                r_new = write_mod.registrar_nuevo_producto.invoke({
                    "sku": "SKU-W-NEW",
                    "nombre": "Nuevo Vino",
                    "marca": "Test",
                    "categoria": "Vinos",
                    "subcategoria": "Tinto",
                    "formato": "750cc",
                    "precio_costo": 2500,
                    "precio_venta": 4500,
                    "stock_inicial": 6,
                    "id_operacion": "PROV1::100::L2",
                })
                assert r_new["exito"] is True and not r_new["ya_aplicado"]

                r_eq1 = write_mod.guardar_equivalencia_proveedor.invoke({
                    "proveedor": "PROV1",
                    "glosa": "VINO NUEVO 750",
                    "sku": "SKU-W-NEW",
                })
                assert r_eq1["exito"] is True and not r_eq1["ya_aplicado"]
                r_eq2 = write_mod.guardar_equivalencia_proveedor.invoke({
                    "proveedor": "PROV1",
                    "glosa": "VINO NUEVO 750",
                    "sku": "SKU-W-NEW",
                })
                assert r_eq2["exito"] is True and r_eq2["ya_aplicado"] is True

                # Escritura fallida (SKU inexistente)
                r_fail = write_mod.actualizar_stock_y_costo.invoke({
                    "sku": "SKU-NO-EXISTE",
                    "cantidad": 5,
                    "nuevo_costo": 1000,
                    "id_operacion": "PROV1::100::L3",
                })
                assert r_fail["exito"] is False

            # B. Reintento exitoso en transacción Firestore (falla intento 1, éxito intento 2)
            class FakeTxClient:
                def transaction(self):
                    tx = MagicMock(spec=Transaction)
                    tx.update.side_effect = lambda ref, upd: ref.update(upd)
                    tx.set.side_effect = lambda ref, data: ref.set(data)
                    return tx

            col_tx_prod = FakeCol(productos_db)
            col_tx_prod._client = FakeTxClient()
            col_tx_mov = FakeCol(movimientos_db)
            intento_contador = {"n": 0}

            def mock_transactional_retry(fn):
                def wrapper(tx):
                    intento_contador["n"] += 1
                    if intento_contador["n"] == 1:
                        raise RuntimeError("Contención transitoria intento 1")
                    return fn(tx)
                return wrapper

            with (
                patch("firebase_admin.firestore.transactional", side_effect=mock_transactional_retry),
                patch.object(write_mod, "get_productos_collection", return_value=col_tx_prod),
                patch.object(write_mod, "get_movimientos_collection", return_value=col_tx_mov),
            ):
                r_retry = write_mod.actualizar_stock_y_costo.invoke({
                    "sku": "SKU-W-1",
                    "cantidad": 4,
                    "nuevo_costo": 3200,
                    "id_operacion": "PROV1::100::L4",
                })
                assert r_retry["exito"] is True
                assert r_retry["numero_intento"] == 2
                assert productos_db["SKU-W-1"]["stock_actual"] == 26

            # C. Reintento exitoso en auditoría (falla 1, éxito 2)
            col_aud = MagicMock()
            col_aud.add.side_effect = [
                RuntimeError("Timeout auditoría"),
                (None, SimpleNamespace(id="AUD-OK-1")),
            ]
            with patch.object(write_mod, "get_historial_collection", return_value=col_aud):
                r_aud = write_mod.registrar_auditoria_factura.invoke({
                    "folio": "100",
                    "proveedor": "PROV1",
                    "total_items": 2,
                    "items_procesados": [],
                    "estado": "COMPLETADO",
                })
                assert r_aud["exito"] is True
                assert r_aud["numero_intento"] == 2

            # Comprobar clasificaciones, errores e incremento de inventario en observability.sqlite
            evs_stock = listar_eventos(run_id="run-w-1", etapa="tool_actualizar_stock")
            resultados_stock = [e["resultado"] for e in evs_stock]
            assert resultados_stock == [
                "MOVIMIENTO_APLICADO",
                "MOVIMIENTO_YA_APLICADO",
                "ESCRITURA_FALLIDA",
                "REINTENTO_EXITOSO",
            ]
            assert evs_stock[1]["tipo_error"] is None
            assert evs_stock[1]["detalle"]["incremento_inventario"] == 0

            met_esc = calcular_metricas_escrituras()
            # 12 (SKU-W-1) + 6 (SKU-W-NEW) + 4 (retry SKU-W-1) = 22 (el ya aplicado NO suma otros 12)
            assert met_esc["unidades_inventario_ingresadas"] == 22
            assert met_esc["movimientos_ya_aplicados"] == 2  # stock dup + equivalencia dup
            assert met_esc["reintentos_exitosos"] == 2       # stock retry + auditoria retry
            assert met_esc["escrituras_fallidas"] == 1

            err_met = calcular_metricas_errores()
            # Solo 1 escritura fallida en tool_actualizar_stock + 1 fallo en transaccion_firestore intento 1 (nunca MOVIMIENTO_YA_APLICADO)
            assert err_met["errores_por_etapa"]["tool_guardar_equivalencia"]["errores"] == 0
            assert err_met["errores_por_etapa"]["tool_actualizar_stock"]["errores"] == 1


def test_10_evaluacion_comparacion_y_metricas_con_denominadores():
    """
    Verifica Item 7:
    - Base vacía retorna 'no disponible' en los indicadores sin denominadores válidos.
    - evaluation/run_evaluation.py ejecuta los casos en repeticiones controladas sin escrituras reales.
    - evaluation/compare_runs.py compara versión base vs modificada con denominadores explícitos.
    """
    from evaluation.compare_runs import comparar_versiones, formatear_comparacion
    from evaluation.run_evaluation import ejecutar_suite_evaluacion
    import src.services.embeddings as emb_svc
    from src.observability import calcular_tabla_metricas

    with tempfile.TemporaryDirectory() as tmpdir:
        obs_db = Path(tmpdir) / "obs_eval_test.sqlite"

        # 1. Base vacía -> 'no disponible'
        tabla_vacia = calcular_tabla_metricas(db_path=obs_db)
        for clave_ind in (
            "precision_automatica",
            "cobertura_automatica",
            "consistencia",
            "frecuencia_errores",
            "latencia",
            "recursos",
            "intervencion_humana",
        ):
            assert tabla_vacia[clave_ind]["disponible"] is False
            assert tabla_vacia[clave_ind]["texto"] == "no disponible"

        # 2. Ejecutar versión base (1.0.0-base) y modificada (2.0.0) con 2 repeticiones cada una
        prev_emb = emb_svc._embedding_model
        emb_svc._embedding_model = None
        try:
            rep_base = ejecutar_suite_evaluacion(
                db_path=obs_db,
                version_sistema="1.0.0-base",
                repeticiones=2,
                modo="simulado",
                perfil="base",
            )
            rep_mod = ejecutar_suite_evaluacion(
                db_path=obs_db,
                version_sistema="2.0.0",
                repeticiones=2,
                modo="simulado",
                perfil="actual",
            )
        finally:
            emb_svc._embedding_model = prev_emb

        assert rep_base["evaluaciones_registradas"] == 26  # 13 líneas esperadas x 2 repeticiones
        assert rep_mod["evaluaciones_registradas"] == 26

        # Comparación entre versiones y validación de todos los indicadores con denominadores
        comp = comparar_versiones(obs_db, version_base="1.0.0-base", version_modificada="2.0.0")
        txt_comp = formatear_comparacion(comp)
        assert "Precisión automática" in txt_comp
        assert "1.0.0-base" in txt_comp and "2.0.0" in txt_comp

        ind_mod = comp["comparacion_indicadores"]
        assert ind_mod["precision_automatica"]["base"]["valor"] < ind_mod["precision_automatica"]["modificada"]["valor"]
        assert ind_mod["precision_automatica"]["modificada"]["valor"] == 1.0
        assert ind_mod["precision_automatica"]["modificada"]["denominador"] == 12
        assert ind_mod["cobertura_automatica"]["modificada"]["denominador"] == 26
        assert ind_mod["consistencia"]["modificada"]["valor"] == 1.0
        assert ind_mod["consistencia"]["modificada"]["grupos_repetidos"] == 13
        assert ind_mod["intervencion_humana"]["modificada"]["denominador"] == 26
        assert ind_mod["frecuencia_errores"]["base"]["disponible"] is True
        assert ind_mod["latencia"]["base"]["disponible"] is True
        assert ind_mod["latencia"]["base"]["denominador"] == 14
        assert ind_mod["latencia"]["modificada"]["denominador"] == 14
        assert ind_mod["recursos"]["base"]["disponible"] is True
        assert ind_mod["recursos"]["modificada"]["tokens_total"] > ind_mod["recursos"]["base"]["tokens_total"]
        assert comp["atribucion_fallos"]["base"]["fallo_seleccion_modelo"] >= 2


if __name__ == "__main__":
    test_1_separacion_sqlite_y_esquema_eventos()
    print("[OK] Test 1: Separación de checkpoints.sqlite / observability.sqlite y esquema completo verificados.")
    test_2_privacidad_y_filtrado_datos_sensibles()
    print("[OK] Test 2: Privacidad (RUT, email, teléfono, rutas, API keys) preservando SKUs y tokens verificada.")
    test_3_reconstruccion_completa_ejecucion_e2e_langgraph()
    print("[OK] Test 3: Reconstrucción determinística E2E en LangGraph (interrupt + resume + parent_event_id) verificada.")
    test_4_metricas_precision_consistencia_errores_latencia_y_recursos()
    print("[OK] Test 4: Métricas de precisión, consistencia, errores/reintentos, latencia y recursos verificadas.")
    test_5_configuracion_retencion_y_langsmith()
    print("[OK] Test 5: Configuración (toggles, retención y verificación de LangSmith sin/con cuenta) verificada.")
    test_6_sesiones_pausa_esperando_intervencion_y_espera_humana()
    print("[OK] Test 6: Sesiones (thread_id vs run_id, ESPERANDO_INTERVENCION y separación de espera humana) verificadas.")
    test_7_errores_diccionario_wrapper_y_persistencia_prioridad_checkpoint()
    print("[OK] Test 7: Wrapper de nodos (errores en dict sin excepción) y persistencia de prioridad en checkpoint verificados.")
    test_8_gemini_groq_y_recuperacion_separada()
    print("[OK] Test 8: Instrumentación de Gemini SDK, Groq/LLM y recuperación semántica separada verificada.")
    test_9_escrituras_reintentos_e_idempotencia_observabilidad()
    print("[OK] Test 9: Escrituras, reintentos exitosos e idempotencia (sin sumar stock ni error) verificados.")
    test_10_evaluacion_comparacion_y_metricas_con_denominadores()
    print("[OK] Test 10: Suite de evaluación, comparación de versiones y 7 indicadores con denominadores verificados.")
    print("\nTODOS LOS TESTS DE OBSERVABILIDAD PASARON AL 100%")
