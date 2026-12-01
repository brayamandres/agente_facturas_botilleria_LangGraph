# Boceto de Diseño: Arquitectura de Observabilidad y Dashboard

Este documento resume el diseño técnico del módulo de observabilidad (`src/observability/`), la suite de evaluación controlada (`evaluation/`) y el dashboard interactivo (`dashboard.py`) implementados para el agente de facturas.

## 1. Arquitectura de Observabilidad y Privacidad

```mermaid
flowchart TD
    subgraph Ejecucion["Ejecución del Agente (LangGraph)"]
        CLI["main.py (CLI interactivo)"] --> Grafo["StateGraph (11 nodos envueltos)"]
        Eval["evaluation/run_evaluation.py"] --> Grafo
        Grafo --> Tools["Servicios y Herramientas\n(Gemini Vision, Embeddings, LLM, Firestore)"]
    end

    subgraph Instrumentacion["Capa de Instrumentación (src/observability/)"]
        Grafo --> Events["events.py\nperf_counter(), tokens, RSS,\nparent_event_id, espera_humana_ms"]
        Tools --> Events
        Events --> Privacy["privacy.py\nSanitización PII/Credenciales\n(RUT, email, tel, tarjetas, rutas, API keys)"]
    end

    subgraph Persistencia["Persistencia Separada"]
        Grafo <--> Ckpt[("data/checkpoints.sqlite\nEstado mutable HITL")]
        Privacy --> ObsDB[("data/observability.sqlite\nTelemetría producción")]
        Privacy --> EvalDB[("data/observability_eval.sqlite\nEvaluación controlada")]
        Privacy -. "Opcional (hide_inputs/outputs)" .-> LS["LangSmith\nTrazado remoto sanitizado"]
    end

    subgraph Consumo["Análisis y Visualización"]
        ObsDB --> Metrics["metrics.py\n7 indicadores + cuellos de botella\n+ atribución de fallos"]
        EvalDB --> Metrics
        Metrics --> Dash["dashboard.py\nStreamlit + Plotly (IE4)"]
        Metrics --> Comp["evaluation/compare_runs.py\nContraste Base vs Actual"]
        Metrics --> PanelCLI["main.py Opción 7\nResumen rápido en consola"]
    end
```

## 2. Boceto de Interfaz del Dashboard (`dashboard.py`)

```text
+------------------------------------------------------------------------------------+
| [BARRA LATERAL]               DASHBOARD DE OBSERVABILIDAD - AGENTE DE FACTURAS     |
|                                                                                    |
| Base SQLite:                  +------------+ +------------+ +------------+ +-----+ |
| [observability_eval.sqlite]   | Precisión  | | Cobertura  | |Consistencia| |HITL | |
|                               | 100.0%     | | 46.2%      | | 100.0%     | |53.8%| |
| Versión del sistema:          +------------+ +------------+ +------------+ +-----+ |
| [Todas / 2.0.0 / 1.0.0-base]  +------------+ +------------+ +------------+ +-----+ |
|                               | Errores    | | Latencia   | | Tokens/RSS | | PII | |
| Escenario:                    | 2.70%      | | 358ms /p95 | |12.1k /495MB| |  0  | |
| [Todos / ...]                 +------------+ +------------+ +------------+ +-----+ |
|                                                                                    |
| [Recargar datos]              [Tab 1: Precisión y Errores]                         |
|                               [Tab 2: Latencia y Cuellos de Botella]               |
| Entorno: desarrollo           [Tab 3: Recursos y Privacidad]                       |
| Modo trazas: SOLO_LOCAL       [Tab 4: Comparación de Versiones]                    |
|                               [Tab 5: Inspector de Trazas (run_id)]                |
|                                                                                    |
|                               +-------------------------+ +----------------------+ |
|                               | Gráfico Plotly          | | Tabla / Desglose     | |
|                               | (exportable a PNG)      | | con denominadores    | |
|                               +-------------------------+ +----------------------+ |
+------------------------------------------------------------------------------------+
```

## 3. Modelo de Datos Analítico (`observability.sqlite`)

- **`ejecuciones`**: cabecera por intento (`run_id`, `thread_id`, `parent_run_id`, `version_sistema`, `entorno`, `escenario`, `duracion_total_ms`, `espera_humana_ms`, `estado_final`, `tokens_total`, `memoria_max_mb`, `datos_sensibles_filtrados`).
- **`eventos`**: trazas jerárquicas ordenadas (`event_id`, `run_id`, `parent_event_id`, `secuencia`, `linea_id`, `etapa`, `duracion_ms`, `resultado`, `tipo_error`, `modelo`, `numero_intento`, `tokens_entrada/salida/total`, `memoria_rss_mb`, `memoria_delta_mb`).
- **`evaluaciones`**: resultados contra *ground truth* (`eval_id`, `run_id`, `escenario`, `glosa_evaluada`, `sku_predicho`, `sku_esperado`, `es_correcto`, `confianza_heuristica`, `requirio_hitl`, `detalle_json`).
