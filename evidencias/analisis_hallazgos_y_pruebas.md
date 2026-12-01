# Evidencia de Pruebas y Hallazgos de Observabilidad

Registro técnico objetivo obtenido al ejecutar las pruebas automatizadas (`tests/test_observability.py`), la suite de evaluación controlada (`evaluation/run_evaluation.py`), el comparador de versiones (`evaluation/compare_runs.py`) y la validación del dashboard (`dashboard.py`).

## 1. Evidencia de pruebas automatizadas (`tests/test_observability.py`)

Comando ejecutado:

```powershell
.\.venv\Scripts\python.exe tests\test_observability.py
```

Resultado: **10/10 pruebas aprobadas (`exit code 0`)**:

| Prueba | Alcance validado | Estado |
| --- | --- | --- |
| Test 1 | Separación `checkpoints.sqlite` / `observability.sqlite` y esquema completo | OK |
| Test 2 | Privacidad (RUT, email, teléfono, rutas, API keys) preservando SKUs y tokens | OK |
| Test 3 | Reconstrucción determinística E2E en LangGraph (`interrupt` + `resume` + `parent_event_id`) | OK |
| Test 4 | Métricas de precisión, consistencia, errores/reintentos, latencia y recursos | OK |
| Test 5 | Configuración, política de retención y verificación de LangSmith sin/con cuenta | OK |
| Test 6 | Continuidad de sesiones (`thread_id` vs `run_id`, `ESPERANDO_INTERVENCION` y espera humana separada) | OK |
| Test 7 | Wrapper de nodos (errores en dict sin excepción) y persistencia de prioridad en checkpoint | OK |
| Test 8 | Instrumentación de Gemini SDK (incluida imagen corrupta `data/a.jpg`), LLM y recuperación separada | OK |
| Test 9 | Escrituras, reintentos exitosos e idempotencia (sin duplicar stock ni sumar error falso) | OK |
| Test 10 | Suite de evaluación, comparación de versiones y 7 indicadores con denominadores | OK |

Además se validó `dashboard.py` con `streamlit.testing.v1.AppTest` sobre `data/observability_eval.sqlite` (vista general, filtro `2.0.0` y filtro `1.0.0-base`): **0 excepciones y 0 advertencias de PyArrow**, renderizando 23 métricas, 5 pestañas y 10 tablas.

---

## 2. Evaluación controlada: `1.0.0-base` vs. `2.0.0`

Comandos ejecutados:

```powershell
.\.venv\Scripts\python.exe evaluation\run_evaluation.py --version 1.0.0-base --perfil base --repeticiones 2
.\.venv\Scripts\python.exe evaluation\run_evaluation.py --version 2.0.0 --perfil actual --repeticiones 2
.\.venv\Scripts\python.exe evaluation\compare_runs.py --base 1.0.0-base --modificada 2.0.0
```

Cada versión ejecutó los 7 escenarios definidos en `evaluation/cases.csv` (13 líneas esperadas × 2 repeticiones = **26 evaluaciones** y **14 ejecuciones** por versión):

| Indicador | Base (`1.0.0-base`) | Actual (`2.0.0`) | Delta |
| --- | --- | --- | --- |
| Precisión automática | 80,0 % (8/10) | 100,0 % (12/12) | +20,00 % |
| Cobertura automática | 38,5 % (10/26) | 46,2 % (12/26) | +7,69 % |
| Consistencia | 100,0 % (26/26 en 13 grupos) | 100,0 % (26/26 en 13 grupos) | 0,00 % |
| Frecuencia de errores | 2,68 % (10/373 eventos) | 2,70 % (10/371 eventos) | +0,02 % |
| Latencia de procesamiento | 294,1 ms prom \| p95 = 716,0 ms (n = 14) | 358,2 ms prom \| p95 = 1027,5 ms (n = 14) | +64,1 ms |
| Recursos (tokens / llamadas / RAM) | 6.672 tok (24 llamadas con uso) \| 85/373 IA \| 494,68 MiB pico | 12.132 tok (36 llamadas con uso) \| 85/371 IA \| 495,12 MiB pico | — |
| Intervención humana (HITL) | 61,5 % (16/26) | 53,8 % (14/26) | -7,69 % |

---

## 3. Hallazgos observados en los registros y trazas (`2.0.0` vs. `1.0.0-base`)

### A. Cuellos de botella y efecto *cold-start* en latencia
- **Principal cuello de botella:** la etapa `recuperar_candidatos` concentra el **37,39 %** del tiempo raíz acumulado (`1.874,9 ms` en 24 ítems; `p50 = 40,4 ms`, `p95 = 66,9 ms`, `máx = 918,0 ms`), seguido por `extraer` con **29,25 %** (`1.466,6 ms` en 14 ejecuciones; `p50 = 58,0 ms`, `p95 = 311,6 ms`, `máx = 723,6 ms`) y `razonar_homologacion` con **12,05 %** (`604,2 ms`).
- **Impacto de arranque en frío (*cold-start*):** la primera ejecución (`CASE_01_r1`) tardó **`2.402,3 ms`**, mientras que la misma factura en la segunda repetición (`CASE_01_r2`) tardó **`137,4 ms`** (17,5× menos). Este pico inicial de inicialización explica el valor elevado de `p95` (`1.027,5 ms`).

### B. Tipificación de errores y comportamiento defensivo
- En `2.0.0` se registraron **10 eventos con error sobre 371 (`2,70 %`)**, todos esperados y contenidos correctamente sin caídas del flujo:
  - `DATOS_INVALIDOS_O_FALTANTES`: **4 eventos (40 %)** en `CASE_05` (cantidad fraccionaria `1.6` y caja con `unidades = null`), desviados a revisión humana (Prioridad 2).
  - `IMAGEN_CORRUPTA_O_ILEGIBLE`: **2 eventos (20 %)** en `gemini_preprocesar_imagen` sobre `data/a.jpg` (0 bytes, `CASE_06`).
  - `ERROR_EXTRACCION`: **4 eventos (40 %)** al propagar y auditar el rechazo de `CASE_06` en `extraer` y `registrar_auditoria`.

### C. Atribución de fallos entre versiones
- En `1.0.0-base` hubo **4 desaciertos** (`boleta_mixta_catalogo_y_nuevos` con 66,7 % y `homologacion_abreviaciones` con 50,0 %):
  - **2 `FALLO_SELECCION_MODELO`** (el SKU correcto sí estaba en los candidatos recuperados —`fallo_recuperacion = 0`—, pero el modelo seleccionó otro Gin).
  - **2 `DECISION_REVISION_INCORRECTA`** (abreviaciones válidas escaladas innecesariamente a HITL).
- En `2.0.0` la atribución bajó a **0 fallos**, aumentando la precisión automática en +20 puntos porcentuales y reduciendo la carga de revisión humana en -7,69 puntos porcentuales.

### D. Consumo de recursos (tokens y memoria)
- **Tokens (`2.0.0`):** `12.132` tokens totales (`9.000` entrada + `3.132` salida; promedio `866,57` tokens/ejecución):
  - `openai/gpt-oss-120b`: `6.672` tokens en 24 llamadas (`5.280` entrada / `1.392` salida).
  - `gemini-3.5-flash`: `5.460` tokens en 12 llamadas (`3.720` entrada / `1.740` salida), ahora visibles gracias a la captura de `usage_metadata` del SDK.
- **Memoria RAM (RSS):** promedio `491,07 MiB`, pico `495,12 MiB` (huella base de PyTorch/SentenceTransformers/LangGraph), con mayor incremento puntual de `+2,99 MiB` durante `gemini_preprocesar_imagen` (decodificación y redimensionamiento con PIL).
