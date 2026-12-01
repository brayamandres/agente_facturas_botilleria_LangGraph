import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image, UnidentifiedImageError
from colorist import BgColor
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import GOOGLE_API_KEY, DATA_OPTIMIZADO_DIR, DEFAULT_GEMINI_MODELS
from src.observability.events import registrar_operacion

# ============================================================================
# ESQUEMAS PYDANTIC DE EXTRACCIÓN (IE1, IE2 e IE5)
# ============================================================================

class ItemFacturaExtraido(BaseModel):
    """Esquema de validación para una línea de ítem extraída de la factura."""
    nombre_glosa: Optional[str] = Field(default=None, description="Glosa o descripción original del ítem")
    formato: Optional[str] = Field(default=None, description="Formato, calibre o empaque si existe (ej: 750cc, Pack x6)")
    cantidad: Optional[Any] = Field(default=None, description="Cantidad leída en la factura (debe validarse como entero estricto)")
    unidades: Optional[Any] = Field(default=None, description="Unidades por bulto/pack contenidas")
    es_pack: Optional[bool] = Field(default=None, description="Indica si es un bulto/pack o ítem unitario")
    precio_unitario: Optional[Any] = Field(default=None, description="Precio unitario o por pack listado en la factura")
    tipo_precio: Optional[str] = Field(default=None, description="POR_PACK | POR_UNIDAD | AMBIGUO")
    linea_id: Optional[int] = Field(default=None, description="Identificador correlativo de línea")


class FacturaExtraidaSchema(BaseModel):
    """Esquema de validación para el documento completo de factura."""
    proveedor: Optional[str] = Field(default=None, description="Nombre o razón social del proveedor")
    numero_factura: Optional[str] = Field(default=None, description="Folio o número de la factura")
    items: List[ItemFacturaExtraido] = Field(default_factory=list, description="Lista de ítems extraídos")
    tipo_documento: Optional[str] = Field(default="FACTURA", description="Tipo de documento detectado")
    es_documento_valido: bool = Field(default=True, description="Indica si corresponde a un documento formal")
    motivo_sin_items: Optional[str] = Field(default=None, description="Motivo si la factura no tiene ítems comerciales")
    estado_extraccion: Optional[str] = Field(default="OK", description="Estado de extracción: OK, DOC_SIN_ITEMS o ERROR_EXTRACCION")


def validar_esquema_extraccion(datos_raw: Any) -> Dict[str, Any]:
    """
    Valida y normaliza la extracción multimodal de una factura contra el esquema Pydantic
    (encabezado, lista de ítems, cantidades y precios).
    Distingue explícitamente entre:
    - 'OK': Documento válido con encabezado e ítems detectados.
    - 'DOC_SIN_ITEMS': Documento formal detectado (proveedor o folio legible), pero sin líneas comerciales.
    - 'ERROR_EXTRACCION': Fallo de lectura/OCR, JSON corrupto o imagen ilegible sin datos mínimos.
    """
    if not isinstance(datos_raw, dict):
        return {
            "proveedor": None,
            "numero_factura": None,
            "items": [],
            "tipo_documento": "DESCONOCIDO",
            "es_documento_valido": False,
            "motivo_sin_items": "La respuesta de extracción no es un diccionario válido.",
            "estado_extraccion": "ERROR_EXTRACCION",
        }

    if datos_raw.get("estado_extraccion") == "ERROR_EXTRACCION":
        return {
            "proveedor": datos_raw.get("proveedor"),
            "numero_factura": datos_raw.get("numero_factura"),
            "items": [],
            "tipo_documento": datos_raw.get("tipo_documento") or "ILEGIBLE",
            "es_documento_valido": False,
            "motivo_sin_items": datos_raw.get("motivo_sin_items") or "Extracción multimodal fallida.",
            "estado_extraccion": "ERROR_EXTRACCION",
        }

    try:
        esquema = FacturaExtraidaSchema(**datos_raw)
        res_dict = esquema.model_dump()
    except Exception as e:
        return {
            "proveedor": str(datos_raw.get("proveedor") or "") or None,
            "numero_factura": str(datos_raw.get("numero_factura") or "") or None,
            "items": [],
            "tipo_documento": "INVALIDO",
            "es_documento_valido": False,
            "motivo_sin_items": f"Error de validación contra esquema de factura: {e}",
            "estado_extraccion": "ERROR_EXTRACCION",
        }

    proveedor = res_dict.get("proveedor")
    folio = res_dict.get("numero_factura")
    items = res_dict.get("items") or []

    tiene_encabezado = bool(
        (proveedor and str(proveedor).strip().lower() not in ["none", "null", "s/f", "n/a", "desconocido", ""])
        or (folio and str(folio).strip().lower() not in ["none", "null", "s/f", "n/a", ""])
    )

    if not items:
        if tiene_encabezado:
            res_dict["estado_extraccion"] = "DOC_SIN_ITEMS"
            res_dict["motivo_sin_items"] = (
                res_dict.get("motivo_sin_items")
                or "Documento formal detectado con encabezado, pero sin ítems comerciales."
            )
        else:
            res_dict["estado_extraccion"] = "ERROR_EXTRACCION"
            res_dict["motivo_sin_items"] = "No se detectó encabezado legible ni ítems comerciales en el documento."
    else:
        res_dict["estado_extraccion"] = "OK"

    return res_dict

PROMPT_EXTRACCION = """Rol: Eres un asistente experto en lectura y extracción de datos de facturas de distribuidores de licores en Chile.

Tarea: Extrae el encabezado y el detalle de ítems comprados en la factura de la imagen.

Formato de salida (JSON estricto):
{
  "proveedor": "Nombre del proveedor o null",
  "numero_factura": "Número o folio de la factura o null",
  "items": [
    {
      "nombre_glosa": "Glosa o descripción original del ítem",
      "formato": "Formato, calibre o empaque si existe (ej: 750cc, Pack x6) o null",
      "cantidad": 0,
      "unidades": 0,
      "es_pack": false,
      "precio_unitario": 0,
      "tipo_precio": "POR_PACK | POR_UNIDAD | AMBIGUO | null"
    }
  ]
}

Restricciones:
- No inventes ni asumas datos ausentes (usa null).
- Conserva la glosa original del proveedor sin normalizar ni corregir ortografía.
- Devuelve únicamente el objeto JSON sin explicaciones adicionales.
- Si alguno de los items corresponde a costo de transporte, flete o despacho, ignóralo.
- En el campo 'unidades', indica el número exacto de unidades individuales contenidas por cada bulto/pack (ej: 6 si es pack de 6, 12 si es caja de 12; si es unitario suelto, 1; si es un bulto pero el número de unidades es ilegible o desconocido, usa null).
- En 'es_pack', indica true si el ítem corresponde a un pack, bulto, caja, sixpack, display o fardo; false si es unitario; null si es dudoso.
- En 'tipo_precio', indica 'POR_PACK' si el precio listado en la columna de la factura corresponde al bulto/pack completo, 'POR_UNIDAD' si ya viene expresado por cada botella/lata individual, o 'AMBIGUO' si la factura no lo aclara.
"""

_gemini_client = None

def get_gemini_client():
    """Retorna la instancia del cliente Google Gemini."""
    global _gemini_client
    if _gemini_client is None:
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY no está configurada en el archivo .env.")
        _gemini_client = genai.Client(api_key=GOOGLE_API_KEY)
    return _gemini_client


def _clasificar_error_gemini(exc: Exception) -> str:
    """Clasifica una excepción durante preprocesamiento o llamada a google-genai."""
    if isinstance(exc, FileNotFoundError):
        return "ARCHIVO_NO_ENCONTRADO"
    if isinstance(exc, json.JSONDecodeError):
        return "JSON_INVALIDO"
    if isinstance(exc, (UnidentifiedImageError, OSError)):
        return "IMAGEN_CORRUPTA_O_ILEGIBLE"
    msg = str(exc).lower()
    if isinstance(exc, TimeoutError) or "timeout" in msg or "deadline" in msg:
        return "TIMEOUT_API"
    if "429" in msg or "quota" in msg or "rate" in msg or "resource_exhausted" in msg:
        return "CUOTA_AGOTADA"
    if "401" in msg or "403" in msg or "api_key" in msg or "permission" in msg:
        return "ERROR_AUTENTICACION"
    if "404" in msg or "not found" in msg:
        return "MODELO_NO_DISPONIBLE"
    return type(exc).__name__


def _extraer_uso_sdk_gemini(respuesta: Any) -> Optional[Dict[str, Any]]:
    """Extrae metadatos de uso reportados por el SDK `google-genai`, soportando objetos o diccionarios."""
    usage = getattr(respuesta, "usage_metadata", None)
    if usage is None:
        return None

    def _leer_campo(*nombres: str) -> Optional[int]:
        for nombre in nombres:
            val = usage.get(nombre) if isinstance(usage, dict) else getattr(usage, nombre, None)
            if val is not None and not isinstance(val, bool):
                try:
                    return int(val)
                except (ValueError, TypeError):
                    continue
        return None

    prompt_toks = _leer_campo("prompt_token_count", "input_tokens")
    cand_toks = _leer_campo("candidates_token_count", "output_tokens")
    total_toks = _leer_campo("total_token_count", "total_tokens")
    thoughts_toks = _leer_campo("thoughts_token_count")
    cached_toks = _leer_campo("cached_content_token_count")

    uso: Dict[str, Any] = {}
    if prompt_toks is not None:
        uso["prompt_token_count"] = prompt_toks
    if cand_toks is not None:
        uso["candidates_token_count"] = cand_toks
    if total_toks is not None:
        uso["total_token_count"] = total_toks
    elif prompt_toks is not None or cand_toks is not None:
        uso["total_token_count"] = int(prompt_toks or 0) + int(cand_toks or 0)
    if thoughts_toks is not None:
        uso["thoughts_token_count"] = thoughts_toks
    if cached_toks is not None:
        uso["cached_content_token_count"] = cached_toks
    return uso or None


def preprocesar_imagen_factura(ruta_imagen, max_size=(1280, 720)):
    """
    Optimiza la imagen de la factura redimensionándola manteniendo el aspect ratio
    para reducir consumo de ancho de banda y latencia sin perder legibilidad OCR.
    Registra dimensiones originales, finales y resultado en observabilidad.

    Args:
        ruta_imagen (str | Path): Ruta local o URL de la imagen de la factura.
        max_size (tuple[int, int], optional): Tamaño máximo (ancho, alto) para redimensionar. Default es (1280, 720).
    Returns:
        Path: Ruta de la imagen optimizada.
    """
    ruta_original = Path(ruta_imagen)
    with registrar_operacion(
        etapa="gemini_preprocesar_imagen",
        detalle_inicial={"archivo": ruta_original.name, "max_size": list(max_size)},
    ) as span:
        if not ruta_original.exists():
            msg = f"No se encontró la imagen de factura en: {ruta_original}"
            span.set_resultado("ERROR", tipo_error="ARCHIVO_NO_ENCONTRADO", mensaje_error=msg)
            raise FileNotFoundError(msg)

        try:
            with Image.open(ruta_original) as src_img:
                ancho_orig, alto_orig = src_img.size
                formato_img = src_img.format
                img = src_img.copy()
        except Exception as exc_img:
            span.set_resultado(
                "ERROR",
                tipo_error=_clasificar_error_gemini(exc_img),
                mensaje_error=str(exc_img),
                detalle={"archivo": ruta_original.name},
            )
            raise

        try:
            img.thumbnail(max_size)
            ancho_fin, alto_fin = img.size
            ruta_salida = DATA_OPTIMIZADO_DIR / f"opt_{ruta_original.name}"
            img.save(ruta_salida)
        except Exception as exc_save:
            span.set_resultado(
                "ERROR",
                tipo_error=_clasificar_error_gemini(exc_save),
                mensaje_error=str(exc_save),
                detalle={
                    "archivo": ruta_original.name,
                    "dimensiones_originales": {"ancho": ancho_orig, "alto": alto_orig},
                },
            )
            raise
        finally:
            img.close()

        span.set_resultado(
            "OK",
            detalle={
                "archivo": ruta_original.name,
                "dimensiones_originales": {"ancho": ancho_orig, "alto": alto_orig},
                "dimensiones_finales": {"ancho": ancho_fin, "alto": alto_fin},
                "redimensionada": (ancho_orig, alto_orig) != (ancho_fin, alto_fin),
                "bytes_original": ruta_original.stat().st_size,
                "bytes_final": ruta_salida.stat().st_size,
                "formato": formato_img,
            },
        )
        return ruta_salida


def extraer_datos_factura(ruta_imagen):
    """
    Lee visualmente la factura con Gemini y devuelve los datos estructurados en un diccionario.
    Instrumenta el preprocesamiento y cada intento directo al SDK `google-genai`.

    Args:
        ruta_imagen (str | Path): Ruta local o URL de la imagen de la factura a procesar.
    Returns:
        dict: Diccionario con los datos extraídos de la factura, incluyendo proveedor, número de factura y lista de ítems.
    """
    ruta_optimizada = preprocesar_imagen_factura(ruta_imagen)

    try:
        client = get_gemini_client()
    except Exception as exc_cli:
        with registrar_operacion(
            etapa="gemini_vision_ocr",
            numero_intento=1,
            detalle_inicial={"archivo": Path(ruta_imagen).name, "proveedor_sdk": "google-genai"},
        ) as span_cli:
            span_cli.set_resultado(
                "ERROR",
                tipo_error="CREDENCIALES_FALTANTES" if isinstance(exc_cli, ValueError) else _clasificar_error_gemini(exc_cli),
                mensaje_error=str(exc_cli),
                detalle={"exito": False},
            )
        raise

    imagen = Image.open(ruta_optimizada)
    try:
        for idx_intento, modelo in enumerate(DEFAULT_GEMINI_MODELS, start=1):
            with registrar_operacion(
                etapa="gemini_vision_ocr",
                modelo=modelo,
                numero_intento=idx_intento,
                detalle_inicial={"archivo": Path(ruta_imagen).name, "proveedor_sdk": "google-genai"},
            ) as span:
                try:
                    respuesta = client.models.generate_content(
                        model=modelo,
                        contents=[PROMPT_EXTRACCION, imagen],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                                disable=True
                            )
                        )
                    )
                    uso_sdk = _extraer_uso_sdk_gemini(respuesta)
                    if uso_sdk is not None:
                        span.set_tokens(
                            entrada=uso_sdk.get("prompt_token_count"),
                            salida=uso_sdk.get("candidates_token_count"),
                            total=uso_sdk.get("total_token_count"),
                        )

                    texto_resp = getattr(respuesta, "text", None)
                    if not isinstance(texto_resp, str) or not texto_resp.strip():
                        span.set_resultado(
                            "ERROR",
                            tipo_error="RESPUESTA_VACIA",
                            mensaje_error="Respuesta vacía del SDK google-genai.",
                            detalle={
                                "exito": False,
                                "modelo": modelo,
                                "intento": idx_intento,
                                "uso_reportado": uso_sdk is not None,
                                "uso_sdk": uso_sdk,
                            },
                        )
                        continue

                    datos_raw = json.loads(texto_resp)
                    validado = validar_esquema_extraccion(datos_raw)
                    estado_ext = validado.get("estado_extraccion", "OK")
                    es_exito = estado_ext != "ERROR_EXTRACCION"
                    span.set_resultado(
                        estado_ext,
                        detalle={
                            "exito": es_exito,
                            "total_items": len(validado.get("items") or []),
                            "folio": validado.get("numero_factura"),
                            "uso_reportado": uso_sdk is not None,
                            "uso_sdk": uso_sdk,
                        },
                        tipo_error="ERROR_EXTRACCION" if not es_exito else None,
                        mensaje_error=validado.get("motivo_sin_items") if not es_exito else None,
                    )
                    return validado
                except Exception as e:
                    tipo_err = _clasificar_error_gemini(e)
                    span.set_resultado(
                        "ERROR",
                        tipo_error=tipo_err,
                        mensaje_error=str(e),
                        detalle={
                            "exito": False,
                            "modelo": modelo,
                            "intento": idx_intento,
                        },
                    )
                    print(f"{BgColor.WHITE}[Gemini Service]{BgColor.OFF} Aviso en modelo '{modelo}' ({tipo_err}): {e}. Probando siguiente modelo...")
    finally:
        imagen.close()

    return validar_esquema_extraccion({
        "proveedor": None,
        "numero_factura": None,
        "items": [],
        "tipo_documento": "ILEGIBLE",
        "es_documento_valido": False,
        "motivo_sin_items": "No fue posible extraer los datos de la factura con los modelos de Gemini configurados.",
        "estado_extraccion": "ERROR_EXTRACCION",
    })
