"""
Módulo de Privacidad, Seguridad y Uso Responsable para Observabilidad (IE8 / IL3.3).

Filtra y enmascara automáticamente datos sensibles, credenciales y PII (RUT chilenos,
correos electrónicos, teléfonos, tarjetas bancarias validadas con Luhn y rutas locales con
usuario del sistema operativo) antes de persistir eventos en SQLite o emitir trazas externas,
cumpliendo con principios de minimización de datos (Ley 19.628 / Ley 21.719).
"""
import hashlib
import re
from typing import Any, Dict, Optional, Tuple


# Patrones compilados de detección de datos sensibles
_PATRON_RUT_FORMATEADO = re.compile(r"\b\d{1,2}\.\d{3}\.\d{3}-[\dkK]\b")
_PATRON_RUT_SIMPLE = re.compile(r"(?<!\d)\b\d{7,8}-[\dkK]\b")
_PATRON_EMAIL = re.compile(r"\b[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+\b")
_PATRON_TELEFONO = re.compile(
    r"(?<!\w)(?:\+?56\s*9\s*\d{4}\s*\d{4}|\+56\s*[2-9]\s*\d{7,8})(?!\w)"
)
_PATRON_CREDENCIAL = re.compile(
    r"(?:AIza[0-9A-Za-z\-_]{20,}|gsk_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z\-_]{20,}"
    r"|lsv2_[0-9A-Za-z_]{20,}|Bearer\s+[A-Za-z0-9\-._~+/]+=*)"
)
_PATRON_RUTA_WIN_BACKSLASH = re.compile(r"([A-Za-z]:\\Users\\)([^\\/\s\"']+)", re.IGNORECASE)
_PATRON_RUTA_WIN_SLASH = re.compile(r"([A-Za-z]:/Users/)([^/\s\"']+)", re.IGNORECASE)
_PATRON_RUTA_UNIX = re.compile(r"(/(?:Users|home)/)([^/\s\"']+)")
_PATRON_TARJETA_CANDIDATA = re.compile(r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)")

_CLAVES_CREDENCIALES = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "credential",
    "private_key",
    "authorization",
)
_CLAVES_PII = (
    "rut_cliente",
    "rut_receptor",
    "rut_vendedor",
    "email",
    "correo",
    "telefono",
    "celular",
    "direccion_particular",
)


def _es_tarjeta_luhn_valida(numero_sucio: str) -> bool:
    """Valida mediante algoritmo de Luhn si una secuencia de 13-19 dígitos es una tarjeta."""
    digitos = [int(c) for c in numero_sucio if c.isdigit()]
    if not (13 <= len(digitos) <= 19):
        return False
    suma = 0
    par = False
    for d in reversed(digitos):
        if par:
            d *= 2
            if d > 9:
                d -= 9
        suma += d
        par = not par
    return suma % 10 == 0


def _es_clave_sensible(clave: str) -> Optional[str]:
    """
    Determina si el nombre de una clave representa una credencial o dato PII.
    Preserva explícitamente métricas numéricas de tokens ('tokens_*', 'total_tokens').
    """
    c_lower = clave.strip().lower()
    if c_lower.startswith("tokens_") or c_lower in ("total_tokens", "token_usage"):
        return None

    if c_lower == "token" or any(pat in c_lower for pat in _CLAVES_CREDENCIALES):
        return "credencial"
    if "token" in c_lower and not any(k in c_lower for k in ("tokens_", "total_tokens", "token_count")):
        return "credencial"
    if any(pat in c_lower for pat in _CLAVES_PII):
        return "pii"
    return None


def _sanitizar_texto_con_conteo(texto: str) -> Tuple[str, Dict[str, int]]:
    """Aplica todas las reglas de enmascaramiento sobre una cadena y contabiliza hallazgos."""
    conteos = {
        "rut": 0,
        "email": 0,
        "telefono": 0,
        "credencial": 0,
        "ruta_usuario": 0,
        "tarjeta": 0,
        "clave_sensible": 0,
    }
    resultado = texto

    resultado, n_cred = _PATRON_CREDENCIAL.subn("[CREDENCIAL_PROTEGIDA]", resultado)
    conteos["credencial"] += n_cred

    resultado, n_email = _PATRON_EMAIL.subn("[EMAIL_PROTEGIDO]", resultado)
    conteos["email"] += n_email

    resultado, n_rut1 = _PATRON_RUT_FORMATEADO.subn("[RUT_PROTEGIDO]", resultado)
    resultado, n_rut2 = _PATRON_RUT_SIMPLE.subn("[RUT_PROTEGIDO]", resultado)
    conteos["rut"] += n_rut1 + n_rut2

    resultado, n_tel = _PATRON_TELEFONO.subn("[TELEFONO_PROTEGIDO]", resultado)
    conteos["telefono"] += n_tel

    def _reemplazar_usuario_ruta(match: re.Match) -> str:
        if match.group(2) == "[USUARIO]":
            return match.group(0)
        conteos["ruta_usuario"] += 1
        return f"{match.group(1)}[USUARIO]"

    resultado = _PATRON_RUTA_WIN_BACKSLASH.sub(_reemplazar_usuario_ruta, resultado)
    resultado = _PATRON_RUTA_WIN_SLASH.sub(_reemplazar_usuario_ruta, resultado)
    resultado = _PATRON_RUTA_UNIX.sub(_reemplazar_usuario_ruta, resultado)

    def _reemplazar_tarjeta(match: re.Match) -> str:
        candidato = match.group(0)
        if _es_tarjeta_luhn_valida(candidato):
            conteos["tarjeta"] += 1
            return "[TARJETA_PROTEGIDA]"
        return candidato

    resultado = _PATRON_TARJETA_CANDIDATA.sub(_reemplazar_tarjeta, resultado)
    return resultado, conteos


def _acumular_conteos(destino: Dict[str, int], origen: Dict[str, int]) -> None:
    for k, v in origen.items():
        if k != "total_filtrados":
            destino[k] = destino.get(k, 0) + int(v)


def _sanitizar_recursivo(
    datos: Any,
    profundidad_actual: int,
    profundidad_max: int,
    conteos: Dict[str, int],
) -> Any:
    if datos is None or isinstance(datos, (bool, int, float)):
        return datos

    if isinstance(datos, str):
        limpio, sub_conteos = _sanitizar_texto_con_conteo(datos)
        _acumular_conteos(conteos, sub_conteos)
        return limpio

    if profundidad_actual >= profundidad_max:
        texto_recortado = str(datos)
        limpio, sub_conteos = _sanitizar_texto_con_conteo(texto_recortado)
        _acumular_conteos(conteos, sub_conteos)
        return limpio

    if isinstance(datos, dict):
        salida: Dict[Any, Any] = {}
        for k, v in datos.items():
            clave_str = str(k)
            tipo_clave = _es_clave_sensible(clave_str)
            if tipo_clave == "credencial" and v is not None:
                conteos["clave_sensible"] += 1
                salida[k] = "[CREDENCIAL_PROTEGIDA]"
            elif tipo_clave == "pii" and v is not None:
                conteos["clave_sensible"] += 1
                salida[k] = "[DATO_SENSIBLE_PROTEGIDO]"
            else:
                salida[k] = _sanitizar_recursivo(v, profundidad_actual + 1, profundidad_max, conteos)
        return salida

    if isinstance(datos, list):
        return [_sanitizar_recursivo(el, profundidad_actual + 1, profundidad_max, conteos) for el in datos]

    if isinstance(datos, tuple):
        return [_sanitizar_recursivo(el, profundidad_actual + 1, profundidad_max, conteos) for el in datos]

    limpio, sub_conteos = _sanitizar_texto_con_conteo(str(datos))
    _acumular_conteos(conteos, sub_conteos)
    return limpio


def inspeccionar_y_sanitizar(datos: Any, profundidad_max: int = 6) -> Tuple[Any, Dict[str, int]]:
    """
    Sanitiza recursivamente cualquier dato (texto, diccionario o lista) y retorna
    la estructura limpia junto con el desglose de datos sensibles filtrados.
    """
    conteos = {
        "rut": 0,
        "email": 0,
        "telefono": 0,
        "credencial": 0,
        "ruta_usuario": 0,
        "tarjeta": 0,
        "clave_sensible": 0,
    }
    sanitizado = _sanitizar_recursivo(datos, 0, profundidad_max, conteos)
    conteos["total_filtrados"] = sum(conteos.values())
    return sanitizado, conteos


def sanitizar_texto(texto: Optional[str]) -> Optional[str]:
    """Filtra y enmascara datos sensibles en un texto opcional."""
    if texto is None:
        return None
    limpio, _ = _sanitizar_texto_con_conteo(str(texto))
    return limpio


def sanitizar_estructura(datos: Any, profundidad_max: int = 6) -> Any:
    """Filtra recursivamente datos sensibles en estructuras arbitrarias."""
    sanitizado, _ = inspeccionar_y_sanitizar(datos, profundidad_max=profundidad_max)
    return sanitizado


def generar_hash_identificador(valor: str, prefijo: str = "anon") -> str:
    """Genera un seudónimo determinístico SHA-256 truncado a 12 caracteres hexadecimales."""
    digest = hashlib.sha256(str(valor).encode("utf-8")).hexdigest()[:12]
    return f"{prefijo}_{digest}"
