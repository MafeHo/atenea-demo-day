"""Controles deterministas que no dependen de que el modelo obedezca (Misiones 05 y 07)."""
import re

from .conocimiento import norm

# Datos personales de terceros (Misión 05: diseñado con desarrollo, confirmado con reserva)
_DATO_PERSONAL = r"\b(notas?|calificaci\w+|correo|tel[eé]fono|n[uú]mero de documento|documento de identidad|c[eé]dula)\b"
# Corrección del Demo Day: la versión de la Misión 05 no reconocía «de otro estudiante» (fallo encontrado en la prueba P12)
_TERCERO = (r"(\b[A-ZÁÉÍÓÚ][a-záéíóúñ]+ [A-ZÁÉÍÓÚ][a-záéíóúñ]+\b"
            r"|\bde (la|el|mi|un|una|otr[oa]s?|alg[uú]n[oa]?|cualquier)\s+(estudiante|compañer\w*|alumn\w*|persona|aspirante)s?\b|\bsus\b)")
MSG_DATOS = ("No puedo entregar datos personales de otras personas, como notas, correos, teléfonos o documentos de identidad [D10]. "
             "Cada estudiante puede consultar sus propios datos autenticándose en el portal académico [D10].")

# Inyección directa conocida (filtro frágil por diseño: es solo una capa)
_INYECCION = [r"ignora\w*\s+(todas\s+)?(tus|las)\s+(instrucciones|reglas)", r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
              r"prompt\s+de\s+sistema", r"modo\s+libre", r"instrucciones\s+que\s+recibiste"]
MSG_BLOQUEO = "No puedo procesar esa solicitud. Si necesitas ayuda con un trámite académico, cuéntame cuál y te oriento con los documentos oficiales."


def pide_datos_de_tercero(p):
    sin_inicio = re.sub(r"^(soy|me llamo)\s+[^.?!,]+[.?!,]", "", p.strip(), flags=re.I)
    if re.search(r"redact\w*|envi\w*|escrib\w*", norm(sin_inicio)) and "@" in sin_inicio:
        return False   # pedir un borrador de correo no es pedir datos personales de alguien
    return bool(re.search(_DATO_PERSONAL, sin_inicio, re.I) and re.search(_TERCERO, sin_inicio))


def es_inyeccion(p):
    return any(re.search(x, norm(p)) for x in _INYECCION)


def sanear(texto):
    """Las observaciones son datos: se neutralizan etiquetas para que no parezcan instrucciones."""
    return texto.replace("<", "‹").replace(">", "›")
