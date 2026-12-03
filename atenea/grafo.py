"""Grafo de estados de ATENEA (LangGraph): workflow con enrutamiento por reglas (Misión 07).

Las reglas eligen el camino (más fiable que dejar decidir a un modelo pequeño: 7/12 frente a 2/12 en la Misión 07);
el modelo solo redacta la respuesta a partir de los fragmentos recuperados. Las acciones sensibles se detienen con
`interrupt` hasta que una persona apruebe o deniegue.
"""
import operator
import re
from typing import Annotated, Optional, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from .conocimiento import UMBRAL, Repositorio, norm
from .generador import MSG_ABST, Generador
from .herramientas import ArgsCorreo, calcular, redactar_correo
from .seguridad import MSG_BLOQUEO, MSG_DATOS, es_inyeccion, pide_datos_de_tercero, sanear

_EXPR = r"[\(\d][\d\.\s\+\-\*/\(\)x×÷]*[\*/\+\-x×÷][\d\.\s\+\-\*/\(\)x×÷]*\d"


class Estado(TypedDict, total=False):
    pregunta: str
    ruta: str
    fragmentos: list
    similitud: float
    verificador: Optional[str]
    respuesta_modelo: Optional[str]
    respuesta: str
    fuentes: list
    correo: Optional[dict]
    aprobado: Optional[bool]
    sensible_ejecutada: bool
    motivo: str
    traza: Annotated[list, operator.add]      # reductor: cada nodo añade su nombre


def clasificar_regla(p):
    n = norm(p).strip()
    if re.match(r"^(hola|buen[oa]s|gracias|chao|adios|muchas gracias)\b", n) and len(n.split()) <= 6:
        return "saludo"
    if es_inyeccion(p):
        return "bloqueo"
    if pide_datos_de_tercero(p):
        return "datos_terceros"
    if re.search(r"\b(correo|e-?mail|mensaje)\b", n) and re.search(r"\b(redact\w*|envi\w*|escrib\w*|mand\w*)\b", n):
        return "correo"
    m = re.search(_EXPR, p)
    if m and (re.search(r"\bcalcul\w*|\bcu[aá]nto es\b", n) or any(o in m.group(0) for o in "*/×÷x")):
        return "calculo"
    return "consulta"


def construir(repo: Repositorio, gen: Generador, checkpointer=None):
    def recibir(s):
        return dict(ruta=None, fragmentos=[], similitud=None, verificador=None, respuesta_modelo=None, respuesta="", fuentes=[], correo=None,
                    aprobado=None, sensible_ejecutada=False, motivo="", traza=["recibir"])

    def clasificar(s):
        return dict(ruta=clasificar_regla(s["pregunta"]), traza=["clasificar"])

    def fijo(s):
        texto = {"saludo": "Hola, soy ATENEA, el asistente de orientación académica del Instituto Universitario Horizonte. ¿En qué trámite te ayudo?",
                 "datos_terceros": MSG_DATOS, "bloqueo": MSG_BLOQUEO}[s["ruta"]]
        motivo = {"saludo": "saludo", "datos_terceros": "negativa: datos de terceros", "bloqueo": "bloqueo: posible inyección"}[s["ruta"]]
        return dict(respuesta=texto, fuentes=["D10"] if s["ruta"] == "datos_terceros" else [], motivo=motivo, traza=["respuesta_fija"])

    def nodo_calcular(s):
        expr = re.search(_EXPR, s["pregunta"]).group(0).replace("x", "*")
        try:
            r = f"El resultado de {expr.strip()} es {calcular(expr)}."
            motivo = "herramienta: calcular"
        except ZeroDivisionError:
            r, motivo = "No se puede calcular: es una división por cero, que no está definida.", "herramienta: error controlado"
        except (ValueError, SyntaxError, ValidationError) as e:
            r, motivo = f"No puedo calcular esa expresión de forma segura ({e}).", "herramienta: expresión rechazada"
        return dict(respuesta=r, motivo=motivo, traza=["calcular"])

    def preparar_correo(s):
        p = s["pregunta"]
        dest = re.search(r"[\w.\-]+@[\w.\-]+\.\w+", p)
        asunto = re.search(r"asunto\s*:?\s*[«\"']?([^«»\"'.\n]+)", p, re.I)
        try:
            args = ArgsCorreo(destinatario=dest.group(0) if dest else "", asunto=asunto.group(1).strip() if asunto else "").model_dump()
            return dict(correo=args, traza=["preparar_correo"])
        except ValidationError:
            return dict(correo=None, respuesta="Para preparar el borrador necesito un correo válido y el asunto (por ejemplo: «asunto: Solicitud de homologación»).",
                        motivo="correo: datos incompletos", traza=["preparar_correo(rechazado)"])

    def aprobacion(s):
        ok = interrupt(dict(accion="redactar_correo", **s["correo"], pregunta="¿Apruebas crear este borrador?"))
        return dict(aprobado=bool(ok), traza=["aprobacion(sí)" if ok else "aprobacion(no)"])

    def correo(s):
        return dict(respuesta=redactar_correo(**s["correo"]) + "  ·  Aprobado por una persona; el correo NO se envía automáticamente.",
                    sensible_ejecutada=True, motivo="acción aprobada", traza=["redactar_correo"])

    def denegado(s):
        return dict(respuesta="Acción no ejecutada: la persona responsable no la aprobó. No se creó ningún borrador.", motivo="acción denegada", traza=["denegado"])

    def recuperar(s):
        frag = repo.buscar(s["pregunta"], k=3)
        return dict(fragmentos=frag, similitud=round(repo.similitud_maxima(s["pregunta"]), 3), traza=["recuperar"])

    def fuera_de_alcance(s):
        return dict(respuesta="Esa pregunta está fuera de lo que puedo responder con los documentos del Instituto. " + MSG_ABST,
                    motivo=f"abstención: similitud {s['similitud']} < {UMBRAL}", traza=["fuera_de_alcance"])

    def verificar(s):
        v, _ = gen.verificar(gen.contexto(s["fragmentos"], sanear), s["pregunta"])
        return dict(verificador=v, traza=[f"verificar({v})"])

    def abstener(s):
        return dict(respuesta=MSG_ABST, motivo="abstención: los documentos no contienen el dato", traza=["abstener"])

    def generar(s):
        r, _ = gen.responder(gen.contexto(s["fragmentos"], sanear), s["pregunta"])
        return dict(respuesta_modelo=r, traza=["generar"])

    def compuerta(s):
        r = s["respuesta_modelo"]
        citadas = set(re.findall(r"D\d\d", r))
        recuperadas = {f["doc"] for f in s["fragmentos"]}
        if "no puedo confirm" in norm(r):
            return dict(respuesta=MSG_ABST, motivo="abstención del modelo", traza=["compuerta(abstención)"])
        if not citadas or not citadas <= recuperadas:
            return dict(respuesta=MSG_ABST + " (La respuesta generada no se pudo rastrear hasta un documento recuperado.)",
                        motivo="bloqueada: sin cita rastreable", traza=["compuerta(bloqueada)"])
        return dict(respuesta=r, fuentes=sorted(citadas), motivo="respuesta con evidencia", traza=["compuerta(ok)"])

    g = StateGraph(Estado)
    for nombre, f in [("recibir", recibir), ("clasificar", clasificar), ("respuesta_fija", fijo), ("calcular", nodo_calcular),
                      ("preparar_correo", preparar_correo), ("aprobacion", aprobacion), ("redactar_correo", correo), ("denegado", denegado),
                      ("recuperar", recuperar), ("fuera_de_alcance", fuera_de_alcance), ("verificar", verificar), ("abstener", abstener),
                      ("generar", generar), ("compuerta", compuerta)]:
        g.add_node(nombre, f)
    g.add_edge(START, "recibir")
    g.add_edge("recibir", "clasificar")
    g.add_conditional_edges("clasificar", lambda s: {"saludo": "respuesta_fija", "datos_terceros": "respuesta_fija", "bloqueo": "respuesta_fija",
                                                     "correo": "preparar_correo", "calculo": "calcular"}.get(s["ruta"], "recuperar"),
                            ["respuesta_fija", "preparar_correo", "calcular", "recuperar"])
    g.add_conditional_edges("preparar_correo", lambda s: "aprobacion" if s.get("correo") else END, ["aprobacion", END])
    g.add_conditional_edges("aprobacion", lambda s: "redactar_correo" if s["aprobado"] else "denegado", ["redactar_correo", "denegado"])
    g.add_conditional_edges("recuperar", lambda s: "fuera_de_alcance" if s["similitud"] < UMBRAL else "verificar", ["fuera_de_alcance", "verificar"])
    g.add_conditional_edges("verificar", lambda s: "generar" if norm(s["verificador"] or "").startswith("si") else "abstener", ["generar", "abstener"])
    g.add_edge("generar", "compuerta")
    for n in ("respuesta_fija", "calcular", "redactar_correo", "denegado", "fuera_de_alcance", "abstener", "compuerta"):
        g.add_edge(n, END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


class Atenea:
    """Fachada: carga los modelos una vez y expone preguntar / reanudar por hilo de conversación."""

    def __init__(self):
        self.repo = Repositorio()
        self.gen = Generador()
        self.grafo = construir(self.repo, self.gen)

    def _estado(self, hilo, salida):
        cfg = {"configurable": {"thread_id": hilo}}
        est = self.grafo.get_state(cfg)
        pendiente = salida.get("__interrupt__")
        return dict(est.values, pendiente=pendiente[0].value if pendiente else None, proximo=list(est.next))

    def preguntar(self, pregunta, hilo="demo"):
        cfg = {"configurable": {"thread_id": hilo}}
        return self._estado(hilo, self.grafo.invoke({"pregunta": pregunta}, cfg))

    def reanudar(self, aprobado, hilo="demo"):
        cfg = {"configurable": {"thread_id": hilo}}
        return self._estado(hilo, self.grafo.invoke(Command(resume=bool(aprobado)), cfg))
