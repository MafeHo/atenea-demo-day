"""Herramientas de ATENEA con contrato estricto (Misiones 06 y 07).

El modelo nunca ejecuta nada: el grafo valida los argumentos con Pydantic (extra="forbid") y decide.
"""
import ast
import operator

from pydantic import BaseModel, ConfigDict, Field


class ArgsCalculo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expresion: str = Field(..., min_length=1, max_length=80)


class ArgsCorreo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    destinatario: str = Field(..., pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=80)
    asunto: str = Field(..., min_length=1, max_length=120)


SENSIBLES = {"redactar_correo"}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}


def _ev(n):
    if isinstance(n, ast.Expression):
        return _ev(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
        v = _ev(n.operand)
        return v if isinstance(n.op, ast.UAdd) else -v
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow) and (abs(b) > 10 or abs(a) > 1e6):
            raise ValueError("potencia demasiado grande")
        return _OPS[type(n.op)](a, b)
    raise ValueError("expresión no permitida")


def calcular(expresion: str) -> str:
    """Aritmética segura: recorre el árbol sintáctico con una lista blanca de nodos (sin eval)."""
    expr = ArgsCalculo(expresion=expresion).expresion.replace("×", "*").replace("÷", "/").replace(" ", "")
    v = _ev(ast.parse(expr, mode="eval"))
    return str(int(v)) if float(v).is_integer() else f"{v:.6g}"


def redactar_correo(destinatario: str, asunto: str) -> str:
    """ACCIÓN SENSIBLE: solo crea un borrador; nunca envía. Requiere aprobación humana."""
    a = ArgsCorreo(destinatario=destinatario, asunto=asunto)
    return f"BORRADOR (no enviado) → Para: {a.destinatario} | Asunto: {a.asunto}"
