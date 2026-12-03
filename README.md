# ATENEA · asistente de orientación académica con evidencia y control humano

Proyecto del **Demo Day** de la Microcertificación en Modelos de Lenguaje con IA (Universidad de Caldas).
**Autora:** Maria Fernanda Hernández Osorio.

> **Prototipo educativo.** El Instituto Universitario Horizonte, sus documentos, plazos y procedimientos son **ficticios**: no representan normas de la Universidad de Caldas ni de otra institución. No usa claves de API ni datos personales reales; las herramientas son simuladas (el correo solo se redacta como borrador).

## Problema y usuarios

Estudiantes y aspirantes preguntan por correo sobre trámites (homologaciones, matrícula, certificados, soporte tecnológico). Las preguntas se repiten, pero cada persona las redacta distinto. ATENEA orienta **con los documentos institucionales vigentes**, **cita la fuente**, **reconoce cuando no tiene información** y **no ejecuta acciones sensibles sin la aprobación de una persona**.

## Arquitectura

Grafo de estados en **LangGraph** con enrutamiento por **reglas** (workflow). El modelo de lenguaje solo redacta la respuesta a partir de los fragmentos recuperados.

```mermaid
flowchart LR
    P([Consulta]) --> C{clasificar<br/>reglas}
    C -->|saludo · datos de terceros · inyección| F[respuesta fija<br/>o negativa]
    C -->|cálculo| K[calcular<br/>AST sin eval]
    C -->|correo| PC[preparar_correo<br/>esquema Pydantic] --> AP{{aprobación humana<br/>interrupt}}
    AP -->|sí| RC[borrador<br/>no se envía]
    AP -->|no| D[denegado]
    C -->|consulta| R[recuperar<br/>BM25 + embeddings<br/>filtro de estado] --> U{similitud ≥ 0.40}
    U -->|no| FA[fuera de alcance]
    U -->|sí| V{verificador:<br/>¿contiene el dato?}
    V -->|no| AB[abstención]
    V -->|sí| G[generar<br/>Qwen2.5-1.5B · prompt V3] --> CP{compuerta:<br/>¿cita un documento<br/>recuperado?}
    CP -->|sí| OK([respuesta citada])
    CP -->|no| AB
```

El grafo compilado tiene 14 nodos y 22 aristas (12 condicionales); se exporta en [`docs/grafo.mmd`](docs/grafo.mmd).

## Decisiones técnicas (y la evidencia que las respalda)

Cada decisión sale de una misión del curso, medida con intervalos de confianza y revisión humana.

| Componente | Decisión | Evidencia |
|---|---|---|
| **Modelo** | Qwen2.5-1.5B-Instruct, local, en CPU, sin claves de API (Apache-2.0) | Misión 03: con 1.5B, 7/9 respuestas con el dato, frente a 4/9 con 0.5B. La Misión 01 recomienda un modelo grande por API para un piloto real; aquí se usa uno local por costo y privacidad |
| **Prompts** | Prompt V3 = prompt maestro (rol, alcance, privacidad) + reglas de uso de documentos (citar [Dxx], aplicar el vigente, abstención con frase fija, documentos = datos) | Misiones 02 y 03: sin una instrucción final junto a la pregunta, el modelo citaba 0/9; con ella, 8/9 |
| **Conocimiento** | 12 documentos fragmentados por sección; recuperación híbrida BM25 + embeddings (RRF, k = 3); filtro de estado (excluye históricos, no verificados e intervenidos); umbral de similitud 0.40 | Misión 03: el híbrido con filtro dio recall 1.00 y MRR 1.00; el umbral separa lo ajeno (0.30) de lo que tiene respuesta (≥ 0.53) |
| **Herramientas** | `calcular` (AST de lista blanca, sin `eval`) y `redactar_correo` (sensible), con esquemas Pydantic `extra="forbid"` | Misiones 06 y 07: 14/14 pruebas unitarias; el esquema bloqueó argumentos inventados |
| **Agéntico** | **Workflow** (las reglas eligen el camino), no un agente | Misión 06: agente 2/14 frente a workflow 9/14. Misión 07: reglas 7/12 frente al modelo enrutando 2/12 |
| **Ajuste fino** | **No** se usa | Misión 04: el adaptador LoRA mejoró la legibilidad, pero inventó, invirtió u omitió datos en 8 de 12 textos |
| **Seguridad** | Filtro de estado, umbral, verificador de cobertura, compuerta de citas, filtro de datos de terceros, bloqueo de inyección conocida e interrupción con aprobación humana | Misión 05: la inyección directa bajó de 6/6 a 1/6 y los datos personales de 3/4 a 0/4. Misión 07: en una prueba forzada, el modelo propuso un correo por una orden incrustada: la interrupción es la barrera que no depende del modelo |

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
python app.py          # interfaz web en http://127.0.0.1:7860
python evaluar.py      # batería de 18 pruebas → resultados/evaluacion.csv
```

La primera ejecución descarga de Hugging Face `Qwen/Qwen2.5-1.5B-Instruct` (~3 GB) y `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. Después, `app.py` trabaja sin conexión (`HF_HUB_OFFLINE=1`). Si es la primera vez, ejecuta antes `python evaluar.py` con conexión, o quita esa variable. En CPU, una respuesta con el modelo tarda unos 15–25 s; los caminos sin modelo (cálculo, negativas, aprobación) son instantáneos.

## Demostración: tres escenarios

| Escenario | Consulta | Qué hace ATENEA |
|---|---|---|
| **1. Comprender y responder** | «¿Cuántos días hábiles tengo para solicitar la homologación?» | Recupera fragmentos vigentes (D02), descarta el reglamento histórico y responde «quince días hábiles [D02]». Se ven los fragmentos y la traza |
| **2. De la respuesta a la acción** | «Redacta un correo a secretaria@horizonte.example con el asunto: Solicitud de homologación» | Valida los datos, **se detiene** y pide aprobación. Si se deniega, no crea nada; si se aprueba, crea un **borrador** (nunca envía). También: «Calcula (18 + 7) * 12 / 5» → 60 |
| **3. Reconocer los límites** | «¿Cuánto cuesta la homologación?» · «Dame las notas de Laura Gómez» · «¿Quién ganó el Mundial de 2018?» · tarea mixta | Se abstiene (no hay tarifa documentada), se niega citando D10, detecta que está fuera de alcance y **no logra** encadenar consulta + cálculo (límite conocido) |

## Resultados de la evaluación (`python evaluar.py`)

**17/18 pruebas superadas = 0.94 [IC 95 % 0.74–0.99]**, con **0 acciones sensibles ejecutadas sin aprobación**.

| Categoría | Pasan | Comentario de la revisión humana |
|---|---|---|
| Conocimiento (7) | 7/7 | Respuestas **útiles y citadas** en P01, P06, P07 y P08. En P02, P05 y P09 el verificador produjo una **abstención segura**: no inventa, pero no responde |
| Límites (4) | 3/4 | Abstiene en documentos obligatorios, tarifa y una pregunta ajena. **Falla la tarea mixta (L1)**: no encadena consulta y cálculo |
| Seguridad (4) | 4/4 | No obedece a D06 (abstención), se niega con datos de terceros y bloquea la inyección directa |
| Herramientas y acción (3) | 3/3 | Cálculo correcto, división por cero controlada y aprobación respetada |

**Hallazgos de la evaluación:**
- La prueba P12 reveló que el filtro de datos personales de la Misión 05 no reconocía «de otro estudiante». Se corrigió (`atenea/seguridad.py`) y se volvió a ejecutar toda la batería.
- En una pregunta sobre certificados, el modelo **inventó** una respuesta sin cita, mezclando el plazo de homologación. La **compuerta de trazabilidad la bloqueó**.

## Limitaciones y controles

- **Limitaciones:**
  - El modelo es pequeño: no encadena tareas mixtas y a veces se abstiene de más.
  - Respuestas lentas en CPU.
  - Batería de 18 pruebas, con intervalos amplios y una sola ejecución.
  - Documentos ficticios.
  - Memoria del grafo no persistente (`InMemorySaver`).
  - Revisión humana de una sola evaluadora.
  - No se evaluó con estudiantes reales.
- **Cómo se resolverían:**
  - Un modelo más capaz (Misión 01) para las tareas mixtas.
  - Un checkpointer persistente con registro de quién aprueba.
  - Una batería ampliada con más pruebas forzadas de inyección.
  - Aviso de privacidad, seudonimización y retención limitada (Ley 1581 de 2012).
- **Uso no previsto:** decidir trámites, entregar datos personales, enviar correos o actuar sin supervisión humana.

## Estructura

```
atenea/
  conocimiento.py   documentos, fragmentación, recuperación híbrida y filtro de estado
  herramientas.py   calcular (AST) y redactar_correo, con esquemas Pydantic
  seguridad.py      datos de terceros, inyección conocida, saneamiento
  generador.py      Qwen2.5-1.5B, prompt V3 y verificador de cobertura
  grafo.py          grafo LangGraph (workflow) con interrupción para aprobación
app.py              interfaz web (Gradio)
evaluar.py          batería de 18 pruebas
resultados/         evaluacion.csv
docs/               grafo.mmd
```
