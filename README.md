# Asistente de documentos (RAG local)

Asistente que responde preguntas en lenguaje natural usando únicamente el contenido de una carpeta de documentos de texto. Funciona 100 % en local con [Ollama](https://ollama.com): no usa APIs de pago ni envía datos fuera de la máquina. Cada respuesta indica de qué archivos salió y, si la información no está en los documentos, el sistema lo dice en lugar de inventar una respuesta.

El proyecto incluye una API REST, tests unitarios y una evaluación automática con preguntas de respuesta conocida, para medir qué tan bien responde y si un cambio en el prompt mejora o empeora el resultado.

**Video de demostración:** [ver en LinkedIn](https://www.linkedin.com/posts/enzo-dalmasso-804a78237_python-rag-fastapi-activity-7536061106314977280-x7Tt)

## Características

- Recuperación semántica: encuentra el fragmento relevante aunque la pregunta use otras palabras que el documento.
- Respuestas fundamentadas solo en los documentos, con la lista de archivos fuente.
- Rechazo explícito cuando la información no está disponible: en ese caso no se listan fuentes.
- API REST con validación de entrada y documentación interactiva (Swagger).
- Errores claros: si Ollama está apagado, es lento o falta un modelo, el sistema lo dice en lugar de mostrar un error técnico (la API responde `503`).
- Evaluación automática reproducible que mide por separado la búsqueda (Recall@K, MRR) y las respuestas, y guarda un reporte.
- Lógica de negocio probada con tests que no dependen del modelo.

## Stack tecnológico

| Área | Tecnología |
|---|---|
| Lenguaje | Python |
| API | FastAPI, Pydantic, Uvicorn |
| Modelo de embeddings | `nomic-embed-text` (Ollama) |
| Modelo conversacional | `qwen2.5:7b` (Ollama) |
| Cliente de modelos | librería `ollama` |
| Tests | pytest |

## Cómo funciona

```mermaid
flowchart LR
    A[Documentos .txt] --> B[Partir en fragmentos]
    B --> C[Embeddings<br/>nomic-embed-text]
    C --> D[(Índice en memoria)]
    Q[Pregunta] --> E[Embedding de la pregunta]
    E --> F[Similitud coseno<br/>top-k fragmentos]
    D --> F
    F --> G[Prompt con fragmentos<br/>y reglas]
    G --> H[LLM local<br/>qwen2.5:7b]
    H --> R[Respuesta + fuentes]
```

1. **Indexado (al iniciar):** cada documento se parte en párrafos y cada párrafo se convierte en un vector con `nomic-embed-text`, usando el prefijo `search_document:` que recomienda el modelo. Todos los párrafos se envían a Ollama en una sola llamada.
2. **Búsqueda (por cada pregunta):** la pregunta se convierte en un vector (prefijo `search_query:`) y se ordenan los fragmentos por similitud coseno. Se toman los 3 más parecidos.
3. **Generación:** esos fragmentos, con su archivo de origen, se insertan en un prompt que obliga al modelo a responder solo con esa información, o a contestar "No encontré esa información en los documentos". La temperatura es 0 para que las respuestas sean reproducibles.
4. **Salida:** el texto de la respuesta y la lista de archivos fuente, sin repetir.

## Decisiones de diseño

- **Todo local.** Los dos modelos corren en Ollama. Se priorizó que cualquiera pueda reproducir el proyecto sin cuenta ni costo.
- **Similitud coseno escrita a mano, sin base vectorial.** Con un corpus chico, una búsqueda por fuerza bruta en memoria es suficiente y deja visible cómo funciona la recuperación. Una base vectorial recién aporta valor cuando el corpus crece.
- **Fragmentos por párrafo.** Es simple y funciona bien con documentos cortos y bien estructurados, donde cada párrafo trata un tema.
- **Prefijos del modelo de embeddings.** Se usaron los que recomienda su autor. En una comparación puntual separaron un poco mejor el fragmento correcto del incorrecto (diferencia de similitud de 0,021 sin prefijos contra 0,028 con prefijos).
- **Dependencias inyectadas.** `indexar`, `buscar` y `responder` reciben como parámetro la función que calcula embeddings y la que genera texto. Los tests las reemplazan por versiones falsas, así la lógica se prueba rápido y sin Ollama.
- **Evaluación antes de ajustar.** Primero se armó el conjunto de preguntas y recién después se modificó el prompt, para saber si cada cambio mejoraba o no.
- **Errores propios (`ErrorModelo`, `ErrorDocumentos`).** El núcleo traduce los fallos técnicos de Ollama a mensajes claros, y la API decide cómo mostrarlos. El cliente de Ollama tiene un timeout de 120 segundos para que una pregunta no quede esperando para siempre.
- **El índice se arma al arrancar el servidor, no al importar el módulo.** Si Ollama está apagado o faltan los documentos, el servidor no inicia y explica el motivo.

## Evaluación

`evaluacion.py` ejecuta preguntas con respuesta conocida contra el sistema real. Incluye preguntas cuya respuesta **no** está en los documentos, donde lo correcto es admitir que no se encuentra. Mide dos cosas por separado, porque fallan por motivos distintos:

- **Recuperación:** para cada pregunta con respuesta en los documentos, ¿el fragmento correcto aparece entre los recuperados? Se informa Recall@1, Recall@3 y MRR (qué tan arriba queda el fragmento correcto).
- **Respuestas:** cada caso define qué texto debe (y a veces no debe) aparecer. Además se detectan **cifras inventadas**: números de la respuesta que no están ni en la pregunta ni en los fragmentos. Se comparan tres configuraciones: prompt v1 con k=3, prompt v2 con k=3 y prompt v2 con k=1.

El reporte se guarda en `resultados/evaluacion.md` y `resultados/evaluacion.json`.

### Resultados medidos

Primera versión de la evaluación (solo comprobaba el texto esperado en la respuesta, con k=3):

| Versión del prompt | Preguntas | Aciertos |
|---|---|---|
| 1. Instrucciones básicas | 12 | 10 (83 %) |
| 2. Instrucciones ajustadas | 12 | 11 (92 %) |
| 2. Instrucciones ajustadas, con 5 preguntas nuevas que no se usaron para ajustar | 17 | 15 (88 %) |

La versión 2 corrigió el caso más importante: el modelo se negaba a responder sobre devoluciones de productos en oferta aunque el fragmento correcto le llegaba. Las 5 preguntas nuevas sirvieron para comprobar que la mejora no era un ajuste a medida de las 12 originales.

Evaluación actual (17 preguntas, ejecutada el 2026-12-08 con `python evaluacion.py`):

| Recuperación (13 preguntas con respuesta en los documentos) | Valor |
|---|---|
| Recall@1 | 0,69 |
| Recall@3 | 1,00 |
| MRR | 0,83 |

| Configuración | Aprobados | Con cifras inventadas |
|---|---|---|
| Prompt v1, k=3 | 14/17 | 0 |
| Prompt v2, k=3 | 15/17 | 0 |
| Prompt v2, k=1 | 12/17 | 0 |

![Reporte de evaluación en la terminal](docs/evaluacion.png)

Con k=3 el fragmento correcto siempre está entre los recuperados (Recall@3 = 1,00), pero solo en 9 de 13 preguntas queda primero. Por eso usar k=1 empeora el resultado: las 4 preguntas donde el fragmento correcto no queda primero coinciden con las 4 fallas nuevas de esa configuración (despacho, reembolso y garantías de televisor y heladera), que responden "No encontré esa información". Las dos fallas de la v2 con k=3 son las descritas abajo y son de generación, no de búsqueda.

**Fallos que quedan:**

- *Garantía de un televisor:* el modelo inventa que un televisor es un "electrodoméstico grande" (24 meses) cuando los documentos lo ubican como producto electrónico (12 meses). Es una inferencia que no está en el texto.
- *Cambio de un producto en liquidación "si viene fallado":* el documento dice "falla de fábrica" y el modelo no relaciona ambas expresiones, así que contesta que no encontró la información (falso negativo).

En ambos casos la búsqueda trajo los fragmentos correctos; el error está en la generación.

## Limitaciones conocidas

- El corpus de ejemplo es chico (3 documentos, 9 fragmentos) y sintético: políticas de una tienda ficticia.
- La evaluación verifica la presencia de texto esperado en la respuesta; no evalúa si la redacción es buena. Detecta números inventados, pero no afirmaciones inventadas que no contengan cifras.
- Los casos de evaluación son pocos (17) y se escribieron sobre el mismo corpus de ejemplo, así que los porcentajes sirven para comparar cambios, no como medida general de calidad.
- El modelo de 7B parámetros puede inventar equivalencias entre conceptos, como muestra el caso del televisor.
- El índice se construye en memoria al iniciar y no se guarda; con muchos documentos el arranque sería lento.
- Solo lee archivos `.txt`.

## Seguridad

- No requiere claves ni variables de entorno: los modelos corren en local y los documentos no salen de la máquina.
- La entrada de la API se valida: la pregunta debe tener entre 3 y 300 caracteres, sin contar espacios en los extremos.
- Los errores de Ollama no exponen detalles internos: la API devuelve `503` con un mensaje explicativo.
- La API no tiene autenticación ni límite de consultas, por lo que no está pensada para exponerse a internet tal como está.
- El contenido de los documentos se inserta en el prompt. Si se usaran documentos de origen no confiable, un texto malicioso podría intentar darle instrucciones al modelo. Por eso conviene indexar solo documentos propios.

## Estructura del proyecto

```
.
├── api.py               # API FastAPI: /preguntar y /salud
├── rag.py               # Fragmentos, embeddings, búsqueda, prompt y generación
├── evaluacion.py        # Casos, métricas de recuperación y respuestas, reporte
├── documentos/          # Documentos de ejemplo (.txt)
├── resultados/          # Reporte de evaluación (se genera al ejecutarla)
├── test_rag.py          # Tests del pipeline
├── test_api.py          # Tests de la API (sin Ollama)
├── test_evaluacion.py   # Tests de la evaluación
├── requirements.txt     # Dependencias para ejecutar
└── requirements-dev.txt # Ejecución + pytest
```

## Requisitos previos

- Python 3. Desarrollado y probado con Python 3.14.
- [Ollama](https://ollama.com) instalado y en ejecución.
- Espacio para los modelos: `qwen2.5:7b` ocupa unos 4,7 GB y `nomic-embed-text` unos 270 MB.

## Instalación

```bash
git clone https://github.com/EnzoDalmasso/AsistenteDocumentos.git
cd AsistenteDocumentos

ollama pull nomic-embed-text
ollama pull qwen2.5:7b

python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt   # solo para ejecutar: requirements.txt
```

## Ejecución

```bash
uvicorn api:app
```

Ollama tiene que estar en ejecución. El arranque tarda unos segundos porque calcula el índice; si Ollama no responde o faltan los documentos, el servidor no inicia y muestra el motivo. La documentación interactiva queda en `http://127.0.0.1:8000/docs`.

## Uso

### API

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/salud` | Estado y cantidad de fragmentos indexados |
| `POST` | `/preguntar` | Responde una pregunta con base en los documentos. `422` si la pregunta no es válida, `503` si Ollama falla |

```bash
curl -X POST http://127.0.0.1:8000/preguntar \
  -H "Content-Type: application/json" \
  -d '{"pregunta": "¿Cuánto cuesta el envío?"}'
```

```json
{
  "respuesta": "El envío cuesta 4500 pesos por pedidos por debajo de 50000 pesos. Para pedidos de más de 50000 pesos, el envío es gratis.",
  "fuentes": ["envios.txt"]
}
```

Desde la documentación interactiva (`/docs`), una pregunta con respuesta en los documentos:

![Swagger: pregunta con respuesta y fuente](docs/envios.png)

Una pregunta que no está en los documentos: el sistema lo admite y no lista fuentes.

![Swagger: pregunta fuera de los documentos](docs/fuera-de-corpus.png)

### Evaluación

Usa el modelo real y tarda varios minutos (ejecuta las 17 preguntas con 3 configuraciones).

```bash
python evaluacion.py                      # recuperación + respuestas
python evaluacion.py --solo-recuperacion  # solo la búsqueda, rápido
```

### Tests

No requieren que Ollama esté en ejecución.

```bash
pytest
```

![Tests en verde](docs/tests.png)

### Usar documentos propios

Copiá archivos `.txt` (UTF-8) a la carpeta `documentos/`, separando los temas con una línea en blanco, y reiniciá la API. Para evaluar con tus documentos hay que reemplazar también los casos de `evaluacion.py`.

## Posibles mejoras

- Ampliar el corpus y los casos de evaluación, y sumar preguntas que mezclen varios documentos.
- Probar otras estrategias de partición (por tamaño con solapamiento) y comparar con Recall@K.
- Guardar el índice en disco para acelerar el arranque.
- Leer otros formatos, como PDF.
- Agregar autenticación y límite de consultas si se quisiera exponer la API.

## Autor

Enzo Dalmasso

- GitHub: [EnzoDalmasso](https://github.com/EnzoDalmasso)
- LinkedIn: [enzo-dalmasso](https://www.linkedin.com/in/enzo-dalmasso-804a78237)
- Portfolio: [porfolio-enzo-dalmasso.vercel.app](https://porfolio-enzo-dalmasso.vercel.app/)
