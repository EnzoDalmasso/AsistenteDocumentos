"""Núcleo del asistente: partir documentos, indexar, buscar y responder.

Todo corre local con Ollama. Las funciones que hablan con el modelo reciben
la función a usar por parámetro, así los tests pueden usar fakes sin Ollama.
"""

import math
from collections.abc import Callable
from pathlib import Path

import httpx
import ollama

MODELO_EMBEDDING = "nomic-embed-text"
MODELO_CHAT = "qwen2.5:7b"
PREFIJO_DOCUMENTO = "search_document: "
PREFIJO_PREGUNTA = "search_query: "
TIMEOUT_SEGUNDOS = 120
MENSAJE_SIN_INFORMACION = "No encontré esa información en los documentos."

INSTRUCCIONES = (
    "Sos un asistente de atención al cliente. "
    "Respondé la pregunta usando SOLO la información de los fragmentos. "
    "Primero buscá en los fragmentos las reglas que apliquen a la pregunta, "
    "aunque estén dichas con otras palabras, y respondé en base a ellas. "
    "Si la pregunta menciona un producto, elegí la categoría que mejor le corresponde "
    "según los fragmentos. "
    "Solo si ningún fragmento trata el tema de la pregunta, respondé exactamente: "
    f"{MENSAJE_SIN_INFORMACION} "
    "Respondé en español, de forma breve."
)

# Una función que recibe una lista de textos y devuelve un vector por texto.
FuncionEmbeddings = Callable[[list[str]], list[list[float]]]
FuncionGenerar = Callable[[str], str]


class ErrorModelo(Exception):
    """Ollama no respondió bien: apagado, sin el modelo, o demasiado lento."""


class ErrorDocumentos(Exception):
    """No se pudieron leer los documentos (carpeta inexistente, vacía, etc.)."""


# Un solo cliente para todo el módulo, con timeout: sin esto, un modelo
# colgado dejaría la pregunta esperando para siempre.
cliente = ollama.Client(timeout=TIMEOUT_SEGUNDOS)


def _llamar_ollama(funcion: Callable, **kwargs):
    """Ejecuta una llamada a Ollama y traduce sus errores técnicos a ErrorModelo."""
    try:
        return funcion(**kwargs)
    except ollama.ResponseError as error:
        raise ErrorModelo(
            f"Ollama devolvió un error: {error.error}. "
            f"¿Está descargado el modelo? Probá: ollama pull {kwargs.get('model')}"
        ) from error
    except httpx.TimeoutException as error:
        raise ErrorModelo(
            f"Ollama tardó más de {TIMEOUT_SEGUNDOS} segundos en responder."
        ) from error
    except ConnectionError as error:
        raise ErrorModelo(
            "No se pudo conectar con Ollama. ¿Está corriendo? (ollama serve)"
        ) from error


def embeddings(textos: list[str]) -> list[list[float]]:
    """Pide un vector por texto, todos en una sola llamada a Ollama."""
    if not textos:
        return []
    respuesta = _llamar_ollama(cliente.embed, model=MODELO_EMBEDDING, input=textos)
    return respuesta["embeddings"]


def embedding(texto: str) -> list[float]:
    return embeddings([texto])[0]


def indexar(
    fragmentos: list[dict],
    obtener_embeddings: FuncionEmbeddings = embeddings,
) -> list[dict]:
    """Agrega a cada fragmento su vector (modifica la lista que recibe)."""
    textos = [PREFIJO_DOCUMENTO + fragmento["texto"] for fragmento in fragmentos]
    vectores = obtener_embeddings(textos)
    if len(vectores) != len(fragmentos):
        raise ErrorModelo(
            f"Ollama devolvió {len(vectores)} vectores para {len(fragmentos)} fragmentos."
        )
    for fragmento, vector in zip(fragmentos, vectores):
        fragmento["vector"] = vector
    return fragmentos


def partir_en_fragmentos(texto: str) -> list[str]:
    partes = texto.split("\n\n")
    return [parte.strip() for parte in partes if parte.strip()]


def cargar_fragmentos(carpeta: str) -> list[dict]:
    ruta_carpeta = Path(carpeta)
    if not ruta_carpeta.is_dir():
        raise ErrorDocumentos(f"No existe la carpeta de documentos: {carpeta}")

    fragmentos = []
    for ruta in sorted(ruta_carpeta.glob("*.txt")):
        try:
            texto = ruta.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ErrorDocumentos(
                f"{ruta.name} no está guardado en UTF-8."
            ) from error
        for fragmento in partir_en_fragmentos(texto):
            fragmentos.append({"fuente": ruta.name, "texto": fragmento})

    if not fragmentos:
        raise ErrorDocumentos(f"No hay texto en archivos .txt dentro de: {carpeta}")
    return fragmentos


def construir_indice(
    carpeta: str = "documentos",
    obtener_embeddings: FuncionEmbeddings = embeddings,
) -> list[dict]:
    """Atajo: carga los documentos y calcula sus vectores."""
    return indexar(cargar_fragmentos(carpeta), obtener_embeddings)


def similitud(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Los vectores tienen distinto largo: {len(a)} y {len(b)}")
    producto = sum(x * y for x, y in zip(a, b))
    norma_a = math.sqrt(sum(x * x for x in a))
    norma_b = math.sqrt(sum(y * y for y in b))
    if norma_a == 0 or norma_b == 0:
        raise ValueError("No se puede comparar un vector de ceros")
    return producto / (norma_a * norma_b)


def buscar_por_vector(
    vector_pregunta: list[float], indice: list[dict], k: int = 3
) -> list[dict]:
    if k < 1:
        raise ValueError(f"k tiene que ser al menos 1 (recibí {k})")
    if not indice:
        raise ValueError("El índice está vacío: no hay dónde buscar")
    ordenados = sorted(
        indice,
        key=lambda f: similitud(vector_pregunta, f["vector"]),
        reverse=True,
    )
    return ordenados[:k]


def buscar(
    pregunta: str,
    indice: list[dict],
    k: int = 3,
    obtener_embeddings: FuncionEmbeddings = embeddings,
) -> list[dict]:
    vector_pregunta = obtener_embeddings([PREFIJO_PREGUNTA + pregunta])[0]
    return buscar_por_vector(vector_pregunta, indice, k=k)


def armar_prompt(
    pregunta: str, fragmentos: list[dict], instrucciones: str = INSTRUCCIONES
) -> str:
    contexto = "\n\n".join(f"[{f['fuente']}] {f['texto']}" for f in fragmentos)
    return f"{instrucciones}\n\nFragmentos:\n{contexto}\n\nPregunta: {pregunta}"


def generar_respuesta(prompt: str) -> str:
    respuesta = _llamar_ollama(
        cliente.chat,
        model=MODELO_CHAT,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    texto = respuesta["message"]["content"].strip()
    if not texto:
        raise ErrorModelo("El modelo devolvió una respuesta vacía.")
    return texto


def responder(
    pregunta: str,
    indice: list[dict],
    k: int = 3,
    generar: FuncionGenerar = generar_respuesta,
    obtener_embeddings: FuncionEmbeddings = embeddings,
    instrucciones: str = INSTRUCCIONES,
) -> dict:
    """Devuelve la respuesta, las fuentes sin repetir y los fragmentos usados.

    Si el modelo dice que no encontró la información, no se listan fuentes:
    los archivos recuperados no respaldan ninguna respuesta. Los fragmentos
    sí se devuelven siempre, porque la evaluación los necesita.
    """
    fragmentos = buscar(pregunta, indice, k, obtener_embeddings)
    prompt = armar_prompt(pregunta, fragmentos, instrucciones)
    texto = generar(prompt)
    if MENSAJE_SIN_INFORMACION.lower() in texto.lower():
        fuentes = []
    else:
        fuentes = list(dict.fromkeys(f["fuente"] for f in fragmentos))
    return {
        "respuesta": texto,
        "fuentes": fuentes,
        "fragmentos": [{"fuente": f["fuente"], "texto": f["texto"]} for f in fragmentos],
    }
