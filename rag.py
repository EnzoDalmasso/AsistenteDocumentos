import math
from pathlib import Path

import ollama

MODELO_EMBEDDING = "nomic-embed-text"
MODELO_CHAT = "qwen2.5:7b"
PREFIJO_DOCUMENTO = "search_document: "
PREFIJO_PREGUNTA = "search_query: "


def embedding(text: str) -> list[float]:
    respuesta = ollama.embed(model=MODELO_EMBEDDING, input=text)
    return respuesta["embeddings"][0]


def indexar(fragmentos: list[dict], obtener_embedding=embedding) -> list[dict]:
    for fragmento in fragmentos:
        fragmento["vector"] = obtener_embedding(PREFIJO_DOCUMENTO + fragmento["texto"])
    return fragmentos


def partir_en_fragmentos(texto: str) -> list[str]:
    partes = texto.split("\n\n")
    return [parte.strip() for parte in partes if parte.strip()]

def cargar_fragmentos(carpeta: str) -> list[dict]:
    fragmentos = []
    for ruta in sorted(Path(carpeta).glob("*.txt")):
        texto = ruta.read_text(encoding="utf-8")
        for fragmento in partir_en_fragmentos(texto):
            fragmentos.append({"fuente": ruta.name, "texto": fragmento})
    return fragmentos

def similitud(a: list[float], b: list[float]) -> float:
    producto= sum(x*y for x,y in zip(a,b))
    norma_a = math.sqrt(sum(x*x for x in a))
    norma_b = math.sqrt(sum(y*y for y in b))
    return producto / (norma_a* norma_b)

def buscar_por_vector(vector_pregunta, indice, k=3):
    ordenes = sorted(indice, key=lambda f: similitud(vector_pregunta,f["vector"]),reverse=True)
    return ordenes[:k]

def buscar(pregunta: str, indice: list[dict], k: int = 3, obtener_embedding=embedding) -> list[dict]:
    vector_pregunta = obtener_embedding(PREFIJO_PREGUNTA + pregunta)
    return buscar_por_vector(vector_pregunta, indice, k=k)

INSTRUCCIONES = (
    "Sos un asistente de atención al cliente. "
    "Respondé la pregunta usando SOLO la información de los fragmentos. "
    "Primero buscá en los fragmentos las reglas que apliquen a la pregunta, "
    "aunque estén dichas con otras palabras, y respondé en base a ellas. "
    "Si la pregunta menciona un producto, elegí la categoría que mejor le corresponde "
    "según los fragmentos. "
    "Solo si ningún fragmento trata el tema de la pregunta, respondé exactamente: "
    "No encontré esa información en los documentos. "
    "Respondé en español, de forma breve."
)

def armar_prompt(pregunta: str, fragmentos: list[dict]) -> str:
    contexto = "\n\n".join(f"[{f['fuente']}] {f['texto']}" for f in fragmentos)
    return f"{INSTRUCCIONES}\n\nFragmentos:\n{contexto}\n\nPregunta: {pregunta}"


def generar_respuesta(prompt: str) -> str:
    respuesta = ollama.chat(
        model=MODELO_CHAT,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return respuesta["message"]["content"]


def responder(pregunta, indice, k=3, generar=generar_respuesta, obtener_embedding=embedding):
    fragmentos = buscar(pregunta, indice, k, obtener_embedding)
    prompt = armar_prompt(pregunta, fragmentos)
    texto = generar(prompt)
    fuentes = []
    for fragmento in fragmentos:
        if fragmento["fuente"] not in fuentes:
            fuentes.append(fragmento["fuente"])
    return {"respuesta": texto, "fuentes": fuentes}