import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from rag import ErrorDocumentos, ErrorModelo, construir_indice, responder

logger = logging.getLogger("asistente")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Arma el índice al arrancar el servidor (no al importar el módulo).

    Si Ollama está apagado o faltan los documentos, el servidor no arranca y
    el mensaje dice por qué, en vez de fallar recién con la primera pregunta.
    """
    try:
        # construir_indice bloquea (habla con Ollama): lo mandamos a otro hilo.
        app.state.indice = await asyncio.to_thread(construir_indice)
    except (ErrorModelo, ErrorDocumentos) as error:
        logger.error("No se pudo construir el índice: %s", error)
        raise
    logger.info("Índice listo: %d fragmentos", len(app.state.indice))
    yield


app = FastAPI(title="Asistente de documentos", lifespan=lifespan)


class Pregunta(BaseModel):
    # Saca los espacios de los costados antes de validar el largo:
    # "   " ya no pasa como pregunta válida.
    model_config = ConfigDict(str_strip_whitespace=True)

    pregunta: str = Field(min_length=3, max_length=300)


class Respuesta(BaseModel):
    respuesta: str
    fuentes: list[str]


@app.get("/salud")
def salud(request: Request) -> dict:
    return {"estado": "ok", "fragmentos": len(request.app.state.indice)}


@app.post(
    "/preguntar",
    response_model=Respuesta,
    responses={503: {"description": "Ollama no está disponible o falló"}},
)
def preguntar(entrada: Pregunta, request: Request) -> Respuesta:
    # `def` (no `async def`): FastAPI corre estas funciones en un hilo aparte,
    # así una pregunta lenta no frena a las demás.
    try:
        resultado = responder(entrada.pregunta, request.app.state.indice)
    except ErrorModelo as error:
        logger.error("Falló el modelo: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    return Respuesta(respuesta=resultado["respuesta"], fuentes=resultado["fuentes"])
