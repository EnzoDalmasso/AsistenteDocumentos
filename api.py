from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag import cargar_fragmentos, indexar, responder

app = FastAPI(title="Asistente de documentos")

indice = indexar(cargar_fragmentos("documentos"))


class Pregunta(BaseModel):
    pregunta: str = Field(min_length=3, max_length=300)


class Respuesta(BaseModel):
    respuesta: str
    fuentes: list[str]


@app.get("/salud")
def salud():
    return {"estado": "ok"}


@app.post("/preguntar", response_model=Respuesta)
def preguntar(entrada: Pregunta) -> Respuesta:
    return responder(entrada.pregunta, indice)