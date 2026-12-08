import pytest
from fastapi.testclient import TestClient

import api
from rag import ErrorDocumentos, ErrorModelo

INDICE_FALSO = [{"fuente": "envios.txt", "texto": "El envío cuesta 4500 pesos.", "vector": [1.0]}]


@pytest.fixture
def cliente(monkeypatch):
    monkeypatch.setattr(api, "construir_indice", lambda: INDICE_FALSO)
    # `with` es lo que dispara el lifespan (el armado del índice).
    with TestClient(api.app) as cliente:
        yield cliente


def test_salud_informa_cuantos_fragmentos_hay(cliente):
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "fragmentos": 1}


def test_preguntar_devuelve_respuesta_y_fuentes(cliente, monkeypatch):
    def falso_responder(pregunta, indice):
        assert pregunta == "¿Cuánto cuesta el envío?"
        assert indice is INDICE_FALSO
        return {"respuesta": "4500 pesos", "fuentes": ["envios.txt"], "fragmentos": []}

    monkeypatch.setattr(api, "responder", falso_responder)

    respuesta = cliente.post("/preguntar", json={"pregunta": "  ¿Cuánto cuesta el envío?  "})

    assert respuesta.status_code == 200
    assert respuesta.json() == {"respuesta": "4500 pesos", "fuentes": ["envios.txt"]}


@pytest.mark.parametrize("pregunta", ["", "ab", "     ", "x" * 301])
def test_preguntar_rechaza_preguntas_invalidas(cliente, pregunta):
    respuesta = cliente.post("/preguntar", json={"pregunta": pregunta})
    assert respuesta.status_code == 422


def test_preguntar_devuelve_503_si_falla_el_modelo(cliente, monkeypatch):
    def falla(pregunta, indice):
        raise ErrorModelo("No se pudo conectar con Ollama.")

    monkeypatch.setattr(api, "responder", falla)

    respuesta = cliente.post("/preguntar", json={"pregunta": "hola que tal"})

    assert respuesta.status_code == 503
    assert "Ollama" in respuesta.json()["detail"]


@pytest.mark.parametrize("error", [ErrorModelo("Ollama apagado"), ErrorDocumentos("sin carpeta")])
def test_el_servidor_no_arranca_si_no_se_puede_armar_el_indice(monkeypatch, error):
    def falla():
        raise error

    monkeypatch.setattr(api, "construir_indice", falla)

    with pytest.raises(type(error)):
        with TestClient(api.app):
            pass
