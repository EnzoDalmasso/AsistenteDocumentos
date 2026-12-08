from rag import partir_en_fragmentos,cargar_fragmentos,similitud,buscar_por_vector,indexar,buscar, armar_prompt,responder

import pytest


def test_partir_en_fragmentos_separa_parrafos():
    texto = "Primer párrafo.\n\nSegundo párrafo.\n\n\nTercer párrafo."
    assert partir_en_fragmentos(texto) == ["Primer párrafo.", "Segundo párrafo.", "Tercer párrafo."]

def test_cargar_fragmentos_lee_todos_los_documentos():
    fragmentos= cargar_fragmentos("documentos")
    assert len(fragmentos)==9
    assert {f["fuente"]for f in fragmentos} == {"devoluciones.txt","envios.txt","garantia.txt"}


def test_similitud_de_vectores_iguales_es_1():
    assert similitud([1,0],[1,0]) == pytest.approx(1.0)

def test_similitud_de_vectores_perpendiculares_es_0():
    assert similitud([1,0],[0,1]) == pytest.approx(0.0)

def test_buscar_por_vector_devuelve_los_mas_parecidos_primero():
    indice= [
        {"fuente": "a.txt","texto": "A", "vector": [1,0]},
        {"fuente": "b.txt","texto": "B", "vector": [0,1]},
        {"fuente": "c.txt","texto": "C", "vector": [0.9,0.1]}
    ]

    resultado = buscar_por_vector([1,0],indice, k=2)
    assert [f["texto"] for f in resultado] == ["A","C"]

def test_indexar_agrega_el_vector_al_fragmento():
    fragmentos = [{"fuente": "a.txt", "texto": "hola"}]
    indice = indexar(fragmentos, obtener_embedding=lambda texto: [1.0, 2.0])
    assert indice[0]["vector"] == [1.0, 2.0]
    assert indice[0]["texto"] =="hola"

def test_indexar_usa_el_prefijo_de_documento():
    fragmentos= [{"fuente": "a.txt", "texto": "hola"}]
    indice = indexar(fragmentos, obtener_embedding=lambda texto: [float(texto.startswith("search_document: "))])
    assert indice[0]["vector"] == [1.0]

def test_buscar_usa_el_prefijo_de_pregunta():
    indice = [
        {"fuente": "a.text", "texto": "A", "vector": [1.0,0.0]},
        {"fuente": "b.text", "texto": "B", "vector": [0.0,1.0]}
    ]
    obtener = lambda texto: [1.0, 0.0] if texto.startswith("search_query: ") else [0.0, 1.0]
    resultado = buscar("hola", indice, k=1, obtener_embedding=obtener)
    assert resultado[0]["texto"] == "A"

def test_armar_prompt_incluye_pregunta_y_fuentes():
    fragmentos = [{"fuente": "envios.txt", "texto": "El envío cuesta 4500 pesos."}]
    prompt = armar_prompt("¿Cuánto cuesta el envío?", fragmentos)
    assert "¿Cuánto cuesta el envío?" in prompt
    assert "El envío cuesta 4500 pesos." in prompt
    assert "envios.txt" in prompt


def test_armar_prompt_ordena_responder_solo_con_los_fragmentos():
    prompt = armar_prompt("hola", [])
    assert "SOLO" in prompt


def test_responder_devuelve_respuesta_y_fuentes():
    indice = [
        {"fuente": "envios.txt", "texto": "El envío cuesta 4500 pesos.", "vector": [1.0, 0.0]},
        {"fuente": "garantia.txt", "texto": "La garantía dura 12 meses.", "vector": [0.0, 1.0]},
    ]
    resultado = responder(
        "¿cuánto cuesta el envío?",
        indice,
        k=1,
        generar=lambda prompt: "4500 pesos",
        obtener_embedding=lambda texto: [1.0, 0.0],
    )
    assert resultado["respuesta"] == "4500 pesos"
    assert resultado["fuentes"] == ["envios.txt"]


def test_responder_le_pasa_al_modelo_solo_los_fragmentos_encontrados():
    indice = [
        {"fuente": "envios.txt", "texto": "El envío cuesta 4500 pesos.", "vector": [1.0, 0.0]},
        {"fuente": "garantia.txt", "texto": "La garantía dura 12 meses.", "vector": [0.0, 1.0]},
    ]
    resultado = responder(
        "¿cuánto cuesta el envío?",
        indice,
        k=1,
        generar=lambda prompt: prompt,
        obtener_embedding=lambda texto: [1.0, 0.0],
    )
    assert "El envío cuesta 4500 pesos." in resultado["respuesta"]
    assert "La garantía dura 12 meses." not in resultado["respuesta"]


def test_responder_no_repite_las_fuentes():
    indice = [
        {"fuente": "envios.txt", "texto": "A", "vector": [1.0, 0.0]},
        {"fuente": "envios.txt", "texto": "B", "vector": [0.9, 0.1]},
    ]
    resultado = responder(
        "hola",
        indice,
        k=2,
        generar=lambda prompt: "ok",
        obtener_embedding=lambda texto: [1.0, 0.0],
    )
    assert resultado["fuentes"] == ["envios.txt"]