import httpx
import ollama
import pytest

import rag
from rag import (
    ErrorDocumentos,
    ErrorModelo,
    armar_prompt,
    buscar,
    buscar_por_vector,
    cargar_fragmentos,
    construir_indice,
    indexar,
    partir_en_fragmentos,
    responder,
    similitud,
)


def fake_embeddings(vector):
    """Devuelve una función de embeddings que da el mismo vector para todo."""
    return lambda textos: [vector for _ in textos]


def indice_de_ejemplo():
    return [
        {"fuente": "envios.txt", "texto": "El envío cuesta 4500 pesos.", "vector": [1.0, 0.0]},
        {"fuente": "garantia.txt", "texto": "La garantía dura 12 meses.", "vector": [0.0, 1.0]},
    ]


# --- partir y cargar documentos -------------------------------------------

def test_partir_en_fragmentos_separa_parrafos():
    texto = "Primer párrafo.\n\nSegundo párrafo.\n\n\nTercer párrafo."
    assert partir_en_fragmentos(texto) == [
        "Primer párrafo.",
        "Segundo párrafo.",
        "Tercer párrafo.",
    ]


def test_cargar_fragmentos_lee_todos_los_txt(tmp_path):
    (tmp_path / "a.txt").write_text("Uno.\n\nDos.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Tres.", encoding="utf-8")
    (tmp_path / "ignorado.md").write_text("No va.", encoding="utf-8")

    fragmentos = cargar_fragmentos(str(tmp_path))

    assert [(f["fuente"], f["texto"]) for f in fragmentos] == [
        ("a.txt", "Uno."),
        ("a.txt", "Dos."),
        ("b.txt", "Tres."),
    ]


def test_cargar_fragmentos_falla_si_la_carpeta_no_existe(tmp_path):
    with pytest.raises(ErrorDocumentos, match="No existe la carpeta"):
        cargar_fragmentos(str(tmp_path / "no_existe"))


def test_cargar_fragmentos_falla_si_no_hay_texto(tmp_path):
    (tmp_path / "vacio.txt").write_text("\n\n  \n", encoding="utf-8")
    with pytest.raises(ErrorDocumentos, match="No hay texto"):
        cargar_fragmentos(str(tmp_path))


def test_cargar_fragmentos_falla_si_un_archivo_no_es_utf8(tmp_path):
    (tmp_path / "raro.txt").write_bytes("envío".encode("latin-1"))
    with pytest.raises(ErrorDocumentos, match="UTF-8"):
        cargar_fragmentos(str(tmp_path))


def test_los_documentos_reales_tienen_contenido():
    fragmentos = cargar_fragmentos("documentos")
    assert len(fragmentos) > 0
    assert all(f["texto"] for f in fragmentos)


# --- similitud y búsqueda --------------------------------------------------

def test_similitud_de_vectores_iguales_es_1():
    assert similitud([1, 0], [1, 0]) == pytest.approx(1.0)


def test_similitud_de_vectores_perpendiculares_es_0():
    assert similitud([1, 0], [0, 1]) == pytest.approx(0.0)


def test_similitud_falla_si_los_vectores_tienen_distinto_largo():
    with pytest.raises(ValueError, match="distinto largo"):
        similitud([1, 0], [1, 0, 0])


def test_similitud_falla_con_vector_de_ceros():
    with pytest.raises(ValueError, match="ceros"):
        similitud([0, 0], [1, 0])


def test_buscar_por_vector_devuelve_los_mas_parecidos_primero():
    indice = [
        {"fuente": "a.txt", "texto": "A", "vector": [1, 0]},
        {"fuente": "b.txt", "texto": "B", "vector": [0, 1]},
        {"fuente": "c.txt", "texto": "C", "vector": [0.9, 0.1]},
    ]
    resultado = buscar_por_vector([1, 0], indice, k=2)
    assert [f["texto"] for f in resultado] == ["A", "C"]


def test_buscar_por_vector_rechaza_k_menor_a_1():
    with pytest.raises(ValueError, match="k"):
        buscar_por_vector([1, 0], indice_de_ejemplo(), k=0)


def test_buscar_por_vector_rechaza_indice_vacio():
    with pytest.raises(ValueError, match="vacío"):
        buscar_por_vector([1, 0], [], k=1)


def test_buscar_usa_el_prefijo_de_pregunta():
    recibidos = []

    def obtener(textos):
        recibidos.extend(textos)
        return [[1.0, 0.0] for _ in textos]

    buscar("hola", indice_de_ejemplo(), k=1, obtener_embeddings=obtener)
    assert recibidos == ["search_query: hola"]


# --- indexar ---------------------------------------------------------------

def test_indexar_agrega_el_vector_al_fragmento():
    fragmentos = [{"fuente": "a.txt", "texto": "hola"}]
    indice = indexar(fragmentos, obtener_embeddings=fake_embeddings([1.0, 2.0]))
    assert indice[0]["vector"] == [1.0, 2.0]
    assert indice[0]["texto"] == "hola"


def test_indexar_usa_el_prefijo_de_documento_y_pide_todo_junto():
    llamadas = []

    def obtener(textos):
        llamadas.append(list(textos))
        return [[1.0] for _ in textos]

    indexar(
        [{"fuente": "a.txt", "texto": "uno"}, {"fuente": "a.txt", "texto": "dos"}],
        obtener_embeddings=obtener,
    )
    assert llamadas == [["search_document: uno", "search_document: dos"]]


def test_indexar_falla_si_vuelven_menos_vectores_que_fragmentos():
    fragmentos = [{"fuente": "a.txt", "texto": "uno"}, {"fuente": "a.txt", "texto": "dos"}]
    with pytest.raises(ErrorModelo, match="vectores"):
        indexar(fragmentos, obtener_embeddings=lambda textos: [[1.0]])


def test_construir_indice_junta_carga_y_vectores(tmp_path):
    (tmp_path / "a.txt").write_text("Uno.\n\nDos.", encoding="utf-8")
    indice = construir_indice(str(tmp_path), obtener_embeddings=fake_embeddings([1.0]))
    assert len(indice) == 2
    assert all(f["vector"] == [1.0] for f in indice)


# --- prompt y responder ----------------------------------------------------

def test_armar_prompt_incluye_pregunta_y_fuentes():
    fragmentos = [{"fuente": "envios.txt", "texto": "El envío cuesta 4500 pesos."}]
    prompt = armar_prompt("¿Cuánto cuesta el envío?", fragmentos)
    assert "¿Cuánto cuesta el envío?" in prompt
    assert "El envío cuesta 4500 pesos." in prompt
    assert "envios.txt" in prompt


def test_armar_prompt_pone_las_instrucciones_antes_de_los_fragmentos():
    prompt = armar_prompt("hola", [{"fuente": "a.txt", "texto": "X"}], instrucciones="REGLAS")
    assert prompt.index("REGLAS") < prompt.index("Fragmentos:") < prompt.index("[a.txt] X")
    assert prompt.endswith("Pregunta: hola")


def test_responder_devuelve_respuesta_fuentes_y_fragmentos():
    resultado = responder(
        "¿cuánto cuesta el envío?",
        indice_de_ejemplo(),
        k=1,
        generar=lambda prompt: "4500 pesos",
        obtener_embeddings=fake_embeddings([1.0, 0.0]),
    )
    assert resultado["respuesta"] == "4500 pesos"
    assert resultado["fuentes"] == ["envios.txt"]
    assert resultado["fragmentos"] == [
        {"fuente": "envios.txt", "texto": "El envío cuesta 4500 pesos."}
    ]


def test_responder_le_pasa_al_modelo_solo_los_fragmentos_encontrados():
    resultado = responder(
        "¿cuánto cuesta el envío?",
        indice_de_ejemplo(),
        k=1,
        generar=lambda prompt: prompt,
        obtener_embeddings=fake_embeddings([1.0, 0.0]),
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
        obtener_embeddings=fake_embeddings([1.0, 0.0]),
    )
    assert resultado["fuentes"] == ["envios.txt"]


def test_responder_usa_las_instrucciones_que_le_pasan():
    resultado = responder(
        "hola",
        indice_de_ejemplo(),
        k=1,
        generar=lambda prompt: prompt,
        obtener_embeddings=fake_embeddings([1.0, 0.0]),
        instrucciones="REGLAS DE PRUEBA",
    )
    assert "REGLAS DE PRUEBA" in resultado["respuesta"]


def test_responder_no_lista_fuentes_si_el_modelo_no_encontro_la_informacion():
    resultado = responder(
        "¿Tienen sucursal en Brasil?",
        indice_de_ejemplo(),
        k=2,
        generar=lambda prompt: "No encontré esa información en los documentos.",
        obtener_embeddings=fake_embeddings([1.0, 0.0]),
    )
    assert resultado["fuentes"] == []
    assert len(resultado["fragmentos"]) == 2


# --- errores de Ollama (sin Ollama real) -----------------------------------

def test_embeddings_con_lista_vacia_no_llama_a_ollama(monkeypatch):
    def no_deberia_llamarse(**kwargs):
        raise AssertionError("no se esperaba una llamada")

    monkeypatch.setattr(rag.cliente, "embed", no_deberia_llamarse)
    assert rag.embeddings([]) == []


def test_embeddings_devuelve_un_vector_por_texto(monkeypatch):
    monkeypatch.setattr(
        rag.cliente, "embed", lambda **kwargs: {"embeddings": [[1.0], [2.0]]}
    )
    assert rag.embeddings(["a", "b"]) == [[1.0], [2.0]]


@pytest.mark.parametrize(
    "error, texto_esperado",
    [
        (ConnectionError("rechazada"), "No se pudo conectar"),
        (httpx.ReadTimeout("lento"), "tardó más de"),
        (ollama.ResponseError("model not found", 404), "model not found"),
    ],
)
def test_los_errores_de_ollama_se_traducen_a_error_modelo(monkeypatch, error, texto_esperado):
    def falla(**kwargs):
        raise error

    monkeypatch.setattr(rag.cliente, "embed", falla)
    monkeypatch.setattr(rag.cliente, "chat", falla)

    with pytest.raises(ErrorModelo, match=texto_esperado):
        rag.embeddings(["hola"])
    with pytest.raises(ErrorModelo, match=texto_esperado):
        rag.generar_respuesta("hola")


def test_generar_respuesta_falla_si_el_modelo_devuelve_vacio(monkeypatch):
    monkeypatch.setattr(
        rag.cliente, "chat", lambda **kwargs: {"message": {"content": "  "}}
    )
    with pytest.raises(ErrorModelo, match="vacía"):
        rag.generar_respuesta("hola")


def test_generar_respuesta_devuelve_el_texto_del_modelo(monkeypatch):
    monkeypatch.setattr(
        rag.cliente, "chat", lambda **kwargs: {"message": {"content": " 4500 pesos \n"}}
    )
    assert rag.generar_respuesta("hola") == "4500 pesos"
