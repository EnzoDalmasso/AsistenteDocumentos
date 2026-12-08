import json

import pytest

import evaluacion
from evaluacion import (
    CASOS,
    CONFIGURACIONES,
    cifras_inventadas,
    cumple,
    evaluar_recuperacion,
    evaluar_respuestas,
    generar_reporte,
    posicion_de_evidencia,
)
from rag import ErrorModelo, cargar_fragmentos


# --- cumple ----------------------------------------------------------------

def test_cumple_acepta_si_contiene_lo_esperado():
    assert cumple("El envío cuesta 4500 pesos", {"debe_contener": ["4500"]}) is True


def test_cumple_rechaza_si_falta_lo_esperado():
    assert cumple("No sé", {"debe_contener": ["4500"]}) is False


def test_cumple_rechaza_si_aparece_algo_prohibido():
    assert cumple("No encontré esa información", {"no_debe_contener": ["No encontré"]}) is False


def test_cumple_ignora_mayusculas_y_minusculas():
    assert cumple("NO ENCONTRÉ eso", {"debe_contener": ["no encontré"]}) is True


def test_cumple_no_confunde_un_numero_con_otro_que_lo_contiene():
    assert cumple("Se despacha hasta las 140", {"debe_contener": ["14"]}) is False
    assert cumple("Se despacha hasta las 14 horas", {"debe_contener": ["14"]}) is True


# --- cifras inventadas -------------------------------------------------------

FRAGMENTOS = [{"fuente": "envios.txt", "texto": "El envío cuesta 4500 pesos."}]


def test_cifras_inventadas_vacio_si_todo_viene_de_los_fragmentos():
    assert cifras_inventadas("¿Cuánto cuesta?", "Cuesta 4500 pesos.", FRAGMENTOS) == []


def test_cifras_inventadas_detecta_un_numero_que_no_esta_en_ningun_lado():
    assert cifras_inventadas("¿Cuánto cuesta?", "Cuesta 3000 pesos.", FRAGMENTOS) == ["3000"]


def test_cifras_inventadas_permite_numeros_de_la_pregunta():
    assert cifras_inventadas("Si compro por 60000 pesos...", "Con 60000 es gratis", FRAGMENTOS) == []


def test_cifras_inventadas_entiende_separador_de_miles():
    assert cifras_inventadas("¿Cuánto?", "Cuesta 4.500 pesos.", FRAGMENTOS) == []


# --- recuperación ----------------------------------------------------------

def test_posicion_de_evidencia_devuelve_la_posicion_empezando_en_1():
    fragmentos = [{"texto": "otra cosa"}, {"texto": "El envío cuesta 4500 pesos."}]
    assert posicion_de_evidencia({"evidencia": "4500 pesos"}, fragmentos) == 2


def test_posicion_de_evidencia_none_si_no_esta_o_no_hay_evidencia():
    fragmentos = [{"texto": "otra cosa"}]
    assert posicion_de_evidencia({"evidencia": "4500 pesos"}, fragmentos) is None
    assert posicion_de_evidencia({"evidencia": None}, fragmentos) is None


def test_evaluar_recuperacion_calcula_recall_y_mrr():
    casos = [
        {"pregunta": "p1", "evidencia": "uno"},   # posición 1
        {"pregunta": "p2", "evidencia": "dos"},   # posición 2
        {"pregunta": "p3", "evidencia": "tres"},  # no aparece
        {"pregunta": "p4", "evidencia": None},    # se ignora
    ]
    resultados_falsos = {
        "p1": [{"texto": "uno"}, {"texto": "x"}],
        "p2": [{"texto": "x"}, {"texto": "dos"}],
        "p3": [{"texto": "x"}, {"texto": "y"}],
    }
    resumen = evaluar_recuperacion(
        casos, indice=[], k=2, buscar_fn=lambda pregunta, indice, k: resultados_falsos[pregunta]
    )
    assert resumen["total"] == 3
    assert resumen["recall_1"] == pytest.approx(1 / 3)
    assert resumen["recall_k"] == pytest.approx(2 / 3)
    assert resumen["mrr"] == pytest.approx((1 + 0.5) / 3)
    assert resumen["fallos"] == ["p3"]


def test_evaluar_recuperacion_sin_casos_con_evidencia_no_divide_por_cero():
    resumen = evaluar_recuperacion([{"pregunta": "p", "evidencia": None}], indice=[],
                                   buscar_fn=lambda *args: [])
    assert resumen["total"] == 0 and resumen["mrr"] == 0.0


# --- respuestas ------------------------------------------------------------

CONFIG = {"nombre": "prueba", "instrucciones": "REGLAS", "k": 2}


def test_evaluar_respuestas_cuenta_aprobados_y_pasa_la_configuracion():
    recibido = {}

    def falso(pregunta, indice, k, instrucciones):
        recibido.update(k=k, instrucciones=instrucciones)
        return {"respuesta": "4500 pesos", "fuentes": [], "fragmentos": FRAGMENTOS}

    casos = [{"pregunta": "¿Cuánto?", "debe_contener": ["4500"]},
             {"pregunta": "¿Otra?", "debe_contener": ["999"]}]
    resumen = evaluar_respuestas(casos, [], CONFIG, responder_fn=falso)

    assert (resumen["aprobados"], resumen["total"]) == (1, 2)
    assert recibido == {"k": 2, "instrucciones": "REGLAS"}


def test_evaluar_respuestas_cuenta_cifras_inventadas():
    def falso(pregunta, indice, k, instrucciones):
        return {"respuesta": "Son 7777 pesos", "fuentes": [], "fragmentos": FRAGMENTOS}

    resumen = evaluar_respuestas([{"pregunta": "¿Cuánto?"}], [], CONFIG, responder_fn=falso)
    assert resumen["con_cifras_inventadas"] == 1


def test_evaluar_respuestas_sigue_si_un_caso_falla_por_el_modelo():
    def falso(pregunta, indice, k, instrucciones):
        if pregunta == "mala":
            raise ErrorModelo("Ollama apagado")
        return {"respuesta": "ok", "fuentes": [], "fragmentos": []}

    casos = [{"pregunta": "mala"}, {"pregunta": "buena"}]
    resumen = evaluar_respuestas(casos, [], CONFIG, responder_fn=falso)

    assert resumen["errores"] == 1
    assert resumen["aprobados"] == 1
    assert resumen["resultados"][0]["error"] == "Ollama apagado"


# --- reporte ---------------------------------------------------------------

def test_generar_reporte_muestra_metricas_y_fallas():
    recuperacion = {"total": 2, "k": 3, "recall_1": 0.5, "recall_k": 1.0, "mrr": 0.75, "fallos": []}
    config = {
        "nombre": "prompt v2, k=3", "k": 3, "aprobados": 1, "total": 2,
        "con_cifras_inventadas": 0, "errores": 0,
        "resultados": [{"pregunta": "¿Mala?", "respuesta": "no sé", "cumple": False,
                        "cifras_inventadas": [], "error": None}],
    }
    reporte = generar_reporte(recuperacion, [config], "2026-12-08 10:00")

    assert "Recall@1 | 0.50" in reporte
    assert "MRR | 0.75" in reporte
    assert "prompt v2, k=3 | 1/2" in reporte
    assert "¿Mala? → no sé" in reporte


# --- main --------------------------------------------------------------------

def test_main_solo_recuperacion_guarda_el_reporte(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluacion, "construir_indice", lambda carpeta: [])
    monkeypatch.setattr(
        evaluacion, "evaluar_recuperacion",
        lambda casos, indice: {"total": 1, "k": 3, "recall_1": 1.0, "recall_k": 1.0,
                               "mrr": 1.0, "fallos": []},
    )
    salida = tmp_path / "res"

    codigo = evaluacion.main(["--solo-recuperacion", "--salida", str(salida)])

    assert codigo == 0
    assert "Recall@1" in (salida / "evaluacion.md").read_text(encoding="utf-8")
    assert json.loads((salida / "evaluacion.json").read_text(encoding="utf-8"))["configuraciones"] == []


def test_main_devuelve_1_si_ollama_falla(tmp_path, monkeypatch, capsys):
    def falla(carpeta):
        raise ErrorModelo("Ollama apagado")

    monkeypatch.setattr(evaluacion, "construir_indice", falla)

    assert evaluacion.main(["--salida", str(tmp_path)]) == 1
    assert "Ollama apagado" in capsys.readouterr().out


# --- coherencia de los datos de evaluación -----------------------------------

def test_cada_evidencia_existe_en_los_documentos_reales():
    textos = [f["texto"].lower() for f in cargar_fragmentos("documentos")]
    for caso in CASOS:
        if caso["evidencia"] is not None:
            assert any(caso["evidencia"].lower() in t for t in textos), caso["pregunta"]


def test_las_configuraciones_tienen_nombre_k_e_instrucciones():
    for config in CONFIGURACIONES:
        assert config["nombre"] and config["k"] >= 1 and config["instrucciones"]
