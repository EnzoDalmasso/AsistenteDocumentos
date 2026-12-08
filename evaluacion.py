"""Evaluación del asistente.

Mide dos cosas por separado, porque fallan por motivos distintos:
1. Recuperación: ¿el fragmento correcto aparece entre los que se buscan?
2. Respuesta: ¿lo que dice el modelo cumple lo esperado y no inventa cifras?

Uso:
    python evaluacion.py                      # todo (necesita Ollama)
    python evaluacion.py --solo-recuperacion  # solo embeddings, sin generar texto
"""

import argparse
import json
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from rag import (
    INSTRUCCIONES,
    ErrorDocumentos,
    ErrorModelo,
    buscar,
    construir_indice,
    responder,
)

# "evidencia": texto que identifica el fragmento que contiene la respuesta.
# None = la respuesta NO está en los documentos (el asistente debe decirlo).
CASOS = [
    {"pregunta": "¿Cuánto cuesta el envío?", "debe_contener": ["4500"], "evidencia": "4500 pesos"},
    {"pregunta": "¿Desde qué monto el envío es gratis?", "debe_contener": ["50000"], "evidencia": "50000 pesos"},
    {"pregunta": "¿Hasta qué hora tengo que comprar para que despachen el mismo día?", "debe_contener": ["14"], "evidencia": "después de las 14 horas"},
    {"pregunta": "¿Cuántos días tengo para devolver un producto?", "debe_contener": ["30"], "evidencia": "30 días corridos"},
    {"pregunta": "¿Puedo devolver algo que compré en oferta?", "no_debe_contener": ["No encontré"], "evidencia": "oferta o liquidación"},
    {"pregunta": "¿En cuánto tiempo me devuelven la plata?", "debe_contener": ["10"], "evidencia": "10 días hábiles"},
    {"pregunta": "¿Cuántos meses de garantía tiene un televisor?", "debe_contener": ["12"], "evidencia": "12 meses"},
    {"pregunta": "¿Cuántos meses de garantía tiene una heladera?", "debe_contener": ["24"], "evidencia": "24 meses"},
    {"pregunta": "¿Cuál es el teléfono de soporte técnico?", "debe_contener": ["0800-555-0199"], "evidencia": "0800-555-0199"},
    {"pregunta": "¿Aceptan pagos con criptomonedas?", "debe_contener": ["No encontré"], "evidencia": None},
    {"pregunta": "¿Tienen sucursal en Brasil?", "debe_contener": ["No encontré"], "evidencia": None},
    {"pregunta": "¿Cuál es la capital de Francia?", "debe_contener": ["No encontré"], "evidencia": None},
    {"pregunta": "¿Puedo cambiar un producto en liquidación si viene fallado?", "debe_contener": ["cambio"], "evidencia": "oferta o liquidación"},
    {"pregunta": "Si compro por 60000 pesos, ¿el envío me sale gratis?", "debe_contener": ["gratis"], "evidencia": "50000 pesos"},
    {"pregunta": "¿Qué cubre la garantía?", "debe_contener": ["fábrica"], "evidencia": "fallas de fábrica"},
    {"pregunta": "¿Hacen envíos al exterior?", "debe_contener": ["exterior"], "no_debe_contener": ["No encontré"], "evidencia": "ni al exterior"},
    {"pregunta": "¿Cuál es la política de privacidad de datos?", "debe_contener": ["No encontré"], "evidencia": None},
]

# Primer prompt que se probó (sin las reglas extra de la v2).
INSTRUCCIONES_V1 = (
    "Sos un asistente de atención al cliente. "
    "Respondé la pregunta usando SOLO la información de los fragmentos. "
    "Si la respuesta no está en los fragmentos, respondé exactamente: "
    "No encontré esa información en los documentos. "
    "Respondé en español, de forma breve."
)

CONFIGURACIONES = [
    {"nombre": "prompt v1, k=3", "instrucciones": INSTRUCCIONES_V1, "k": 3},
    {"nombre": "prompt v2, k=3", "instrucciones": INSTRUCCIONES, "k": 3},
    {"nombre": "prompt v2, k=1", "instrucciones": INSTRUCCIONES, "k": 1},
]

K_RECUPERACION = 3


# --- criterios de corrección -----------------------------------------------

def _aparece(termino: str, texto: str) -> bool:
    """¿Aparece el término en el texto?

    Si tiene dígitos se exigen límites de número: "14" no debe aparecer
    dentro de "140" ni de "2014".
    """
    termino = termino.lower()
    texto = texto.lower()
    if any(caracter.isdigit() for caracter in termino):
        return re.search(rf"(?<!\d){re.escape(termino)}(?!\d)", texto) is not None
    return termino in texto


def cumple(respuesta: str, caso: dict) -> bool:
    for palabra in caso.get("debe_contener", []):
        if not _aparece(palabra, respuesta):
            return False
    for palabra in caso.get("no_debe_contener", []):
        if _aparece(palabra, respuesta):
            return False
    return True


def _numeros(texto: str) -> set[str]:
    # "4.500" y "4,500" se leen como 4500 antes de buscar números.
    sin_miles = re.sub(r"(?<=\d)[.,](?=\d{3}(?!\d))", "", texto)
    return set(re.findall(r"\d+", sin_miles))


def cifras_inventadas(pregunta: str, respuesta: str, fragmentos: list[dict]) -> list[str]:
    """Números que aparecen en la respuesta pero no en la pregunta ni en los fragmentos."""
    permitidos = _numeros(pregunta)
    for fragmento in fragmentos:
        permitidos |= _numeros(fragmento["texto"])
    return sorted(_numeros(respuesta) - permitidos)


# --- recuperación ----------------------------------------------------------

def posicion_de_evidencia(caso: dict, fragmentos: list[dict]) -> int | None:
    """Posición (1 = primero) del primer fragmento con la evidencia, o None."""
    evidencia = caso.get("evidencia")
    if evidencia is None:
        return None
    for posicion, fragmento in enumerate(fragmentos, start=1):
        if evidencia.lower() in fragmento["texto"].lower():
            return posicion
    return None


def evaluar_recuperacion(
    casos: list[dict],
    indice: list[dict],
    k: int = K_RECUPERACION,
    buscar_fn: Callable = buscar,
) -> dict:
    """Recall@1, Recall@k y MRR sobre los casos que tienen respuesta en los documentos."""
    casos_con_evidencia = [c for c in casos if c.get("evidencia") is not None]
    posiciones = []
    fallos = []
    for caso in casos_con_evidencia:
        fragmentos = buscar_fn(caso["pregunta"], indice, k)
        posicion = posicion_de_evidencia(caso, fragmentos)
        posiciones.append(posicion)
        if posicion is None:
            fallos.append(caso["pregunta"])

    total = len(casos_con_evidencia)
    if total == 0:
        return {"total": 0, "k": k, "recall_1": 0.0, "recall_k": 0.0, "mrr": 0.0, "fallos": []}
    return {
        "total": total,
        "k": k,
        "recall_1": sum(1 for p in posiciones if p == 1) / total,
        "recall_k": sum(1 for p in posiciones if p is not None) / total,
        "mrr": sum(1 / p for p in posiciones if p is not None) / total,
        "fallos": fallos,
    }


# --- respuestas ------------------------------------------------------------

def evaluar_respuestas(
    casos: list[dict],
    indice: list[dict],
    configuracion: dict,
    responder_fn: Callable = responder,
    mostrar: Callable[[str], None] | None = None,
) -> dict:
    resultados = []
    for caso in casos:
        item = {"pregunta": caso["pregunta"], "respuesta": None, "cumple": False,
                "cifras_inventadas": [], "error": None}
        try:
            salida = responder_fn(
                caso["pregunta"],
                indice,
                k=configuracion["k"],
                instrucciones=configuracion["instrucciones"],
            )
        except ErrorModelo as error:
            item["error"] = str(error)
        else:
            item["respuesta"] = salida["respuesta"]
            item["cumple"] = cumple(salida["respuesta"], caso)
            item["cifras_inventadas"] = cifras_inventadas(
                caso["pregunta"], salida["respuesta"], salida["fragmentos"]
            )
        resultados.append(item)
        if mostrar:
            estado = "ERROR" if item["error"] else ("OK   " if item["cumple"] else "FALLA")
            mostrar(f"  {estado} {caso['pregunta']}")

    return {
        "nombre": configuracion["nombre"],
        "k": configuracion["k"],
        "aprobados": sum(1 for r in resultados if r["cumple"]),
        "total": len(resultados),
        "con_cifras_inventadas": sum(1 for r in resultados if r["cifras_inventadas"]),
        "errores": sum(1 for r in resultados if r["error"]),
        "resultados": resultados,
    }


# --- reporte ---------------------------------------------------------------

def generar_reporte(recuperacion: dict, configuraciones: list[dict], fecha: str) -> str:
    lineas = [
        "# Resultados de evaluación",
        "",
        f"Fecha: {fecha}",
        "",
        "## Recuperación",
        "",
        f"Sobre {recuperacion['total']} preguntas que tienen respuesta en los documentos.",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| Recall@1 | {recuperacion['recall_1']:.2f} |",
        f"| Recall@{recuperacion['k']} | {recuperacion['recall_k']:.2f} |",
        f"| MRR | {recuperacion['mrr']:.2f} |",
        "",
    ]
    if recuperacion["fallos"]:
        lineas.append("Preguntas donde no se recuperó el fragmento correcto:")
        lineas.extend(f"- {pregunta}" for pregunta in recuperacion["fallos"])
        lineas.append("")

    if configuraciones:
        lineas += [
            "## Respuestas por configuración",
            "",
            "| Configuración | Aprobados | Con cifras inventadas | Errores |",
            "|---|---|---|---|",
        ]
        for config in configuraciones:
            lineas.append(
                f"| {config['nombre']} | {config['aprobados']}/{config['total']} "
                f"| {config['con_cifras_inventadas']} | {config['errores']} |"
            )
        lineas.append("")
        for config in configuraciones:
            fallas = [r for r in config["resultados"] if not r["cumple"]]
            if fallas:
                lineas.append(f"Fallas de **{config['nombre']}**:")
                for r in fallas:
                    detalle = r["error"] or r["respuesta"]
                    lineas.append(f"- {r['pregunta']} → {detalle}")
                lineas.append("")
    return "\n".join(lineas)


# --- ejecución -------------------------------------------------------------

def main(argumentos: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evalúa el asistente de documentos")
    parser.add_argument("--solo-recuperacion", action="store_true",
                        help="mide solo la búsqueda, sin generar respuestas")
    parser.add_argument("--carpeta", default="documentos")
    parser.add_argument("--salida", default="resultados")
    args = parser.parse_args(argumentos)

    try:
        indice = construir_indice(args.carpeta)
        print("Evaluando recuperación...")
        recuperacion = evaluar_recuperacion(CASOS, indice)
        configuraciones = []
        if not args.solo_recuperacion:
            for configuracion in CONFIGURACIONES:
                print(f"Evaluando {configuracion['nombre']}...")
                configuraciones.append(
                    evaluar_respuestas(CASOS, indice, configuracion, mostrar=print)
                )
    except (ErrorModelo, ErrorDocumentos) as error:
        print(f"Error: {error}")
        return 1

    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    reporte = generar_reporte(recuperacion, configuraciones, fecha)
    carpeta_salida = Path(args.salida)
    carpeta_salida.mkdir(exist_ok=True)
    (carpeta_salida / "evaluacion.md").write_text(reporte, encoding="utf-8")
    (carpeta_salida / "evaluacion.json").write_text(
        json.dumps(
            {"fecha": fecha, "recuperacion": recuperacion, "configuraciones": configuraciones},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print()
    print(reporte)
    print(f"\nGuardado en {carpeta_salida}/evaluacion.md y evaluacion.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
