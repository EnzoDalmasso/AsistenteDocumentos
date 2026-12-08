CASOS = [
    {"pregunta": "¿Cuánto cuesta el envío?", "debe_contener": ["4500"]},
    {"pregunta": "¿Desde qué monto el envío es gratis?", "debe_contener": ["50000"]},
    {"pregunta": "¿Hasta qué hora tengo que comprar para que despachen el mismo día?", "debe_contener": ["14"]},
    {"pregunta": "¿Cuántos días tengo para devolver un producto?", "debe_contener": ["30"]},
    {"pregunta": "¿Puedo devolver algo que compré en oferta?", "no_debe_contener": ["No encontré"]},
    {"pregunta": "¿En cuánto tiempo me devuelven la plata?", "debe_contener": ["10"]},
    {"pregunta": "¿Cuántos meses de garantía tiene un televisor?", "debe_contener": ["12"]},
    {"pregunta": "¿Cuántos meses de garantía tiene una heladera?", "debe_contener": ["24"]},
    {"pregunta": "¿Cuál es el teléfono de soporte técnico?", "debe_contener": ["0800-555-0199"]},
    {"pregunta": "¿Aceptan pagos con criptomonedas?", "debe_contener": ["No encontré"]},
    {"pregunta": "¿Tienen sucursal en Brasil?", "debe_contener": ["No encontré"]},
    {"pregunta": "¿Cuál es la capital de Francia?", "debe_contener": ["No encontré"]},
    {"pregunta": "¿Puedo cambiar un producto en liquidación si viene fallado?", "debe_contener": ["cambio"]},
    {"pregunta": "Si compro por 60000 pesos, ¿el envío me sale gratis?", "debe_contener": ["gratis"]},
    {"pregunta": "¿Qué cubre la garantía?", "debe_contener": ["fábrica"]},
    {"pregunta": "¿Hacen envíos al exterior?", "debe_contener": ["exterior"], "no_debe_contener": ["No encontré"]},
    {"pregunta": "¿Cuál es la política de privacidad de datos?", "debe_contener": ["No encontré"]},
]

def cumple(respuesta: str, caso: dict) -> bool:
    respuesta = respuesta.lower()
    for palabra in caso.get("debe_contener", []):
        if palabra.lower() not in respuesta:
            return False
    for palabra in caso.get("no_debe_contener", []):
        if palabra.lower() in respuesta:
            return False
    return True


if __name__ == "__main__":
    from rag import cargar_fragmentos, indexar, responder

    indice = indexar(cargar_fragmentos("documentos"))
    aprobados = 0
    for caso in CASOS:
        respuesta = responder(caso["pregunta"], indice)["respuesta"]
        paso = cumple(respuesta, caso)
        if paso:
            aprobados += 1
        print("OK   " if paso else "FALLA", caso["pregunta"])
        if not paso:
            print("      respuesta:", respuesta)
    print(f"\nPuntaje: {aprobados}/{len(CASOS)}")