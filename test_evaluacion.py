from evaluacion import cumple


def test_cumple_acepta_si_contiene_lo_esperado():
    assert cumple("El envío cuesta 4500 pesos", {"debe_contener": ["4500"]}) is True


def test_cumple_rechaza_si_falta_lo_esperado():
    assert cumple("No sé", {"debe_contener": ["4500"]}) is False


def test_cumple_rechaza_si_aparece_algo_prohibido():
    assert cumple("No encontré esa información", {"no_debe_contener": ["No encontré"]}) is False


def test_cumple_ignora_mayusculas_y_minusculas():
    assert cumple("NO ENCONTRÉ eso", {"debe_contener": ["no encontré"]}) is True