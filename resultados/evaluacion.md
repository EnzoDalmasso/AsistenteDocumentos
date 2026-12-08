# Resultados de evaluación

Fecha: 2026-12-08 10:17

## Recuperación

Sobre 13 preguntas que tienen respuesta en los documentos.

| Métrica | Valor |
|---|---|
| Recall@1 | 0.69 |
| Recall@3 | 1.00 |
| MRR | 0.83 |

## Respuestas por configuración

| Configuración | Aprobados | Con cifras inventadas | Errores |
|---|---|---|---|
| prompt v1, k=3 | 14/17 | 0 | 0 |
| prompt v2, k=3 | 15/17 | 0 | 0 |
| prompt v2, k=1 | 12/17 | 0 | 0 |

Fallas de **prompt v1, k=3**:
- ¿Puedo devolver algo que compré en oferta? → No encontré esa información en los documentos.
- ¿Cuántos meses de garantía tiene un televisor? → Los electrodomésticos grandes tienen una garantía de 24 meses, por lo que un televisor tendría 24 meses de garantía.
- ¿Puedo cambiar un producto en liquidación si viene fallado? → No encontré esa información en los documentos.

Fallas de **prompt v2, k=3**:
- ¿Cuántos meses de garantía tiene un televisor? → Según los fragmentos, los electrodomésticos grandes de Tienda Pampa tienen una garantía de 24 meses. Dado que un televisor se considera un electrodoméstico grande, la garantía es de 24 meses.
- ¿Puedo cambiar un producto en liquidación si viene fallado? → No encontré esa información en los documentos.

Fallas de **prompt v2, k=1**:
- ¿Hasta qué hora tengo que comprar para que despachen el mismo día? → No encontré esa información en los documentos.
- ¿En cuánto tiempo me devuelven la plata? → No encontré esa información en los documentos.
- ¿Cuántos meses de garantía tiene un televisor? → No encontré esa información en los documentos.
- ¿Cuántos meses de garantía tiene una heladera? → No encontré esa información en los documentos.
- ¿Puedo cambiar un producto en liquidación si viene fallado? → No encontré esa información en los documentos.
