"""Marca de la aplicación: nombre, símbolo (historial que se abre en escenarios) y sus versiones SVG y PNG."""
from __future__ import annotations

import io

NOMBRE = "Leonardo Valencia"
PRODUCTO = "Pronóstico de fallas"

# Trazos del símbolo en una cuadrícula de 32 × 32
HISTORIAL = [(2, 19), (6.5, 13.5), (10.5, 18.5), (15, 16)]
FUTUROS = [[(15, 16), (28, 5.5)], [(15, 16), (28, 26.5)]]
PROMEDIO = [(15, 16), (27, 16)]
PUNTO = (28, 16)


def svg(alto: int = 28, trazo: str = "#ffffff", acento: str = "#4aa3f0") -> str:
    """Símbolo en SVG para la página (sin fondo)."""
    pts = lambda t: " ".join(f"{x},{y}" for x, y in t)
    linea = lambda t, c, w, o=1: (f"<polyline points='{pts(t)}' fill='none' stroke='{c}' stroke-width='{w}' stroke-opacity='{o}' "
                                  "stroke-linecap='round' stroke-linejoin='round'/>")
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{alto}' height='{alto}' viewBox='0 0 32 32' aria-hidden='true'>"
            + "".join(linea(f, acento, 2, .55) for f in FUTUROS) + linea(PROMEDIO, acento, 2.6) + linea(HISTORIAL, trazo, 2.6)
            + f"<circle cx='{PUNTO[0]}' cy='{PUNTO[1]}' r='2.7' fill='{acento}'/></svg>")


def imagen(lado: int = 192, fondo: str | None = "#1d2d3e", trazo: str = "#ffffff", acento: str = "#4aa3f0", margen: float = .16):
    """Símbolo como imagen PIL (íconos y documentos)."""
    from PIL import Image, ImageColor, ImageDraw
    s = 4                                                        # se dibuja más grande y se reduce para suavizar bordes
    n = lado * s
    lienzo = Image.new("RGBA", (n, n), ImageColor.getrgb(fondo) + (255,) if fondo else (0, 0, 0, 0))
    k, o = n * (1 - 2 * margen) / 32, n * margen
    xy = lambda p: (o + p[0] * k, o + p[1] * k)
    tenue = ImageColor.getrgb(acento)
    base = ImageColor.getrgb(fondo) if fondo else (255, 255, 255)
    tenue = tuple(int(.55 * a + .45 * b) for a, b in zip(tenue, base))
    d = ImageDraw.Draw(lienzo)

    def linea(t, color, w):
        r = w * k / 2
        d.line([xy(p) for p in t], fill=color, width=round(w * k), joint="curve")
        for p in t:
            x, y = xy(p)
            d.ellipse([x - r, y - r, x + r, y + r], fill=color)
    for f in FUTUROS:
        linea(f, tenue, 2)
    linea(PROMEDIO, acento, 2.6)
    linea(HISTORIAL, trazo, 2.6)
    x, y = xy(PUNTO)
    d.ellipse([x - 2.7 * k, y - 2.7 * k, x + 2.7 * k, y + 2.7 * k], fill=acento)
    return lienzo.resize((lado, lado), Image.LANCZOS)


def png(lado: int = 192, **opciones) -> io.BytesIO:
    buf = io.BytesIO()
    imagen(lado, **opciones).save(buf, format="PNG")
    buf.seek(0)
    return buf
