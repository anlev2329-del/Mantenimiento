"""Presentación en PowerPoint del pronóstico de fallas (python-pptx; funciona también en el navegador).

Los gráficos son nativos de PowerPoint: se pueden editar y traen sus datos. Cada diapositiva tiene un mensaje en el título,
una explicación al lado del gráfico y el detalle en las notas del orador.
"""
from __future__ import annotations

import copy
import io
import re

import numpy as np
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

import motor_fallas as mf
import narrativa as nv
from narrativa import cuanto, num, pct

NAVY, AZUL, AZUL_CLARO, TEAL, AMBAR = "1D2D3E", "0A6ED1", "A9C8EA", "1B9AAA", "C77700"
GRIS, TEXTO, TENUE, BORDE = "7A8794", "2C3E52", "556B82", "C8D1DC"
FONDO, TARJETA, REJILLA, LECTURA = "E6EBF1", "F6F8FA", "DDE4EB", "DDE8F4"
MENOS, MAS = "0F8292", "B93424"
ESCALA = [(0, "0F8292"), (.25, "6BB3BD"), (.5, "B4BFCA"), (.75, "DD9180"), (1, "B93424")]
SECUENCIA = [AZUL, AMBAR, TEAL, "8A4FB0", "66747F", "87939D", "A5AFB8"]
FUENTE = "Calibri"
PRODUCTO = "Pronóstico de fallas"
ANCHO, ALTO = 13.333, 7.5
X0, ANCHO_UTIL = .6, 12.13
Y_CUERPO, H_CUERPO = 1.78, 4.92
MES_CORTO = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]


def _mes(t: pd.Timestamp) -> str:
    return f"{MES_CORTO[t.month - 1]} {t.year % 100:02d}"


def _rgb(c: str) -> RGBColor:
    return RGBColor.from_string(c)


def _corta(t: str, n: int) -> str:
    return t if len(t) <= n else t[:n - 1].rstrip(" -.,") + "…"


def _tope(v: float) -> float:
    """Límite redondo del eje justo por encima de v."""
    paso = 10 ** np.floor(np.log10(max(v, 1)))
    return float(max(np.ceil(v / (paso / 2)) * paso / 2, 2))


# ── Texto ──────────────────────────────────────────────────────────────────

def _alto_texto(parrafos: list[str], pt: float, ancho: float, espacio: float) -> float:
    """Alto aproximado en pulgadas: Calibri ocupa en promedio 0,42 del tamaño por carácter; se usa 0,44 para dejar holgura."""
    por_linea = max(int(ancho * 72 / (pt * .44)), 1)
    total = 0.0
    for p in parrafos:
        largo, lineas = 0, 1
        for w in p.replace("**", "").split(" "):
            if largo + len(w) + (largo > 0) > por_linea:
                lineas, largo = lineas + 1, len(w)
            else:
                largo += len(w) + (largo > 0)
        total += lineas * pt * 1.2 + espacio
    return total / 72


def _ancho_titulo(t: str) -> float:
    """Ancho en pulgadas de un título a 28 pt, con anchos medios de Calibri negrita."""
    return sum(.27 if c in "iljtfrI.,:()· " else .85 if c in "mwMW" else .58 if c.isupper() else .53 for c in t) * 28 / 72


def _escribir(marco, parrafos: list[str], pt: float, color: str, espacio: float = 6, negrita: bool = False,
              alinear=PP_ALIGN.LEFT) -> None:
    for i, p in enumerate(parrafos):
        par = marco.paragraphs[0] if i == 0 else marco.add_paragraph()
        par.alignment, par.space_after = alinear, Pt(espacio if i < len(parrafos) - 1 else 0)
        for k, parte in enumerate(re.split(r"\*\*(.+?)\*\*", p)):
            if parte:
                r = par.add_run()
                r.text, r.font.size, r.font.bold = parte, Pt(pt), bool(k % 2) or negrita
                r.font.color.rgb = _rgb(NAVY if k % 2 and color == TEXTO else color)


def _texto(slide, x, y, w, h, parrafos, pt=14, color=TEXTO, minimo=11.5, ancla=MSO_ANCHOR.TOP, nombre=None, **kw):
    parrafos = [parrafos] if isinstance(parrafos, str) else [p for p in parrafos if p]
    espacio = kw.get("espacio", 6)
    while h > .45 and pt > minimo and _alto_texto(parrafos, pt, w, espacio) > h:
        pt -= .5
    caja = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if nombre:
        caja.name = nombre
    m = caja.text_frame
    m.word_wrap, m.vertical_anchor = True, ancla
    m.margin_left = m.margin_right = m.margin_top = m.margin_bottom = 0
    _escribir(m, parrafos, pt, color, **kw)
    return caja


def _tarjeta(slide, x, y, w, h, relleno=TARJETA, borde=BORDE, nombre="Tarjeta"):
    f = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    f.adjustments[0] = min(.09 / min(w, h), .5)
    f.name = nombre
    f.fill.solid(); f.fill.fore_color.rgb = _rgb(relleno)
    f.line.color.rgb = _rgb(borde); f.line.width = Pt(.75)
    f.shadow.inherit = False
    return f


def _explicacion(slide, x, y, w, h, dice: list[str], leer: list[str]) -> None:
    """Panel al lado del gráfico: qué dicen los datos y cómo se lee."""
    _tarjeta(slide, x, y, w, h, LECTURA, "C3D5E8", "Panel de explicación")
    ini, util = x + .25, w - .5
    pt = 15.0
    alto = lambda p: _alto_texto(dice, p, util, 7) + _alto_texto(leer, p - 1.5, util, 5) + 1.25
    while pt > 12.5 and alto(pt) > h - .1:
        pt -= .5
    _texto(slide, ini, y + .2, util, .3, "Qué dicen los datos", 15, NAVY, negrita=True, nombre="Título: qué dicen los datos")
    h1 = _alto_texto(dice, pt, util, 7) + .1
    _texto(slide, ini, y + .55, util, h1, dice, pt, espacio=7, minimo=pt, nombre="Qué dicen los datos")
    y2 = y + .55 + h1 + .15
    _texto(slide, ini, y2, util, .3, "Cómo leer el gráfico", 15, NAVY, negrita=True, nombre="Título: cómo leer")
    _texto(slide, ini, y2 + .35, util, max(y + h - y2 - .45, .4), leer, pt - 1.5, espacio=5, minimo=11, nombre="Cómo leer el gráfico")


def _leyenda(slide, x, y, items: list[tuple[str, str, str]]) -> None:
    """items: (forma, color, texto); forma = linea | guiones | barra | punto | escala."""
    for forma, color, texto in items:
        if forma in ("linea", "guiones"):
            f = slide.shapes.add_connector(1, Inches(x), Inches(y + .12), Inches(x + .34), Inches(y + .12))
            f.line.color.rgb = _rgb(color); f.line.width = Pt(2.75)
            if forma == "guiones":
                f.line.dash_style = 4
        elif forma == "escala":
            f = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y + .08), Inches(.34), Inches(.08))
            f.line.fill.background(); f.fill.gradient(); f.fill.gradient_angle = 0
            f.fill.gradient_stops[0].color.rgb = _rgb(MENOS); f.fill.gradient_stops[1].color.rgb = _rgb(MAS)
        else:
            f = slide.shapes.add_shape(MSO_SHAPE.OVAL if forma == "punto" else MSO_SHAPE.RECTANGLE,
                                       Inches(x + .1), Inches(y + .05), Inches(.15), Inches(.15))
            f.fill.solid(); f.fill.fore_color.rgb = _rgb(color); f.line.fill.background()
        f.name = f"Leyenda: {texto}"
        ancho = len(texto) * .083 + .1
        _texto(slide, x + .42, y, ancho, .25, texto, 12, TEXTO, minimo=12, ancla=MSO_ANCHOR.MIDDLE, nombre=f"Leyenda: {texto}")
        x += .42 + ancho + .22


# ── Gráficos nativos ───────────────────────────────────────────────────────

def _grafico(slide, tipo, categorias, series, x, y, w, h, nombre, formato="#,##0"):
    cd = CategoryChartData(number_format=formato)
    cd.categories = categorias
    for n, v in series:
        cd.add_series(n, [None if q is None or not np.isfinite(q) else float(q) for q in v])
    marco = slide.shapes.add_chart(tipo, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    marco.name = _corta(nombre, 60)
    marco._element.nvGraphicFramePr.cNvPr.set("descr", nombre)
    g = marco.chart
    g.has_legend = g.has_title = False
    vacios = g._chartSpace.chart.find(qn("c:dispBlanksAs"))
    if vacios is not None:
        vacios.set("val", "gap")                                  # los meses sin dato no se dibujan en cero
    g.font.size, g.font.name, g.font.color.rgb = Pt(12), FUENTE, _rgb(TENUE)
    return g


def _ejes(g, valores=True, formato='#,##0', maximo=None, minimo=0, salto=None, lineas=True):
    c, v = g.category_axis, g.value_axis
    c.has_major_gridlines = False
    c.major_tick_mark = v.major_tick_mark = XL_TICK_MARK.NONE
    c.format.line.color.rgb = _rgb("B3C0CD")
    v.format.line.fill.background()
    v.has_major_gridlines = lineas and valores
    if v.has_major_gridlines:
        v.major_gridlines.format.line.color.rgb = _rgb(REJILLA); v.major_gridlines.format.line.width = Pt(.75)
    v.tick_labels.number_format, v.tick_labels.number_format_is_linked = formato, False
    if minimo is not None:
        v.minimum_scale = minimo
    if maximo is not None:
        v.maximum_scale = maximo
    v.visible = valores
    if salto and salto > 1:
        ax = c._element
        for etiqueta in ("c:tickLblSkip", "c:tickMarkSkip"):
            e = etree.SubElement(ax, qn(etiqueta)); e.set("val", str(salto))
            ax.remove(e)
            sig = ax.find(qn("c:noMultiLvlLbl"))
            sig.addprevious(e) if sig is not None else ax.append(e)


def _linea(serie, color, pt=2.5, guiones=False, alfa=None, marcador=None, suave=False):
    serie.smooth = suave
    ln = serie.format.line
    ln.color.rgb, ln.width = _rgb(color), Pt(pt)
    if guiones:
        ln.dash_style = 4
    if alfa is not None:
        _alfa(serie._element.find(qn("c:spPr")), alfa)
    m = serie.marker
    if marcador:
        m.style, m.size = 8, marcador
        m.format.fill.solid(); m.format.fill.fore_color.rgb = _rgb(color)
        m.format.line.color.rgb = _rgb(TARJETA)
    else:
        m.style = -4142


def _alfa(elemento, alfa: float) -> None:
    for c in elemento.iter(qn("a:srgbClr")):
        for a in c.findall(qn("a:alpha")):
            c.remove(a)
        etree.SubElement(c, qn("a:alpha")).set("val", str(int(alfa * 100000)))


def _relleno(serie, color, alfa=None):
    serie.format.fill.solid(); serie.format.fill.fore_color.rgb = _rgb(color)
    serie.format.line.fill.background()
    if alfa is not None:
        _alfa(serie._element.find(qn("c:spPr")), alfa)


def _sin_relleno(serie):
    serie.format.fill.background(); serie.format.line.fill.background()


def _rotulos(punto_o_serie, pt=12, negrita=False, posicion=XL_LABEL_POSITION.OUTSIDE_END, formato='#,##0', color=NAVY):
    d = punto_o_serie.data_labels
    d.show_value, d.number_format, d.number_format_is_linked = True, formato, False
    if posicion is not None:
        d.position = posicion
    d.font.size, d.font.bold, d.font.name = Pt(pt), negrita, FUENTE
    d.font.color.rgb = _rgb(color)


def _rotular_punto(serie, i, texto, posicion=XL_LABEL_POSITION.ABOVE):
    d = serie.points[i].data_label
    m = d.text_frame
    m.text = texto
    r = m.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.name = Pt(13), True, FUENTE
    r.font.color.rgb = _rgb(NAVY)
    d.position = posicion


def _pasar_a_lineas(g, cuantas: int):
    """Mueve las últimas series del gráfico (áreas o barras apiladas) a un gráfico de líneas sobre los mismos ejes."""
    area = g._chartSpace.find(f".//{qn('c:plotArea')}")
    origen = next(e for e in area if e.tag in (qn("c:areaChart"), qn("c:barChart")))
    series = origen.findall(qn("c:ser"))[-cuantas:]
    destino = OxmlElement("c:lineChart")
    for etiqueta, valor in (("c:grouping", "standard"), ("c:varyColors", "0")):
        e = OxmlElement(etiqueta); e.set("val", valor); destino.append(e)
    for s in series:
        origen.remove(s)
        for sobra in ("c:invertIfNegative", "c:dLbls", "c:pictureOptions"):
            for e in s.findall(qn(sobra)):
                s.remove(e)
        destino.append(s)
    e = OxmlElement("c:marker"); e.set("val", "1"); destino.append(e)
    for e in origen.findall(qn("c:axId")):
        destino.append(copy.deepcopy(e))
    origen.addnext(destino)
    return list(g.plots[1].series)


def _color_escala(p: float) -> str:
    for (a, ca), (b, cb) in zip(ESCALA, ESCALA[1:]):
        if p <= b:
            t = (p - a) / (b - a)
            return "".join(f"{round(int(ca[k:k + 2], 16) * (1 - t) + int(cb[k:k + 2], 16) * t):02X}" for k in (0, 2, 4))
    return ESCALA[-1][1]


# ── Plantilla ──────────────────────────────────────────────────────────────

def _plantilla(titulo: str, autor: str, pie: str) -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(ANCHO), Inches(ALTO)
    pr = prs.core_properties
    pr.title, pr.author, pr.last_modified_by = titulo, autor, autor
    pr.subject, pr.keywords = PRODUCTO, "pronóstico, fallas, Monte Carlo"
    maestro = prs.slide_master
    tema = maestro.part.part_related_by(RT.THEME)
    xml = tema.blob.decode("utf-8")
    for clave, color in dict(dk2=NAVY, lt2=FONDO, accent1=AZUL, accent2=AMBAR, accent3=TEAL, accent4="8A4FB0", accent5=MAS,
                             accent6=GRIS, hlink=AZUL, folHlink="8A4FB0").items():
        xml = re.sub(rf"(<a:{clave}>).*?(</a:{clave}>)", rf'\g<1><a:srgbClr val="{color}"/>\g<2>', xml, flags=re.S)
    xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=")[^"]*', rf"\g<1>{FUENTE}", xml)
    tema._blob = xml.encode("utf-8")
    for lay in list(prs.slide_layouts):
        if lay.name not in ("Title Slide", "Title Only"):
            prs.slide_layouts.remove(lay)
    portada, contenido = prs.slide_layouts[0], prs.slide_layouts[1]
    portada.name, contenido.name = "Portada", "Contenido"
    for hoja in (maestro, portada, contenido):
        for sp in list(hoja.placeholders):
            if sp.placeholder_format.type in (13, 15, 16):         # número, pie y fecha de la plantilla original
                sp._element.getparent().remove(sp._element)
    maestro.background.fill.solid(); maestro.background.fill.fore_color.rgb = _rgb(FONDO)
    portada.background.fill.solid(); portada.background.fill.fore_color.rgb = _rgb(NAVY)

    def titular(ph, x, y, w, h, pt, color, ancla):
        ph.left, ph.top, ph.width, ph.height = (Inches(v) for v in (x, y, w, h))
        cuerpo = ph._element.txBody
        bp = cuerpo.find(qn("a:bodyPr"))
        for k, v in dict(lIns="0", rIns="0", tIns="0", bIns="0", anchor=ancla).items():
            bp.set(k, v)
        for e in list(bp):
            bp.remove(e)
        lst = cuerpo.find(qn("a:lstStyle"))
        for e in list(lst):
            lst.remove(e)
        n1 = etree.SubElement(lst, qn("a:lvl1pPr")); n1.set("algn", "l"); n1.set("marL", "0"); n1.set("indent", "0")
        esp = etree.SubElement(etree.SubElement(n1, qn("a:lnSpc")), qn("a:spcPct")); esp.set("val", "92000")
        etree.SubElement(n1, qn("a:buNone"))
        d = etree.SubElement(n1, qn("a:defRPr")); d.set("sz", str(int(pt * 100))); d.set("b", "1" if ancla != "x" else "0")
        etree.SubElement(etree.SubElement(d, qn("a:solidFill")), qn("a:srgbClr")).set("val", color)
    for ph in contenido.placeholders:
        titular(ph, X0, .42, ANCHO_UTIL, .92, 28, NAVY, "t")
    for ph in portada.placeholders:
        if ph.placeholder_format.idx == 0:
            titular(ph, X0 + .1, 1.55, 11.2, 1.35, 42, "FFFFFF", "b")
        else:
            titular(ph, X0 + .1, 3.02, 10.5, .85, 18, "C3CFDB", "t")
            ph._element.txBody.find(qn("a:lstStyle")).find(qn("a:lvl1pPr")).find(qn("a:defRPr")).set("b", "0")
    # pie con el tema y el número de página, en el diseño: aparece igual en todas las diapositivas
    lienzo = prs.slides.add_slide(contenido)
    _texto(lienzo, X0, 6.95, 9, .26, pie, 11, TENUE, minimo=11, ancla=MSO_ANCHOR.MIDDLE, nombre="Pie")
    n = _texto(lienzo, 11.73, 6.95, 1, .26, "#", 11, TENUE, minimo=11, ancla=MSO_ANCHOR.MIDDLE, alinear=PP_ALIGN.RIGHT, nombre="Número de página")
    r = n._element.txBody.find(f".//{qn('a:r')}")
    fld = etree.Element(qn("a:fld")); fld.set("id", "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}"); fld.set("type", "slidenum")
    for e in list(r):
        fld.append(e)
    r.getparent().replace(r, fld)
    arbol = contenido.shapes._spTree
    for f in list(lienzo.shapes):
        if not f.is_placeholder:
            arbol.append(f._element)
    ids = prs.slides._sldIdLst
    prs.part.drop_rel(ids[0].rId); ids.remove(ids[0])
    return prs


# ── Presentación ───────────────────────────────────────────────────────────

class _Deck:
    def __init__(self, c: dict):
        self.c = c
        self.prs = _plantilla(f"{PRODUCTO}: {c['nombre']}", (c.get("autor") or "").strip(), f"{PRODUCTO}  ·  {_corta(c['nombre'], 90)}")

    def hoja(self, titulo: str, sub: str, notas: str):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[1])
        s.shapes.title.text = titulo
        dos = _ancho_titulo(titulo) > ANCHO_UTIL * .97
        _texto(s, X0, 1.36 if dos else .98, ANCHO_UTIL, .32, sub, 15, TENUE, minimo=12.5, nombre="Subtítulo")
        s.notes_slide.notes_text_frame.text = notas.replace("**", "")
        return s

    def tarjeta_grafico(self, s, w=8.15, x=X0, y=Y_CUERPO, h=H_CUERPO):
        _tarjeta(s, x, y, w, h, nombre="Fondo del gráfico")


def _portada(d: _Deck) -> None:
    c, an, sim = d.c, d.c["an"], d.c["sim"]
    s = d.prs.slides.add_slide(d.prs.slide_layouts[0])
    movil = mf.movil_12m(an.mensual)["fallas"].tail(30)
    fut = mf.escenarios_12m(an.mensual, sim.fallas, "fallas")
    if len(movil) >= 6:
        orden = np.argsort(fut[:, -1])
        eleg = orden[np.linspace(len(orden) * .03, len(orden) * .97, 28).astype(int)]
        vacio, m = [None] * (len(movil) - 1), len(sim.meses)
        cats = [_mes(t) for t in [*movil.index, *sim.meses]]
        series = [(f"Escenario {k + 1}", [*vacio, movil.iloc[-1], *fut[i]]) for k, i in enumerate(eleg)]
        series += [("Promedio de los escenarios", [*vacio, movil.iloc[-1], *fut.mean(0)]), ("Real", [*movil, *[None] * m])]
        g = _grafico(s, XL_CHART_TYPE.LINE, cats, series, 0, 3.7, ANCHO, 3.35,
                     "Fallas acumuladas en 12 meses: historial real y escenarios del pronóstico")
        _ejes(g, valores=False, minimo=max(0, .75 * min(movil.min(), fut[eleg].min())))
        g.category_axis.visible = False
        *esc, media, real = g.plots[0].series
        for q in esc:
            _linea(q, "4AA3F0", 1, alfa=.32)
        _linea(media, "4AA3F0", 3.5)
        _linea(real, "FFFFFF", 3.5)
    s.shapes.title.text = f"{PRODUCTO}\n{c['nombre']}"
    for r in s.shapes.title.text_frame.paragraphs[1].runs:
        r.font.size = Pt(26 if len(c["nombre"]) < 60 else 20); r.font.bold = False
    s.placeholders[1].text = (f"{nv.mes(sim.meses[0]).capitalize()} a {nv.mes(sim.meses[-1])}  ·  {num(c['n_sim'])} escenarios simulados  ·  "
                              f"datos de SAP al {c['corte']:%d/%m/%Y}")
    if (c.get("autor") or "").strip():
        _texto(s, X0 + .1, .6, 10, .4, f"Elaborado por {c['autor']}", 14, "C3CFDB", ancla=MSO_ANCHOR.MIDDLE, nombre="Autor")
    s.notes_slide.notes_text_frame.text = (
        "El dibujo de la portada son datos reales: en blanco, las fallas acumuladas en 12 meses; en azul, una muestra de los escenarios "
        "simulados y su promedio.")


def _resumen(d: _Deck) -> None:
    c, an, sim, lo, hi = d.c, d.c["an"], d.c["sim"], d.c["lo"], d.c["hi"]
    tf, th = sim.fallas.sum(1), sim.horas.sum(1)
    s = d.hoja(f"Se esperan {cuanto(tf.mean())} fallas y {cuanto(th.mean())} horas de parada en {c['horizonte']} meses",
               f"{c['nombre']}, de {nv.mes(sim.meses[0])} a {nv.mes(sim.meses[-1])}", c["resumen"])
    datos = [("Fallas esperadas", cuanto(tf.mean()), f"entre {num(np.percentile(tf, lo))} y {num(np.percentile(tf, hi))}"),
             ("Horas de parada", f"{cuanto(th.mean())} h", f"entre {num(np.percentile(th, lo))} y {num(np.percentile(th, hi))}"),
             ("Una falla cada", f"{num(an.mtbf_h / 24, 1)} días", c["periodo"].lower()),
             ("Cada falla detiene", f"{num(an.mttr_h, 1)} h", c["periodo"].lower()),
             ("Disponibilidad por fallas", pct(an.disponibilidad, 1), c["periodo"].lower())]
    hueco, w = .2, (ANCHO_UTIL - .2 * 4) / 5
    for i, (a, b, e) in enumerate(datos):
        x = X0 + i * (w + hueco)
        _tarjeta(s, x, Y_CUERPO - .25, w, 1.5, nombre=f"Indicador: {a}")
        _texto(s, x + .2, Y_CUERPO - .1, w - .3, .3, a, 13, TENUE, negrita=True, nombre=f"{a}: nombre")
        _texto(s, x + .2, Y_CUERPO + .2, w - .3, .45, b, 30, NAVY, negrita=True, minimo=24, nombre=f"{a}: valor")
        _texto(s, x + .2, Y_CUERPO + .8, w - .3, .3, e, 13, TENUE, nombre=f"{a}: detalle")
    w3, y3, h3 = (ANCHO_UTIL - .4) / 3, Y_CUERPO + 1.5, 3.42
    pt = 15.0
    while pt > 12 and max(_alto_texto([t], pt, w3 - .5, 0) for _, t in c["bloques"]) > h3 - .8:
        pt -= .5
    for i, (tit, txt) in enumerate(c["bloques"]):
        x = X0 + i * (w3 + .2)
        _tarjeta(s, x, y3, w3, h3, LECTURA, "C3D5E8", f"Panel: {tit}")
        _texto(s, x + .25, y3 + .22, w3 - .5, .3, tit, 17, NAVY, negrita=True, nombre=f"Título: {tit}")
        _texto(s, x + .25, y3 + .64, w3 - .5, h3 - .8, txt, pt, minimo=pt, nombre=tit)


def _escenarios(d: _Deck, col: str) -> None:
    c, an, sim, lo, hi, conf = d.c, d.c["an"], d.c["sim"], d.c["lo"], d.c["hi"], d.c["confianza"]
    en_h = col == "horas"
    matriz, uni = (sim.horas, "horas de parada") if en_h else (sim.fallas, "fallas")
    tot = matriz.sum(1)
    t_lo, t_hi = np.percentile(tot, [lo, hi])
    s = d.hoja(f"Se esperan {cuanto(tot.mean())} {uni}, con un rango de {num(t_lo)} a {num(t_hi)}",
               f"{uni.capitalize()} por mes: lo ocurrido y los escenarios simulados", c["lectura_horas" if en_h else "lectura_fallas"])
    d.tarjeta_grafico(s)
    hist = an.mensual.loc[~an.mensual["parcial"], col].tail(18)
    orden = np.argsort(tot)
    eleg = orden[np.linspace(0, len(orden) - 1, 48).astype(int)]
    vacio, m = [None] * (len(hist) - 1), len(sim.meses)
    une = lambda v: [*vacio, hist.iloc[-1], *v]
    cats = [_mes(t) for t in [*hist.index, *sim.meses]]
    p_lo, p_hi = np.percentile(matriz, [lo, hi], axis=0)
    series = [(f"Escenario {k + 1}", une(matriz[i])) for k, i in enumerate(eleg)]
    series += [(f"P{lo}", [*vacio, None, *p_lo]), (f"P{hi}", [*vacio, None, *p_hi]),
               ("Promedio de los escenarios", une(matriz.mean(0))), ("Real", [*hist, *[None] * m])]
    g = _grafico(s, XL_CHART_TYPE.LINE, cats, series, X0 + .12, Y_CUERPO + .55, 7.9, H_CUERPO - .65, f"{uni.capitalize()} por mes: real y escenarios simulados")
    _ejes(g, salto=max(1, round(len(cats) / 8)))
    *esc, a, b, media, real = g.plots[0].series
    for k, q in enumerate(esc):
        _linea(q, _color_escala(k / (len(esc) - 1)), 1, alfa=.45)
    for q in (a, b):
        _linea(q, NAVY, 1.5, guiones=True)
    _linea(media, AZUL, 3.5)
    _linea(real, NAVY, 3)
    _leyenda(s, X0 + .3, Y_CUERPO + .2, [("linea", NAVY, "Real"), ("linea", AZUL, "Promedio"), ("guiones", NAVY, f"Rango de {conf} % de cada mes"),
                                         ("escala", MENOS, "Escenarios, de menos a más")])
    prom12 = an.mensual.loc[~an.mensual["parcial"], col].tail(12).mean()
    dice = [f"En promedio se esperan **{num(matriz.mean(), 1)} {'horas' if en_h else 'fallas'} por mes**; en los últimos 12 meses fueron **{num(prom12, 1)}**.",
            f"En {conf} de cada 100 escenarios, el total del período queda entre **{num(t_lo)} y {num(t_hi)}**."]
    if en_h:
        dur = np.sort(np.asarray(an.paradas, dtype=float))[::-1]
        n10 = max(int(np.ceil(len(dur) * .1)), 1)
        dice.append(f"El 10 % de las paradas más largas suma el **{pct(dur[:n10].sum() / max(dur.sum(), 1e-9))}** de las horas. Por eso las horas "
                    "varían más que el número de fallas.")
    _explicacion(s, 8.95, Y_CUERPO, 3.78, H_CUERPO, dice,
                 ["Cada línea delgada es un futuro posible, no una predicción de ese mes.",
                  "Verde azulado: escenarios con menos de lo típico. Rojo: con más."]
                 + ([] if en_h else ["Para planear, use la línea azul y tenga presente el rango."]))


def _evolucion(d: _Deck) -> None:
    an, sim, lo, hi, conf = d.c["an"], d.c["sim"], d.c["lo"], d.c["hi"], d.c["confianza"]
    if len(an.mensual) <= 24:
        return
    movil, media, b = mf.evolucion_12m(an.mensual, sim.fallas, "fallas", (lo, hi))
    movil = movil.tail(36)
    antes = movil.iloc[-13] if len(movil) > 12 else None
    cambio = movil.iloc[-1] / antes - 1 if antes else None
    if cambio is None:
        tit = f"En los últimos 12 meses completos hubo {num(movil.iloc[-1])} fallas"
    else:
        tit = (f"Las fallas de 12 meses {'subieron' if cambio > .005 else 'bajaron' if cambio < -.005 else 'se mantuvieron'} de {num(antes)} a "
               f"{num(movil.iloc[-1])} en un año")
    s = d.hoja(tit, "Fallas acumuladas en 12 meses: cada punto suma los 12 meses anteriores",
               f"Sumar 12 meses quita las subidas y bajadas de un mes a otro. {tit}. El pronóstico al final del período es de {num(media[-1])} fallas en 12 meses, "
               f"con un rango de {num(b[lo][-1])} a {num(b[hi][-1])}. Se cuentan meses completos, por eso puede diferir un poco del resumen, que llega hasta la fecha de los datos.")
    d.tarjeta_grafico(s)
    n, m = len(movil), len(sim.meses)
    cats = [_mes(t) for t in [*movil.index, *sim.meses]]
    v, u = [None] * (n - 1), movil.iloc[-1]
    baja = [*movil, *b[lo]]                                       # en el historial la franja va pegada a la línea real, con ancho cero
    g = _grafico(s, XL_CHART_TYPE.AREA_STACKED, cats,
                 [("Límite inferior del rango", baja), ("Ancho del rango", [*[0] * n, *(b[hi] - b[lo])]),
                  ("Pronóstico (promedio)", [*v, u, *media]), ("Real", [*movil, *[None] * m])],
                 X0 + .12, Y_CUERPO + .55, 7.9, H_CUERPO - .65, "Fallas acumuladas en 12 meses: real, promedio pronosticado y rango")
    _ejes(g, salto=max(1, round(len(cats) / 8)), maximo=_tope(max(movil.max(), b[hi].max()) * 1.12))
    base, banda = list(g.plots[0].series)[:2]
    _sin_relleno(base); _relleno(banda, AZUL, .2)
    prom, real = _pasar_a_lineas(g, 2)
    _linea(prom, AZUL, 3.25, guiones=True); _linea(real, NAVY, 3.25)
    _rotular_punto(real, n - 1, num(u)); _rotular_punto(prom, n + m - 1, num(media[-1]))
    _leyenda(s, X0 + .3, Y_CUERPO + .2, [("linea", NAVY, "Real"), ("guiones", AZUL, "Pronóstico (promedio)"), ("barra", "BCD6F1", f"Rango de {conf} %")])
    _explicacion(s, 8.95, Y_CUERPO, 3.78, H_CUERPO,
                 [f"Hoy el acumulado es de **{num(u)} fallas en 12 meses**." + (f" Un año antes era de **{num(antes)}**." if antes else ""),
                  f"Al final del período el promedio pronosticado es de **{num(media[-1])}**, con un rango de **{num(b[lo][-1])} a {num(b[hi][-1])}**.",
                  f"El punto más alto de los últimos {num(n / 12, 0)} años fue de **{num(movil.max())}** ({nv.mes(movil.idxmax())}) y el más bajo, de **{num(movil.min())}** ({nv.mes(movil.idxmin())})."],
                 ["Si la línea sube, los últimos 12 meses tuvieron más fallas que los 12 que terminaban un mes antes.",
                  "La franja se abre porque cuanto más lejos se mira, menos seguro es el resultado."])


def _tabla_meses(d: _Deck) -> None:
    c, sim, lo, hi = d.c, d.c["sim"], d.c["lo"], d.c["hi"]
    n = len(sim.meses)
    f, h = sim.fallas, sim.horas
    s = d.hoja("Pronóstico mes a mes", f"Promedio y rango de {c['confianza']} % de cada mes",
               "El rango de un mes es amplio porque un mes suelto varía mucho más que el total. La suma de los límites de los meses no es el límite del total: "
               "no todos los meses salen altos o bajos a la vez.")
    grupos = np.array_split(np.arange(n), 1 if n <= 13 else 2 if n <= 26 else 3)
    ancho_g = (ANCHO_UTIL - .3 * (len(grupos) - 1)) / len(grupos)
    cab = ["Mes", "Fallas", "Rango", "Horas", "Rango"]
    for k, g in enumerate(grupos):
        filas = [[_mes(sim.meses[i]), num(f[:, i].mean(), 1), f"{num(np.percentile(f[:, i], lo))} a {num(np.percentile(f[:, i], hi))}",
                  num(h[:, i].mean(), 1), f"{num(np.percentile(h[:, i], lo))} a {num(np.percentile(h[:, i], hi))}"] for i in g]
        if len(grupos) == 1:
            tf, th = f.sum(1), h.sum(1)
            filas.append(["Total", cuanto(tf.mean()), f"{num(np.percentile(tf, lo))} a {num(np.percentile(tf, hi))}", cuanto(th.mean()),
                          f"{num(np.percentile(th, lo))} a {num(np.percentile(th, hi))}"])
        _tabla(s, X0 + k * (ancho_g + .3), 1.7, ancho_g, cab, filas, [1, 1, 1.2, 1, 1.2], pt=13, alto_fila=min(.36, 4.95 / (len(filas) + 1)),
               total=len(grupos) == 1)


def _tabla(s, x, y, w, cab, filas, anchos, pt=13, alto_fila=.36, total=False, izquierda=(0,)):
    marco = s.shapes.add_table(len(filas) + 1, len(cab), Inches(x), Inches(y), Inches(w), Inches(alto_fila * (len(filas) + 1)))
    marco.name = "Tabla"
    t = marco.table
    pr = t._tbl.tblPr
    pr.set("bandRow", "0")
    for e in list(pr):
        pr.remove(e)
    for j, a in enumerate(anchos):
        t.columns[j].width = Inches(w * a / sum(anchos))
    for i, fila in enumerate([cab, *filas]):
        t.rows[i].height = Inches(alto_fila)
        for j, v in enumerate(fila):
            cel = t.cell(i, j)
            cel.vertical_anchor = MSO_ANCHOR.MIDDLE
            cel.margin_top = cel.margin_bottom = Inches(.02); cel.margin_left = cel.margin_right = Inches(.12)
            pr_c = cel._tc.get_or_add_tcPr()
            for lado in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = etree.SubElement(pr_c, qn(lado)); ln.set("w", "9525")
                if lado in ("a:lnL", "a:lnR"):
                    etree.SubElement(ln, qn("a:noFill"))
                else:
                    etree.SubElement(etree.SubElement(ln, qn("a:solidFill")), qn("a:srgbClr")).set("val", BORDE)
            cel.fill.solid()
            fuerte = i == 0 or (total and i == len(filas))
            cel.fill.fore_color.rgb = _rgb(NAVY if i == 0 else LECTURA if fuerte else TARJETA if i % 2 else "EDF1F5")
            _escribir(cel.text_frame, [str(v)], pt, "FFFFFF" if i == 0 else NAVY if fuerte or j == 0 else TEXTO, negrita=fuerte,
                      alinear=PP_ALIGN.LEFT if j in izquierda else PP_ALIGN.RIGHT)


def _equipos(d: _Deck) -> None:
    c, rq, v = d.c, nv.con_equipo(d.c["rq"]), d.c["ventana"]
    if rq.empty:
        return
    top = rq.nlargest(10, "Horas esperadas")
    lider = top.iloc[0]
    tot = max(rq["Horas esperadas"].sum(), 1e-9)
    s = d.hoja(f"Más horas de parada esperadas: {_corta(nv.equipo(lider['Equipo']), 40)}",
               f"Los 10 equipos con más horas esperadas en los próximos {v} días", c["lectura_equipos"])
    d.tarjeta_grafico(s)
    orden = top.iloc[::-1]
    dec = 1 if lider["Horas esperadas"] >= .3 else 2
    nombres = [_corta(nv.equipo(e), 36) for e in orden["Equipo"]]
    g = _grafico(s, XL_CHART_TYPE.BAR_CLUSTERED, nombres, [("Horas de parada esperadas", orden["Horas esperadas"].round(dec))],
                 X0 + .12, Y_CUERPO + .12, 7.9, H_CUERPO - .24, f"Horas de parada esperadas por equipo en {v} días", "0.0")
    _ejes(g, valores=False, maximo=float(orden["Horas esperadas"].max() * 1.15))
    g.plots[0].gap_width = 70
    q = g.plots[0].series[0]
    _relleno(q, AZUL_CLARO)
    for i in range(max(len(orden) - 3, 0), len(orden)):
        q.points[i].format.fill.solid(); q.points[i].format.fill.fore_color.rgb = _rgb(AZUL)
    _rotulos(q, 13, True, formato=f'0.{"0" * dec}" h"')
    prob = rq.nlargest(3, "Prob. falla")
    _explicacion(s, 8.95, Y_CUERPO, 3.78, H_CUERPO,
                 [f"Los tres primeros suman el **{pct(top['Horas esperadas'].head(3).sum() / tot)}** de las horas esperadas entre {num(len(rq))} equipos.",
                  "Más probables de fallar: " + ", ".join(f"**{_corta(nv.equipo(e), 34)}** ({pct(p)})" for e, p in zip(prob["Equipo"], prob["Prob. falla"])) + "."],
                 ["Horas esperadas = fallas esperadas × horas que detiene cada falla.",
                  "Un equipo sube en la lista porque falla seguido, porque cada falla detiene mucho, o por ambas."])


def _cambios(d: _Deck) -> None:
    ce = d.c.get("cambios")
    if ce is None or ce.empty:
        return
    claros = ce[ce["Señal"] == "Clara"]
    if len(claros):
        f = claros.iloc[claros["Cambio"].abs().argmax()]
        tit = f"{_corta(nv.equipo(f['Equipo']), 40)} pasó de {f['Antes']} a {f['Ahora']} fallas en un año"
    else:
        tit = "Ningún equipo muestra un cambio que supere claramente la variación normal"
    texto = nv.lectura_cambios(ce)
    s = d.hoja(tit, "Fallas por equipo: últimos 12 meses frente a los 12 previos", texto + " La prueba compara días con falla y corrige por revisar muchos equipos a la vez.")
    d.tarjeta_grafico(s)
    peso = ce["Señal"].map({"Clara": 0, "Por confirmar": 1, "Variación normal": 2})
    sel = ce.assign(o=peso, m=ce["Cambio"].abs()).sort_values(["o", "m"], ascending=[True, False]).head(8).iloc[::-1]
    g = _grafico(s, XL_CHART_TYPE.BAR_CLUSTERED, [_corta(nv.equipo(e), 36) for e in sel["Equipo"]],
                 [("Últimos 12 meses", sel["Ahora"]), ("12 meses previos", sel["Antes"])], X0 + .12, Y_CUERPO + .55, 7.9, H_CUERPO - .65,
                 "Fallas por equipo en los últimos 12 meses y en los 12 previos")
    _ejes(g, valores=False, maximo=float(max(sel["Ahora"].max(), sel["Antes"].max()) * 1.12))
    g.plots[0].gap_width, g.plots[0].overlap = 60, -5
    ahora, antes = g.plots[0].series
    _relleno(ahora, AZUL); _relleno(antes, AZUL_CLARO)
    for i, (sn, dif) in enumerate(zip(sel["Señal"], sel["Cambio"])):
        if sn != "Variación normal":
            p = ahora.points[i].format.fill
            p.solid(); p.fore_color.rgb = _rgb(MAS if dif > 0 else MENOS)
    _rotulos(ahora, 12, True); _rotulos(antes, 12)
    hay = sel[sel["Señal"] != "Variación normal"]["Cambio"]
    items = [("barra", AZUL_CLARO, "12 meses previos"), ("barra", AZUL, "Últimos 12 meses")]
    items += [("barra", MENOS, "Bajó")] * bool((hay < 0).any()) + [("barra", MAS, "Subió")] * bool((hay > 0).any())
    _leyenda(s, X0 + .3, Y_CUERPO + .2, items)
    _explicacion(s, 8.95, Y_CUERPO, 3.78, H_CUERPO, [texto],
                 ["En verde azulado o rojo, los cambios que superan la variación normal o están por confirmar.",
                  "El gráfico muestra que hubo un cambio, no por qué ocurrió."])


def _causas(d: _Deck) -> None:
    c, u = d.c, d.c["unidad"]
    g0 = u.groupby("causa").agg(n=("inicio", "size"), h=("duracion_h", "sum")).sort_values("n", ascending=False)
    lider = g0.index[0]
    mas_h = g0["h"].idxmax()
    tit = f"El tipo de falla más frecuente desde {nv.mes(c['an'].desde)}: {nv.tipo(lider).lower()} ({pct(g0['n'].iloc[0] / len(u))})"
    s = d.hoja(tit, f"Tipos de falla, síntomas y causas raíz registrados en SAP desde {nv.mes(c['an'].desde)}", c["lectura_causas"])
    _tarjeta(s, X0, Y_CUERPO, 4.55, H_CUERPO, nombre="Fondo del gráfico")
    g = _grafico(s, XL_CHART_TYPE.DOUGHNUT, [nv.tipo(k) for k in g0.index], [("Fallas", g0["n"])], X0 + .1, Y_CUERPO + .25, 4.35, H_CUERPO - .5,
                 "Proporción de fallas por tipo")
    q = g.plots[0].series[0]
    for i in range(len(g0)):
        p = q.points[i].format
        p.fill.solid(); p.fill.fore_color.rgb = _rgb(SECUENCIA[min(i, 6)])
        p.line.color.rgb = _rgb(TARJETA); p.line.width = Pt(2)
        if g0["n"].iloc[i] / len(u) >= .08:
            m = q.points[i].data_label.text_frame
            m.text = pct(g0["n"].iloc[i] / len(u))
            r = m.paragraphs[0].runs[0]
            r.font.size, r.font.bold, r.font.name = Pt(14), True, FUENTE
            r.font.color.rgb = _rgb("FFFFFF")
    hueco = g._chartSpace.find(f".//{qn('c:holeSize')}")
    if hueco is not None:
        hueco.set("val", "56")
    _texto(s, X0 + 1.4, Y_CUERPO + H_CUERPO / 2 - .42, 1.75, .5, num(len(u)), 30, NAVY, negrita=True, alinear=PP_ALIGN.CENTER, nombre="Total de fallas")
    _texto(s, X0 + 1.4, Y_CUERPO + H_CUERPO / 2 + .1, 1.75, .3, "fallas", 14, TENUE, alinear=PP_ALIGN.CENTER, nombre="Unidad")
    filas = []
    for k in g0.index[:7]:
        e = u[u["causa"] == k]
        filas.append(["", nv.tipo(k), num(len(e)), num(e["duracion_h"].sum() / len(e), 1), _corta(nv.tipo(e["sintoma"].value_counts().index[0]), 21),
                      _corta(nv.tipo(e["detalle_causa"].value_counts().index[0]), 21)])
    x, w, anchos = X0 + 4.8, ANCHO_UTIL - 4.8, [.35, 1.6, .75, .95, 1.75, 1.75]
    alto = .42
    _tabla(s, x, Y_CUERPO, w, ["", "Tipo", "Fallas", "Horas c/u", "Síntoma principal", "Causa raíz principal"], filas, anchos, 13, alto, izquierda=(0, 1, 4, 5))
    for i in range(len(filas)):
        f = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + .11), Inches(Y_CUERPO + alto * (i + 1.5) - .08), Inches(.16), Inches(.16))
        f.fill.solid(); f.fill.fore_color.rgb = _rgb(SECUENCIA[min(i, 6)]); f.line.fill.background(); f.name = f"Color de {filas[i][1]}"
    y = Y_CUERPO + alto * (len(filas) + 1) + .2
    h = min(Y_CUERPO + H_CUERPO - y, 1.5)
    _tarjeta(s, x, y, w, h, LECTURA, "C3D5E8", "Panel de explicación")
    texto = [f"**{nv.tipo(mas_h)}** es el tipo con más horas de parada: {num(g0.at[mas_h, 'h'])} h, el {pct(g0.at[mas_h, 'h'] / max(g0['h'].sum(), 1e-9))} del total.",
             "«Horas c/u» es lo que detiene en promedio cada falla. Síntoma y causa raíz son los más registrados en cada tipo."]
    _texto(s, x + .25, y + .12, w - .5, h - .24, texto, 14, ancla=MSO_ANCHOR.MIDDLE, espacio=4, minimo=11.5, nombre="Qué dicen los datos")


def _causas_cambio(d: _Deck) -> None:
    c, u = d.c, d.c["unidad"]
    ed = (c["corte"] - u["inicio"]).dt.days
    t = pd.DataFrame({"antes": u[(ed >= 365) & (ed < 730)].groupby("causa").size(), "ahora": u[ed < 365].groupby("causa").size()}).fillna(0)
    t = t[t.sum(axis=1) > 0].sort_values("ahora")
    if len(t) < 2 or t["antes"].sum() == 0:
        return
    dif = t["ahora"] - t["antes"]
    m = dif.abs().idxmax()
    s = d.hoja(f"El mayor cambio está en {nv.tipo(m).lower()}: de {num(t.at[m, 'antes'])} a {num(t.at[m, 'ahora'])} fallas en un año",
               "Fallas por tipo: últimos 12 meses frente a los 12 previos",
               f"En total se pasó de {num(t['antes'].sum())} a {num(t['ahora'].sum())} fallas. Los datos muestran qué tipos cambiaron; no explican por qué.")
    d.tarjeta_grafico(s)
    g = _grafico(s, XL_CHART_TYPE.BAR_CLUSTERED, [nv.tipo(k) for k in t.index], [("Últimos 12 meses", t["ahora"]), ("12 meses previos", t["antes"])],
                 X0 + .12, Y_CUERPO + .55, 7.9, H_CUERPO - .65, "Fallas por tipo en los últimos 12 meses y en los 12 previos")
    _ejes(g, valores=False, maximo=float(t.to_numpy().max() * 1.12))
    g.plots[0].gap_width, g.plots[0].overlap = 60, -5
    a, b = g.plots[0].series
    _relleno(a, AZUL); _relleno(b, AZUL_CLARO); _rotulos(a, 12, True); _rotulos(b, 12)
    _leyenda(s, X0 + .3, Y_CUERPO + .2, [("barra", AZUL_CLARO, "12 meses previos"), ("barra", AZUL, "Últimos 12 meses")])
    sube, baja = dif[dif > 0].sort_values(ascending=False).head(3), dif[dif < 0].sort_values().head(3)
    lista = lambda x: ", ".join(f"**{nv.tipo(k).lower()}** ({num(t.at[k, 'antes'])}\u00a0→\u00a0{num(t.at[k, 'ahora'])})" for k in x.index)
    _explicacion(s, 8.95, Y_CUERPO, 3.78, H_CUERPO,
                 [f"En total, las fallas pasaron de **{num(t['antes'].sum())}** a **{num(t['ahora'].sum())}**.",
                  f"Subieron: {lista(sube)}." if len(sube) else "Ningún tipo subió.", f"Bajaron: {lista(baja)}." if len(baja) else "Ningún tipo bajó."],
                 ["Compare las dos barras de cada tipo: oscura, el último año; clara, el anterior.",
                  "En tipos con pocas fallas, un cambio pequeño puede ser casualidad."])


def _metas(d: _Deck) -> None:
    c, sim, m, hz = d.c, d.c["sim"], d.c["metas"], d.c["horizonte"]
    tf, th = sim.fallas.sum(1), sim.horas.sum(1)
    p_h, p_f = (th > m["presupuesto"]).mean(), (tf > m["meta_total"]).mean()
    prob = (sim.fallas > m["meta_mes"]).mean(0)
    s = d.hoja(f"Hay un {pct(p_h)} de probabilidad de pasar de {num(m['presupuesto'])} horas de parada", f"Metas a {hz} meses, comparadas con {num(c['n_sim'])} escenarios",
               c["lectura_metas"][1])
    w = (ANCHO_UTIL - .4) / 3
    for i, (v, t) in enumerate([(pct(p_h), f"de superar {num(m['presupuesto'])} horas de parada en {hz} meses"),
                                (pct(p_f), f"de superar {num(m['meta_total'])} fallas en {hz} meses"),
                                (f"{num((sim.fallas > m['meta_mes']).sum(1).mean(), 1)} de {hz}", f"meses por encima de {m['meta_mes']} fallas, en promedio")]):
        x = X0 + i * (w + .2)
        _tarjeta(s, x, Y_CUERPO - .3, w, 1.2, nombre=f"Meta {i + 1}")
        _texto(s, x + .22, Y_CUERPO - .18, w - .4, .55, v, 32, NAVY, negrita=True, nombre=f"Meta {i + 1}: valor")
        _texto(s, x + .22, Y_CUERPO + .42, w - .4, .36, t, 13, TENUE, minimo=12, nombre=f"Meta {i + 1}: detalle")
    y, h = Y_CUERPO + 1.1, 3.82
    d.tarjeta_grafico(s, y=y, h=h)
    _texto(s, X0 + .3, y + .15, 7.5, .3, f"Probabilidad de pasar de {m['meta_mes']} fallas en cada mes", 14, NAVY, negrita=True, nombre="Título del gráfico")
    g = _grafico(s, XL_CHART_TYPE.COLUMN_CLUSTERED, [_mes(t) for t in sim.meses], [("Probabilidad", prob)], X0 + .12, y + .45, 7.9, h - .55,
                 f"Probabilidad de pasar de {m['meta_mes']} fallas en cada mes", "0%")
    _ejes(g, formato="0%", maximo=float(min(1, max(.6, np.ceil(prob.max() * 11.5) / 10))), salto=max(1, round(hz / 12)))
    g.value_axis.major_unit = .2
    g.plots[0].gap_width = 60
    _relleno(g.plots[0].series[0], AZUL)
    if hz <= 14:
        _rotulos(g.plots[0].series[0], 12, True, formato="0%")
    _explicacion(s, 8.95, y, 3.78, h, [c["lectura_metas"][1].split(". ")[-1].rstrip(".") + "."],
                 ["Cada barra es la parte de los escenarios que supera la meta ese mes.", "Por encima de 50 %, superar la meta es más probable que cumplirla."])


def _comparativo(d: _Deck) -> None:
    c, comp = d.c, d.c["comp"]
    if comp is None or len(comp) < 2:
        return
    mf_, mh_ = comp.loc[comp["Fallas media"].idxmax()], comp.loc[comp["Horas media"].idxmax()]
    tit = (f"{mf_['Proceso']} es la línea con más fallas y más horas de parada esperadas" if mf_["Proceso"] == mh_["Proceso"] else
           f"{mf_['Proceso']} tendría más fallas y {mh_['Proceso']}, más horas de parada")
    s = d.hoja(tit, f"Pronóstico a {c['horizonte']} meses de todas las líneas, con la misma configuración y sin filtros", c["lectura_comparativo"])
    o = comp.sort_values("Fallas media")
    w = (ANCHO_UTIL - .25) / 2
    h = 2.75
    for k, (col, bajo, alto, t, color) in enumerate([("Fallas media", "Fallas bajo", "Fallas alto", "Fallas esperadas", AZUL),
                                                     ("Horas media", "Horas bajo", "Horas alto", "Horas de parada esperadas", TEAL)]):
        x = X0 + k * (w + .25)
        _tarjeta(s, x, 1.7, w, h, nombre="Fondo del gráfico")
        _texto(s, x + .25, 1.8, w - .5, .3, t, 14, NAVY, negrita=True, nombre=f"Título: {t}")
        g = _grafico(s, XL_CHART_TYPE.BAR_CLUSTERED, o["Proceso"].tolist(), [(t, o[col])], x + .1, 2.08, w - .2, h - .45, f"{t} por línea")
        _ejes(g, valores=False, maximo=float(o[col].max() * 1.15))
        g.plots[0].gap_width = 55
        q = g.plots[0].series[0]
        _relleno(q, AZUL_CLARO if color == AZUL else "A9D8DE")
        q.points[int(np.argmax(o[col]))].format.fill.solid(); q.points[int(np.argmax(o[col]))].format.fill.fore_color.rgb = _rgb(color)
        _rotulos(q, 12, True)
    filas = [[r["Proceso"], r["Nombre"], num(r["Últimos 12 m"]), num(r["Fallas media"]), f"{num(r['Fallas bajo'])} a {num(r['Fallas alto'])}", num(r["Horas media"]),
              f"{num(r['Horas bajo'])} a {num(r['Horas alto'])}", num(r["Falla cada (días)"], 1), pct(r["Disponibilidad"], 1)]
             for _, r in comp.sort_values("Fallas media", ascending=False).iterrows()]
    _tabla(s, X0, 4.62, ANCHO_UTIL, ["Línea", "Nombre", "Fallas 12 m", "Pronóstico", "Rango", "Horas", "Rango", "Falla cada (días)", "Disponibilidad"], filas,
           [.8, 2.5, 1.1, 1.1, 1.2, .9, 1.2, 1.4, 1.3], 12, min(.31, 2.2 / (len(filas) + 1)), izquierda=(0, 1))


def _validacion(d: _Deck) -> None:
    c, vc = d.c, d.c.get("vc")
    if vc is None or not len(vc):
        return
    r, rh = nv.resumen_validacion(vc, "fallas"), nv.resumen_validacion(vc, "horas")
    s = d.hoja(f"Al probarlo en fechas pasadas, el total real de fallas quedó dentro del rango {r['dentro']} de {r['n']} veces",
               "Lo que se habría pronosticado a 12 meses en cada fecha y lo que ocurrió después",
               c["lectura_validacion"][1] + " Las fechas están separadas 3 meses y los períodos se traslapan: es una referencia, no una garantía.")
    d.tarjeta_grafico(s)
    g = _grafico(s, XL_CHART_TYPE.COLUMN_STACKED, [_mes(t) for t in vc["corte"]],
                 [("Límite inferior del rango", vc["fallas_lo"]), ("Ancho del rango", vc["fallas_hi"] - vc["fallas_lo"]),
                  ("Pronóstico (promedio)", vc["fallas"]), ("Lo que ocurrió", vc["fallas_real"])],
                 X0 + .12, Y_CUERPO + .55, 7.9, H_CUERPO - .65, "Rango pronosticado, promedio y fallas reales en cada fecha de prueba")
    _ejes(g)
    g.plots[0].gap_width, g.plots[0].overlap = 110, 100
    base, banda = list(g.plots[0].series)[:2]
    _sin_relleno(base); _relleno(banda, AZUL, .26)
    prom, real = _pasar_a_lineas(g, 2)
    for q, color, forma, tam in [(prom, AZUL, -4115, 16), (real, NAVY, 8, 11)]:
        q.smooth = False
        q.format.line.fill.background()
        q.marker.style, q.marker.size = forma, tam
        q.marker.format.fill.solid(); q.marker.format.fill.fore_color.rgb = _rgb(color)
        q.marker.format.line.color.rgb = _rgb(color if forma == -4115 else TARJETA)
    _leyenda(s, X0 + .3, Y_CUERPO + .2, [("barra", "BCD6F1", "Rango pronosticado (80 %)"), ("linea", AZUL, "Pronóstico (promedio)"), ("punto", NAVY, "Lo que ocurrió")])
    _explicacion(s, 8.95, Y_CUERPO, 3.78, H_CUERPO,
                 [f"En fallas, el promedio se desvió **{pct(r['error'])}** de lo real; suponer que se repite el año anterior, **{pct(r['error_igual'])}**.",
                  f"En horas de parada, **{pct(rh['error'])}** frente a **{pct(rh['error_igual'])}**, y el rango acertó **{rh['dentro']} de {rh['n']}** veces."],
                 ["Si el punto cae dentro de la barra, el rango acertó. Lo esperado es 8 de cada 10.",
                  "Las fechas se traslapan: es una referencia, no una garantía."])


def _metodo(d: _Deck) -> None:
    c = d.c
    s = d.hoja("Cómo se calcula y qué límites tiene", "De los avisos de SAP a un rango de resultados posibles",
               f"Método: {c['metodo']}. Ritmo de referencia: {c['base'].lower()}. MTBF = horas calendario / fallas. MTTR = horas de parada / fallas. "
               "Disponibilidad por fallas = 1 − horas de parada / horas calendario; no incluye paradas programadas y no equivale a la del OEE. "
               "Riesgo por equipo: fallas esperadas = ritmo del equipo × días, con más peso a los avisos recientes; probabilidad = E ÷ (1 + E), donde E son las fallas esperadas.")
    pasos = [("1. Datos", f"Cada aviso de SAP con parada es una falla: {num(c['an'].n_fallas)} en esta selección."),
             ("2. Ritmo", f"Cuántas fallas hubo en el período de referencia: {c['base'].lower()}."),
             ("3. Simulación", f"Se generan {num(c['n_sim'])} futuros posibles; cada falla toma la duración de una parada reciente."),
             ("4. Resultado", f"De todos los futuros salen el promedio, el rango de {c['confianza']} % y la probabilidad de cumplir cada meta.")]
    w = (ANCHO_UTIL - .6) / 4
    for i, (t, x_) in enumerate(pasos):
        x = X0 + i * (w + .2)
        _tarjeta(s, x, 1.75, w, 1.95, nombre=t)
        _texto(s, x + .22, 1.93, w - .44, .32, t, 17, NAVY, negrita=True, nombre=f"Paso: {t}")
        _texto(s, x + .22, 2.35, w - .44, 1.25, x_, 14, minimo=12.5, nombre=f"Detalle: {t}")
    w2 = (ANCHO_UTIL - .25) / 2
    listas = [("Qué tener presente", ["Supone que la operación y el mantenimiento siguen de forma parecida al período de referencia.",
                                      "Solo cuenta los avisos de falla registrados en SAP.",
                                      "Lo más útil es el rango y las probabilidades, no la cifra exacta de un mes."]),
              ("Términos", [f"**Rango de {c['confianza']} %:** {c['confianza']} de cada 100 escenarios quedan dentro.",
                            "**Escenario:** un futuro posible simulado a partir del historial.",
                            "**Disponibilidad por fallas:** tiempo calendario sin parada por avisos de falla. No es la del OEE."])]
    for i, (t, l) in enumerate(listas):
        x = X0 + i * (w2 + .25)
        _tarjeta(s, x, 3.95, w2, 2.75, LECTURA, "C3D5E8", f"Panel: {t}")
        _texto(s, x + .28, 4.15, w2 - .56, .32, t, 17, NAVY, negrita=True, nombre=f"Título: {t}")
        _texto(s, x + .28, 4.6, w2 - .56, 2, l, 15, espacio=8, minimo=12.5, nombre=t)


def _notas(d: _Deck) -> None:
    if not (d.c.get("notas") or "").strip():
        return
    s = d.hoja("Notas del responsable", f"Observaciones sobre {d.c['nombre']}", d.c["notas"])
    _tarjeta(s, X0, Y_CUERPO, ANCHO_UTIL, H_CUERPO, LECTURA, "C3D5E8", "Panel de notas")
    _texto(s, X0 + .4, Y_CUERPO + .35, ANCHO_UTIL - .8, H_CUERPO - .7, [p for p in d.c["notas"].split("\n") if p.strip()], 18, minimo=12, nombre="Notas")


def generar(c: dict, secciones: list[str]) -> bytes:
    """`c` es el mismo contexto del informe PDF; `secciones`, claves de informe_pdf.SECCIONES."""
    d = _Deck(c)
    _portada(d)
    if "kpi" in secciones:
        _resumen(d)
    _notas(d)
    if "escenarios" in secciones:
        _escenarios(d, "fallas"); _evolucion(d); _escenarios(d, "horas")
    if "tabla" in secciones:
        _tabla_meses(d)
    if "equipos" in secciones:
        _equipos(d); _cambios(d)
    if "causas" in secciones:
        _causas(d); _causas_cambio(d)
    if "metas" in secciones:
        _metas(d)
    if "comparativo" in secciones:
        _comparativo(d)
    if "validacion" in secciones:
        _validacion(d)
    if "metodo" in secciones:
        _metodo(d)
    for hoja in [*d.prs.slide_layouts, *d.prs.slides]:            # sin las sombras del tema original
        for e in hoja._element.iter(qn("a:effectRef")):
            e.set("idx", "0")
    buf = io.BytesIO()
    d.prs.save(buf)
    return buf.getvalue()
