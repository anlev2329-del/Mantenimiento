"""Convierte Datos_Pronostico_Fallas.xlsx a CSV, que el navegador lee mucho más rápido. Ejecutar cada vez que cambie ese Excel:

    python preparar_web.py

La primera línea de fallas_rapido.csv guarda la huella del Excel; si no coincide, la aplicación ignora el CSV y lee el Excel.
"""
import hashlib
from pathlib import Path

import pandas as pd

import motor_fallas as mf

AQUI = Path(__file__).parent
EXCEL = AQUI / "Datos_Pronostico_Fallas.xlsx"


def main() -> None:
    contenido = EXCEL.read_bytes()
    hoja = pd.read_excel(EXCEL)
    with open(AQUI / "fallas_rapido.csv", "w", encoding="utf-8", newline="") as f:
        f.write(hashlib.sha256(contenido).hexdigest() + "\n")
        hoja.to_csv(f, index=False)

    d = mf.cargar_fallas(EXCEL)
    rapido = mf.cargar_fallas_rapido(contenido, AQUI / "fallas_rapido.csv")
    assert rapido is not None
    pd.testing.assert_frame_equal(d, rapido)   # el CSV debe dar exactamente los mismos datos


if __name__ == "__main__":
    main()
