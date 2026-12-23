#!/bin/sh
# Arma la versión web estática (stlite) en la carpeta public/
set -e
rm -rf public && mkdir -p public
cp web/index.html web/manifest.webmanifest web/icono-*.png app.py motor_fallas.py narrativa.py informe_pdf.py informe_ppt.py marca.py Datos_Pronostico_Fallas.xlsx criticidad_abc.csv ubicaciones_abc.csv costos_abc.csv fallas_rapido.csv public/
cp .streamlit/config.toml public/streamlit_config.toml
