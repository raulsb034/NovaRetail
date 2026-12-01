
# NovaRetail

Proyecto académico de Business Process Support basado en el análisis de datos de una empresa ficticia de comercio minorista omnicanal.

## 1. Objetivo

Desarrollar una plataforma de datos reproducible que permita recopilar, validar y preparar información de NovaRetail para apoyar la toma de decisiones.

El proyecto utiliza una arquitectura de tres capas:

- **Bronze:** conserva los datos originales.
- **Silver:** valida los datos y separa los registros incorrectos.
- **Gold:** prepara indicadores y conjuntos de datos para el análisis y los modelos predictivos.

## 2. Herramientas utilizadas

- Python: desarrollo del pipeline.
- pandas y NumPy: generación, transformación y validación de datos.
- Parquet y PyArrow: almacenamiento de los conjuntos de datos.
- DuckDB: consultas analíticas.
- uv: gestión de dependencias y ejecución reproducible.
- GitHub: control de versiones.

## 3. Estructura del proyecto

```text
NovaRetail/
├── pipeline.py
├── pyproject.toml
├── uv.lock
├── README.md
├── src/
│   └── novaretail/
│       ├── bronze.py
│       ├── silver.py
│       └── gold.py
└── data/
    ├── bronze/
    ├── silver/
    ├── gold/
    └── quarantine/
```

Las carpetas de datos se generan automáticamente al ejecutar el pipeline.

## 4. Instalación y ejecución

Clonar el repositorio:

```bash
git clone https://github.com/raulsb034/NovaRetail.git
cd NovaRetail
```

Instalar las dependencias:

```bash
uv sync --python 3.12 --locked
```

Ejecutar el pipeline:

```bash
uv run --python 3.12 python pipeline.py
```

Si todo funciona correctamente, aparecerá:

```text
PIPELINE COMPLETADO CORRECTAMENTE
```

## 5. Funcionamiento del pipeline

### Bronze
Genera y almacena los datos sintéticos originales en formato Parquet.

### Silver
Aplica reglas de calidad, comprueba los datos y separa los registros incorrectos en cuarentena.

### Gold
Genera cuatro conjuntos de datos:
- `pedidos_kpi.parquet`
- `ventas.parquet`
- `inventario.parquet`
- `prediccion_retrasos.parquet`

El último conjunto contiene los datos preparados para el modelo de predicción de retrasos.

## 6. Linaje de datos

| Origen | Bronze | Silver | Gold |
|---|---|---|---|
| Pedidos | pedidos.parquet | pedidos.parquet | pedidos_kpi.parquet |
| Ventas y dimensiones | ventas, productos y tiendas | Tablas validadas | ventas.parquet |
| Inventario | inventario.parquet | inventario.parquet | inventario.parquet |
| Eventos logísticos | eventos.parquet | eventos.parquet | prediccion_retrasos.parquet |

## 7. Validaciones

El pipeline incluye comprobaciones de identificadores, duplicados, importes, fechas, estados de pedidos y relaciones entre tablas.

Los registros incorrectos se separan en `data/quarantine/`.

Las pruebas críticas detienen la ejecución cuando no se cumplen las condiciones establecidas.

## 8. Reproducibilidad

El proyecto utiliza semillas fijas para generar datos sintéticos.

Las dependencias están definidas en `pyproject.toml` y sus versiones se registran en `uv.lock`.

El pipeline puede ejecutarse desde cero sin depender de las variables de una sesión anterior de Google Colab.

### Ejecución de pruebas automáticas

Después de ejecutar el pipeline, comprobar sus resultados con:

```bash
uv run --python 3.12 pytest -q
