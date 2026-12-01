
from pathlib import Path
import pandas as pd
import pytest

# Carpetas del proyecto
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
QUARANTINE = DATA / "quarantine"


def leer(capa, nombre):
    ruta = capa / f"{nombre}.parquet"
    assert ruta.exists(), f"No existe el archivo: {ruta}"
    return pd.read_parquet(ruta)


# TEST 1: comprobar que las tres capas se han generado
def test_archivos_generados():
    archivos = {
        BRONZE: ["pedidos", "ventas", "inventario", "eventos"],
        SILVER: ["pedidos", "ventas", "inventario", "eventos"],
        GOLD: [
            "pedidos_kpi",
            "ventas",
            "inventario",
            "prediccion_retrasos"
        ]
    }

    for carpeta, nombres in archivos.items():
        for nombre in nombres:
            assert (carpeta / f"{nombre}.parquet").exists()


# TEST 2: comprobar la validación de pedidos
def test_calidad_pedidos():
    pedidos = leer(SILVER, "pedidos")

    assert not pedidos.empty
    assert pedidos["order_id"].is_unique

    assert pedidos["order_id"].str.fullmatch(
        r"ORD-\d{6}"
    ).all()

    assert pedidos["revenue_eur"].ge(0).all()

    assert pedidos["variable_cost_eur"].notna().all()
    assert pedidos["variable_cost_eur"].ge(0).all()

    assert (
        pedidos["variable_cost_eur"]
        <= pedidos["revenue_eur"]
    ).all()

    assert (
        pedidos["promised_ts"]
        >= pedidos["created_ts"]
    ).all()

    assert (
        pedidos["delivered_ts"].isna()
        | pedidos["delivered_ts"].ge(pedidos["created_ts"])
    ).all()


# TEST 3: comprobar la conservación de pedidos
def test_pedidos_y_cuarentena():
    originales = leer(BRONZE, "pedidos")
    validos = leer(SILVER, "pedidos")
    rechazados = leer(QUARANTINE, "pedidos")

    assert len(originales) == len(validos) + len(rechazados)

    assert len(validos) > 0
    assert len(rechazados) > 0


# TEST 4: comprobar la protección de tickets en Silver
def test_tickets_enmascarados():
    tickets = leer(SILVER, "tickets")

    assert "text_masked" in tickets.columns
    assert "text" not in tickets.columns

    assert not tickets["text_masked"].str.contains(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        regex=True,
        na=False
    ).any()


# TEST 5: comprobar las tablas Gold
def test_tablas_gold():
    pedidos = leer(GOLD, "pedidos_kpi")
    ventas = leer(GOLD, "ventas")
    inventario = leer(GOLD, "inventario")

    assert not pedidos.empty
    assert not ventas.empty
    assert not inventario.empty

    assert pedidos["channel"].is_unique

    assert not ventas.duplicated(
        ["mes", "region", "category"]
    ).any()

    assert not inventario.duplicated(
        ["snapshot_date", "store_id", "product_id"]
    ).any()


# TEST 6: comprobar los datos para el modelo
def test_prediccion_retrasos():
    datos = leer(GOLD, "prediccion_retrasos")

    assert not datos.empty
    assert datos["order_id"].is_unique

    assert datos["retrasado"].isin([0, 1]).all()

    assert datos["horas_hasta_pago"].ge(0).all()

    # Evitar introducir información futura
    assert "delivered_ts" not in datos.columns
    assert "total_h" not in datos.columns

    variables = [
        "warehouse",
        "carrier",
        "channel",
        "hora_creacion",
        "dia_semana",
        "mes",
        "horas_hasta_pago"
    ]

    assert datos[variables].notna().all().all()
