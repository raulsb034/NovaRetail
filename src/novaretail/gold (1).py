"""Capa Gold de NovaRetail: tablas de negocio y preparación para el modelo.

Ejecutar desde la raíz del repositorio:
    uv run python src/novaretail/gold.py

Requiere que Silver haya terminado correctamente. No entrena ningún modelo.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

SILVER = Path('data/silver')
GOLD = Path('data/gold')


def leer(nombre):
    archivo = SILVER / f'{nombre}.parquet'
    if not archivo.is_file():
        raise FileNotFoundError(f'No existe {archivo}. Ejecuta Silver primero.')
    datos = pd.read_parquet(archivo)
    if datos.empty:
        raise ValueError(f'La tabla Silver {nombre} esta vacia.')
    return datos


def pedidos_kpi():
    df = leer('pedidos').copy()
    for c in ('created_ts', 'promised_ts', 'delivered_ts'):
        df[c] = pd.to_datetime(df[c], errors='coerce')
    if df['created_ts'].isna().any() or df['promised_ts'].isna().any():
        raise ValueError('Fechas requeridas de pedidos invalidas')
    df['entregado'] = df['status'].eq('delivered')
    df['a_tiempo'] = df['entregado'] & df['delivered_ts'].le(df['promised_ts'])
    df['margen_eur'] = df['revenue_eur'] - df['variable_cost_eur']
    resultado = df.groupby('channel', as_index=False).agg(
        total_pedidos=('order_id', 'nunique'),
        pedidos_entregados=('entregado', 'sum'),
        entregas_a_tiempo=('a_tiempo', 'sum'),
        ingresos_eur=('revenue_eur', 'sum'),
        costes_eur=('variable_cost_eur', 'sum'),
        margen_eur=('margen_eur', 'sum'),
    )
    resultado['pct_entregas_a_tiempo'] = (
        100 * resultado['entregas_a_tiempo'] /
        resultado['pedidos_entregados'].replace(0, np.nan)
    ).round(2)
    assert resultado['total_pedidos'].sum() == df['order_id'].nunique()
    assert resultado['entregas_a_tiempo'].le(resultado['pedidos_entregados']).all()
    return resultado


def ventas_region_categoria():
    ventas = leer('ventas').copy()
    productos = leer('productos')[['product_id', 'category']]
    tiendas = leer('tiendas')[['store_id', 'region']]
    ventas = ventas.merge(productos, on='product_id', how='left', validate='many_to_one')
    ventas = ventas.merge(tiendas, on='store_id', how='left', validate='many_to_one')
    if ventas[['category', 'region']].isna().any().any():
        raise ValueError('ERROR CRITICO: ventas sin dimension producto/tienda')
    ventas['mes'] = pd.to_datetime(ventas['sale_ts'], errors='raise').dt.strftime('%Y-%m')
    resultado = ventas.groupby(['mes', 'region', 'category'], as_index=False).agg(
        total_ventas=('sale_id', 'nunique'),
        unidades_vendidas=('units', 'sum'),
        ingresos_eur=('net_revenue_eur', 'sum'),
        margen_eur=('gross_margin_eur', 'sum'),
    )
    assert resultado['unidades_vendidas'].sum() == ventas['units'].sum()
    return resultado


def inventario_ultimo_snapshot():
    inventario = leer('inventario').copy()
    productos = leer('productos')[['product_id', 'category', 'list_price_eur', 'unit_cost_eur']]
    tiendas = leer('tiendas')[['store_id', 'region']]
    inventario['snapshot_date'] = pd.to_datetime(inventario['snapshot_date'], errors='raise')
    fecha = inventario['snapshot_date'].max()
    resultado = inventario.loc[inventario['snapshot_date'].eq(fecha)].copy()
    resultado = resultado.merge(productos, on='product_id', how='left', validate='many_to_one')
    resultado = resultado.merge(tiendas, on='store_id', how='left', validate='many_to_one')
    if resultado[['region', 'category', 'list_price_eur', 'unit_cost_eur']].isna().any().any():
        raise ValueError('ERROR CRITICO: inventario sin dimension producto/tienda')
    resultado['margen_unitario_eur'] = resultado['list_price_eur'] - resultado['unit_cost_eur']
    resultado['stock_total'] = resultado['on_hand_units'] + resultado['on_order_units']
    assert resultado['stock_total'].ge(0).all()
    return resultado


def preparar_prediccion_retrasos():
    """Una fila por pedido ya entregado; predicción planteada al confirmar pago.

    'retrasado' es SOLO la etiqueta de entrenamiento. El entrenador debe
    excluir order_id, created_ts, payment_ts y retrasado de sus features.
    La tabla no predice todavía pedidos abiertos (requiere inferencia aparte).
    """
    log = leer('eventos').copy()
    requeridas = {'order_id', 'activity', 'event_ts', 'ingested_at', 'warehouse', 'carrier', 'channel'}
    faltantes = requeridas - set(log.columns)
    if faltantes:
        raise ValueError(f'ERROR CRITICO: faltan columnas en event log: {sorted(faltantes)}')
    log['event_ts'] = pd.to_datetime(log['event_ts'], utc=True, errors='coerce')
    log['ingested_at'] = pd.to_datetime(log['ingested_at'], utc=True, errors='coerce')
    if log[['event_ts', 'ingested_at']].isna().any().any():
        raise ValueError('ERROR CRITICO: event log tiene timestamps nulos')

    def primer_evento(actividad, columnas, nombres):
        # Ordenar antes de seleccionar columnas: algunas salidas
        # (como delivered) no incluyen ingested_at.
        return (
            log.loc[log['activity'].eq(actividad)]
            .sort_values(['event_ts', 'ingested_at'])
            .drop_duplicates('order_id', keep='first')
            [['order_id', *columnas]]
            .rename(columns=nombres)
        )

    creaciones = primer_evento(
        'created', ['event_ts', 'ingested_at', 'warehouse', 'carrier', 'channel'],
        {'event_ts': 'created_ts', 'ingested_at': 'created_ingested_at'})
    pagos = primer_evento(
        'payment_confirmed', ['event_ts', 'ingested_at'],
        {'event_ts': 'payment_ts', 'ingested_at': 'payment_ingested_at'})
    entregas = primer_evento('delivered', ['event_ts'], {'event_ts': 'delivered_ts'})

    base = (creaciones.merge(pagos, on='order_id', how='inner', validate='one_to_one')
            .merge(entregas, on='order_id', how='inner', validate='one_to_one'))
    base = base.loc[
        base['created_ts'].le(base['payment_ts'])
        & base['payment_ts'].le(base['delivered_ts'])
        & base['created_ingested_at'].le(base['payment_ingested_at'])
    ].copy()
    if base.empty:
        raise ValueError('No hay pedidos elegibles para el modelo de retrasos')

    base['horas_hasta_pago'] = (
        (base['payment_ts'] - base['created_ts']).dt.total_seconds() / 3600
    )
    fecha_local = base['created_ts'].dt.tz_convert('Europe/Madrid')
    base['hora_creacion'] = fecha_local.dt.hour
    base['dia_semana'] = fecha_local.dt.dayofweek
    base['mes'] = fecha_local.dt.month

    # La etiqueta usa la entrega final SOLO para entrenamiento/evaluacion.
    # El objetivo es tardar mas de 48 horas desde la creacion, no desde el pago.
    duracion_h = (base['delivered_ts'] - base['created_ts']).dt.total_seconds() / 3600
    base['retrasado'] = duracion_h.gt(48).astype(int)
    columnas = [
        'order_id', 'created_ts', 'payment_ts', 'warehouse', 'carrier', 'channel',
        'hora_creacion', 'dia_semana', 'mes', 'horas_hasta_pago', 'retrasado'
    ]
    resultado = base[columnas].copy()
    if resultado[['warehouse', 'carrier', 'channel', 'hora_creacion', 'dia_semana',
                  'mes', 'horas_hasta_pago', 'retrasado']].isna().any().any():
        raise ValueError('ERROR CRITICO: variables del modelo con nulos')
    if resultado['order_id'].duplicated().any():
        raise ValueError('ERROR CRITICO: pedidos duplicados en features')
    if resultado['retrasado'].nunique() < 2:
        raise ValueError('El dataset del modelo no contiene ambas clases')
    return resultado


def main():
    GOLD.mkdir(parents=True, exist_ok=True)
    tablas = {
        'pedidos_kpi': pedidos_kpi(),
        'ventas': ventas_region_categoria(),
        'inventario': inventario_ultimo_snapshot(),
        'prediccion_retrasos': preparar_prediccion_retrasos(),
    }
    linaje = {
        'pedidos_kpi': ['silver/pedidos.parquet'],
        'ventas': ['silver/ventas.parquet', 'silver/productos.parquet', 'silver/tiendas.parquet'],
        'inventario': ['silver/inventario.parquet', 'silver/productos.parquet', 'silver/tiendas.parquet'],
        'prediccion_retrasos': ['silver/eventos.parquet'],
    }
    resumen = []
    for nombre, datos in tablas.items():
        if datos.empty:
            raise ValueError(f'ERROR CRITICO: Gold {nombre} vacia')
        destino = GOLD / f'{nombre}.parquet'
        datos.to_parquet(destino, index=False)
        leidos = pd.read_parquet(destino)
        if len(leidos) != len(datos):
            raise ValueError(f'ERROR CRITICO: lectura de {destino} incompleta')
        resumen.append({'tabla': nombre, 'filas': len(datos), 'columnas': len(datos.columns), 'archivo': str(destino)})
        print(f'Gold {nombre}: {len(datos)} filas -> {destino}')

    pd.DataFrame(resumen).to_csv(GOLD / 'resumen_gold.csv', index=False)
    (GOLD / 'linaje.json').write_text(json.dumps(linaje, indent=2, ensure_ascii=False), encoding='utf-8')
    print('GOLD FINALIZADA. Resumen:', GOLD / 'resumen_gold.csv')


if __name__ == '__main__':
    main()
