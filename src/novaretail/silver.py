"""Capa Silver de NovaRetail: Bronze -> datos validados y cuarentena.

Ejecutar desde la raíz del repositorio:
    uv run python src/novaretail/silver.py

Los registros de Bronze se conservan; Silver no altera los archivos originales.
"""

from pathlib import Path
import hashlib
import json
import re
import pandas as pd

BRONZE = Path('data/bronze')
SILVER = Path('data/silver')
QUARANTINE = Path('data/quarantine')

EMAIL_RE = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')
PHONE_RE = re.compile(r'(?<!\d)(?:\+34\s*)?[6789](?:[\s-]*\d){8}(?!\d)')
ORDER_RE = re.compile(r'\bORD-\d{6}\b', re.IGNORECASE)


def mask_pii(text):
    text = EMAIL_RE.sub('[EMAIL]', str(text))
    return PHONE_RE.sub('[PHONE]', text)


def leer(nombre):
    path = BRONZE / f'{nombre}.parquet'
    if not path.exists():
        raise FileNotFoundError(f'No existe {path}. Ejecuta Bronze primero.')
    return pd.read_parquet(path)


def guardar(nombre, original, limpio, rechazado, resumen):
    if 'motivo_rechazo' not in rechazado.columns:
        rechazado = rechazado.copy()
        rechazado['motivo_rechazo'] = pd.Series(dtype='string')
    limpio.to_parquet(SILVER / f'{nombre}.parquet', index=False)
    rechazado.to_parquet(QUARANTINE / f'{nombre}.parquet', index=False)
    resumen.append({'conjunto': nombre, 'entrada': len(original),
                    'silver': len(limpio), 'cuarentena': len(rechazado)})
    print(f'Silver {nombre}: {len(original)} entrada, {len(limpio)} válidos, {len(rechazado)} cuarentena')


def limpiar_pedidos(resumen):
    df = leer('pedidos')
    columnas_originales = [c for c in df.columns if not c.startswith('bronze_')]
    duplicado = df.duplicated(columnas_originales, keep='first')
    duplicados = df.loc[duplicado].copy()
    duplicados['motivo_rechazo'] = 'duplicado_exacto'
    d = df.loc[~duplicado].copy()
    reglas = {
        'id': d['order_id'].astype('string').str.fullmatch(r'ORD-\d{6}').fillna(False),
        'unicidad': ~d.duplicated('order_id', keep=False),
        'promesa': d['promised_ts'].ge(d['created_ts']),
        'importe': d['revenue_eur'].ge(0),
        'coste': d['variable_cost_eur'].notna() & d['variable_cost_eur'].ge(0) & d['variable_cost_eur'].le(d['revenue_eur']),
        'fechas': d['delivered_ts'].isna() | d['delivered_ts'].ge(d['created_ts']),
        'estado': (d['status'].eq('delivered') & d['delivered_ts'].notna()) | (d['status'].ne('delivered') & d['delivered_ts'].isna()),
    }
    flags = pd.DataFrame(reglas, index=d.index).fillna(False).astype(bool)
    ok = flags.all(axis=1)
    limpio = d.loc[ok].copy()
    errores = d.loc[~ok].copy()
    errores['motivo_rechazo'] = flags.loc[~ok].apply(
        lambda fila: ', '.join(f'regla_{k}' for k, valor in fila.items() if not valor), axis=1
    )
    rechazados = pd.concat([duplicados, errores], ignore_index=True)
    assert len(limpio) + len(rechazados) == len(df)
    assert limpio['order_id'].is_unique
    guardar('pedidos', df, limpio, rechazados, resumen)


def limpiar_tablas(resumen):
    specs = {
        'productos': (['product_id'], ['product_id', 'category', 'list_price_eur', 'unit_cost_eur']),
        'tiendas': (['store_id'], ['store_id', 'region']),
        'clientes': (['customer_id'], ['customer_id', 'signup_date']),
        'ventas': (['sale_id'], ['sale_id', 'product_id', 'store_id', 'customer_id', 'sale_ts', 'units', 'net_revenue_eur']),
        'inventario': (['snapshot_date', 'store_id', 'product_id'], ['snapshot_date', 'store_id', 'product_id', 'on_hand_units', 'on_order_units', 'lead_time_days']),
        'tickets': (['ticket_id'], ['ticket_id', 'created_ts', 'channel', 'text']),
    }
    for nombre, (clave, obligatorias) in specs.items():
        df = leer(nombre)
        faltan = set(obligatorias) - set(df.columns)
        if faltan:
            raise ValueError(f'{nombre}: faltan columnas {sorted(faltan)}')
        nulos = df[obligatorias].isna().any(axis=1)
        duplicados = df.duplicated(clave, keep='first')
        rango = pd.Series(False, index=df.index)
        if nombre == 'productos':
            rango |= df['list_price_eur'].lt(0) | df['unit_cost_eur'].lt(0) | df['unit_cost_eur'].gt(df['list_price_eur'])
        elif nombre == 'ventas':
            rango |= df['units'].le(0) | df['net_revenue_eur'].lt(0)
        elif nombre == 'inventario':
            rango |= df['on_hand_units'].lt(0) | df['on_order_units'].lt(0) | df['lead_time_days'].le(0)
        invalidos = nulos | duplicados | rango
        limpio = df.loc[~invalidos].copy()
        rechazados = df.loc[invalidos].copy()
        rechazados['motivo_rechazo'] = [
            ', '.join(m for m, flag in [
                ('campo_nulo', bool(nulos.loc[i])),
                ('clave_duplicada', bool(duplicados.loc[i])),
                ('fuera_de_rango', bool(rango.loc[i])),
            ] if flag) for i in rechazados.index
        ]
        if nombre == 'tickets':
            limpio['order_id'] = limpio['text'].map(
                lambda s: (m.group(0).upper() if (m := ORDER_RE.search(str(s))) else None)
            )
            limpio['text_masked'] = limpio['text'].map(mask_pii)
            limpio = limpio.drop(columns=['text'])
        guardar(nombre, df, limpio, rechazados, resumen)


# Funciones de limpieza de eventos del notebook del grupo, adaptadas para ejecución como script.

HITOS = [
    "created",
    "payment_confirmed",
    "picked",
    "packed",
    "shipped",
    "delivered",
    "cancelled",
    "returned",
]

CADENA = HITOS[:6]

ACTIVIDADES = set(HITOS) | {"pick_failed"}

DIMENSIONES = [
    "warehouse",
    "carrier",
    "channel",
]

REQUERIDAS = [
    "event_id",
    "order_id",
    "activity",
    "event_ts",
    "ingested_at",
    "source",
    "resource",
    *DIMENSIONES,
]

# Cada indicador relaciona un hito inicial y un hito final.
METRICAS = {
    "creacion_a_pago_h": (
        "created",
        "payment_confirmed",
    ),
    "pago_a_picking_h": (
        "payment_confirmed",
        "picked",
    ),
    "picking_a_embalado_h": (
        "picked",
        "packed",
    ),
    "embalado_a_envio_h": (
        "packed",
        "shipped",
    ),
    "envio_a_entrega_h": (
        "shipped",
        "delivered",
    ),
    "total_h": (
        "created",
        "delivered",
    ),
    "creacion_a_picking_h": (
        "created",
        "picked",
    ),
    "creacion_a_embalado_h": (
        "created",
        "packed",
    ),
    "pago_a_embalado_h": (
        "payment_confirmed",
        "packed",),
}

# Estas cinco etapas suman el proceso total
# cuando todos los hitos están presentes.
ETAPAS = list(METRICAS)[:5]

ESTADOS_WIP = {
    "created": "pendiente_pago",
    "payment_confirmed": "pendiente_picking",
    "picked": "pendiente_embalado",
    "packed": "pendiente_envio",
    "shipped": "en_transito",
}


def _fecha_utc(valor, zona="Europe/Madrid"):
    """
    Un corte sin zona se interpreta en
    la zona local del simulador.
    """

    t = pd.Timestamp(valor)

    if pd.isna(t):
        raise ValueError(
            "El corte temporal no puede ser NaT.")

    if t.tzinfo is None:
        return (
            t.tz_localize(zona)
            .tz_convert("UTC"))

    return t.tz_convert("UTC")


def _serie_utc(serie, zona):
    """
    Admite una serie homogénea sin zona o con zona.
    No adivina mezclas de zonas horarias.
    """

    fechas = pd.to_datetime(
        serie,
        errors="coerce",
        format="mixed",)

    try:
        tz = fechas.dt.tz

    except AttributeError as exc:
        raise ValueError(
            "Mezcla de zonas horarias: "
            "normalice la columna antes de analizar." ) from exc

    if tz is None:
        return (
            fechas.dt.tz_localize(
                zona,
                ambiguous="NaT",
                nonexistent="NaT",
            )
            .dt.tz_convert("UTC") )

    return fechas.dt.tz_convert("UTC")


def _hitos_por_pedido(eventos):
    """
    Construye una fila por pedido.

    Mantiene el tipo temporal incluso cuando
    un hito está completamente ausente.
    """

    t = ( eventos.pivot_table(
            index="order_id",
            columns="activity",
            values="event_ts",
            aggfunc="min",)
        .reindex(columns=HITOS))

    for actividad in HITOS:
        t[actividad] = pd.to_datetime(
            t[actividad],
            utc=True, )

    return t


def limpiar_eventos(
    log,
    corregir_sevilla=True,
    zona_local="Europe/Madrid",):
    """
    Limpieza específica del simulador,
    sin alterar el DataFrame original.

    1. Corregir_sevilla=True:
        Solo para simular_fulfilment(con_ruido=True).
        El simulador deja event_ts sin zona, pero en UTC,
        para Sevilla/source=almacen.

    2. Mismo event_id con distinto ingested_at
    puede ser una reentrega válida.

    3. Si cambia el contenido de negocio del mismo ID,
    el pedido se pone en cuarentena.
    """

    faltan = sorted(
        set(REQUERIDAS) - set(log.columns))

    if faltan:
        raise ValueError(
            f"Faltan columnas del event log: {faltan}")

    if log.empty:
        raise ValueError(
            "El event log está vacío.")

    original = log.copy(deep=True)

    d = (
        original[REQUERIDAS]
        .copy()
        .reset_index(drop=True))

    # Huella para comparar entradas.No es una firma digital ni prueba autenticidad.
    huella = hashlib.sha256(
        pd.util.hash_pandas_object(
            d.astype(str),
            index=False,
        )
        .to_numpy()
        .tobytes()
    ).hexdigest()

    incidencias = []
    pedidos_bloqueados = set()

    def registrar(
        mascara,
        regla,
        severidad="cuarentena",):
        filas = d.loc[
            mascara,
            ["event_id", "order_id"],
        ].copy()

        if filas.empty:
            return

        filas["regla"] = regla
        filas["severidad"] = severidad

        incidencias.append(filas)

        if severidad == "cuarentena":
            pedidos_bloqueados.update(
                filas["order_id"].dropna()
            )

    # Campos obligatorios.
    for c in [
        "event_id",
        "order_id",
        "activity",]:
        mal = (
            d[c].isna()
            | d[c]
            .astype("string")
            .str.strip()
            .eq("")
            .fillna(True))

        registrar(
            mal,
            f"{c}_ausente",)

    ids_validos = (
        d["event_id"].notna()
        & d["order_id"].notna()
        & d["event_id"]
        .astype("string")
        .str.strip()
        .ne("")
        & d["order_id"]
        .astype("string")
        .str.strip()
        .ne("") )

    d = d.loc[ids_validos].copy()

    registrar(
        ~d["activity"].isin(ACTIVIDADES),
        "actividad_desconocida",
    )

    # Comparar contenido de negocio.Se excluye solamente el momento de recepción.
    payload = [
        c
        for c in REQUERIDAS
        if c != "ingested_at"
    ]

    variantes = (
        d.drop_duplicates(payload)
        .groupby("event_id")
        .size()
    )

    ids_conflictivos = variantes[
        variantes.gt(1)
    ].index

    registrar(
        d["event_id"].isin(ids_conflictivos),
        "event_id_con_payload_distinto",
    )

    # Reentregas:conservar la primera recepción.
    d["_ingesta_orden"] = _serie_utc(
        d["ingested_at"],
        zona_local,)

    d = d.sort_values(
        "_ingesta_orden",
        na_position="last",
        kind="stable",)

    antes = len(d)

    d = (
        d.drop_duplicates(
            "event_id",
            keep="first",
        )
        .copy() )

    reentregas = antes - len(d)

    d = d.drop(
        columns="_ingesta_orden")

    # Conservar el timestamp original para trazabilidad.
    d["event_ts_original"] = (
        d["event_ts"].astype("string") )

    evento_utc = _serie_utc(
        d["event_ts"],
        zona_local, )

    if corregir_sevilla:
        m_sevilla = (
            d["warehouse"].eq("Sevilla")
            & d["source"].eq("almacen"))
    else:
        m_sevilla = pd.Series(
            False,
            index=d.index,)

    # Interpretar los timestamps de Sevilla como UTC.No se suma siempre un número fijo de horas.
    if m_sevilla.any():
        evento_utc.loc[m_sevilla] = (
            _serie_utc(
                d.loc[m_sevilla, "event_ts"],
                "UTC",) )

    d["event_ts"] = evento_utc

    d["ingested_at"] = _serie_utc(
        d["ingested_at"],
        zona_local,)

    d["correccion_zona"] = m_sevilla

    registrar(
        d["event_ts"].isna()
        | d["ingested_at"].isna(),
        "timestamp_invalido",)

    registrar(
        d["ingested_at"].lt(
            d["event_ts"]
        ),
        "ingesta_anterior_al_evento", )

    # Dimensiones consistentes dentro de cada pedido.
    for dim in DIMENSIONES:

        registrar(
            d[dim].isna(),
            f"{dim}_ausente", )

        n_dim = (
            d.groupby("order_id")[dim]
            .nunique(dropna=False) )

        registrar(
            d["order_id"].isin(
                n_dim[n_dim.gt(1)].index
            ),
            f"{dim}_inconsistente", )

    # Hitos repetidos sin identificador de intento.
    n_hitos = (
        d[d["activity"].isin(HITOS)]
        .groupby([
            "order_id",
            "activity",
        ])
        .size())

    repetidos = (
        n_hitos[n_hitos.gt(1)]
        .index
        .get_level_values("order_id"))

    registrar(
        d["order_id"].isin(repetidos),
        "hito_repetido_sin_id_de_intento",)

    # Comprobar secuencias aunque falte un hito intermedio.
    aptos = d[
        ~d["order_id"].isin(
            pedidos_bloqueados
        )
    ]

    t = _hitos_por_pedido(aptos)

    sin_creacion = t.index[
        t["created"].isna() ]

    registrar(
        d["order_id"].isin(sin_creacion),
        "pedido_sin_creacion", )

    anterior = t["created"]

    mala_secuencia = pd.Series(
        False,
        index=t.index, )

    for actividad in CADENA[1:]:

        actual = t[actividad]

        mala_secuencia |= (
            actual.notna()
            & anterior.notna()
            & actual.lt(anterior) )

        anterior = (
            actual.combine_first(anterior) )

    # En este simulador, un cancelado no puede tener progresión posterior.
    mala_secuencia |= (
        t["cancelled"].notna()
        & (
            t["cancelled"].lt(
                t["created"]
            )
            | t[
                CADENA[1:] + ["returned"]
            ]
            .notna()
            .any(axis=1) ))

    # Una devolución requiere entrega previa.
    mala_secuencia |= (
        t["returned"].notna()
        & (
            t["delivered"].isna()
            | t["returned"].lt(
                t["delivered"] )
        )
    )

    registrar(
        d["order_id"].isin(
            t.index[mala_secuencia]
        ),
        "secuencia_incompatible",)

    # Un hito ausente es una advertencia.Nunca se inventa su fecha.
    for actividad in CADENA[1:-1]:

        posteriores = CADENA[
            CADENA.index(actividad) + 1: ]

        incompletos = (
            t[actividad].isna()
            & t[posteriores]
            .notna()
            .any(axis=1))

        registrar(
            d["order_id"].isin(
                t.index[incompletos]
            ),
            f"falta_{actividad}_con_hitos_posteriores",
            "advertencia", )

    if incidencias:
        detalle = (
            pd.concat(
                incidencias,
                ignore_index=True,
            )
            .drop_duplicates())
    else:
        detalle = pd.DataFrame(
            columns=[
                "event_id",
                "order_id",
                "regla",
                "severidad",] )

    cuarentena = d[
        d["order_id"].isin(pedidos_bloqueados)].copy()

    limpio = d[
        ~d["order_id"].isin(pedidos_bloqueados )].copy()

    limpio = (
        limpio.sort_values([
            "event_ts",
            "event_id",])
        .reset_index(drop=True) )

    auditoria = pd.DataFrame([{
        "filas_entrada": len(original),

        "pedidos_entrada": (
            original["order_id"].nunique()
        ),

        "reentregas_eliminadas": (
            reentregas
        ),

        "eventos_zona_corregida": (
            int(m_sevilla.sum())
        ),

        "pedidos_cuarentena": (
            len(pedidos_bloqueados)
        ),

        "eventos_limpios": len(limpio),

        "pedidos_limpios": (
            limpio["order_id"].nunique()
        ),

        "sha256_entrada": huella,

        "pandas_version": pd.__version__,
    }])

    return {
        "eventos": limpio,
        "incidencias": detalle,
        "cuarentena": cuarentena,
        "auditoria": auditoria,
    }



def limpiar_log(resumen):
    original = leer('eventos')
    resultado = limpiar_eventos(original, corregir_sevilla=True)
    limpio = resultado['eventos']
    rechazados = resultado['cuarentena'].copy()
    rechazados['motivo_rechazo'] = 'pedido_cuarentena_consultar_incidencias'
    guardar('eventos', original, limpio, rechazados, resumen)
    resultado['incidencias'].to_parquet(SILVER / 'eventos_incidencias.parquet', index=False)
    resultado['auditoria'].to_parquet(SILVER / 'eventos_auditoria.parquet', index=False)
    print('Reentregas detectadas:', int(resultado['auditoria']['reentregas_eliminadas'].iloc[0]))


def limpiar_json(resumen):
    path = BRONZE / 'pedidos_json_original.json'
    if not path.exists():
        raise FileNotFoundError(f'No existe {path}. Ejecuta Bronze primero.')
    with path.open(encoding='utf-8') as f:
        datos = json.load(f)
    df = pd.json_normalize(datos, sep='_')
    df['total_eur'] = pd.to_numeric(df['total_eur'].astype('string').str.replace(',', '.', regex=False), errors='coerce')
    sin_id = ~df['order_id'].astype('string').str.fullmatch(r'NR-\d{5}').fillna(False)
    repetido = df.duplicated('order_id', keep='first')
    importe_mal = df['total_eur'].isna() | df['total_eur'].lt(0)
    invalido = sin_id | repetido | importe_mal
    limpio = df.loc[~invalido].copy()
    rechazado = df.loc[invalido].copy()
    rechazado['motivo_rechazo'] = [
        ', '.join(m for m, flag in [
            ('id_incorrecto', bool(sin_id.loc[i])),
            ('duplicado', bool(repetido.loc[i])),
            ('importe_invalido', bool(importe_mal.loc[i])),
        ] if flag) for i in rechazado.index
    ]
    # Evitar exponer identificadores directos en las tablas Silver analíticas.
    if 'customer_email' in limpio.columns:
        limpio['customer_email'] = limpio['customer_email'].map(mask_pii)
    # Guardar las líneas y pagos de una sola copia válida de cada pedido.
    ids = set(limpio['order_id'])
    originales_unicos = {}
    for p in datos:
        if p['order_id'] in ids and p['order_id'] not in originales_unicos:
            originales_unicos[p['order_id']] = p
    lineas = pd.DataFrame([{'order_id': p['order_id'], **linea}
                           for p in originales_unicos.values() for linea in p.get('lines', [])])
    pagos = pd.DataFrame([{'order_id': p['order_id'], **pago}
                          for p in originales_unicos.values() for pago in p.get('payments', [])])
    for col in ('lines', 'payments'):
        if col in limpio.columns:
            limpio = limpio.drop(columns=[col])
        if col in rechazado.columns:
            rechazado = rechazado.drop(columns=[col])
    guardar('pedidos_json', df, limpio, rechazado, resumen)
    lineas.to_parquet(SILVER / 'pedidos_json_lineas.parquet', index=False)
    pagos.to_parquet(SILVER / 'pedidos_json_pagos.parquet', index=False)


def validar_relaciones():
    ventas = pd.read_parquet(SILVER / 'ventas.parquet')
    for archivo, columna in [('productos', 'product_id'), ('tiendas', 'store_id'), ('clientes', 'customer_id')]:
        dimension = pd.read_parquet(SILVER / f'{archivo}.parquet')
        if not ventas[columna].isin(dimension[columna]).all():
            raise ValueError(f'ERROR CRÍTICO: ventas con {columna} inexistente en {archivo}')
    tickets = pd.read_parquet(SILVER / 'tickets.parquet')
    if 'text' in tickets.columns or 'text_masked' not in tickets.columns:
        raise ValueError('ERROR CRÍTICO: tickets sin enmascarar')
    print('Relaciones entre ventas y dimensiones: correctas.')


def main():
    if not BRONZE.exists():
        raise FileNotFoundError('Falta data/bronze/. Ejecuta Bronze primero.')
    SILVER.mkdir(parents=True, exist_ok=True)
    QUARANTINE.mkdir(parents=True, exist_ok=True)
    resumen = []
    limpiar_pedidos(resumen)
    limpiar_tablas(resumen)
    limpiar_json(resumen)
    limpiar_log(resumen)
    validar_relaciones()
    pd.DataFrame(resumen).to_csv(SILVER / 'resumen_calidad.csv', index=False)
    print('SILVER FINALIZADA. Resumen:', SILVER / 'resumen_calidad.csv')


if __name__ == '__main__':
    main()
