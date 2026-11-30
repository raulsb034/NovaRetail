"""Generación e ingesta Bronze de NovaRetail (fuentes sintéticas del profesor).

Ejecutar desde la raíz del proyecto: uv run python src/novaretail/bronze.py
No requiere ejecutar Google Colab.
"""

import json
import random
import heapq
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1500
created_ts = pd.Timestamp('2026-08-01') + pd.to_timedelta(rng.integers(0, 31 * 24 * 60, size=n), unit='m')
promised_hours = rng.integers(24, 97, size=n)
promised_ts = created_ts + pd.to_timedelta(promised_hours, unit='h')
status = rng.choice(['delivered', 'cancelled', 'in_transit'], size=n, p=[0.82, 0.08, 0.1])
actual_delta = rng.normal(loc=54, scale=22, size=n).clip(5, 160)
delivered_ts = created_ts + pd.to_timedelta(actual_delta, unit='h')
delivered_ts = pd.Series(delivered_ts).where(status == 'delivered', pd.NaT)
revenue = rng.gamma(shape=3.0, scale=28.0, size=n).round(2)
variable_cost = (revenue * rng.uniform(0.48, 0.79, size=n)).round(2)
orders = pd.DataFrame({'order_id': [f'ORD-{i:06d}' for i in range(1, n + 1)], 'store': rng.choice(['Madrid', 'Barcelona', 'Valencia', 'Sevilla'], size=n), 'channel': rng.choice(['web', 'app', 'marketplace'], size=n, p=[0.45, 0.4, 0.15]), 'created_ts': created_ts, 'promised_ts': promised_ts, 'delivered_ts': delivered_ts, 'status': status, 'revenue_eur': revenue, 'variable_cost_eur': variable_cost})
idx_negative = rng.choice(orders.index, size=14, replace=False)
orders.loc[idx_negative, 'revenue_eur'] *= -1
idx_missing_cost = rng.choice(orders.index.difference(idx_negative), size=32, replace=False)
orders.loc[idx_missing_cost, 'variable_cost_eur'] = np.nan
idx_cost_too_high = rng.choice(orders.index.difference(idx_negative).difference(idx_missing_cost), size=18, replace=False)
orders.loc[idx_cost_too_high, 'variable_cost_eur'] = orders.loc[idx_cost_too_high, 'revenue_eur'].abs() * 1.35
idx_time_travel = rng.choice(orders.index.difference(idx_negative).difference(idx_missing_cost), size=17, replace=False)
orders.loc[idx_time_travel, 'delivered_ts'] = orders.loc[idx_time_travel, 'created_ts'] - pd.Timedelta(hours=2)
orders.loc[idx_time_travel, 'status'] = 'delivered'
idx_status_conflict = rng.choice(orders.index.difference(idx_time_travel), size=21, replace=False)
orders.loc[idx_status_conflict, 'status'] = 'cancelled'
orders.loc[idx_status_conflict, 'delivered_ts'] = orders.loc[idx_status_conflict, 'created_ts'] + pd.Timedelta(hours=40)
duplicates = orders.sample(30, random_state=7)
orders_raw = pd.concat([orders, duplicates], ignore_index=True).sample(frac=1, random_state=8).reset_index(drop=True)

rng = np.random.default_rng(123)
product_count = 80
categories = np.array(['Electronics', 'Home', 'Sports', 'Beauty', 'Food'])
products = pd.DataFrame({'product_id': [f'P{i:03d}' for i in range(1, product_count + 1)], 'category': rng.choice(categories, product_count, p=[0.18, 0.24, 0.18, 0.2, 0.2])})
category_price = {'Electronics': 115, 'Home': 48, 'Sports': 62, 'Beauty': 29, 'Food': 12}
products['list_price_eur'] = products['category'].map(category_price) * rng.uniform(0.65, 1.45, product_count)
products['unit_cost_eur'] = products['list_price_eur'] * rng.uniform(0.42, 0.72, product_count)
products[['list_price_eur', 'unit_cost_eur']] = products[['list_price_eur', 'unit_cost_eur']].round(2)
store_count = 12
stores = pd.DataFrame({'store_id': [f'S{i:02d}' for i in range(1, store_count + 1)], 'region': np.repeat(['North', 'Centre', 'East', 'South'], 3), 'format': rng.choice(['urban', 'mall', 'compact'], store_count)})
customer_count = 4000
customers = pd.DataFrame({'customer_id': [f'C{i:05d}' for i in range(1, customer_count + 1)], 'acquisition_channel': rng.choice(['organic', 'paid_search', 'social', 'referral'], customer_count, p=[0.36, 0.28, 0.21, 0.15]), 'signup_date': pd.Timestamp('2025-10-01') + pd.to_timedelta(rng.integers(0, 305, customer_count), unit='D')})
sale_count = 90000
sales = pd.DataFrame({'sale_id': [f'L{i:07d}' for i in range(1, sale_count + 1)], 'sale_ts': pd.Timestamp('2026-01-01') + pd.to_timedelta(rng.integers(0, 243 * 24 * 60, sale_count), unit='m'), 'product_id': rng.choice(products['product_id'], sale_count), 'store_id': rng.choice(stores['store_id'], sale_count), 'customer_id': rng.choice(customers['customer_id'], sale_count), 'units': rng.choice([1, 2, 3, 4], sale_count, p=[0.7, 0.2, 0.08, 0.02]), 'discount_pct': rng.choice([0, 5, 10, 15, 20, 30], sale_count, p=[0.46, 0.12, 0.16, 0.12, 0.09, 0.05])})
sales = sales.merge(products[['product_id', 'list_price_eur', 'unit_cost_eur']], on='product_id', how='left')
sales['net_revenue_eur'] = (sales['units'] * sales['list_price_eur'] * (1 - sales['discount_pct'] / 100)).round(2)
sales['variable_cost_eur'] = (sales['units'] * sales['unit_cost_eur']).round(2)
sales['gross_margin_eur'] = sales['net_revenue_eur'] - sales['variable_cost_eur']
weeks = pd.date_range('2026-06-01', '2026-08-31', freq='W-MON')
index = pd.MultiIndex.from_product([weeks, stores['store_id'], products['product_id']], names=['snapshot_date', 'store_id', 'product_id'])
inventory = index.to_frame(index=False)
inventory['on_hand_units'] = rng.poisson(lam=22, size=len(inventory))
inventory['on_order_units'] = rng.poisson(lam=5, size=len(inventory))
inventory['lead_time_days'] = rng.choice([2, 4, 7, 10, 14], len(inventory), p=[0.12, 0.24, 0.32, 0.2, 0.12])
risk_keys = inventory[['store_id', 'product_id']].drop_duplicates().sample(85, random_state=5)
risk_index = pd.MultiIndex.from_frame(risk_keys)
mask_risk = pd.MultiIndex.from_frame(inventory[['store_id', 'product_id']]).isin(risk_index)
inventory.loc[mask_risk, 'on_hand_units'] = rng.poisson(4, mask_risk.sum())

rng = np.random.default_rng(2026)
TOPICS = {'delivery_delay': ['Mi pedido {order} debía llegar ayer y todavía no aparece', 'El paquete {order} lleva varios días sin moverse', 'Necesito saber cuándo llegará {order}, voy tarde para un regalo', 'La entrega está retrasada y el seguimiento no cambia', 'Prometisteis entrega rápida pero sigo esperando el pedido {order}'], 'return_refund': ['Quiero devolver {order} y no encuentro la etiqueta', 'Hice una devolución pero el reembolso no ha llegado', 'Necesito cancelar y recuperar el dinero de {order}', 'El paquete fue devuelto al almacén, ¿cuándo recibiré el abono?', 'La talla no me sirve y quiero tramitar la devolución'], 'payment_charge': ['Me habéis cobrado dos veces el pedido {order}', 'El pago falla aunque mi tarjeta funciona', 'Veo un cargo que no reconozco en mi cuenta', 'El descuento no se aplicó y el importe cobrado es incorrecto', 'La compra aparece pendiente y no sé si repetir el pago'], 'defective_product': ['El producto de {order} llegó roto y no funciona', 'La pantalla tiene una grieta al abrir la caja', 'El artículo hace un ruido extraño y parece defectuoso', 'Falta una pieza y no puedo usar el producto', 'Recibí el color equivocado y además está dañado'], 'account_access': ['No puedo iniciar sesión y el enlace de contraseña ha caducado', 'Mi cuenta está bloqueada desde esta mañana', 'No recibo el código de verificación para entrar', 'Al acceder veo los datos de otro perfil', 'Cambió mi correo y ahora no puedo recuperar la cuenta']}
PREFIXES = ['Hola, ', 'Buenos días, ', 'Necesito ayuda: ', 'Por favor, ', 'URGENTE: ', '']
SUFFIXES = [' Gracias.', ' ¿Podéis ayudarme?', ' Espero respuesta hoy.', '', ' Esto es frustrante.']
rows = []
for i in range(900):
    topic = rng.choice(list(TOPICS))
    order = f'ORD-{rng.integers(1, 999999):06d}'
    body = rng.choice(TOPICS[topic]).format(order=order)
    body = rng.choice(PREFIXES) + body + rng.choice(SUFFIXES)
    email = f'cliente{i}@example.com'
    phone = f'+34 6{rng.integers(0, 100000000):08d}'
    if rng.random() < 0.34:
        body += f' Mi correo es {email}.'
    if rng.random() < 0.2:
        body += f' Llámame al {phone}.'
    if rng.random() < 0.08:
        body += ' Es la tercera vez que contacto y presentaré una reclamación.'
    if rng.random() < 0.05:
        body += ' Lo necesito antes de mañana por un viaje.'
    rows.append({'ticket_id': f'TKT-{i + 1:05d}', 'created_ts': pd.Timestamp('2026-08-01') + pd.to_timedelta(rng.integers(0, 31 * 24 * 60), unit='m'), 'channel': rng.choice(['email', 'web_form', 'chat'], p=[0.38, 0.34, 0.28]), 'text': body, 'true_topic': topic})
tickets = pd.DataFrame(rows).sort_values('created_ts').reset_index(drop=True)

TIENDAS = [('S01', 'Madrid', 'ES-MD'), ('S02', 'Barcelona', 'ES-CT'), ('S03', 'Valencia', 'ES-VC'), ('S04', 'Sevilla', 'ES-AN')]
CATEGORIAS = {'hogar': (8, 60), 'moda': (12, 90), 'electronica': (25, 400), 'deporte': (10, 120), 'belleza': (5, 45)}

def generar_pedidos(n=400, semilla=5):
    """Simula la exportación JSON del sistema de pedidos de NovaRetail (agosto de 2026)."""
    rng = random.Random(semilla)
    pedidos = []
    for i in range(1, n + 1):
        tienda = rng.choice(TIENDAS)
        creado = datetime(2026, 8, 1) + timedelta(minutes=rng.randint(0, 31 * 24 * 60 - 1))
        lineas = []
        for num in range(1, rng.choice([1, 1, 2, 2, 3, 4]) + 1):
            cat = rng.choice(list(CATEGORIAS))
            lo, hi = CATEGORIAS[cat]
            lineas.append({'line_no': num, 'sku': f'{cat[:3].upper()}-{rng.randint(100, 999)}', 'category': cat, 'qty': rng.choice([1, 1, 1, 2, 3]), 'unit_price': round(rng.uniform(lo, hi), 2)})
        bruto = round(sum((l['qty'] * l['unit_price'] for l in lineas)), 2)
        pedido = {'order_id': f'NR-{i:05d}', 'created_at': creado.isoformat(timespec='seconds'), 'channel': rng.choice(['web', 'web', 'app', 'app', 'marketplace', 'APP']), 'store': {'id': tienda[0], 'city': tienda[1], 'region': tienda[2]}, 'customer': {'id': f'C{rng.randint(1, 900):04d}', 'email': f'cliente{rng.randint(1, 900)}@example.com'}, 'lines': lineas, 'shipment': {'carrier': rng.choice(['RapidExpress', 'EcoLogistic', 'CityCourier']), 'promised_at': (creado + timedelta(hours=rng.choice([24, 48, 72]))).isoformat(timespec='seconds')}}
        if rng.random() < 0.6:
            pedido['customer']['loyalty_tier'] = rng.choice(['basic', 'silver', 'gold'])
        descuento = 0.0
        if rng.random() < 0.2:
            descuento = round(bruto * 0.1, 2)
            pedido['coupon'] = {'code': 'VERANO10', 'discount_eur': descuento}
        total = round(bruto - descuento, 2)
        pedido['total_eur'] = total if rng.random() < 0.85 else f'{total:.2f}'.replace('.', ',')
        r = rng.random()
        if r < 0.85:
            pedido['shipment']['delivered_at'] = (creado + timedelta(hours=rng.uniform(12, 110))).isoformat(timespec='seconds')
        elif r < 0.93:
            pedido['shipment']['delivered_at'] = None
        if rng.random() < 0.1:
            tarjeta = round(total * 0.7, 2)
            pedido['payments'] = [{'method': 'card', 'amount': tarjeta, 'status': 'captured'}, {'method': 'gift_card', 'amount': round(total - tarjeta, 2), 'status': 'captured'}]
        elif rng.random() < 0.05:
            pedido['payments'] = [{'method': 'card', 'amount': total, 'status': 'failed'}, {'method': 'card', 'amount': total, 'status': 'captured'}]
        else:
            pedido['payments'] = [{'method': rng.choice(['card', 'paypal', 'bizum']), 'amount': total, 'status': 'captured'}]
        pedidos.append(pedido)
    pedidos[17]['total_eur'] = round(float(str(pedidos[17]['total_eur']).replace(',', '.')) + 25.0, 2)
    pedidos[203]['total_eur'] = round(float(str(pedidos[203]['total_eur']).replace(',', '.')) - 9.99, 2)
    for k in (40, 41, 300):
        pedidos.append(json.loads(json.dumps(pedidos[k])))
    return pedidos
pedidos = generar_pedidos()

import heapq
ALMACENES = {'Madrid': {'peso': 0.34, 'pick': 3, 'pack': 3, 'media_pack': 16.0, 'cod': 'MAD'}, 'Barcelona': {'peso': 0.3, 'pick': 3, 'pack': 2, 'media_pack': 18.5, 'cod': 'BCN'}, 'Valencia': {'peso': 0.18, 'pick': 2, 'pack': 2, 'media_pack': 16.0, 'cod': 'VLC'}, 'Sevilla': {'peso': 0.18, 'pick': 2, 'pack': 2, 'media_pack': 16.0, 'cod': 'SVQ'}}
TRANSPORTISTAS = {'RapidExpress': {'peso': 0.45, 'media': 16, 'sd': 4}, 'CityCourier': {'peso': 0.3, 'media': 19, 'sd': 5}, 'EcoLogistic': {'peso': 0.25, 'media': 30, 'sd': 9}}
INICIO_TURNO, FIN_TURNO = (8, 22)
HORA_REPARTO = (9, 21)

def _norm(p):
    p = np.asarray(p, dtype=float)
    return p / p.sum()

def _laborable(t, h0=INICIO_TURNO, h1=FIN_TURNO):
    """Primer instante >= t dentro del horario [h0, h1)."""
    d = t.normalize()
    if t < d + pd.Timedelta(hours=h0):
        return d + pd.Timedelta(hours=h0)
    if t >= d + pd.Timedelta(hours=h1):
        return d + pd.Timedelta(days=1, hours=h0)
    return t

def _cola(listos, servidores, media_min, rng):
    """Cola FIFO con varios servidores y horario laboral.
    listos: lista de (instante_listo, clave). Devuelve {clave: (inicio, fin, servidor)}."""
    libres = [(pd.Timestamp('2026-07-31'), s) for s in range(servidores)]
    heapq.heapify(libres)
    out = {}
    for listo, clave in sorted(listos, key=lambda x: x[0]):
        libre, s = heapq.heappop(libres)
        inicio = _laborable(max(listo, libre))
        dur = pd.Timedelta(minutes=float(rng.gamma(4.0, media_min / 4.0)))
        fin = inicio + dur
        if fin.hour >= FIN_TURNO or fin.normalize() > inicio.normalize():
            inicio = _laborable(inicio.normalize() + pd.Timedelta(days=1))
            fin = inicio + dur
        out[clave] = (inicio, fin, s)
        heapq.heappush(libres, (fin, s))
    return out

def simular_fulfilment(n=9000, semilla=6, capacidad=None, recogidas=(13, 20), pesos_transportista=None, media_pick=11.0, con_ruido=True):
    """Simula agosto de 2026 en NovaRetail y devuelve el event log."""
    rng = np.random.default_rng(semilla)
    cap = {a: dict(v) for a, v in ALMACENES.items()}
    for a, c in (capacidad or {}).items():
        cap[a].update(c)
    perfil = np.array([1, 0.6, 0.4, 0.3, 0.3, 0.4, 0.7, 1.1, 1.5, 1.8, 2.1, 2.3, 2.4, 2.2, 1.9, 1.8, 1.9, 2.1, 2.4, 2.7, 2.9, 2.8, 2.2, 1.5])
    perfil = perfil / perfil.sum()
    dias = rng.integers(0, 31, n)
    horas = rng.choice(24, n, p=perfil)
    creado = pd.Timestamp('2026-08-01') + pd.to_timedelta(dias, 'D') + pd.to_timedelta(horas, 'h') + pd.to_timedelta(rng.integers(0, 3600, n), 's')
    pedidos = pd.DataFrame({'order_id': [f'NR-{i:05d}' for i in range(1, n + 1)], 'created': creado, 'warehouse': rng.choice(list(cap), n, p=_norm([cap[a]['peso'] for a in cap])), 'carrier': rng.choice(list(TRANSPORTISTAS), n, p=_norm([(pesos_transportista or {}).get(t, v['peso']) for t, v in TRANSPORTISTAS.items()])), 'channel': rng.choice(['web', 'app', 'marketplace'], n, p=[0.45, 0.4, 0.15])}).sort_values('created').reset_index(drop=True)
    ev = []

    def add(oid, act, ts, src, res=None):
        ev.append((oid, act, ts, src, res))
    pedidos['paid'] = pedidos['created'] + pd.to_timedelta(rng.gamma(2, 2.5, n), 'm')
    cancel = rng.random(n) < 0.03
    for r, c in zip(pedidos.itertuples(), cancel):
        add(r.order_id, 'created', r.created, 'oms')
        if c:
            add(r.order_id, 'cancelled', r.created + pd.Timedelta(minutes=float(rng.uniform(20, 180))), 'oms')
        else:
            add(r.order_id, 'payment_confirmed', r.paid, 'pagos')
    activos = pedidos[~cancel].copy()
    fallo_pick = set(activos.sample(frac=0.04, random_state=semilla)['order_id'])
    packed_at = {}
    for alm, grp in activos.groupby('warehouse'):
        cod = cap[alm]['cod']
        listos = [(t, o) for t, o in zip(grp['paid'], grp['order_id'])]
        pk = _cola(listos, cap[alm]['pick'], media_pick, rng)
        segundo = []
        for o, (ini, fin, s) in pk.items():
            if o in fallo_pick:
                add(o, 'pick_failed', fin, 'almacen', f'{cod}-K{s + 1}')
                segundo.append((fin + pd.Timedelta(hours=float(rng.uniform(6, 30))), o))
            else:
                add(o, 'picked', fin, 'almacen', f'{cod}-K{s + 1}')
        if segundo:
            pk2 = _cola(segundo, cap[alm]['pick'], media_pick, rng)
            for o, (ini, fin, s) in pk2.items():
                add(o, 'picked', fin, 'almacen', f'{cod}-K{s + 1}')
                pk[o] = (ini, fin, s)
        listos = [(pk[o][1], o) for o in grp['order_id']]
        pc = _cola(listos, cap[alm]['pack'], cap[alm]['media_pack'], rng)
        for o, (ini, fin, s) in pc.items():
            add(o, 'packed', fin, 'almacen', f'{cod}-E{s + 1}')
            packed_at[o] = fin
    hrs = sorted(recogidas)
    for r in activos.itertuples():
        p = packed_at[r.order_id]
        d = p.normalize()
        cand = [d + pd.Timedelta(hours=h) for h in hrs if d + pd.Timedelta(hours=h) >= p + pd.Timedelta(minutes=15)]
        envio = cand[0] if cand else d + pd.Timedelta(days=1, hours=hrs[0])
        add(r.order_id, 'shipped', envio, 'transportista')
        t = TRANSPORTISTAS[r.carrier]
        entrega = envio + pd.Timedelta(hours=float(max(4, rng.normal(t['media'], t['sd']))))
        entrega = _laborable(entrega, *HORA_REPARTO)
        add(r.order_id, 'delivered', entrega, 'transportista')
        if rng.random() < 0.06:
            add(r.order_id, 'returned', entrega + pd.Timedelta(days=float(rng.uniform(2, 10))), 'oms')
    log = pd.DataFrame(ev, columns=['order_id', 'activity', 'event_ts', 'source', 'resource'])
    log = log.merge(pedidos[['order_id', 'warehouse', 'carrier', 'channel']], on='order_id')
    log['event_ts'] = log['event_ts'].dt.floor('s')
    lag = pd.to_timedelta(rng.uniform(5, 180, len(log)), 's')
    log['ingested_at'] = log['event_ts'] + lag
    if con_ruido:
        m = (log['carrier'] == 'EcoLogistic') & (log['activity'] == 'delivered')
        log.loc[m, 'ingested_at'] = log.loc[m, 'event_ts'].dt.normalize() + pd.Timedelta(days=1, hours=6) + pd.to_timedelta(rng.uniform(0, 3600, m.sum()), 's')
        m2 = rng.random(len(log)) < 0.01
        log.loc[m2, 'ingested_at'] += pd.to_timedelta(rng.uniform(1, 3, m2.sum()), 'D')
        m3 = (log['warehouse'] == 'Sevilla') & (log['source'] == 'almacen')
        log.loc[m3, 'event_ts'] -= pd.Timedelta(hours=2)
        sin_pack = set(activos.sample(frac=0.01, random_state=semilla + 1)['order_id'])
        log = log[~((log['activity'] == 'packed') & log['order_id'].isin(sin_pack))]
        log = log.reset_index(drop=True)
        log['event_id'] = [f'EV-{i:07d}' for i in range(1, len(log) + 1)]
        dup = log.sample(frac=0.02, random_state=semilla).copy()
        dup['ingested_at'] += pd.to_timedelta(rng.uniform(1, 600, len(dup)), 's')
        log = pd.concat([log, dup])
    else:
        log = log.reset_index(drop=True)
        log['event_id'] = [f'EV-{i:07d}' for i in range(1, len(log) + 1)]
    log = log.sort_values('ingested_at').reset_index(drop=True)
    log = log[['event_id', 'order_id', 'activity', 'event_ts', 'ingested_at', 'source', 'resource', 'warehouse', 'carrier', 'channel']]
    return log

def ejecutar_bronze():
    """Guarda cada fuente sintética y su procedencia sin limpieza de negocio."""
    carpeta = Path("data/bronze")
    carpeta.mkdir(parents=True, exist_ok=True)
    instante = datetime.now(timezone.utc)
    fuentes = {
        "pedidos": orders_raw,
        "productos": products,
        "tiendas": stores,
        "clientes": customers,
        "ventas": sales,
        "inventario": inventory,
        "tickets": tickets[["ticket_id", "created_ts", "channel", "text", "true_topic"]],
        "eventos": simular_fulfilment(),
    }
    registro = []
    for nombre, datos in fuentes.items():
        tabla = datos.copy(deep=True)
        tabla["bronze_ingested_at"] = instante
        tabla["bronze_source"] = nombre
        destino = carpeta / f"{nombre}.parquet"
        tabla.to_parquet(destino, index=False)
        registro.append({
            "fuente": nombre,
            "archivo": destino.name,
            "filas": len(tabla),
            "fecha_ingesta_utc": instante.isoformat(),
        })
        print(f"Bronze: {nombre} - {len(tabla)} filas")

    datos_json = generar_pedidos(n=400, semilla=5)
    destino_json = carpeta / "pedidos_json_original.json"
    with destino_json.open("w", encoding="utf-8") as f:
        json.dump(datos_json, f, ensure_ascii=False, indent=2)
    registro.append({
        "fuente": "pedidos_json_original",
        "archivo": destino_json.name,
        "filas": len(datos_json),
        "fecha_ingesta_utc": instante.isoformat(),
    })
    pd.DataFrame(registro).to_csv(carpeta / "manifest.csv", index=False)
    assert (carpeta / "pedidos.parquet").exists()
    assert len(pd.read_parquet(carpeta / "pedidos.parquet")) == 1530
    print("BRONZE FINALIZADA. Manifiesto:", carpeta / "manifest.csv")


if __name__ == "__main__":
    ejecutar_bronze()
