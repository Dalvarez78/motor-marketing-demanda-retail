"""Generación de datos sintéticos realistas para retail (clientes, catálogo, ventas y campañas A/B)."""

from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

RUTA_DATOS = Path(__file__).resolve().parent.parent / "data"

CATEGORIAS = ["Moda Mujer", "Moda Hombre", "Calzado", "Accesorios", "Deporte"]

CATALOGO_BASE = {
    "Moda Mujer": [
        ("Abrigo Lana Oversize", 89.99, 41.0),
        ("Vestido Midi Satinado", 49.99, 21.0),
        ("Blazer Estructurado Negro", 59.99, 26.0),
        ("Vaquero Recto Tiro Alto", 39.99, 16.5),
        ("Jersey Punto Cashmere", 64.99, 29.0),
        ("Camisa Popelín Blanca", 29.99, 12.0),
        ("Falda Plisada Midi", 35.99, 14.5),
        ("Sudadera Algodón Orgánico", 32.99, 13.5),
        ("Gabardina Clásica Beige", 79.99, 36.0),
        ("Top Canalé Básico", 17.99, 6.8),
    ],
    "Moda Hombre": [
        ("Cazadora Piel Sintética", 74.99, 34.0),
        ("Camisa Oxford Slim", 34.99, 14.0),
        ("Pantalón Chino Elástico", 39.99, 16.0),
        ("Jersey Cuello Pico Merino", 49.99, 21.5),
        ("Vaquero Selvedge Oscuro", 45.99, 19.0),
        ("Polo Piqué Clásico", 27.99, 10.5),
        ("Parka Impermeable Urbana", 84.99, 39.0),
        ("Camiseta Heavy Cotton", 19.99, 7.5),
        ("Sudadera Capucha Minimal", 37.99, 15.0),
        ("Americana Lino Verano", 69.99, 31.0),
    ],
    "Calzado": [
        ("Zapatillas Running Cloud", 79.99, 35.0),
        ("Botín Piel Chelsea", 89.99, 40.0),
        ("Sneaker Urbana Blanca", 59.99, 25.0),
        ("Mocasín Ante Clásico", 64.99, 28.0),
        ("Sandalia Tiras Piel", 44.99, 18.0),
        ("Bota Alta Tacón Medio", 94.99, 43.0),
        ("Zapatilla Trail Agarre", 84.99, 37.5),
        ("Alpargata Yute Verano", 29.99, 11.5),
        ("Zapato Derby Formal", 74.99, 33.0),
        ("Chancla Piscina Ligera", 19.99, 7.0),
    ],
    "Accesorios": [
        ("Bolso Tote Piel Vegana", 45.99, 18.0),
        ("Mochila Portátil Urbana", 54.99, 22.0),
        ("Gafas de Sol Polarizadas", 34.99, 11.0),
        ("Cinturón Piel Reversible", 24.99, 9.0),
        ("Bufanda Lana Cuadros", 22.99, 8.5),
        ("Cartera Minimalista RFID", 29.99, 10.5),
        ("Gorra Sarga Bordada", 17.99, 6.0),
        ("Reloj Correa Malla Acero", 69.99, 26.0),
        ("Pañuelo Seda Estampado", 25.99, 9.5),
        ("Bandolera Compacta Diaria", 39.99, 15.5),
    ],
    "Deporte": [
        ("Mallas Técnicas Compresión", 39.99, 15.5),
        ("Chaqueta Cortavientos Run", 59.99, 24.5),
        ("Camiseta Transpirable Dry", 24.99, 9.0),
        ("Pantalón Jogger Entreno", 37.99, 14.5),
        ("Sujetador Deportivo Alto", 29.99, 11.0),
        ("Bolsa Gimnasio Impermeable", 34.99, 13.0),
        ("Calcetines Técnicos Pack 3", 14.99, 4.8),
        ("Sudadera Térmica Outdoor", 54.99, 23.0),
        ("Short Running Ligero", 26.99, 9.8),
        ("Forro Polar Senderismo", 44.99, 18.5),
    ],
}


def _crear_catalogo(rng: np.random.Generator) -> pd.DataFrame:
    """Construye los 50 SKUs con precios, márgenes y niveles de stock variados."""
    filas = []
    idx = 1
    for categoria, productos in CATALOGO_BASE.items():
        for nombre, precio, coste in productos:
            demanda_base = float(rng.uniform(2.2, 5.5))
            # Simulamos inventario realista: algunos productos van justos para activar alertas de stock
            dias_cobertura = float(rng.choice([9, 14, 22, 35, 48], p=[0.20, 0.25, 0.25, 0.20, 0.10]))
            stock_actual = int(round(demanda_base * dias_cobertura))
            stock_seguridad = int(round(demanda_base * 10))
            filas.append({
                "sku_id": f"SKU-{idx:03d}",
                "nombre": nombre,
                "categoria": categoria,
                "precio_unitario": precio,
                "coste_unitario": coste,
                "margen_pct": round((precio - coste) / precio, 3),
                "stock_actual": stock_actual,
                "stock_seguridad": stock_seguridad,
                "demanda_base_diaria": round(demanda_base, 2),
            })
            idx += 1
    return pd.DataFrame(filas)


def _crear_clientes(n_clientes: int, rng: np.random.Generator, fake: Faker) -> pd.DataFrame:
    """Genera 10.000 clientes con arquetipos de comportamiento realistas."""
    ciudades = [fake.city() for _ in range(45)]
    nombres = [fake.name() for _ in range(1500)]

    arquetipos = rng.choice(
        ["vip", "leal", "ofertas", "riesgo"],
        size=n_clientes,
        p=[0.15, 0.30, 0.30, 0.25],
    )

    sensibilidad = np.where(
        arquetipos == "ofertas", rng.uniform(0.70, 0.95, n_clientes),
        np.where(
            arquetipos == "leal", rng.uniform(0.45, 0.75, n_clientes),
            np.where(
                arquetipos == "vip", rng.uniform(0.10, 0.35, n_clientes),
                rng.uniform(0.15, 0.45, n_clientes),
            ),
        ),
    )

    return pd.DataFrame({
        "cliente_id": [f"CLI-{i + 1:05d}" for i in range(n_clientes)],
        "nombre": rng.choice(nombres, size=n_clientes),
        "ciudad": rng.choice(ciudades, size=n_clientes),
        "edad": rng.integers(19, 68, size=n_clientes),
        "antiguedad_dias": rng.integers(45, 1100, size=n_clientes),
        "canal_preferido": rng.choice(["Email", "App"], size=n_clientes, p=[0.54, 0.46]),
        "categoria_favorita": rng.choice(CATEGORIAS, size=n_clientes, p=[0.28, 0.22, 0.20, 0.16, 0.14]),
        "arquetipo_real": arquetipos,
        "sensibilidad_descuento": np.round(sensibilidad, 3),
        "tasa_apertura_email": np.round(rng.beta(2.5, 4.0, size=n_clientes), 3),
        "uso_app_mensual": rng.integers(0, 25, size=n_clientes),
    })


def _calendario_estacional(fechas: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Calcula multiplicadores diarios de estacionalidad y días de campaña activa."""
    mes = fechas.month.to_numpy()
    dia_sem = fechas.dayofweek.to_numpy()

    # Picos típicos de retail: rebajas enero/julio, Black Friday (nov) y Navidad (dic)
    estacionalidad = np.ones(len(fechas), dtype=float)
    estacionalidad = np.where(mes == 1, 1.25, estacionalidad)
    estacionalidad = np.where(mes == 7, 1.20, estacionalidad)
    estacionalidad = np.where(mes == 11, 1.42, estacionalidad)
    estacionalidad = np.where(mes == 12, 1.55, estacionalidad)
    estacionalidad = np.where(mes == 2, 0.85, estacionalidad)

    # Más tráfico de viernes a domingo
    fin_semana = np.where(dia_sem >= 4, 1.22, 0.92)

    # Campañas promocionales activas ~24% de los días (sobre todo en periodos clave)
    prob_campana = np.where(np.isin(mes, [1, 7, 11, 12]), 0.45, 0.16)
    campana_activa = (rng.random(len(fechas)) < prob_campana).astype(int)
    descuento_campana = np.where(
        campana_activa == 1,
        rng.choice([10, 15, 20, 25], size=len(fechas), p=[0.30, 0.35, 0.25, 0.10]),
        0,
    )

    return pd.DataFrame({
        "fecha": fechas,
        "factor_estacional": estacionalidad * fin_semana,
        "campana_activa": campana_activa,
        "descuento_medio": descuento_campana,
    })


def _generar_transacciones(
    clientes_df: pd.DataFrame,
    catalogo_df: pd.DataFrame,
    calendario_df: pd.DataFrame,
    n_transacciones: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Genera 50.000 transacciones en 2 años coherentes con el perfil de cada cliente."""
    fecha_max = calendario_df["fecha"].max()
    mapa_dias = calendario_df.set_index("fecha")

    # Garantizamos al menos 1 transacción por cliente para segmentar a los 10.000 completos
    pesos_cliente = np.where(
        clientes_df["arquetipo_real"] == "vip", 4.0,
        np.where(
            clientes_df["arquetipo_real"] == "leal", 1.9,
            np.where(clientes_df["arquetipo_real"] == "ofertas", 1.2, 0.28),
        ),
    )
    pesos_cliente = pesos_cliente / pesos_cliente.sum()
    idx_base = np.arange(len(clientes_df))
    idx_extra = rng.choice(len(clientes_df), size=max(0, n_transacciones - len(clientes_df)), p=pesos_cliente)
    idx_clientes = np.concatenate([idx_base, idx_extra])
    rng.shuffle(idx_clientes)

    arquetipos_tx = clientes_df["arquetipo_real"].to_numpy()[idx_clientes]
    dias_totales = len(calendario_df)

    # Los clientes en riesgo llevan meses sin comprar; los leales compran en temporadas recientes
    offsets = np.empty(n_transacciones, dtype=int)
    es_riesgo = arquetipos_tx == "riesgo"
    es_vip = arquetipos_tx == "vip"
    es_oferta = arquetipos_tx == "ofertas"
    es_leal = arquetipos_tx == "leal"

    offsets[es_riesgo] = rng.integers(200, dias_totales, size=es_riesgo.sum())
    offsets[es_vip] = (rng.integers(0, int(dias_totales * 0.70), size=es_vip.sum()) * rng.uniform(0.10, 0.80, size=es_vip.sum())).astype(int)
    offsets[es_leal] = rng.integers(3, 210, size=es_leal.sum())

    # Los cazadores de ofertas concentran ~85% de sus compras en días con campaña activa
    dias_campana_idx = np.where(calendario_df["campana_activa"].to_numpy() == 1)[0]
    dias_desde_fin_campana = (dias_totales - 1) - dias_campana_idx
    n_ofertas = es_oferta.sum()
    elige_campana = rng.random(n_ofertas) < 0.85
    offsets_oferta = np.where(
        elige_campana,
        rng.choice(dias_desde_fin_campana, size=n_ofertas),
        rng.integers(0, dias_totales, size=n_ofertas),
    )
    offsets[es_oferta] = offsets_oferta

    # Los VIPs y leales compran también fuera de campaña; los cazadores casi solo en promo
    fechas_tx = pd.to_datetime(fecha_max) - pd.to_timedelta(offsets, unit="D")

    # Selección de SKU respetando en ~55% la categoría favorita del cliente
    skus_por_cat = {
        cat: catalogo_df[catalogo_df["categoria"] == cat].index.to_numpy()
        for cat in CATEGORIAS
    }
    cats_fav = clientes_df["categoria_favorita"].to_numpy()[idx_clientes]
    usa_fav = rng.random(n_transacciones) < 0.55
    idx_skus = rng.integers(0, len(catalogo_df), size=n_transacciones)
    for i in range(n_transacciones):
        if usa_fav[i]:
            idx_skus[i] = rng.choice(skus_por_cat[cats_fav[i]])

    unidades = np.where(
        es_vip, rng.choice([1, 2, 3, 4], size=n_transacciones, p=[0.40, 0.35, 0.18, 0.07]),
        rng.choice([1, 2, 3], size=n_transacciones, p=[0.70, 0.23, 0.07]),
    )

    precios = catalogo_df["precio_unitario"].to_numpy()[idx_skus]
    costes = catalogo_df["coste_unitario"].to_numpy()[idx_skus]
    en_campana = mapa_dias.loc[fechas_tx, "campana_activa"].to_numpy()
    descuento_dia = mapa_dias.loc[fechas_tx, "descuento_medio"].to_numpy()

    descuento_pct = np.where(en_campana == 1, descuento_dia, 0)
    importe_total = np.round(unidades * precios * (1.0 - descuento_pct / 100.0), 2)
    margen_eur = np.round(importe_total - (unidades * costes), 2)

    canales_pref = clientes_df["canal_preferido"].to_numpy()[idx_clientes]
    mantiene_canal = rng.random(n_transacciones) < 0.78
    canal_tx = np.where(
        mantiene_canal,
        canales_pref,
        np.where(canales_pref == "Email", "App", "Email"),
    )

    df_tx = pd.DataFrame({
        "transaccion_id": [f"TX-{i + 1:06d}" for i in range(n_transacciones)],
        "fecha": fechas_tx,
        "cliente_id": clientes_df["cliente_id"].to_numpy()[idx_clientes],
        "sku_id": catalogo_df["sku_id"].to_numpy()[idx_skus],
        "categoria": catalogo_df["categoria"].to_numpy()[idx_skus],
        "unidades": unidades,
        "precio_unitario": precios,
        "descuento_pct": descuento_pct,
        "importe_total": importe_total,
        "margen_eur": margen_eur,
        "canal": canal_tx,
        "en_campana": en_campana,
    })
    return df_tx.sort_values("fecha").reset_index(drop=True)


def _generar_experimento_ab(
    clientes_df: pd.DataFrame,
    transacciones_df: pd.DataFrame,
    fecha_corte: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Construye el histórico de campaña A/B (70% tratamiento / 30% control) para medir Uplift."""
    rfm = (
        transacciones_df.groupby("cliente_id")
        .agg(
            ultima_compra=("fecha", "max"),
            frequency=("transaccion_id", "count"),
            monetary=("importe_total", "sum"),
            pct_compras_promo=("en_campana", "mean"),
        )
        .reindex(clientes_df["cliente_id"])
    )
    rfm["recency"] = (fecha_corte - rfm["ultima_compra"]).dt.days.fillna(500).astype(int)
    rfm["frequency"] = rfm["frequency"].fillna(1).astype(int)
    rfm["monetary"] = rfm["monetary"].fillna(35.0).round(2)
    rfm["pct_compras_promo"] = rfm["pct_compras_promo"].fillna(0.25).round(3)

    df = clientes_df.merge(rfm.drop(columns=["ultima_compra"]), on="cliente_id", how="left")

    n = len(df)
    tratamiento = (rng.random(n) < 0.70).astype(int)
    grupo = np.where(tratamiento == 1, "Tratamiento", "Control")
    descuento = np.where(tratamiento == 1, rng.choice([10, 15, 20], size=n, p=[0.35, 0.40, 0.25]), 0)
    canal_envio = df["canal_preferido"].to_numpy()

    # Probabilidad base sin descuento (Control) y efecto causal real de recibir campaña (Uplift)
    arquetipo = df["arquetipo_real"].to_numpy()
    rec_norm = np.clip(df["recency"].to_numpy() / 365.0, 0.0, 1.5)
    freq_norm = np.clip(df["frequency"].to_numpy() / 12.0, 0.0, 1.5)
    sens = df["sensibilidad_descuento"].to_numpy()
    apertura = df["tasa_apertura_email"].to_numpy()

    prob_base = (
        0.08
        + 0.25 * freq_norm
        - 0.10 * rec_norm
        + 0.24 * (arquetipo == "vip")
        + 0.14 * (arquetipo == "leal")
        + 0.05 * apertura
    )
    prob_base = np.clip(prob_base, 0.04, 0.78)

    # Persuadables: cazadores de ofertas + parte de leales sensibles al cupón.
    # Sure Things: VIPs y leales habituales que ya compran al precio completo.
    # Lost Causes: clientes en riesgo muy desconectados.
    efecto_causal = np.where(
        arquetipo == "ofertas",
        0.16 + 0.12 * sens + 0.003 * descuento + 0.04 * apertura,
        np.where(
            arquetipo == "leal",
            np.where(sens > 0.56, 0.11 + 0.08 * sens + 0.002 * descuento, 0.02),
            np.where(
                arquetipo == "vip",
                np.where(sens < 0.22, -0.06, 0.01),
                0.02 + 0.03 * apertura,
            ),
        ),
    )

    prob_final = np.where(tratamiento == 1, prob_base + efecto_causal, prob_base)
    prob_final = np.clip(prob_final, 0.02, 0.92)
    compro = (rng.random(n) < prob_final).astype(int)

    ticket_medio = np.clip(df["monetary"] / np.maximum(df["frequency"], 1), 25.0, 160.0)
    gasto_eur = np.where(
        compro == 1,
        np.round(ticket_medio * rng.uniform(0.85, 1.25, size=n) * (1.0 - descuento / 100.0), 2),
        0.0,
    )
    # Coste del incentivo: envío (0.15 € si hay contacto) + descuento cedido si compra
    coste_contacto = np.where(tratamiento == 1, np.where(canal_envio == "Email", 0.12, 0.18), 0.0)
    coste_descuento = np.where(
        (tratamiento == 1) & (compro == 1),
        np.round(gasto_eur * (descuento / np.maximum(100 - descuento, 1)), 2),
        0.0,
    )

    return pd.DataFrame({
        "cliente_id": df["cliente_id"],
        "grupo": grupo,
        "tratamiento": tratamiento,
        "canal": canal_envio,
        "descuento_ofrecido": descuento,
        "recency": df["recency"],
        "frequency": df["frequency"],
        "monetary": df["monetary"],
        "pct_compras_promo": df["pct_compras_promo"],
        "edad": df["edad"],
        "antiguedad_dias": df["antiguedad_dias"],
        "tasa_apertura_email": df["tasa_apertura_email"],
        "uso_app_mensual": df["uso_app_mensual"],
        "categoria_favorita": df["categoria_favorita"],
        "compro": compro,
        "gasto_campana_eur": gasto_eur,
        "coste_campana_eur": np.round(coste_contacto + coste_descuento, 2),
    })


def _construir_demanda_diaria(
    catalogo_df: pd.DataFrame,
    calendario_df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Genera la serie diaria de unidades vendidas por SKU durante 2 años ligada a las campañas."""
    filas = []
    fechas = calendario_df["fecha"].to_numpy()
    factor_est = calendario_df["factor_estacional"].to_numpy()
    campana = calendario_df["campana_activa"].to_numpy()
    desc = calendario_df["descuento_medio"].to_numpy()

    for _, sku in catalogo_df.iterrows():
        base = float(sku["demanda_base_diaria"])
        # Cada categoría responde con distinta elasticidad a las promociones
        elasticidad = {
            "Moda Mujer": 0.028,
            "Moda Hombre": 0.023,
            "Calzado": 0.025,
            "Accesorios": 0.020,
            "Deporte": 0.024,
        }[sku["categoria"]]

        impulso_promo = 1.0 + campana * (elasticidad * desc)
        lambda_esperada = np.maximum(0.4, base * factor_est * impulso_promo)
        unidades = rng.poisson(lambda_esperada)

        df_sku = pd.DataFrame({
            "fecha": fechas,
            "sku_id": sku["sku_id"],
            "categoria": sku["categoria"],
            "precio_unitario": sku["precio_unitario"],
            "campana_activa": campana,
            "descuento_pct": desc,
            "unidades_vendidas": unidades,
        })
        filas.append(df_sku)

    return pd.concat(filas, ignore_index=True)


def generar_dataset_retail(
    n_clientes: int = 10_000,
    n_transacciones: int = 50_000,
    dias_historial: int = 730,
    semilla: int = 42,
    guardar: bool = True,
) -> dict[str, pd.DataFrame]:
    """Genera todo el ecosistema de datos retail sintéticos y lo guarda en data/."""
    rng = np.random.default_rng(semilla)
    fake = Faker("es_ES")
    Faker.seed(semilla)

    fecha_fin = pd.Timestamp("2026-12-15")
    fechas = pd.date_range(end=fecha_fin, periods=dias_historial, freq="D")

    catalogo_df = _crear_catalogo(rng)
    clientes_df = _crear_clientes(n_clientes, rng, fake)
    calendario_df = _calendario_estacional(fechas, rng)
    transacciones_df = _generar_transacciones(
        clientes_df, catalogo_df, calendario_df, n_transacciones, rng
    )
    campanas_df = _generar_experimento_ab(clientes_df, transacciones_df, fecha_fin, rng)
    demanda_df = _construir_demanda_diaria(catalogo_df, calendario_df, rng)

    # Quitamos columnas de arquetipo oculto para que los modelos aprendan de verdad sin trampas
    clientes_publico = clientes_df.drop(columns=["arquetipo_real", "sensibilidad_descuento"])

    dataset = {
        "catalogo": catalogo_df,
        "clientes": clientes_publico,
        "transacciones": transacciones_df,
        "campanas_ab": campanas_df,
        "demanda_diaria": demanda_df,
    }

    if guardar:
        RUTA_DATOS.mkdir(parents=True, exist_ok=True)
        for nombre, df in dataset.items():
            df.to_pickle(RUTA_DATOS / f"{nombre}.pkl", compression="gzip")

    return dataset


def cargar_datos_retail(forzar_regeneracion: bool = False) -> dict[str, pd.DataFrame]:
    """Carga los datos desde data/*.pkl o los genera si aún no existen."""
    nombres = ["catalogo", "clientes", "transacciones", "campanas_ab", "demanda_diaria"]
    rutas = {nombre: RUTA_DATOS / f"{nombre}.pkl" for nombre in nombres}

    if not forzar_regeneracion and all(r.exists() for r in rutas.values()):
        try:
            return {nombre: pd.read_pickle(ruta, compression="gzip") for nombre, ruta in rutas.items()}
        except Exception:
            return {nombre: pd.read_pickle(ruta) for nombre, ruta in rutas.items()}

    return generar_dataset_retail(guardar=True)
