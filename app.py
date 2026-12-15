"""Aplicación interactiva en Streamlit para segmentación RFM, Uplift y demanda."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_generator import CATEGORIAS, cargar_datos_retail
from src.demand_forecast import PredictorDemanda
from src.segmentation import SegmentadorRFM
from src.uplift_model import ModeloUplift

st.set_page_config(
    page_title="Motor de Marketing, Segmentación y Demanda | Retail",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORES_SEGMENTO = {
    "VIPs": "#00C49A",
    "Leales Estacionales": "#3B82F6",
    "Cazadores de Ofertas": "#F59E0B",
    "En Riesgo de Abandono": "#EF4444",
}

COLORES_UPLIFT = {
    "Persuadables": "#00C49A",
    "Sure Things": "#3B82F6",
    "Lost Causes": "#6B7280",
    "Sleeping Dogs": "#EF4444",
}

ESTILOS_CSS = """
<style>
    .stApp {
        background-color: #0E1117;
        color: #F0F6FC;
    }
    section[data-testid="stSidebar"] {
        background-color: #161B22;
        border-right: 1px solid #262C36;
    }
    .alerta-rotura {
        background-color: rgba(239, 68, 68, 0.14);
        border: 1px solid #EF4444;
        border-left: 5px solid #EF4444;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0 1.2rem 0;
    }
    .alerta-ajustado {
        background-color: rgba(245, 158, 11, 0.14);
        border: 1px solid #F59E0B;
        border-left: 5px solid #F59E0B;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0 1.2rem 0;
    }
    .alerta-ok {
        background-color: rgba(0, 196, 154, 0.14);
        border: 1px solid #00C49A;
        border-left: 5px solid #00C49A;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0 1.2rem 0;
    }
    .tarjeta-info {
        background-color: #161B22;
        border: 1px solid #2A313D;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.8rem;
    }
</style>
"""


@st.cache_resource(show_spinner=False)
def cargar_y_entrenar_pipeline():
    """Carga el dataset retail y entrena los tres modelos de negocio una sola vez."""
    datos = cargar_datos_retail()

    segmentador = SegmentadorRFM()
    rfm_df, resumen_seg = segmentador.entrenar_y_segmentar(
        datos["transacciones"], datos["clientes"]
    )

    modelo_uplift = ModeloUplift()
    df_uplift, metricas_ab = modelo_uplift.entrenar_y_evaluar(
        datos["campanas_ab"], rfm_df
    )

    predictor_demanda = PredictorDemanda()
    metricas_demanda = predictor_demanda.entrenar_y_evaluar(datos["demanda_diaria"])

    return {
        "datos": datos,
        "segmentador": segmentador,
        "rfm_df": rfm_df,
        "resumen_seg": resumen_seg,
        "modelo_uplift": modelo_uplift,
        "df_uplift": df_uplift,
        "metricas_ab": metricas_ab,
        "predictor_demanda": predictor_demanda,
        "metricas_demanda": metricas_demanda,
    }


def _formatear_eur(valor: float) -> str:
    """Formato europeo sencillo con separador de miles y símbolo euro."""
    return f"{valor:,.2f} €".replace(",", "X").replace(".", ",").replace("X", ".")


def _render_tab_segmentacion(res: dict):
    segmentador = res["segmentador"]
    rfm_df = res["rfm_df"]
    resumen_seg = res["resumen_seg"]
    var_pca = segmentador.varianza_pca

    st.subheader("Segmentación de clientes con RFM + K-Means")
    st.markdown(
        "Agrupo a los clientes según cuándo compraron por última vez (**Recency**), "
        "cuántas veces lo hacen (**Frequency**) y cuánto gastan (**Monetary**). "
        "Así adapto las promociones en lugar de mandar el mismo descuento a todo el mundo."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Silhouette Score (4 clusters)", f"{segmentador.silhouette:.3f}")
    vip_row = resumen_seg[resumen_seg["segmento"] == "VIPs"]
    riesgo_row = resumen_seg[resumen_seg["segmento"] == "En Riesgo de Abandono"]
    if not vip_row.empty:
        c2.metric(
            "Peso de VIPs en ingresos",
            f"{vip_row['pct_ingresos'].iloc[0]}%",
            delta=f"{vip_row['pct_clientes'].iloc[0]}% de clientes",
            delta_color="off",
        )
        c3.metric("Gasto medio VIP", _formatear_eur(float(vip_row["gasto_medio_eur"].iloc[0])))
    if not riesgo_row.empty:
        c4.metric(
            "Clientes en riesgo",
            f"{int(riesgo_row['clientes'].iloc[0]):,}".replace(",", "."),
            delta=f"Recency media: {riesgo_row['recency_media'].iloc[0]} días",
            delta_color="off",
        )

    col_izq, col_der = st.columns([3, 2])

    with col_izq:
        vista = st.radio(
            "Proyección PCA de los clusters",
            ["Vista 2D", "Vista 3D"],
            horizontal=True,
        )
        # Muestra estratificada para mantener el gráfico ágil en el navegador
        muestra_pca = rfm_df.sample(n=min(2200, len(rfm_df)), random_state=42)

        if vista == "Vista 2D":
            fig_pca = px.scatter(
                muestra_pca,
                x="pca_1",
                y="pca_2",
                color="segmento",
                color_discrete_map=COLORES_SEGMENTO,
                hover_data={"cliente_id": True, "recency": True, "frequency": True, "monetary": ":.2f", "pca_1": False, "pca_2": False},
                labels={
                    "pca_1": f"Componente Principal 1 ({var_pca[0]}% var.)",
                    "pca_2": f"Componente Principal 2 ({var_pca[1]}% var.)",
                    "segmento": "Segmento",
                },
                title="Mapa de clientes en espacio PCA (2D)",
                opacity=0.72,
            )
        else:
            fig_pca = px.scatter_3d(
                muestra_pca,
                x="pca_1",
                y="pca_2",
                z="pca_3",
                color="segmento",
                color_discrete_map=COLORES_SEGMENTO,
                hover_data={"cliente_id": True, "recency": True, "frequency": True, "monetary": ":.2f"},
                labels={
                    "pca_1": f"PC1 ({var_pca[0]}%)",
                    "pca_2": f"PC2 ({var_pca[1]}%)",
                    "pca_3": f"PC3 ({var_pca[2]}%)",
                    "segmento": "Segmento",
                },
                title="Mapa de clientes en espacio PCA (3D)",
                opacity=0.70,
            )
            fig_pca.update_traces(marker=dict(size=3.5))

        fig_pca.update_layout(
            plot_bgcolor="#161B22",
            paper_bgcolor="#161B22",
            font=dict(color="#E6EDF3"),
            height=430,
            margin=dict(t=45, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_pca, width="stretch")

    with col_der:
        fig_pareto = go.Figure()
        fig_pareto.add_trace(go.Bar(
            name="% de clientes",
            x=resumen_seg["segmento"],
            y=resumen_seg["pct_clientes"],
            marker_color="#3B82F6",
        ))
        fig_pareto.add_trace(go.Bar(
            name="% de ingresos (€)",
            x=resumen_seg["segmento"],
            y=resumen_seg["pct_ingresos"],
            marker_color="#00C49A",
        ))
        fig_pareto.update_layout(
            barmode="group",
            title="Peso en clientes vs. peso en facturación (€)",
            plot_bgcolor="#161B22",
            paper_bgcolor="#161B22",
            font=dict(color="#E6EDF3"),
            yaxis_title="Porcentaje (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=430,
            margin=dict(t=60, b=40, l=40, r=20),
        )
        st.plotly_chart(fig_pareto, width="stretch")

    # Distribución del gasto monetario por segmento
    fig_box = px.box(
        rfm_df.sample(n=min(3500, len(rfm_df)), random_state=42),
        x="segmento",
        y="monetary",
        color="segmento",
        color_discrete_map=COLORES_SEGMENTO,
        labels={"segmento": "Segmento", "monetary": "Gasto total acumulado (€)"},
        title="Distribución del gasto acumulado (€) por segmento",
    )
    fig_box.update_layout(
        showlegend=False,
        plot_bgcolor="#161B22",
        paper_bgcolor="#161B22",
        font=dict(color="#E6EDF3"),
        height=320,
        margin=dict(t=45, b=20, l=40, r=20),
    )
    st.plotly_chart(fig_box, width="stretch")

    st.markdown("**Perfilado accionable por segmento**")
    tabla_seg = resumen_seg[[
        "segmento", "clientes", "pct_clientes", "recency_media",
        "frequency_media", "gasto_medio_eur", "pct_ingresos",
        "pct_en_promo", "estrategia_recomendada",
    ]].rename(columns={
        "segmento": "Segmento",
        "clientes": "Clientes",
        "pct_clientes": "% Clientes",
        "recency_media": "Recency (días)",
        "frequency_media": "Compras medias",
        "gasto_medio_eur": "Gasto medio (€)",
        "pct_ingresos": "% Ingresos",
        "pct_en_promo": "% Compras en promo",
        "estrategia_recomendada": "Acción comercial recomendada",
    })
    st.dataframe(tabla_seg, width="stretch", hide_index=True)


def _render_tab_uplift(res: dict):
    modelo_uplift = res["modelo_uplift"]
    df_uplift = res["df_uplift"]
    m = res["metricas_ab"]

    st.subheader("Efectividad real de campañas: A/B Testing y Uplift Modeling")
    st.markdown(
        "Un modelo tradicional solo predice quién comprará. Con el enfoque **Two-Model (T-Learner)** "
        "separo a quien compra *gracias al descuento* (**Persuadables**) de quien ya iba a comprar "
        "al precio completo (**Sure Things**), evitando quemar margen innecesariamente."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Conversión Tratamiento vs Control",
        f"{m['tasa_conversion_tratamiento']}% vs {m['tasa_conversion_control']}%",
        delta=f"+{m['lift_observado_pp']} pp lift A/B (p < 0.001)" if m["p_valor"] < 0.001 else f"+{m['lift_observado_pp']} pp",
    )
    k2.metric("Ganancia Qini / AUUC (Test 20%)", f"{m['qini_auuc']:.3f}")
    k3.metric("Ahorro de presupuesto en campaña", _formatear_eur(m["ahorro_presupuesto_eur"]))
    k4.metric("Mejora neta en ROI (€)", f"+{_formatear_eur(m['mejora_beneficio_neto_eur'])}")

    col1, col2 = st.columns([3, 2])

    with col1:
        muestra_up = df_uplift.sample(n=min(2500, len(df_uplift)), random_state=42)
        fig_matriz = px.scatter(
            muestra_up,
            x="prob_sin_campana",
            y="uplift_estimado",
            color="cuadrante_uplift",
            color_discrete_map=COLORES_UPLIFT,
            hover_data={"cliente_id": True, "segmento": True, "monetary": ":.2f"},
            labels={
                "prob_sin_campana": "Probabilidad orgánica de compra (Grupo Control)",
                "uplift_estimado": "Incremental Lift estimado (Tratamiento − Control)",
                "cuadrante_uplift": "Cuadrante Uplift",
            },
            title="Matriz de decisión causal: a quién enviar descuento y a quién no",
            opacity=0.75,
        )
        fig_matriz.add_hline(y=0.08, line_dash="dash", line_color="#00C49A", annotation_text="Umbral Persuadables (+8 pp)")
        fig_matriz.add_hline(y=-0.02, line_dash="dot", line_color="#EF4444", annotation_text="Riesgo saturación")
        fig_matriz.add_vline(x=0.35, line_dash="dash", line_color="#3B82F6")
        fig_matriz.update_layout(
            plot_bgcolor="#161B22",
            paper_bgcolor="#161B22",
            font=dict(color="#E6EDF3"),
            height=420,
            margin=dict(t=45, b=30, l=30, r=20),
        )
        st.plotly_chart(fig_matriz, width="stretch")

    with col2:
        curva = modelo_uplift.curva_qini
        fig_qini = go.Figure()
        fig_qini.add_trace(go.Scatter(
            x=curva["pct_poblacion"],
            y=curva["ganancia_modelo"],
            mode="lines+markers",
            name="Modelo Uplift (Two-Model)",
            line=dict(color="#00C49A", width=3),
        ))
        fig_qini.add_trace(go.Scatter(
            x=curva["pct_poblacion"],
            y=curva["ganancia_aleatoria"],
            mode="lines",
            name="Envío aleatorio (sin filtro)",
            line=dict(color="#6B7280", dash="dash"),
        ))
        fig_qini.update_layout(
            title="Curva Qini acumulada (conjunto de test 20%)",
            xaxis_title="% de clientes impactados (ordenados por Uplift)",
            yaxis_title="Compras incrementales netas",
            plot_bgcolor="#161B22",
            paper_bgcolor="#161B22",
            font=dict(color="#E6EDF3"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=420,
            margin=dict(t=60, b=40, l=40, r=20),
        )
        st.plotly_chart(fig_qini, width="stretch")

    # Comparativa económica masiva vs inteligente + distribución por cuadrante
    col_a, col_b = st.columns(2)
    with col_a:
        fig_comp = go.Figure(data=[
            go.Bar(
                name="Coste total (envío + descuentos cedidos)",
                x=["Campaña masiva (100%)", "Campaña filtrada (Persuadables)"],
                y=[m["coste_masivo_eur"], m["coste_inteligente_eur"]],
                marker_color=["#EF4444", "#00C49A"],
                text=[_formatear_eur(m["coste_masivo_eur"]), _formatear_eur(m["coste_inteligente_eur"])],
                textposition="auto",
            )
        ])
        fig_comp.update_layout(
            title="Impacto presupuestario: filtrar Sure Things y Lost Causes",
            yaxis_title="Coste promocional (€)",
            plot_bgcolor="#161B22",
            paper_bgcolor="#161B22",
            font=dict(color="#E6EDF3"),
            height=330,
            margin=dict(t=50, b=30, l=40, r=20),
        )
        st.plotly_chart(fig_comp, width="stretch")

    with col_b:
        resumen_cuadrantes = (
            df_uplift.groupby("cuadrante_uplift")
            .agg(
                clientes=("cliente_id", "count"),
                conv_control=("prob_sin_campana", "mean"),
                uplift_medio=("uplift_estimado", "mean"),
            )
            .reset_index()
        )
        resumen_cuadrantes["conv_control"] = (resumen_cuadrantes["conv_control"] * 100).round(1)
        resumen_cuadrantes["uplift_medio"] = (resumen_cuadrantes["uplift_medio"] * 100).round(1)
        resumen_cuadrantes["Decision"] = resumen_cuadrantes["cuadrante_uplift"].map({
            "Persuadables": "✅ Enviar campaña (alto retorno)",
            "Sure Things": "🛑 Excluir (compran sin descuento)",
            "Lost Causes": "🛑 Excluir (no convierten)",
            "Sleeping Dogs": "⚠️ No molestar (efecto negativo)",
        })
        st.markdown("**Resumen de los 4 cuadrantes de Uplift**")
        st.dataframe(
            resumen_cuadrantes.rename(columns={
                "cuadrante_uplift": "Cuadrante",
                "clientes": "Clientes",
                "conv_control": "Conv. base (%)",
                "uplift_medio": "Uplift medio (pp)",
                "Decision": "Decisión de negocio",
            }),
            width="stretch",
            hide_index=True,
        )


def _render_tab_simulador(res: dict):
    datos = res["datos"]
    catalogo_df = datos["catalogo"]
    df_uplift = res["df_uplift"]
    modelo_uplift = res["modelo_uplift"]
    predictor_demanda = res["predictor_demanda"]
    metricas_dem = res["metricas_demanda"]

    st.subheader("Simulador de Campañas, Beneficio Neto y Stock de Almacén")
    st.markdown(
        "Conecta en vivo el motor de **Uplift** con el predictor de demanda **LightGBM** para validar "
        "si una promoción es rentable en euros y si el almacén soporta el pico de pedidos."
    )

    with st.container():
        c1, c2, c3, c4 = st.columns(4)
        segmento = c1.selectbox(
            "Segmento RFM objetivo",
            ["Leales Estacionales", "Cazadores de Ofertas", "En Riesgo de Abandono", "VIPs"],
        )
        categoria = c2.selectbox("Categoría de producto", CATEGORIAS)
        descuento = c3.slider("Descuento de la campaña (%)", min_value=5, max_value=30, value=15, step=5)
        canal = c4.radio("Canal de envío", ["Email", "App"], horizontal=True)

        solo_persuadables = st.checkbox(
            "Aplicar filtro inteligente Uplift (excluir Sure Things y Lost Causes)",
            value=True,
            help="Desmarca esta casilla para ver cuánto margen se pierde al enviar descuentos a clientes que iban a comprar sin promoción.",
        )

    # 1. Cálculo de impacto de marketing (Uplift Modeling)
    sim_mkt = modelo_uplift.simular_campana_segmento(
        df_uplift,
        segmento=segmento,
        descuento_pct=descuento,
        canal=canal,
        solo_persuadables=solo_persuadables,
    )

    cat_info = catalogo_df[catalogo_df["categoria"] == categoria]
    precio_medio_cat = float(cat_info["precio_unitario"].mean())
    margen_medio_cat = float(cat_info["margen_pct"].mean())
    coste_por_contacto = 0.12 if canal == "Email" else 0.18

    # Beneficio neto incremental real:
    # + margen bruto de compras incrementales (Uplift)
    # - descuento cedido a quienes compran con cupón (el peso real del descuento sobre compras base + incrementales)
    # - coste de envío del canal
    unidades_por_compra = 1.45
    ticket_cat = precio_medio_cat * unidades_por_compra
    margen_bruto_inc = sim_mkt["compras_incrementales"] * ticket_cat * margen_medio_cat
    descuento_cedido_en_base = sim_mkt["compras_base"] * ticket_cat * (descuento / 100.0)
    descuento_cedido_en_inc = sim_mkt["compras_incrementales"] * ticket_cat * (descuento / 100.0)
    coste_envios = sim_mkt["clientes_impactados"] * coste_por_contacto

    beneficio_neto_eur = margen_bruto_inc - descuento_cedido_en_base - descuento_cedido_en_inc - coste_envios

    # 2. Cálculo de impacto en demanda y stock (LightGBM sobre 7 días de campaña)
    factor_canal = 1.12 if canal == "App" else 1.0
    sim_stock = predictor_demanda.predecir_demanda_campana(
        catalogo_df=catalogo_df,
        categoria=categoria,
        descuento_pct=descuento,
        duracion_dias=7,
        factor_canal=factor_canal,
    )

    # Sumamos la demanda extra estimada por la campaña dirigida al segmento
    unidades_extra_uplift = int(round(max(0.0, sim_mkt["compras_incrementales"]) * 0.35 * unidades_por_compra))
    unidades_extra_totales = sim_stock["unidades_extra_total"] + unidades_extra_uplift
    demanda_total_semana = sim_stock["unidades_base_total"] + unidades_extra_totales

    # KPIs principales del simulador
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Clientes impactados",
        f"{sim_mkt['clientes_impactados']:,}".replace(",", "."),
        delta=f"{sim_mkt['clientes_filtrados']:,} filtrados".replace(",", ".") if solo_persuadables else "Sin filtro Uplift",
        delta_color="off",
    )
    m2.metric(
        "Conversión incremental",
        f"{sim_mkt['tasa_campana_pct']}%",
        delta=f"{sim_mkt['uplift_medio_pp']:+.2f} pp vs sin campaña",
    )
    m3.metric(
        "Beneficio neto estimado",
        _formatear_eur(beneficio_neto_eur),
        delta="Rentable" if beneficio_neto_eur > 0 else "Destruye margen",
        delta_color="normal" if beneficio_neto_eur > 0 else "inverse",
    )
    m4.metric(
        "Unidades extra previstas (7 días)",
        f"+{unidades_extra_totales:,} uds".replace(",", "."),
        delta=f"Total semana: {demanda_total_semana:,} uds".replace(",", "."),
        delta_color="off",
    )

    # Alerta visual de stock y rotura
    detalle_skus = sim_stock["detalle_skus"].copy()
    # Repartimos proporcionalmente las unidades extra del segmento entre los SKUs de la categoría
    if unidades_extra_uplift > 0 and len(detalle_skus) > 0:
        reparto_extra = int(np.ceil(unidades_extra_uplift / len(detalle_skus)))
        detalle_skus["demanda_con_campana"] = detalle_skus["demanda_con_campana"] + reparto_extra
        detalle_skus["unidades_extra"] = detalle_skus["unidades_extra"] + reparto_extra
        detalle_skus["unidades_a_pedir"] = np.maximum(
            0, detalle_skus["demanda_con_campana"] + 15 - detalle_skus["stock_actual"]
        )
        detalle_skus["estado_stock"] = np.where(
            detalle_skus["unidades_a_pedir"] > 0, "Rotura prevista", "Cubierto"
        )

    total_pedir = int(detalle_skus["unidades_a_pedir"].sum())
    n_riesgo = int((detalle_skus["unidades_a_pedir"] > 0).sum())

    if n_riesgo > 0:
        st.markdown(
            f"""
            <div class="alerta-rotura">
                <strong>🔴 Alerta de rotura de stock en {categoria}:</strong>
                con esta campaña hay <strong>{n_riesgo} de {len(detalle_skus)} productos</strong> que superarán su inventario actual en 7 días.
                Es necesario solicitar <strong>{total_pedir:,} unidades al almacén central</strong> antes de lanzar la promoción.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif sim_stock["stock_actual_total"] < demanda_total_semana * 1.25:
        st.markdown(
            f"""
            <div class="alerta-ajustado">
                <strong>🟡 Stock ajustado en {categoria}:</strong>
                el inventario cubre los {demanda_total_semana:,} pedidos previstos para los próximos 7 días,
                pero conviene revisar reposición si la campaña se alarga más de una semana.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="alerta-ok">
                <strong>🟢 Stock cubierto en {categoria}:</strong>
                hay {sim_stock['stock_actual_total']:,} unidades disponibles frente a {demanda_total_semana:,} previstas.
                No hace falta pedir reposición extra al almacén para lanzar la campaña.
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_g, col_t = st.columns([3, 2])
    with col_g:
        fig_stock = go.Figure()
        fig_stock.add_trace(go.Bar(
            name="Stock actual",
            x=detalle_skus["producto"],
            y=detalle_skus["stock_actual"],
            marker_color="#3B82F6",
        ))
        fig_stock.add_trace(go.Bar(
            name="Demanda prevista (7 días con campaña)",
            x=detalle_skus["producto"],
            y=detalle_skus["demanda_con_campana"],
            marker_color="#F59E0B",
        ))
        fig_stock.update_layout(
            barmode="group",
            title=f"Inventario disponible vs. demanda LightGBM ({categoria})",
            yaxis_title="Unidades",
            plot_bgcolor="#161B22",
            paper_bgcolor="#161B22",
            font=dict(color="#E6EDF3"),
            xaxis=dict(tickangle=-25),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=390,
            margin=dict(t=55, b=95, l=40, r=20),
        )
        st.plotly_chart(fig_stock, width="stretch")

    with col_t:
        st.markdown("**Detalle de reposición por SKU**")
        st.dataframe(
            detalle_skus[[
                "producto", "stock_actual", "demanda_con_campana", "unidades_a_pedir", "estado_stock"
            ]].rename(columns={
                "producto": "Producto",
                "stock_actual": "Stock",
                "demanda_con_campana": "Demanda 7d",
                "unidades_a_pedir": "Pedir al almacén",
                "estado_stock": "Estado",
            }),
            width="stretch",
            hide_index=True,
            height=355,
        )

    with st.expander("📐 Métricas técnicas del modelo de demanda (LightGBM)", expanded=False):
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("RMSE Test (últimos 60 días)", f"{metricas_dem['rmse_test']} uds/día")
        d2.metric("MAE Test", f"{metricas_dem['mae_test']} uds/día")
        d3.metric("Error WAPE", f"{metricas_dem['wape_pct']}%")
        d4.metric("Mejora vs. media móvil 7d", f"+{metricas_dem['mejora_vs_baseline_pct']}%")


def main():
    st.markdown(ESTILOS_CSS, unsafe_allow_html=True)

    with st.spinner("Cargando datos y entrenando los modelos de segmentación, uplift y demanda..."):
        res = cargar_y_entrenar_pipeline()

    datos = res["datos"]
    metricas_ab = res["metricas_ab"]
    metricas_dem = res["metricas_demanda"]

    with st.sidebar:
        st.markdown("## 📊 Retail Analytics")
        st.caption("Marketing Science & Supply Chain")
        st.divider()
        st.markdown(
            f"""
            <div class="tarjeta-info">
                <strong>Datos del proyecto</strong><br>
                • {len(datos['clientes']):,} clientes activos<br>
                • {len(datos['transacciones']):,} transacciones (2 años)<br>
                • {len(datos['catalogo'])} SKUs en 5 categorías<br>
                • Experimento A/B con grupo control
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            "**Flujo conectado:**\n"
            "1. **RFM + K-Means** detecta los 4 segmentos de valor.\n"
            "2. **Two-Model Uplift** filtra a quién merece la pena enviar cupón.\n"
            "3. **LightGBM** estima picos de demanda para evitar roturas de stock."
        )
        st.divider()
        st.caption("Desarrollado por **David Álvarez** · Estudiante de Ciencia de Datos")

    st.title("Motor Inteligente de Marketing, Segmentación y Demanda")
    st.markdown(
        "Plataforma unificada que conecta la **segmentación de clientes (RFM)**, "
        "la **optimización causal de presupuesto en campañas (Uplift Modeling)** y la "
        "**previsión de stock en almacén (LightGBM)** para evitar perder margen y evitar roturas de inventario."
    )

    top1, top2, top3, top4 = st.columns(4)
    top1.metric("Clientes segmentados", f"{len(datos['clientes']):,}".replace(",", "."))
    top2.metric("Calidad clustering (Silhouette)", f"{res['segmentador'].silhouette:.3f}")
    top3.metric("Ahorro por filtro Uplift", _formatear_eur(metricas_ab["ahorro_presupuesto_eur"]))
    top4.metric(
        "Precisión demanda LightGBM",
        f"WAPE {metricas_dem['wape_pct']}%",
        delta=f"+{metricas_dem['mejora_vs_baseline_pct']}% vs baseline",
    )

    tab1, tab2, tab3 = st.tabs([
        "👥 1. Segmentación RFM",
        "🎯 2. Efectividad de Campañas (Uplift & ROI)",
        "🚀 3. Simulador de Campañas y Stock",
    ])

    with tab1:
        _render_tab_segmentacion(res)
    with tab2:
        _render_tab_uplift(res)
    with tab3:
        _render_tab_simulador(res)


if __name__ == "__main__":
    main()
