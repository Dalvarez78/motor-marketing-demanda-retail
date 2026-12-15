"""Segmentación de clientes mediante métricas RFM, K-Means y proyección PCA."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ACCIONES_SEGMENTO = {
    "VIPs": "Acceso anticipado a colecciones y servicio exclusivo sin descuentos agresivos (proteger margen).",
    "Leales Estacionales": "Programas de puntos, ventas cruzadas y campañas personalizadas en cambio de temporada.",
    "Cazadores de Ofertas": "Cupones por volumen, packs y promociones puntuales en liquidación de stock.",
    "En Riesgo de Abandono": "Campañas de reactivación con incentivo limitado antes de que abandonen la marca.",
}


class SegmentadorRFM:
    """Calcula RFM por cliente, entrena K-Means (4 grupos) y proyecta en PCA."""

    def __init__(self, n_clusters: int = 4, semilla: int = 42):
        self.n_clusters = n_clusters
        self.semilla = semilla
        self.escalador = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=semilla, n_init=10)
        self.pca = PCA(n_components=3, random_state=semilla)
        self.silhouette = 0.0
        self.varianza_pca = []
        self.mapa_nombres = {}

    def calcular_rfm(
        self,
        transacciones_df: pd.DataFrame,
        clientes_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Agrega transacciones para obtener Recency, Frequency y Monetary por cliente."""
        fecha_ref = pd.to_datetime(transacciones_df["fecha"]).max() + pd.Timedelta(days=1)

        rfm = (
            transacciones_df.groupby("cliente_id")
            .agg(
                ultima_compra=("fecha", "max"),
                frequency=("transaccion_id", "count"),
                monetary=("importe_total", "sum"),
                margen_total=("margen_eur", "sum"),
                unidades_totales=("unidades", "sum"),
                pct_compras_promo=("en_campana", "mean"),
            )
            .reset_index()
        )
        rfm["recency"] = (fecha_ref - pd.to_datetime(rfm["ultima_compra"])).dt.days
        rfm["ticket_medio"] = (rfm["monetary"] / rfm["frequency"]).round(2)
        rfm["monetary"] = rfm["monetary"].round(2)
        rfm["margen_total"] = rfm["margen_total"].round(2)
        rfm["pct_compras_promo"] = rfm["pct_compras_promo"].round(3)

        if clientes_df is not None:
            cols_extra = ["cliente_id", "ciudad", "canal_preferido", "categoria_favorita"]
            disponibles = [c for c in cols_extra if c in clientes_df.columns]
            rfm = rfm.merge(clientes_df[disponibles], on="cliente_id", how="left")

        return rfm.drop(columns=["ultima_compra"])

    def _asignar_nombres_clusters(self, rfm_df: pd.DataFrame) -> dict[int, str]:
        """Asigna un nombre de negocio único a cada cluster según sus medias RFM."""
        resumen = rfm_df.groupby("cluster_id")[["recency", "frequency", "monetary", "pct_compras_promo"]].mean()
        pendientes = list(resumen.index)
        nombres = {}

        # 1. El grupo con mayor gasto y frecuencia corresponde a VIPs
        puntuacion_vip = resumen["monetary"].rank() + resumen["frequency"].rank() - resumen["recency"].rank()
        vip_id = int(puntuacion_vip.idxmax())
        nombres[vip_id] = "VIPs"
        pendientes.remove(vip_id)

        # 2. Entre los restantes, el de mayor recency lleva más tiempo sin comprar (En Riesgo)
        riesgo_id = int(resumen.loc[pendientes, "recency"].idxmax())
        nombres[riesgo_id] = "En Riesgo de Abandono"
        pendientes.remove(riesgo_id)

        # 3. De los dos restantes, el más dependiente de promos o menor gasto es Cazadores de Ofertas
        if len(pendientes) == 2:
            c0, c1 = pendientes[0], pendientes[1]
            if resumen.loc[c0, "pct_compras_promo"] > resumen.loc[c1, "pct_compras_promo"]:
                nombres[c0] = "Cazadores de Ofertas"
                nombres[c1] = "Leales Estacionales"
            else:
                nombres[c1] = "Cazadores de Ofertas"
                nombres[c0] = "Leales Estacionales"
        else:
            for cid in pendientes:
                nombres[cid] = "Leales Estacionales"

        return nombres

    def entrenar_y_segmentar(
        self,
        transacciones_df: pd.DataFrame,
        clientes_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Ejecuta el pipeline completo: RFM -> escalado log+zscore -> K-Means -> PCA."""
        rfm = self.calcular_rfm(transacciones_df, clientes_df)

        # Transformación logarítmica para suavizar colas largas en gasto y frecuencia
        vars_modelo = np.column_stack([
            np.log1p(rfm["recency"].to_numpy()),
            np.log1p(rfm["frequency"].to_numpy()),
            np.log1p(rfm["monetary"].to_numpy()),
        ])
        X_escalada = self.escalador.fit_transform(vars_modelo)

        etiquetas = self.kmeans.fit_predict(X_escalada)
        rfm["cluster_id"] = etiquetas

        # Silhouette sobre una muestra de hasta 3.000 clientes para mantener rapidez
        if len(X_escalada) > 3000:
            rng = np.random.default_rng(self.semilla)
            idx_m = rng.choice(len(X_escalada), size=3000, replace=False)
            self.silhouette = float(silhouette_score(X_escalada[idx_m], etiquetas[idx_m]))
        else:
            self.silhouette = float(silhouette_score(X_escalada, etiquetas))

        self.mapa_nombres = self._asignar_nombres_clusters(rfm)
        rfm["segmento"] = rfm["cluster_id"].map(self.mapa_nombres)

        coords_pca = self.pca.fit_transform(X_escalada)
        self.varianza_pca = [round(float(v) * 100, 1) for v in self.pca.explained_variance_ratio_]
        rfm["pca_1"] = np.round(coords_pca[:, 0], 4)
        rfm["pca_2"] = np.round(coords_pca[:, 1], 4)
        rfm["pca_3"] = np.round(coords_pca[:, 2], 4)

        resumen_segmentos = self.resumir_segmentos(rfm)
        return rfm, resumen_segmentos

    def resumir_segmentos(self, rfm_segmentado: pd.DataFrame) -> pd.DataFrame:
        """Calcula KPIs económicos y accionables por cada segmento RFM."""
        total_clientes = len(rfm_segmentado)
        ingresos_totales = float(rfm_segmentado["monetary"].sum())

        resumen = (
            rfm_segmentado.groupby("segmento")
            .agg(
                clientes=("cliente_id", "count"),
                recency_media=("recency", "mean"),
                frequency_media=("frequency", "mean"),
                gasto_medio_eur=("monetary", "mean"),
                ticket_medio_eur=("ticket_medio", "mean"),
                ingresos_totales_eur=("monetary", "sum"),
                margen_total_eur=("margen_total", "sum"),
                pct_en_promo=("pct_compras_promo", "mean"),
            )
            .reset_index()
        )
        resumen["pct_clientes"] = (resumen["clientes"] / total_clientes * 100).round(1)
        resumen["pct_ingresos"] = (resumen["ingresos_totales_eur"] / max(ingresos_totales, 1.0) * 100).round(1)
        resumen["recency_media"] = resumen["recency_media"].round(1)
        resumen["frequency_media"] = resumen["frequency_media"].round(1)
        resumen["gasto_medio_eur"] = resumen["gasto_medio_eur"].round(2)
        resumen["ticket_medio_eur"] = resumen["ticket_medio_eur"].round(2)
        resumen["ingresos_totales_eur"] = resumen["ingresos_totales_eur"].round(2)
        resumen["margen_total_eur"] = resumen["margen_total_eur"].round(2)
        resumen["pct_en_promo"] = (resumen["pct_en_promo"] * 100).round(1)
        resumen["estrategia_recomendada"] = resumen["segmento"].map(ACCIONES_SEGMENTO)

        return resumen.sort_values("ingresos_totales_eur", ascending=False).reset_index(drop=True)
