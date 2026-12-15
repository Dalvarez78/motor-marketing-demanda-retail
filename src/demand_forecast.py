"""Predicción de demanda diaria por SKU y categoría con LightGBM y variables de campaña."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

FEATURES_DEMANDA = [
    "categoria_cod",
    "precio_unitario",
    "campana_activa",
    "descuento_pct",
    "dia_semana",
    "es_fin_semana",
    "mes",
    "seno_anual",
    "coseno_anual",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "media_movil_7",
    "media_movil_28",
]


class PredictorDemanda:
    """Entrena un modelo LightGBM sobre series diarias para anticipar picos de campaña y stock."""

    def __init__(self, semilla: int = 42):
        self.semilla = semilla
        self.modelo = LGBMRegressor(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=semilla,
            verbose=-1,
        )
        self.mapa_categorias = {}
        self.metricas = {}
        self.importancias = pd.DataFrame()
        self.historico_features = pd.DataFrame()
        self.predicciones_test = pd.DataFrame()
        self.entrenado = False

    def construir_variables_temporales(self, demanda_df: pd.DataFrame) -> pd.DataFrame:
        """Genera lags, medias móviles y señales estacionales sin fuga de datos futuros."""
        df = demanda_df.sort_values(["sku_id", "fecha"]).copy()
        df["fecha"] = pd.to_datetime(df["fecha"])

        if not self.mapa_categorias:
            categorias_ord = sorted(df["categoria"].unique().tolist())
            self.mapa_categorias = {cat: idx for idx, cat in enumerate(categorias_ord)}
        df["categoria_cod"] = df["categoria"].map(self.mapa_categorias).astype(int)

        df["dia_semana"] = df["fecha"].dt.dayofweek
        df["es_fin_semana"] = (df["dia_semana"] >= 4).astype(int)
        df["mes"] = df["fecha"].dt.month
        dia_anio = df["fecha"].dt.dayofyear
        df["seno_anual"] = np.sin(2 * np.pi * dia_anio / 365.25)
        df["coseno_anual"] = np.cos(2 * np.pi * dia_anio / 365.25)

        grupo = df.groupby("sku_id")["unidades_vendidas"]
        df["lag_1"] = grupo.shift(1)
        df["lag_7"] = grupo.shift(7)
        df["lag_14"] = grupo.shift(14)
        df["lag_28"] = grupo.shift(28)

        # Desplazamos 1 día antes de la media móvil para no usar la venta del propio día
        df["media_movil_7"] = grupo.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
        df["media_movil_28"] = grupo.transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean())

        return df.dropna(subset=["lag_28"]).reset_index(drop=True)

    def entrenar_y_evaluar(self, demanda_df: pd.DataFrame, dias_test: int = 60) -> dict:
        """Entrena LightGBM respetando orden temporal y evalúa sobre los últimos 60 días."""
        df_feat = self.construir_variables_temporales(demanda_df)
        self.historico_features = df_feat

        fecha_corte = df_feat["fecha"].max() - pd.Timedelta(days=dias_test)
        df_train = df_feat[df_feat["fecha"] <= fecha_corte]
        df_test = df_feat[df_feat["fecha"] > fecha_corte].copy()

        self.modelo.fit(df_train[FEATURES_DEMANDA], df_train["unidades_vendidas"])

        preds_test = np.clip(self.modelo.predict(df_test[FEATURES_DEMANDA]), 0.0, None)
        y_real = df_test["unidades_vendidas"].to_numpy(dtype=float)

        rmse_lgb = float(root_mean_squared_error(y_real, preds_test))
        mae_lgb = float(mean_absolute_error(y_real, preds_test))
        wape_lgb = float(np.sum(np.abs(y_real - preds_test)) / max(np.sum(y_real), 1.0) * 100)

        # Comparamos contra una referencia sencilla (media móvil de últimos 7 días)
        preds_baseline = df_test["media_movil_7"].to_numpy(dtype=float)
        rmse_base = float(root_mean_squared_error(y_real, preds_baseline))
        mejora_pct = (rmse_base - rmse_lgb) / max(rmse_base, 1e-6) * 100

        df_test["unidades_predichas"] = np.round(preds_test, 2)
        self.predicciones_test = df_test

        self.importancias = pd.DataFrame({
            "variable": FEATURES_DEMANDA,
            "importancia": self.modelo.feature_importances_,
        }).sort_values("importancia", ascending=False).reset_index(drop=True)

        # Reentrenamos con el 100% del historial para predecir las campañas futuras con los datos más recientes
        self.modelo.fit(df_feat[FEATURES_DEMANDA], df_feat["unidades_vendidas"])
        self.entrenado = True

        self.metricas = {
            "rmse_test": round(rmse_lgb, 3),
            "mae_test": round(mae_lgb, 3),
            "wape_pct": round(wape_lgb, 2),
            "rmse_baseline": round(rmse_base, 3),
            "mejora_vs_baseline_pct": round(mejora_pct, 1),
        }
        return self.metricas

    def predecir_demanda_campana(
        self,
        catalogo_df: pd.DataFrame,
        categoria: str,
        descuento_pct: int,
        duracion_dias: int = 7,
        factor_canal: float = 1.0,
    ) -> dict:
        """Predice unidades base vs campaña para una categoría y revisa roturas de stock por SKU."""
        if not self.entrenado:
            raise RuntimeError("El modelo de demanda no está entrenado.")

        skus_cat = catalogo_df[catalogo_df["categoria"] == categoria].copy()
        fecha_inicio = self.historico_features["fecha"].max() + pd.Timedelta(days=1)

        # Tomamos los últimos registros reales de cada SKU como punto de partida para los lags
        ultimos_por_sku = (
            self.historico_features[self.historico_features["categoria"] == categoria]
            .sort_values("fecha")
            .groupby("sku_id")
            .tail(28)
        )

        resumen_skus = []
        for _, sku in skus_cat.iterrows():
            sid = sku["sku_id"]
            hist_sku = ultimos_por_sku[ultimos_por_sku["sku_id"] == sid]["unidades_vendidas"].to_numpy(dtype=float)
            if len(hist_sku) < 28:
                hist_sku = np.pad(hist_sku, (28 - len(hist_sku), 0), constant_values=sku["demanda_base_diaria"])

            # Simulamos día a día dos trayectorias paralelas: sin promoción y con promoción activa
            serie_base = list(hist_sku)
            serie_promo = list(hist_sku)
            tot_base = 0.0
            tot_promo = 0.0

            for d in range(duracion_dias):
                fecha_d = fecha_inicio + pd.Timedelta(days=d)
                dia_sem = fecha_d.dayofweek
                es_fin = int(dia_sem >= 4)
                mes = fecha_d.month
                dia_anio = fecha_d.dayofyear
                seno = np.sin(2 * np.pi * dia_anio / 365.25)
                coseno = np.cos(2 * np.pi * dia_anio / 365.25)

                fila_base = pd.DataFrame([{
                    "categoria_cod": self.mapa_categorias[categoria],
                    "precio_unitario": float(sku["precio_unitario"]),
                    "campana_activa": 0,
                    "descuento_pct": 0,
                    "dia_semana": dia_sem,
                    "es_fin_semana": es_fin,
                    "mes": mes,
                    "seno_anual": seno,
                    "coseno_anual": coseno,
                    "lag_1": serie_base[-1],
                    "lag_7": serie_base[-7],
                    "lag_14": serie_base[-14],
                    "lag_28": serie_base[-28],
                    "media_movil_7": float(np.mean(serie_base[-7:])),
                    "media_movil_28": float(np.mean(serie_base[-28:])),
                }])
                pred_b = max(0.0, float(self.modelo.predict(fila_base)[0]))
                serie_base.append(pred_b)
                tot_base += pred_b

                fila_promo = fila_base.copy()
                fila_promo["campana_activa"] = 1
                fila_promo["descuento_pct"] = int(descuento_pct)
                fila_promo["lag_1"] = serie_promo[-1]
                fila_promo["lag_7"] = serie_promo[-7]
                fila_promo["lag_14"] = serie_promo[-14]
                fila_promo["lag_28"] = serie_promo[-28]
                fila_promo["media_movil_7"] = float(np.mean(serie_promo[-7:]))
                fila_promo["media_movil_28"] = float(np.mean(serie_promo[-28:]))

                pred_p = max(0.0, float(self.modelo.predict(fila_promo)[0]))
                # Ajuste ligero por efectividad del canal elegido (App suele convertir algo más inmediato)
                pred_p = pred_b + (pred_p - pred_b) * factor_canal
                serie_promo.append(pred_p)
                tot_promo += pred_p

            unidades_base_sku = int(round(tot_base))
            unidades_promo_sku = int(round(max(tot_promo, tot_base)))
            unidades_extra_sku = max(0, unidades_promo_sku - unidades_base_sku)
            stock_disp = int(sku["stock_actual"])
            stock_seg = int(sku["stock_seguridad"])
            necesario_con_margen = unidades_promo_sku + int(round(stock_seg * 0.4))
            reposicion = max(0, necesario_con_margen - stock_disp)

            resumen_skus.append({
                "sku_id": sid,
                "producto": sku["nombre"],
                "precio_eur": float(sku["precio_unitario"]),
                "stock_actual": stock_disp,
                "demanda_base": unidades_base_sku,
                "demanda_con_campana": unidades_promo_sku,
                "unidades_extra": unidades_extra_sku,
                "unidades_a_pedir": reposicion,
                "estado_stock": "Rotura prevista" if reposicion > 0 else "Cubierto",
            })

        df_skus = pd.DataFrame(resumen_skus).sort_values("unidades_a_pedir", ascending=False).reset_index(drop=True)

        return {
            "detalle_skus": df_skus,
            "unidades_base_total": int(df_skus["demanda_base"].sum()),
            "unidades_campana_total": int(df_skus["demanda_con_campana"].sum()),
            "unidades_extra_total": int(df_skus["unidades_extra"].sum()),
            "stock_actual_total": int(df_skus["stock_actual"].sum()),
            "unidades_a_pedir_total": int(df_skus["unidades_a_pedir"].sum()),
            "skus_en_riesgo": int((df_skus["unidades_a_pedir"] > 0).sum()),
        }
