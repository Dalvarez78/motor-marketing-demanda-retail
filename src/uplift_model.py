"""Modelado de Uplift (Two-Model Approach) para medir el impacto incremental real de campañas A/B."""

import math
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

VARIABLES_BASE = [
    "recency",
    "frequency",
    "monetary",
    "pct_compras_promo",
    "edad",
    "antiguedad_dias",
    "tasa_apertura_email",
    "uso_app_mensual",
]


def _pvalor_ab(ex_t: int, n_t: int, ex_c: int, n_c: int) -> float:
    """Test Z de dos proporciones para validar si el lift del test A/B es significativo."""
    p_t = ex_t / max(n_t, 1)
    p_c = ex_c / max(n_c, 1)
    p_pool = (ex_t + ex_c) / max(n_t + n_c, 1)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / max(n_t, 1) + 1.0 / max(n_c, 1)), 1e-12))
    z = abs(p_t - p_c) / se
    # Área bajo dos colas de la normal estándar
    return float(math.erfc(z / math.sqrt(2.0)))


class ModeloUplift:
    """Estima el Incremental Lift por cliente entrenando un clasificador para tratamiento y otro para control."""

    def __init__(self, semilla: int = 42):
        self.semilla = semilla
        self.modelo_tratamiento = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.06, max_iter=120, random_state=semilla
        )
        self.modelo_control = HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.06, max_iter=120, random_state=semilla
        )
        self.metricas_ab = {}
        self.curva_qini = pd.DataFrame()
        self.qini_auuc = 0.0
        self.entrenado = False

    def _preparar_features_tratamiento(
        self,
        df: pd.DataFrame,
        descuento_override: float | None = None,
        canal_override: str | None = None,
    ) -> pd.DataFrame:
        X = df[VARIABLES_BASE].copy()
        X["descuento_ofrecido"] = (
            float(descuento_override) if descuento_override is not None else df["descuento_ofrecido"].astype(float)
        )
        canal_serie = canal_override if canal_override is not None else df["canal"]
        X["es_app"] = (canal_serie == "App").astype(float) if not isinstance(canal_serie, str) else float(canal_serie == "App")
        return X

    def _preparar_features_control(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[VARIABLES_BASE].copy()

    @staticmethod
    def clasificar_cuadrante_uplift(prob_control: np.ndarray, uplift: np.ndarray) -> np.ndarray:
        """Divide a los clientes en los 4 cuadrantes clásicos de Uplift Modeling."""
        return np.where(
            uplift >= 0.08,
            "Persuadables",
            np.where(
                uplift < -0.02,
                "Sleeping Dogs",
                np.where(prob_control >= 0.35, "Sure Things", "Lost Causes"),
            ),
        )

    def entrenar_y_evaluar(
        self,
        campanas_df: pd.DataFrame,
        rfm_df: pd.DataFrame | None = None,
    ) -> tuple[pd.DataFrame, dict]:
        """Entrena ambos modelos con split 80/20 estratificado y calcula métricas A/B, Qini y ahorro en €."""
        df = campanas_df.copy()
        if rfm_df is not None and "segmento" in rfm_df.columns:
            df = df.merge(rfm_df[["cliente_id", "segmento"]], on="cliente_id", how="left")
        if "segmento" not in df.columns:
            df["segmento"] = "General"

        estratos = df["tratamiento"].astype(str) + "_" + df["compro"].astype(str)
        df_train, df_test = train_test_split(
            df, test_size=0.20, random_state=self.semilla, stratify=estratos
        )

        # Entrenamiento separado: grupo tratamiento vs grupo control
        tr_train = df_train[df_train["tratamiento"] == 1]
        ct_train = df_train[df_train["tratamiento"] == 0]

        self.modelo_tratamiento.fit(self._preparar_features_tratamiento(tr_train), tr_train["compro"])
        self.modelo_control.fit(self._preparar_features_control(ct_train), ct_train["compro"])
        self.entrenado = True

        # Predicciones sobre el conjunto de test no visto para validar Qini/Uplift
        p_tr_test = self.modelo_tratamiento.predict_proba(
            self._preparar_features_tratamiento(df_test, descuento_override=15.0)
        )[:, 1]
        p_ct_test = self.modelo_control.predict_proba(self._preparar_features_control(df_test))[:, 1]
        uplift_test = p_tr_test - p_ct_test

        self.curva_qini, self.qini_auuc = self._calcular_curva_qini(df_test, uplift_test)

        # Puntuación sobre toda la base para el análisis ejecutivo y simulador
        p_tr_all = self.modelo_tratamiento.predict_proba(
            self._preparar_features_tratamiento(df, descuento_override=15.0)
        )[:, 1]
        p_ct_all = self.modelo_control.predict_proba(self._preparar_features_control(df))[:, 1]
        uplift_all = p_tr_all - p_ct_all

        df["prob_con_campana"] = np.round(p_tr_all, 4)
        df["prob_sin_campana"] = np.round(p_ct_all, 4)
        df["uplift_estimado"] = np.round(uplift_all, 4)
        df["cuadrante_uplift"] = self.clasificar_cuadrante_uplift(p_ct_all, uplift_all)

        # Estadísticas reales del experimento A/B
        grupo_t = df[df["tratamiento"] == 1]
        grupo_c = df[df["tratamiento"] == 0]
        tasa_t = float(grupo_t["compro"].mean())
        tasa_c = float(grupo_c["compro"].mean())
        p_valor = _pvalor_ab(int(grupo_t["compro"].sum()), len(grupo_t), int(grupo_c["compro"].sum()), len(grupo_c))

        # Simulación financiera: campaña masiva (todos) vs campaña inteligente (solo Persuadables)
        ticket_ref = float(df.loc[df["compro"] == 1, "gasto_campana_eur"].mean())
        margen_bruto_pct = 0.54
        descuento_pct = 0.15
        coste_envio = 0.15

        # Escenario 1: enviar cupón del 15% a los 10.000 clientes
        descuento_cedido_masivo = float(
            np.sum(p_tr_all * (ticket_ref / (1.0 - descuento_pct)) * descuento_pct)
        )
        coste_envio_masivo = len(df) * coste_envio
        coste_total_masivo = descuento_cedido_masivo + coste_envio_masivo
        beneficio_incremental_masivo = float(
            np.sum(uplift_all * ticket_ref * margen_bruto_pct) - coste_total_masivo
        )

        # Escenario 2: impactar solo a Persuadables (evita regalar descuentos a Sure Things y gastar en Lost Causes)
        es_persuadable = df["cuadrante_uplift"].to_numpy() == "Persuadables"
        n_pers = int(es_persuadable.sum())
        descuento_cedido_smart = float(
            np.sum(p_tr_all[es_persuadable] * (ticket_ref / (1.0 - descuento_pct)) * descuento_pct)
        )
        coste_envio_smart = n_pers * coste_envio
        coste_total_smart = descuento_cedido_smart + coste_envio_smart
        beneficio_incremental_smart = float(
            np.sum(uplift_all[es_persuadable] * ticket_ref * margen_bruto_pct) - coste_total_smart
        )

        ahorro_presupuesto = coste_total_masivo - coste_total_smart
        mejora_roi_eur = beneficio_incremental_smart - beneficio_incremental_masivo

        self.metricas_ab = {
            "tasa_conversion_tratamiento": round(tasa_t * 100, 2),
            "tasa_conversion_control": round(tasa_c * 100, 2),
            "lift_observado_pp": round((tasa_t - tasa_c) * 100, 2),
            "p_valor": p_valor,
            "qini_auuc": round(self.qini_auuc, 4),
            "n_persuadables": n_pers,
            "n_sure_things": int((df["cuadrante_uplift"] == "Sure Things").sum()),
            "n_lost_causes": int((df["cuadrante_uplift"] == "Lost Causes").sum()),
            "n_sleeping_dogs": int((df["cuadrante_uplift"] == "Sleeping Dogs").sum()),
            "coste_masivo_eur": round(coste_total_masivo, 2),
            "coste_inteligente_eur": round(coste_total_smart, 2),
            "ahorro_presupuesto_eur": round(ahorro_presupuesto, 2),
            "mejora_beneficio_neto_eur": round(mejora_roi_eur, 2),
            "ticket_medio_ref_eur": round(ticket_ref, 2),
        }

        return df, self.metricas_ab

    def _calcular_curva_qini(self, df_test: pd.DataFrame, uplift_pred: np.ndarray):
        """Calcula el lift incremental acumulado por decil en test (curva Qini vs azar)."""
        temp = pd.DataFrame({
            "uplift_pred": uplift_pred,
            "tratamiento": df_test["tratamiento"].to_numpy(),
            "compro": df_test["compro"].to_numpy(),
        }).sort_values("uplift_pred", ascending=False).reset_index(drop=True)

        n_total = len(temp)
        tr_total = max(int(temp["tratamiento"].sum()), 1)
        ct_total = max(int((1 - temp["tratamiento"]).sum()), 1)

        # Lift global de la población en test (referencia aleatoria)
        lift_global = (
            temp.loc[temp["tratamiento"] == 1, "compro"].sum()
            - temp.loc[temp["tratamiento"] == 0, "compro"].sum() * (tr_total / ct_total)
        )

        puntos = [{"pct_poblacion": 0, "ganancia_modelo": 0.0, "ganancia_aleatoria": 0.0}]
        for pct in range(10, 101, 10):
            corte = max(1, int(n_total * pct / 100))
            sub = temp.iloc[:corte]
            n_tr = int(sub["tratamiento"].sum())
            n_ct = int((1 - sub["tratamiento"]).sum())
            y_tr = float(sub.loc[sub["tratamiento"] == 1, "compro"].sum())
            y_ct = float(sub.loc[sub["tratamiento"] == 0, "compro"].sum())
            ganancia_inc = y_tr - y_ct * (n_tr / max(n_ct, 1)) if n_ct > 0 else y_tr
            puntos.append({
                "pct_poblacion": pct,
                "ganancia_modelo": round(ganancia_inc, 1),
                "ganancia_aleatoria": round(lift_global * (pct / 100.0), 1),
            })

        curva = pd.DataFrame(puntos)
        # Área normalizada sobre la línea aleatoria como indicador resumen
        trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        area_modelo = trapz_fn(curva["ganancia_modelo"], curva["pct_poblacion"] / 100.0)
        area_azar = trapz_fn(curva["ganancia_aleatoria"], curva["pct_poblacion"] / 100.0)
        auuc = (area_modelo - area_azar) / max(abs(lift_global), 1.0)
        return curva, float(auuc)

    def simular_campana_segmento(
        self,
        df_scored: pd.DataFrame,
        segmento: str,
        descuento_pct: int,
        canal: str,
        solo_persuadables: bool = True,
    ) -> dict:
        """Simula en tiempo real el resultado de una campaña sobre un segmento RFM concreto."""
        if not self.entrenado:
            raise RuntimeError("El modelo Uplift no está entrenado.")

        sub = df_scored[df_scored["segmento"] == segmento].copy()
        if sub.empty:
            sub = df_scored.copy()

        if solo_persuadables:
            sub_objetivo = sub[sub["uplift_estimado"] > 0.04].copy()
            if sub_objetivo.empty:
                sub_objetivo = sub.copy()
        else:
            sub_objetivo = sub.copy()

        p_tr = self.modelo_tratamiento.predict_proba(
            self._preparar_features_tratamiento(sub_objetivo, descuento_override=descuento_pct, canal_override=canal)
        )[:, 1]
        p_ct = self.modelo_control.predict_proba(self._preparar_features_control(sub_objetivo))[:, 1]
        uplift = p_tr - p_ct

        n_contactados = len(sub_objetivo)
        compras_base = float(np.sum(p_ct))
        compras_con_campana = float(np.sum(p_tr))
        compras_incrementales = float(np.sum(uplift))
        uplift_medio_pp = float(np.mean(uplift) * 100)

        return {
            "clientes_totales_segmento": len(sub),
            "clientes_impactados": n_contactados,
            "clientes_filtrados": len(sub) - n_contactados,
            "tasa_base_pct": round(float(np.mean(p_ct) * 100), 2),
            "tasa_campana_pct": round(float(np.mean(p_tr) * 100), 2),
            "uplift_medio_pp": round(uplift_medio_pp, 2),
            "compras_base": round(compras_base, 1),
            "compras_campana": round(compras_con_campana, 1),
            "compras_incrementales": round(compras_incrementales, 1),
        }
