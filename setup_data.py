"""Script inicial para generar los datos en data/ y verificar los tres modelos."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_generator import generar_dataset_retail
from src.demand_forecast import PredictorDemanda
from src.segmentation import SegmentadorRFM
from src.uplift_model import ModeloUplift


def main():
    print("Retail Analytics Engine - Generando datos y validando modelos...")

    datos = generar_dataset_retail(guardar=True)
    print(
        f"1/4 Datos guardados en data/: {len(datos['clientes'])} clientes, "
        f"{len(datos['transacciones'])} transacciones, {len(datos['catalogo'])} SKUs, "
        f"{len(datos['demanda_diaria'])} registros diarios."
    )

    segmentador = SegmentadorRFM()
    rfm_df, resumen_seg = segmentador.entrenar_y_segmentar(
        datos["transacciones"], datos["clientes"]
    )
    print(f"2/4 Segmentacion RFM lista | Silhouette Score: {segmentador.silhouette:.4f}")
    print(resumen_seg[["segmento", "clientes", "pct_ingresos", "gasto_medio_eur"]].to_string(index=False))

    uplift = ModeloUplift()
    df_uplift, metricas_ab = uplift.entrenar_y_evaluar(datos["campanas_ab"], rfm_df)
    print(
        f"3/4 Modelo Uplift listo | Lift A/B: +{metricas_ab['lift_observado_pp']} pp | "
        f"AUUC/Qini: {metricas_ab['qini_auuc']} | "
        f"Ahorro presupuesto: {metricas_ab['ahorro_presupuesto_eur']:,.2f} EUR"
    )

    demanda = PredictorDemanda()
    metricas_dem = demanda.entrenar_y_evaluar(datos["demanda_diaria"])
    print(
        f"4/4 Demanda LightGBM lista | RMSE: {metricas_dem['rmse_test']} | "
        f"MAE: {metricas_dem['mae_test']} | WAPE: {metricas_dem['wape_pct']}% "
        f"(+{metricas_dem['mejora_vs_baseline_pct']}% vs baseline)"
    )

    print("\nTodo verificado. Ejecuta: streamlit run app.py")


if __name__ == "__main__":
    main()
