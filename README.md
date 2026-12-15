# 📊 Motor Inteligente de Marketing, Segmentación y Demanda (Retail)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard%20Interactivo-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/Scikit--Learn-RFM%20%26%20Uplift-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Previsi%C3%B3n%20Demanda-2EA44F)](https://lightgbm.readthedocs.io/)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-green.svg)](LICENSE)

> **¿Qué he creado en este proyecto?** He construido una plataforma integral de **Retail Analytics** en Python y Streamlit que conecta tres decisiones críticas de negocio en un mismo flujo: **a quién segmentar (RFM + K-Means)**, **a quién merece la pena enviar un descuento (Uplift Modeling sobre A/B Testing)** y **cuánto stock necesita el almacén para no romper inventario (LightGBM)**.

---

## 🎯 El problema de negocio que resuelvo

En muchas empresas de moda y gran consumo, los equipos de **Marketing** y **Supply Chain** trabajan por separado, y eso cuesta mucho dinero por dos lados:

1. **Quemar margen con descuentos innecesarios:** si lanzas un cupón del 15% a toda la base de clientes, acabas regalando margen a clientes VIP que iban a comprar igualmente al precio completo (*Sure Things*).
2. **Roturas de stock en campaña:** si marketing lanza una promoción con éxito pero almacén no ha previsto el pico de demanda, los productos más buscados se agotan a mitad de campaña y se pierden ventas.

Para atacar ambos problemas a la vez, he conectado los modelos de punta a punta dentro de un dashboard interactivo pensado para negocio.

---

## 🏗️ Arquitectura conectada del flujo

```mermaid
flowchart LR
    A[10.000 clientes y 50.000 compras - 2 años] --> B[1. Segmentación RFM + K-Means + PCA]
    A --> C[2. Experimento A/B y Uplift Two-Model]
    A --> D[3. Series diarias 50 SKUs + LightGBM]
    B --> E[Simulador de Campaña y Beneficio Neto en €]
    C --> E
    D --> F[Previsión de unidades extra y alerta de Stock]
    E --> F
```

| Módulo | Archivo | Qué he implementado |
|---|---|---|
| **Generador Retail** | `src/data_generator.py` | He simulado un entorno retail realista de 2 años (`10.000` clientes con `Faker`, `50.000` transacciones, `50` SKUs en 5 categorías, calendario estacional y experimento A/B con grupo control). |
| **Segmentación RFM** | `src/segmentation.py` | He calculado *Recency*, *Frequency* y *Monetary*, he suavizado sesgos con `log1p` + `StandardScaler`, he entrenado **K-Means (4 clusters)** y he proyectado los grupos en **PCA 2D/3D**. |
| **Uplift Modeling** | `src/uplift_model.py` | He entrenado un enfoque **Two-Model (T-Learner)** con dos `HistGradientBoostingClassifier` (Tratamiento vs Control) validado con split 80/20 estratificado y curva Qini. |
| **Demanda con LightGBM** | `src/demand_forecast.py` | He creado variables temporales sin fuga de datos (*lags* 1/7/14/28, medias móviles desplazadas, estacionalidad cíclica y calendario de promos) entrenando **LightGBM** con validación temporal. |
| **Dashboard y Simulador** | `app.py` | He desarrollado la app en **Streamlit** con 3 pestañas ejecutivas y un simulador en vivo que calcula **Beneficio Neto (€)** y **unidades a pedir al almacén**. |

---

## 💰 Resultados e impacto económico

Todas las cifras salen directamente de ejecutar `setup_data.py` y evaluar sobre conjuntos de prueba retenidos:

### 1. Segmentación RFM (10.000 clientes · Silhouette Score: `0.3583`)
| Segmento | Clientes | % Ingresos | Gasto medio | Recency media | Decisión de negocio |
|---|---:|---:|---:|---:|---|
| **VIPs** | 2.152 | **52,9%** | **860,43 €** | 15,4 días | Proteger margen con acceso anticipado sin descuentos agresivos. |
| **Leales Estacionales** | 3.402 | 30,0% | 308,92 € | 38,8 días | Venta cruzada y campañas personalizadas de temporada. |
| **Cazadores de Ofertas** | 2.446 | 13,5% | 193,42 € | 255,8 días | Packs y cupones puntuales (58% de sus compras son en promo). |
| **En Riesgo de Abandono** | 2.000 | 3,6% | 63,75 € | 422,4 días | Reactivación controlada con incentivo limitado. |

> **Lectura directa:** el **21,5%** de los clientes (*VIPs*) genera más de la mitad de la facturación (**52,9%**). Tratar igual a un VIP que a un *Cazador de Ofertas* destruye rentabilidad.

### 2. Uplift Modeling y Ahorro de Presupuesto (`AUUC / Qini: 0.2805`)
- **Validación del test A/B:** la tasa de conversión sube del **25,32%** (Control) al **38,76%** (Tratamiento), un **+13,44 pp** de *lift* estadísticamente significativo ($p < 0.001$).
- **Ahorro real al filtrar *Sure Things* y *Lost Causes*:**
  - Enviar un descuento del 15% de forma masiva a los 10.000 clientes cuesta **45.543,64 €** entre envíos y margen cedido.
  - Impactar únicamente a los **6.120 *Persuadables*** (excluyendo 1.094 *Sure Things*, 1.543 *Lost Causes* y 1.243 *Sleeping Dogs*) reduce el coste a **31.481,79 €**.
  - **Resultado económico:** **14.061,85 € de ahorro directo** en presupuesto promocional y **+14.972,06 € de mejora neta en beneficio** frente a una campaña masiva.

### 3. Previsión de Demanda con LightGBM (Validación temporal últimos 60 días)
- **RMSE Test:** `2.485` unidades/día por SKU · **MAE Test:** `1.944` unidades/día · **WAPE:** `32.02%`.
- **Mejora frente a la referencia (media móvil 7 días):** **+15,0%** menos de error en un histórico de 36.500 registros diarios.
- **Conexión con almacén:** en el simulador de la Pestaña 3, si una campaña en *Moda Mujer* al 15% genera demanda por encima del stock actual + colchón de seguridad, el sistema lanza una alerta roja con las unidades exactas a reponer por SKU.

---

## 📁 Estructura del proyecto

```text
retail-marketing-demand-engine/
│
├── .streamlit/
│   └── config.toml               # Tema oscuro de la app
├── data/                         # Datasets generados comprimidos (~1,7 MB en total)
│   ├── catalogo.pkl
│   ├── clientes.pkl
│   ├── transacciones.pkl
│   ├── campanas_ab.pkl
│   └── demanda_diaria.pkl
├── src/
│   ├── __init__.py
│   ├── data_generator.py         # Generador retail realista con Faker y calendario estacional
│   ├── segmentation.py           # RFM, K-Means y proyección PCA 2D/3D
│   ├── uplift_model.py           # Two-Model Approach, matriz de Uplift y curva Qini
│   └── demand_forecast.py        # LightGBM temporal y simulador de rotura de stock
├── app.py                        # Dashboard Streamlit con 3 pestañas y simulador en vivo
├── setup_data.py                 # Script opcional para regenerar datos y revisar métricas
├── requirements.txt              # Dependencias ligeras para Streamlit Community Cloud
├── LICENSE                       # Licencia MIT
└── README.md
```

---

## 🚀 Cómo ejecutarlo en local

```powershell
# 1. Clona el repositorio
git clone https://github.com/Dalvarez78/retail-marketing-demand-engine.git
cd retail-marketing-demand-engine

# 2. Crea el entorno virtual e instala dependencias
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # En Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 3. Arranca el dashboard
streamlit run app.py
```

*(Los datos en `data/` ocupan solo ~1,7 MB comprimidos en gzip, así que la app arranca directamente en pocos segundos. Si quieres regenerarlos desde cero, ejecuta `python setup_data.py`).*

---

## 🌐 Listo para Streamlit Community Cloud

He dejado el repositorio optimizado para el plan gratuito de [share.streamlit.io](https://share.streamlit.io/) (límite de 1 GB de RAM):
- Dependencias ligeras (`scikit-learn`, `lightgbm`, `plotly`, `faker`, `pandas`) sin librerías pesadas ni compilaciones lentas.
- Datos pregenerados en `data/` y entrenamiento cacheado con `@st.cache_resource` en ~2 segundos al iniciar el contenedor, evitando problemas de incompatibilidad de pickles entre sistemas operativos.
- Archivo principal a indicar en el despliegue: `app.py`.
