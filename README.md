# Predicción de Fuga de Clientes (Churn) – Telco · ACA 1

**CUN · Especialización en IA · Aprendizaje Automático** · Docente: Hamilton Rivera Flor · Autor: Nicolás Guerra

Modelado comparativo de 3 algoritmos (Regresión Logística, XGBoost y Red Neuronal MLP) para predecir la fuga de clientes de una operadora de telecomunicaciones, con despliegue en Streamlit.

**🔗 App en vivo:** https://churn-telco-nicolasguerra.streamlit.app

## Estructura
```
ACA1_Churn_Telco_NicolasGuerra.ipynb   Notebook ejecutado (EDA → preprocesamiento → 3 modelos → evaluación → exportación)
data/Telco-Customer-Churn.csv          Dataset original (IBM / Kaggle)
data/crm/*.csv                         Las 4 fuentes CRM reconstruidas (demografia, servicios, cuenta, estado)
app/app.py                             App Streamlit
app/features.py                        Ingeniería de características (compartida entre notebook y app)
app/models/*.joblib                    Pipelines entrenados + metadata.json con métricas
app/clientes_ejemplo.csv               200 clientes de prueba para el scoring por lotes
app/requirements.txt                   Dependencias
figuras/                               Gráficas del notebook y capturas de la app
poster/                                Póster en PDF y su fuente HTML
```

## Resultados (test, 1.409 clientes)
| Modelo | ROC-AUC | PR-AUC | F1 | Recall | Precisión |
|---|---|---|---|---|---|
| Regresión Logística | 0,845 | 0,653 | 0,632 | 0,754 | 0,543 |
| XGBoost | **0,847** | **0,666** | **0,641** | 0,743 | **0,564** |
| Red Neuronal (MLP 128-64-32) | 0,846 | 0,660 | 0,639 | **0,778** | 0,542 |

## Cómo ejecutar
```bash
pip install -r app/requirements.txt jupyter seaborn matplotlib
jupyter notebook ACA1_Churn_Telco_NicolasGuerra.ipynb   # reentrena y vuelve a exportar los modelos
cd app && streamlit run app.py
```

## Publicar la app gratis (Streamlit Community Cloud)
1. Sube esta carpeta a un repositorio público de GitHub.
2. Entra a share.streamlit.io → *Create app* → elige el repositorio y pon como archivo principal `app/app.py`.
3. Copia la URL `*.streamlit.app` en el póster (sección 10).

Dataset: IBM Sample Data Sets (2018). *Telco Customer Churn*. Kaggle. https://www.kaggle.com/datasets/blastchar/telco-customer-churn
