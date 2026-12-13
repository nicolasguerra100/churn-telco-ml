"""App Streamlit – Predicción de fuga de clientes (Churn) Telco · CUN · Nicolás Guerra"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)  # para que joblib encuentre el módulo features.py

st.set_page_config(page_title="Churn Telco · Simulador ML", page_icon="📉", layout="wide")

COLORES = {"Regresión Logística": "#2E86AB", "XGBoost": "#F18F01", "Red Neuronal (MLP)": "#A23B72"}
ARCHIVOS = {"Regresión Logística": "logreg", "XGBoost": "xgboost", "Red Neuronal (MLP)": "mlp"}


@st.cache_resource
def cargar_modelos():
    import features  # noqa: F401
    modelos = {n: joblib.load(os.path.join(BASE, "models", f"{a}.joblib")) for n, a in ARCHIVOS.items()}
    with open(os.path.join(BASE, "models", "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return modelos, meta


modelos, meta = cargar_modelos()
umbrales = meta["umbrales"]


def predecir(df_raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({n: m.predict_proba(df_raw)[:, 1] for n, m in modelos.items()}, index=df_raw.index)


def nivel(p, u):
    if p >= max(u, 0.6):
        return "🔴 Alto"
    if p >= u * 0.7:
        return "🟠 Medio"
    return "🟢 Bajo"


# ---------------- Encabezado ----------------
st.title("📉 Simulador de Fuga de Clientes – Telecomunicaciones")
st.caption("Especialización en IA · CUN · Aprendizaje Automático · Nicolás Guerra | "
           "Regresión Logística vs XGBoost vs Red Neuronal (MLP)")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Simular cliente", "📂 Scoring por lotes",
                                  "📊 Comparativa de modelos", "💰 Impacto en negocio"])

# ---------------- Sidebar: ficha del cliente ----------------
with st.sidebar:
    st.header("🧾 Ficha del cliente")
    st.subheader("Demografía")
    gender = st.selectbox("Género", ["Female", "Male"])
    senior = st.toggle("Adulto mayor", False)
    partner = st.toggle("Tiene pareja", False)
    dependents = st.toggle("Tiene dependientes", False)
    st.subheader("Cuenta")
    tenure = st.slider("Antigüedad (meses)", 0, 72, 4)
    contract = st.selectbox("Contrato", ["Month-to-month", "One year", "Two year"])
    paperless = st.toggle("Facturación electrónica", True)
    payment = st.selectbox("Medio de pago", ["Electronic check", "Mailed check",
                                             "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.slider("Cargo mensual (USD)", 18.0, 120.0, 85.0, 0.5)
    total = st.number_input("Cargo total acumulado (USD)", 0.0, 9000.0, float(round(monthly * tenure, 2)))
    st.subheader("Servicios")
    phone = st.toggle("Telefonía", True)
    multiple = st.selectbox("Múltiples líneas", ["No", "Yes"] if phone else ["No phone service"])
    internet = st.selectbox("Internet", ["Fiber optic", "DSL", "No"])
    opts = ["No", "Yes"] if internet != "No" else ["No internet service"]
    sec = st.selectbox("Seguridad en línea", opts)
    backup = st.selectbox("Backup en línea", opts)
    prot = st.selectbox("Protección de dispositivo", opts)
    tech = st.selectbox("Soporte técnico", opts)
    tv = st.selectbox("Streaming TV", opts)
    movies = st.selectbox("Streaming películas", opts)

yn = lambda b: "Yes" if b else "No"
cliente = pd.DataFrame([{
    "gender": gender, "SeniorCitizen": int(senior), "Partner": yn(partner), "Dependents": yn(dependents),
    "tenure": tenure, "PhoneService": yn(phone), "MultipleLines": multiple, "InternetService": internet,
    "OnlineSecurity": sec, "OnlineBackup": backup, "DeviceProtection": prot, "TechSupport": tech,
    "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": yn(paperless),
    "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total}])

# ---------------- Tab 1: simulación individual ----------------
with tab1:
    probs = predecir(cliente).iloc[0]
    cols = st.columns(3)
    for c, (nombre, p) in zip(cols, probs.items()):
        with c:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%"},
                title={"text": nombre, "font": {"size": 16}},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORES[nombre]},
                       "steps": [{"range": [0, 30], "color": "#e8f5e9"}, {"range": [30, 60], "color": "#fff3e0"},
                                 {"range": [60, 100], "color": "#ffebee"}],
                       "threshold": {"line": {"color": "black", "width": 3}, "value": umbrales[nombre] * 100}}))
            fig.update_layout(height=230, margin=dict(t=50, b=10, l=40, r=40))
            st.plotly_chart(fig, width="stretch")
            st.markdown(f"**Riesgo:** {nivel(p, umbrales[nombre])} · umbral {umbrales[nombre]:.0%}")

    consenso = probs.mean()
    votos = sum(probs[n] >= umbrales[n] for n in probs.index)
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Probabilidad promedio (ensamble)", f"{consenso:.1%}")
    c2.metric("Modelos que predicen fuga", f"{votos} de 3")
    c3.metric("Valor anual en riesgo", f"USD {monthly * 12 * consenso:,.0f}")

    st.subheader("🎯 Acciones de retención sugeridas")
    acciones = []
    if contract == "Month-to-month":
        acciones.append("Ofrecer migración a **contrato anual** con descuento o beneficio (el contrato es el factor de mayor riesgo).")
    if tenure <= 6:
        acciones.append("Cliente nuevo: activar **onboarding** y llamada de bienvenida en los primeros 90 días.")
    if internet == "Fiber optic" and tech != "Yes":
        acciones.append("Fibra sin soporte técnico: incluir **soporte o seguridad** sin costo por 3 meses.")
    if payment == "Electronic check":
        acciones.append("Incentivar el **pago automático** (tarjeta o débito) con un bono en la factura.")
    if monthly > 80:
        acciones.append("Cargo alto: revisar **ajuste de plan** o paquete con mejor relación valor/precio.")
    if not acciones:
        acciones.append("Perfil estable: mantener la relación con comunicación de valor y programas de fidelización.")
    for a in acciones:
        st.markdown(f"- {a}")

    st.subheader("🧪 Análisis *what-if*: ¿qué pasa si cambia el contrato?")
    escen = pd.concat([cliente.assign(Contract=c) for c in ["Month-to-month", "One year", "Two year"]],
                      ignore_index=True)
    pe = predecir(escen)
    pe.index = ["Mes a mes", "1 año", "2 años"]
    fig = px.bar(pe.reset_index().melt(id_vars="index", var_name="Modelo", value_name="Prob"),
                 x="index", y="Prob", color="Modelo", barmode="group", color_discrete_map=COLORES,
                 labels={"index": "Tipo de contrato", "Prob": "Probabilidad de fuga"})
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(height=330)
    st.plotly_chart(fig, width="stretch")

# ---------------- Tab 2: scoring por lotes ----------------
with tab2:
    st.write("Sube un CSV con el mismo formato del dataset Telco (sin la columna `Churn`) para priorizar "
             "la base de clientes. Si no subes nada, se usa una muestra de 200 clientes de prueba.")
    archivo = st.file_uploader("CSV de clientes", type="csv")
    base = pd.read_csv(archivo) if archivo else pd.read_csv(os.path.join(BASE, "clientes_ejemplo.csv"))
    modelo_sel = st.selectbox("Modelo para priorizar", list(modelos), index=1)
    try:
        p = predecir(base.drop(columns=["Churn"], errors="ignore"))
        out = base[["customerID"]].copy() if "customerID" in base else pd.DataFrame(index=base.index)
        out["Contrato"] = base["Contract"]
        out["Cargo mensual"] = base["MonthlyCharges"]
        for n in modelos:
            out[n] = p[n].round(3)
        out["Riesgo"] = [nivel(v, umbrales[modelo_sel]) for v in p[modelo_sel]]
        out = out.sort_values(modelo_sel, ascending=False)
        c1, c2, c3 = st.columns(3)
        alto = (p[modelo_sel] >= umbrales[modelo_sel])
        c1.metric("Clientes analizados", len(out))
        c2.metric("Clientes a contactar", int(alto.sum()))
        c3.metric("Ingreso mensual en riesgo", f"USD {base.loc[alto, 'MonthlyCharges'].sum():,.0f}")
        st.dataframe(out, width="stretch", height=380)
        st.download_button("⬇️ Descargar priorización", out.to_csv(index=False).encode("utf-8"),
                           "priorizacion_churn.csv", "text/csv")
        fig = px.histogram(p.melt(var_name="Modelo", value_name="Prob"), x="Prob", color="Modelo",
                           barmode="overlay", nbins=30, color_discrete_map=COLORES, opacity=0.6,
                           title="Distribución de probabilidades por modelo")
        st.plotly_chart(fig, width="stretch")
    except Exception as e:
        st.error(f"El archivo no tiene el formato esperado: {e}")

# ---------------- Tab 3: comparativa ----------------
with tab3:
    st.subheader("Métricas en el conjunto de prueba (1.409 clientes, 20 % estratificado)")
    test = pd.DataFrame(meta["test"]).set_index("Modelo")
    st.dataframe(test.style.format("{:.3f}").highlight_max(axis=0, color="#cdeccd",
                 subset=["ROC-AUC", "PR-AUC", "F1", "Recall", "Precisión", "Accuracy"]), width="stretch")
    m = test[["ROC-AUC", "PR-AUC", "F1", "Recall", "Precisión"]].reset_index().melt(id_vars="Modelo")
    fig = px.bar(m, x="variable", y="value", color="Modelo", barmode="group", color_discrete_map=COLORES,
                 labels={"variable": "Métrica", "value": "Valor"}, range_y=[0, 1], text_auto=".3f")
    st.plotly_chart(fig, width="stretch")
    st.subheader("Validación cruzada estratificada (5 folds, media ± desviación)")
    st.dataframe(pd.DataFrame(meta["cv"]).set_index("Modelo"), width="stretch")
    with st.expander("⚙️ Hiperparámetros óptimos (RandomizedSearchCV)"):
        st.json(meta["mejores_parametros"])
    figs = os.path.join(BASE, "..", "figuras")
    if os.path.exists(os.path.join(figs, "06_comparativa.png")):
        st.image(os.path.join(figs, "06_comparativa.png"), caption="Curvas ROC y Precisión-Recall")
    st.info("**Lectura:** los tres modelos están prácticamente empatados en ROC-AUC (≈0,85). XGBoost lidera en "
            "PR-AUC, F1 y precisión; la red neuronal en recall; la regresión logística es la más interpretable.")

# ---------------- Tab 4: negocio ----------------
with tab4:
    st.subheader("Simulador de campaña de retención")
    c1, c2, c3 = st.columns(3)
    costo = c1.number_input("Costo de la oferta por cliente (USD)", 0, 500, 50, 5)
    exito = c2.slider("% de fugas que se retienen con la oferta", 5, 80, 30) / 100
    meses = c3.slider("Meses de ingreso salvados por cliente retenido", 1, 36, 12)
    muestra = pd.read_csv(os.path.join(BASE, "clientes_ejemplo.csv"))
    st.caption("Se usa una muestra de 200 clientes. La ganancia esperada se calcula con la probabilidad "
               "estimada por cada modelo (ganancia esperada = p × éxito × meses × cargo − costo).")
    p = predecir(muestra)
    cargo = muestra["MonthlyCharges"].values
    pcts = np.linspace(0.01, 1, 100)
    fig = go.Figure()
    for n in modelos:
        orden = np.argsort(-p[n].values)
        g = [(p[n].values[orden[:max(1, int(q * len(orden)))]] * exito * meses * cargo[orden[:max(1, int(q * len(orden)))]]).sum()
             - costo * max(1, int(q * len(orden))) for q in pcts]
        fig.add_trace(go.Scatter(x=pcts * 100, y=g, name=n, line=dict(color=COLORES[n], width=3)))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(xaxis_title="% de clientes contactados (de mayor a menor riesgo)",
                      yaxis_title="Ganancia esperada (USD)", height=420)
    st.plotly_chart(fig, width="stretch")
    st.subheader("Resultado en el conjunto de prueba (supuestos base: USD 50, 30 %, 12 meses)")
    st.dataframe(pd.DataFrame(meta["negocio"]).set_index("Modelo"), width="stretch")

st.caption("Datos: IBM Sample Data Sets (2018). Telco Customer Churn. Kaggle. · Modelos entrenados con scikit-learn y XGBoost.")
