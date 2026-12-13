"""Limpieza e ingeniería de características compartida entre entrenamiento y la app Streamlit."""
import numpy as np
import pandas as pd

SERVICIOS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
             "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "n_servicios",
            "cargo_promedio", "dif_cargo", "ratio_total_esperado"]
BIN_COLS = ["SeniorCitizen", "es_mes_a_mes", "pago_automatico", "tiene_familia",
            "fibra_sin_soporte", "cliente_nuevo"]
CAT_COLS = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod", "tramo_antiguedad"]


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
                                       errors="coerce")
    # Clientes con antigüedad 0 aún no tienen facturación acumulada -> 0
    df["TotalCharges"] = df["TotalCharges"].fillna(df["tenure"] * df["MonthlyCharges"]).fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    return df


def agregar_caracteristicas(df: pd.DataFrame) -> pd.DataFrame:
    df = limpiar(df)
    df["n_servicios"] = (df[SERVICIOS] == "Yes").sum(axis=1) + (df["InternetService"] != "No").astype(int)
    df["cargo_promedio"] = np.where(df["tenure"] > 0, df["TotalCharges"] / df["tenure"].clip(lower=1),
                                    df["MonthlyCharges"])
    df["dif_cargo"] = df["MonthlyCharges"] - df["cargo_promedio"]          # aumento reciente de tarifa
    esperado = (df["tenure"] * df["MonthlyCharges"]).replace(0, np.nan)
    df["ratio_total_esperado"] = (df["TotalCharges"] / esperado).fillna(1.0)
    df["es_mes_a_mes"] = (df["Contract"] == "Month-to-month").astype(int)
    df["pago_automatico"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    df["tiene_familia"] = ((df["Partner"] == "Yes") | (df["Dependents"] == "Yes")).astype(int)
    df["fibra_sin_soporte"] = ((df["InternetService"] == "Fiber optic") & (df["TechSupport"] != "Yes")).astype(int)
    df["cliente_nuevo"] = (df["tenure"] <= 6).astype(int)
    df["tramo_antiguedad"] = pd.cut(df["tenure"], bins=[-1, 6, 12, 24, 48, 72],
                                    labels=["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"]).astype(str)
    return df[NUM_COLS + BIN_COLS + CAT_COLS]
