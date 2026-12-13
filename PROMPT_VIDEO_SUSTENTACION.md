Actúa como guionista y director de videos académicos y ejecutivos. Escribe el guion de un video de sustentación de **4 minutos y 15 segundos** (límite estricto: entre 3 y 5 minutos) para un proyecto de la Especialización en Inteligencia Artificial de la CUN, asignatura Aprendizaje Automático, docente Hamilton Rivera Flor. Presenta: Nicolás Guerra.

## Contexto del proyecto (usa SOLO estos datos, no inventes cifras)
- Problema: una operadora de telecomunicaciones pierde el 26,5 % de sus clientes. Contactar a todos con ofertas de retención destruye margen; hay que priorizar.
- Pregunta: ¿qué clientes tienen mayor probabilidad de abandonar y qué modelo de ML permite priorizar mejor la retención?
- Datos: IBM Telco Customer Churn (Kaggle), 7.043 clientes. Se reconstruyó el modelo relacional CRM en 4 fuentes (demografía, servicios, cuenta/facturación, estado) y se integraron por customerID con validación 1:1 (0 duplicados, 0 huérfanos).
- Limpieza: 11 clientes con TotalCharges vacío tenían antigüedad 0 → se imputó 0, no la media. 10 variables nuevas (n.º de servicios, fibra sin soporte, pago automático, cliente nuevo ≤ 6 meses, variación de tarifa, tramo de antigüedad…). Pipeline con escalado y one-hot, sin fuga de información.
- EDA: contrato mes a mes 43 % de fuga vs 3 % a dos años; fibra óptica, cheque electrónico y falta de soporte técnico elevan el riesgo; la fuga se concentra en los primeros meses.
- Modelos (RandomizedSearchCV + validación cruzada estratificada de 5 folds):
  1. Regresión Logística (clásico, interpretable, L2, class_weight balanceado)
  2. XGBoost (600 árboles de profundidad 3, scale_pos_weight)
  3. Red neuronal MLP 54→128→64→32→1, ReLU, Adam, early stopping
- Resultados en test (1.409 clientes): ROC-AUC RL 0,845 · XGBoost 0,847 · MLP 0,846. XGBoost lidera PR-AUC (0,666), F1 (0,641) y precisión (0,564); la MLP lidera recall (0,778). Empate técnico: diferencias menores a la desviación de la CV (±0,011).
- Negocio (oferta USD 50, 30 % de retención, 12 meses de ingreso): ganancia neta MLP USD 52,5K, RL 51,2K, XGB 50,7K vs 27,5K contactando a todos (+91 %). Gestionando ~38 % de la base se detecta ~78 % de las fugas.
- App Streamlit con 4 pestañas: (1) simulador de cliente con medidores de los 3 modelos, acciones de retención sugeridas y análisis what-if del contrato; (2) scoring por lotes con CSV y descarga de la priorización; (3) comparativa de modelos; (4) simulador de campaña con parámetros ajustables.
- Conclusión: XGBoost para producción; RL para explicar a la gerencia; la complejidad no garantiza mejor desempeño en datos tabulares medianos. Acciones: migrar a contrato anual, onboarding en los primeros 6 meses, soporte para clientes de fibra y pago automático.

## Estructura requerida (con tiempos)
1. Gancho + problema de negocio (0:00–0:30)
2. Datos e integración (0:30–1:05)
3. Preprocesamiento y hallazgos del EDA (1:05–1:40)
4. Los 3 modelos y por qué se eligieron (1:40–2:20)
5. Resultados comparativos + impacto económico (2:20–3:05)
6. Demo en vivo de la app Streamlit (3:05–3:55): narración pensada para grabarse mientras muevo los controles (cambiar el contrato de "mes a mes" a "dos años" y ver caer la probabilidad; subir el CSV; ajustar el costo de la oferta)
7. Conclusiones y cierre (3:55–4:15)

## Formato de salida
Entrega una tabla por escena con 4 columnas:
| Tiempo | Visual en pantalla (qué grabar o mostrar: notebook, gráfica, póster o app, con el nombre exacto de la figura o pestaña) | Texto en pantalla / subtítulo clave (máx. 8 palabras) | Locución |

Luego entrega **solo el texto de locución completo, listo para pegar en ElevenLabs**, con estas reglas:
- Español latinoamericano neutro (Colombia), tono profesional, seguro y cercano; primera persona ("analicé", "entrené").
- ~145 palabras por minuto; total entre 590 y 630 palabras.
- Escribe los números como se pronuncian ("cero coma ocho cuatro siete", "veintiséis coma cinco por ciento", "cincuenta y dos mil quinientos dólares") y las siglas como se leen ("ex-yi-bust" para XGBoost la primera vez, luego "XGBoost"; "M-L-P"; "ROC-AUC" como "el área bajo la curva ROC").
- Marca las pausas con `<break time="0.6s" />` entre secciones y `<break time="0.3s" />` antes de cifras clave.
- Frases cortas, una idea por frase, sin muletillas.

Al final agrega: 3 sugerencias de edición (ritmo, zooms y resaltados en las gráficas) y la duración estimada de cada bloque de locución.
