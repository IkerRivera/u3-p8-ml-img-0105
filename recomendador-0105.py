
# ============================================================
# EJERCICIO 42: AGRUPACION DE CURSOS ONLINE (MOOCs)
# APRENDIZAJE NO SUPERVISADO - KMEANS
# Iker Montoya NC 0105
# ============================================================

print("Iker Montoya NC 0105")

# PASO 1: IMPORTACION DE LIBRERIAS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

# PASO 2: CREACION DE CARPETA

os.makedirs("datos", exist_ok=True)

# PASO 3: CREACION DEL DATASET

datos_cursos_online = {
    "Curso_ID": [f"CRS-{i:03d}" for i in range(1, 19)],

    "Duracion_Horas": [
        2, 3, 2, 4, 60, 75, 65, 80,
        15, 18, 14, 20, 5, 8, 45, 30, 55, 10
    ],

    "Tasa_Finalizacion_Pct": [
        85, 80, 88, 78, 12, 10, 15, 8,
        45, 48, 42, 50, 75, 70, 20, 35, 18, 65
    ],

    "Formato": [
        "Micro-curso", "Taller Rápido", "Micro-curso",
        "Introducción", "Bootcamp", "Especialización",
        "Diplomado", "Bootcamp", "Curso Intermedio",
        "Certificación", "Curso Intermedio", "Práctico",
        "Taller Rápido", "Introducción", "Especialización",
        "Práctico", "Bootcamp", "Micro-curso"
    ]
}

df = pd.DataFrame(datos_cursos_online)

df.to_csv("datos/cursos_online.csv", index=False)

print("\n--- DATOS ORIGINALES DE LOS CURSOS ---")
print(df)

# PASO 4: PREPROCESAMIENTO Y ESCALADO

X = df[["Duracion_Horas", "Tasa_Finalizacion_Pct"]]

scaler = StandardScaler()

X_escalado = scaler.fit_transform(X)

# PASO 5: ENTRENAMIENTO DEL MODELO K-MEANS

modelo_kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- CURSOS AGRUPADOS POR EL MODELO ---")

print(df[
    ["Curso_ID", "Duracion_Horas",
     "Tasa_Finalizacion_Pct", "Segmento"]
])

# PASO 6: CATALOGO DE RECOMENDACIONES

catalogo_recomendaciones = {
    0: "Recomendar cursos cortos y faciles de completar",
    1: "Recomendar cursos extensos y especializaciones",
    2: "Recomendar cursos intermedios y certificaciones",
    3: "Recomendar talleres practicos e introducciones"
}

df["Curso_Recomendado"] = df["Segmento"].map(
    catalogo_recomendaciones
)

print("\n--- SISTEMA DE RECOMENDACION ACTIVO ---")

for _, fila in df.iterrows():
    print(
        f"Curso {fila['Curso_ID']} "
        f"(Grupo {fila['Segmento']}) -> "
        f"{fila['Curso_Recomendado']}"
    )

# PASO 7: FUNCION PARA CURSOS NUEVOS

def recomendar_curso():

    print("\n--- RECOMENDACION PARA UN CURSO NUEVO ---")

    duracion = float(
        input("Ingresa la duracion del curso en horas: ")
    )

    finalizacion = float(
        input("Ingresa la tasa de finalizacion (%): ")
    )

    curso_nuevo = [[duracion, finalizacion]]

    curso_escalado = scaler.transform(curso_nuevo)

    segmento = modelo_kmeans.predict(curso_escalado)[0]

    recomendacion = catalogo_recomendaciones[segmento]

    print("\n--- RESULTADO DE LA RECOMENDACION ---")
    print("Segmento asignado:", segmento)
    print("Recomendacion:", recomendacion)


recomendar_curso()

# PASO 8: GRAFICA DE CLUSTERES

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Duracion_Horas",
    y="Tasa_Finalizacion_Pct",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title(
    "Agrupacion de Cursos Online MOOCs - NC 0105",
    fontsize=14
)

plt.xlabel("Duracion del Curso (Horas)")
plt.ylabel("Tasa de Finalizacion (%)")

plt.legend(title="Cluster Asignado")

plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()

plt.show()

# ============================================================
# FINAL DEL PROGRAMA
# ============================================================

print("\nIker Montoya NC 0105")
