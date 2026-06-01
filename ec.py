import numpy as np
from sklearn.neighbors import NearestNeighbors

# 1. CONJUNTO DE DATOS SIMULADOS (Matriz de Características de Películas)
# Cada fila representa: [Nivel de Acción (1-10), Nivel de Comedia (1-10)]
caracteristicas_peliculas = np.array([
    [9.5, 1.5],  # John Wick (Acción extrema, nula comedia)
    [8.0, 3.0],  # Rápidos y Furiosos (Alta acción, poca comedia)
    [2.0, 9.5],  # Toy Story (Baja acción, comedia/animación alta)
    [3.5, 8.5],  # Shrek (Acción moderada, comedia alta)
    [7.0, 7.0]   # Deadpool (Equilibrio perfecto de acción y comedia)
])

# Vector de etiquetas de texto indexado de forma idéntica a la matriz
nombres_peliculas = [
    "John Wick",
    "Rápidos y Furiosos",
    "Toy Story",
    "Shrek",
    "Deadpool"
]

# 2. CONFIGURACIÓN DEL MODELO DE MACHINE LEARNING
# n_neighbors=1 indica que buscará únicamente al vecino más cercano
# metric='euclidean' aplica la fórmula matemática de la distancia en línea recta
modelo_knn = NearestNeighbors(n_neighbors=1, metric='euclidean')
modelo_knn.fit(caracteristicas_peliculas)

# 3. INTERFAZ DE USUARIO POR CONSOLA
print("=" * 55)
print("=== SISTEMA DE RECOMENDACIÓN INDUSTRIAL (MÉTODO KNN) ===")
print("=" * 55)

try:
    print("Defina sus preferencias de entretenimiento en una escala del 1 al 10:")
    usr_accion = float(input(" -> Ingrese nivel de ACCIÓN deseado: "))
    usr_comedia = float(input(" -> Ingrese nivel de COMEDIA deseado: "))
    
    # Validación de rangos permitidos
    if usr_accion < 0 or usr_accion > 10 or usr_comedia < 0 or usr_comedia > 10:
        print("\n[Error] Los valores deben encontrarse en el rango de 0 a 10.")

    else:
        # Estructuración de las preferencias del usuario como una matriz de consulta
        preferencias_usuario = np.array([[usr_accion, usr_comedia]])
        
        # El algoritmo calcula la distancia matemática hacia todos los puntos
        distancias, indices = modelo_knn.kneighbors(preferencias_usuario)
        
        # Extracción del índice y nombre de la película geométricamente más cercana
        indice_seleccionado = indices[0][0]
        pelicula_sugerida = nombres_peliculas[indice_seleccionado]
        distancia_calculada = distancias[0][0]
        
        # 4. DESPLIEGUE DE RESULTADOS CRÍTICOS
        print("\n" + "-" * 22 + " BUSCANDO TU PELÍCULA IDEAL " + "-" * 22)
        print(f"Analizando opciones para tus gustos: [Acción: {usr_accion}, Comedia: {usr_comedia}]")
        print(f"¡La IA te recomienda ver!: {pelicula_sugerida}")
        print(f"Margen de diferencia con tus gustos (Menor es mejor): {distancia_calculada:.2f}")
        print("=" * 55)

except ValueError:
    print("\n[Error Crítico] Ingrese exclusivamente valores numéricos válidos.")
