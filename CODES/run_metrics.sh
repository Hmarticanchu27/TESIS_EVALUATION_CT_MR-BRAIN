#!/bin/bash

# Crear directorios de salida si no existen
mkdir -p output_RL
mkdir -p Dices

# Iterar sobre todos los archivos .nii o .nii.gz en seg/
for file in seg/*.nii seg/*.nii.gz; do
    # Verificar si el archivo existe (evitar errores si no hay archivos)
    if [ ! -f "$file" ]; then
        continue
    fi

    # Obtener el nombre base del archivo (sin extensión)
    filename=$(basename "$file")
    base_name="${filename%.*}"  # Elimina .nii o .nii.gz

    # Definir el nombre de salida para flip.py (siempre .nii.gz)
    output_flip="output_RL/${base_name}_left_flipped_registered.nii.gz"
    output_right="output_RL/${base_name}_right.nii.gz"

    # Ejecutar flip.py
    echo "Procesando $file con flip.py..."
    python flip.py -i "$file" -o "output_RL/${base_name}"

    # Verificar si los archivos de salida de flip.py existen
    if [ ! -f "$output_flip" ] || [ ! -f "$output_right" ]; then
        echo "Error: No se generaron los archivos de salida para $file"
        continue
    fi

    # Ejecutar metric_dice.py
    # NOTA: Asumimos que el archivo original (izquierdo) es el mismo que el de entrada,
    # y el flipped (derecho) es el generado por flip.py.
    # Aquí comparamos el flipped (left) vs. el original (right) o viceversa según tu lógica.
    # Ajusta según tu necesidad real.
    echo "Calculando Dice para $file..."
    python metric_dice.py -i-left "$output_flip" -i-right "$output_right" -o "Dices/${base_name}_dice.csv"
done

echo "Proceso completado."
