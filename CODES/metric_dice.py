import argparse
import nibabel as nib
import numpy as np
import pandas as pd

def calculate_dice_3d(mask1, mask2, label1, label2):
    """
    Calcula el coeficiente de Dice 3D entre dos máscaras binarias para labels correspondientes.
    """
    mask1_binary = (mask1 == label1).astype(int)
    mask2_binary = (mask2 == label2).astype(int)

    intersection = np.logical_and(mask1_binary, mask2_binary).sum()
    sum_mask1 = mask1_binary.sum()
    sum_mask2 = mask2_binary.sum()

    if (sum_mask1 + sum_mask2) == 0:
        return 0.0

    dice = (2.0 * intersection) / (sum_mask1 + sum_mask2)
    return dice

def main():
    # Definir los labels bilaterales con sus nombres y valores correspondientes
    # left_label: labels en -i-left (izquierdos: 2, 3, 4, ...)
    # right_label: labels en -i-right (derechos: 41, 42, 43, ...)
    bilateral_labels = [
        (2, 41, "WM"),
        (3, 42, "GM"),
        (4, 43, "Ventriculo_lat"),
        (5, 44, "Ventriculo_lat_inf"),
        (7, 46, "WM_cerebelar"),
        (8, 47, "GM_cerebelar"),
        (10, 49, "talamo"),
        (11, 50, "caudado"),
        (12, 51, "putamen"),
        (13, 52, "palido"),
        (17, 53, "hipocampo"),
        (18, 54, "amigdala"),
        (26, 58, "accumbens"),
        (28, 60, "nucleo_ventral")
    ]

    parser = argparse.ArgumentParser(description="Calcular el coeficiente de Dice bilateral por label.")
    parser.add_argument("-i-left", required=True, help="Archivo de segmentación izquierda (NIfTI).")
    parser.add_argument("-i-right", required=True, help="Archivo de segmentación derecha (NIfTI).")
    parser.add_argument("-o", required=True, help="Archivo de salida CSV con los resultados.")

    args = parser.parse_args()

    left_img = nib.load(args.i_left)
    right_img = nib.load(args.i_right)

    left_data = left_img.get_fdata()
    right_data = right_img.get_fdata()

    # Depuración: Imprimir los labels únicos en cada archivo
    print("Labels únicos en left:", np.unique(left_data))
    print("Labels únicos en right:", np.unique(right_data), "\n")

    results = []
    for left_label, right_label, label_name in bilateral_labels:
        dice = calculate_dice_3d(left_data, right_data, left_label, right_label)
        results.append({"Label": label_name, "Dice": dice})

    df = pd.DataFrame(results)
    df.to_csv(args.o, index=False)
    print(f"\nResultados guardados en: {args.o}")

if __name__ == "__main__":
    main()