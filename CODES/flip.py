import argparse
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import label, center_of_mass

def clean_and_connect_labels(mask, labels):
    """
    Limpia una máscara para que cada label sea un único objeto 3D conectado.
    """
    cleaned_mask = np.zeros_like(mask, dtype=np.uint8)
    for label_value in labels:
        binary_mask = (mask == label_value).astype(np.uint8)
        labeled_mask, num_features = label(binary_mask)
        if num_features > 0:
            largest_component = np.argmax([np.sum(labeled_mask == i) for i in range(1, num_features + 1)]) + 1
            cleaned_binary_mask = (labeled_mask == largest_component).astype(np.uint8) * label_value
            cleaned_mask += cleaned_binary_mask
    return cleaned_mask

def flip_and_register(input_path, output_left_flipped_path, output_right_path):
    # Cargar la imagen multilabel
    img = nib.load(input_path)
    data = img.get_fdata()
    affine = img.affine
    header = img.header.copy()

    # Definir los labels bilaterales (izquierdo, derecho)
    bilateral_labels = [
        (2, 41), (3, 42), (4, 43), (5, 44),
        (7, 46), (8, 47), (10, 49), (11, 50),
        (12, 51), (13, 52), (17, 53), (18, 54),
        (26, 58), (28, 60)
    ]

    # Extraer labels izquierdos y derechos
    left_labels = [l for l, _ in bilateral_labels]
    right_labels = [r for _, r in bilateral_labels]

    # Crear máscaras para los labels de interés
    left_mask = np.zeros_like(data, dtype=np.uint8)
    right_mask = np.zeros_like(data, dtype=np.uint8)

    for left_label in left_labels:
        left_mask[data == left_label] = left_label

    for right_label in right_labels:
        right_mask[data == right_label] = right_label

    # Limpiar los labels para que sean objetos 3D únicos
    left_mask = clean_and_connect_labels(left_mask, left_labels)
    right_mask = clean_and_connect_labels(right_mask, right_labels)

    # Flip de RL a LR (eje X) para los labels izquierdos
    left_mask_flipped = np.flip(left_mask, axis=0)

    # Convertir las máscaras a float32 para SimpleITK
    left_mask_flipped_float = left_mask_flipped.astype(np.float32)
    right_mask_float = right_mask.astype(np.float32)

    # Crear imágenes SimpleITK para el registro
    left_img_sitk = sitk.GetImageFromArray(left_mask_flipped_float)
    right_img_sitk = sitk.GetImageFromArray(right_mask_float)

    # Calcular el centro de masa de las máscaras para inicializar la transformación
    left_com = np.array(center_of_mass(left_mask_flipped_float))
    right_com = np.array(center_of_mass(right_mask_float))
    translation = right_com - left_com

    # Configurar el registro rígido con Cross-Correlation
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsCorrelation()  # Métrica Cross-Correlation
    registration.SetInterpolator(sitk.sitkNearestNeighbor)
    registration.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0,
        minStep=1e-4,
        numberOfIterations=1000
    )

    # Transformación inicial: traslación basada en el centro de masa
    initial_transform = sitk.TranslationTransform(3)
    initial_transform.SetOffset(translation.tolist())
    registration.SetInitialTransform(initial_transform)

    # Ejecutar el registro (fixed: right, moving: left_flipped)
    final_transform = registration.Execute(right_img_sitk, left_img_sitk)

    # Aplicar la transformación a la máscara izquierda flipped
    left_img_registered = sitk.Resample(
        left_img_sitk,
        right_img_sitk,
        final_transform,
        sitk.sitkNearestNeighbor,
        0.0
    )

    # Convertir de vuelta a numpy array
    left_mask_registered = sitk.GetArrayFromImage(left_img_registered)

    # Asegurar que solo se guarden los labels bilaterales en el output izquierdo
    left_mask_registered_clean = np.zeros_like(left_mask_registered, dtype=np.uint8)
    for left_label in left_labels:
        left_mask_registered_clean[left_mask_registered == left_label] = left_label

    # Limpiar de nuevo para asegurar que cada label sea un único objeto 3D
    left_mask_registered_clean = clean_and_connect_labels(left_mask_registered_clean, left_labels)

    # Guardar los archivos de salida con el header original
    left_flipped_registered_img = nib.Nifti1Image(left_mask_registered_clean, affine, header)
    nib.save(left_flipped_registered_img, output_left_flipped_path)

    right_img = nib.Nifti1Image(right_mask, affine, header)
    nib.save(right_img, output_right_path)

    print(f"Archivos generados: {output_left_flipped_path} y {output_right_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Procesar imagen multilabel: flip RL a LR, registro rígido con Cross-Correlation.")
    parser.add_argument("-i", "--input", required=True, help="Archivo de entrada multilabel (NIfTI).")
    parser.add_argument("-o", "--output", required=True, help="Prefijo para los archivos de salida.")

    args = parser.parse_args()
    output_left_flipped_path = f"{args.output}_left_flipped_registered.nii.gz"
    output_right_path = f"{args.output}_right.nii.gz"

    flip_and_register(args.input, output_left_flipped_path, output_right_path)