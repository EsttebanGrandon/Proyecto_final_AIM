# Detección no supervisada de defectos en tornillos (MVTec AD – *screw*)

Proyecto final · Automatización Industrial Moderna 2026-2 · Universidad del Bío-Bío
Autor: Esteban Chandia Grandon
Profesores: Cristhian Aguilera, Christopher Flores, Claudio Román

Se implementan y comparan dos métodos de detección de anomalías no supervisada, **PatchCore** y **PaDiM**, entrenados únicamente con imágenes de tornillos sin defectos, para detectar y localizar defectos en la categoría *screw* del conjunto de datos MVTec AD.

---

## 1. Contenido de la entrega

| Archivo / carpeta | Descripción |
|---|---|
| `proyecto_screw_anomalias.ipynb` | Notebook ejecutable: exploración del dataset, entrenamiento, evaluación y figuras |
| `requirements.txt` | Versiones de las librerías utilizadas |
| `resultados/patchcore.json`, `resultados/padim.json` | Métricas obtenidas por cada modelo |
| `figura_mapas.png` | Figura de mapas de anomalía usada en el informe |
| `informe_final.pdf` | Informe en formato IEEE |
| `presentacion_screw.pptx` | Presentación |

El dataset **no se incluye** por su tamaño y licencia (CC BY-NC-SA 4.0); se descarga según la sección 3.

---

## 2. Requisitos

**Hardware utilizado**
- GPU NVIDIA GeForce RTX 4050 Laptop (6 GB de VRAM)
- Sistema operativo: Windows

**Software**
- Python 3.12
- PyTorch 2.14 con CUDA 12.6
- Anomalib 2.7.1
- scikit-learn, pandas, matplotlib, Pillow, numpy, ipykernel

El código también funciona en CPU, pero el entrenamiento de PatchCore será considerablemente más lento.

---

## 3. Instalación

### 3.1 Entorno virtual

Desde la carpeta del proyecto (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Si PowerShell bloquea la activación, ejecutar una vez:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### 3.2 Librerías

Instalar primero PyTorch con soporte para GPU y luego el resto:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Verificar que PyTorch reconoce la GPU (debe imprimir `True`):

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 3.3 Dataset

1. Descargar la categoría **screw** de MVTec AD desde la página oficial de MVTec (sección *Research → Datasets → MVTec AD*).
2. Descomprimirla en la misma carpeta del notebook, de modo que la estructura quede así:

```
proyecto/
├── proyecto_screw_anomalias.ipynb
├── requirements.txt
└── screw/
    ├── train/good/          (320 imágenes)
    ├── test/                (good + 5 tipos de defecto, 160 imágenes)
    └── ground_truth/        (máscaras de los defectos)
```

**Importante:** no confundir con el dataset *MVTec Screws* (detección de objetos), que no contiene defectos.

---

## 4. Ejecución

1. Abrir `proyecto_screw_anomalias.ipynb` en VS Code o Jupyter y seleccionar como kernel el Python del entorno `venv`.
2. Ejecutar las celdas **en orden**, desde la primera.
   - La primera celda desactiva las barras de progreso (`TQDM_DISABLE`). **Debe ejecutarse antes de cualquier import**; de lo contrario, Jupyter puede fallar con un `RecursionError`.
3. Secciones del notebook:
   - **Exploración:** versiones del entorno, cantidad de imágenes, tamaño, ejemplos de defectos y su área relativa.
   - **Entrenamiento y evaluación:** semilla, carga de datos, funciones de entrenamiento, PatchCore y PaDiM.
   - **Resultados:** tablas de métricas, AUROC por tipo de defecto, mapas de anomalía, figura del informe, umbrales y tiempos de inferencia.

**Tiempos aproximados (RTX 4050):** PatchCore ~5 min de ajuste; PaDiM ~30 s.

### Salidas generadas

- `resultados/*.json`: métricas de cada modelo (se guardan automáticamente, por lo que las tablas pueden regenerarse aunque se reinicie el kernel).
- `results/`: imágenes de cada muestra de prueba con su mapa de anomalía, generadas por Anomalib.
- `figura_mapas.png`: figura comparativa para el informe.

---

## 5. Configuración experimental

| Parámetro | Valor |
|---|---|
| Datos de entrenamiento | 320 imágenes normales (`train/good`) |
| Datos de prueba | 160 imágenes (41 normales, 119 defectuosas) |
| Preprocesamiento | Redimensionado a 256×256, normalización de ImageNet |
| PatchCore | WideResNet-50, capas 2 y 3, *coreset* del 10 % |
| PaDiM | ResNet-18, capas 1 a 3 |
| Semilla | 42, con modo determinista de cuDNN |
| Métricas | AUROC de imagen y de píxel, F1-score de imagen y de píxel, AUROC de imagen por tipo de defecto |
| Umbral | Adaptativo de Anomalib (maximiza el F1-score); la validación usa el mismo conjunto de prueba (`SAME_AS_TEST`) |

---

## 6. Resultados esperados

| Modelo | AUROC imagen | AUROC píxel | F1 imagen | F1 píxel | Ajuste | Inferencia |
|---|---|---|---|---|---|---|
| PatchCore | 0,962 | 0,989 | 0,959 | 0,371 | 297 s | 154 ms/img |
| PaDiM | 0,789 | 0,977 | 0,874 | 0,216 | 24 s | 99 ms/img |

Pueden aparecer diferencias mínimas en los últimos decimales según la GPU y las versiones de las librerías. Los tiempos de inferencia incluyen la lectura de imágenes y el guardado de figuras.

---

## 7. Problemas conocidos

- **`CUDA out of memory` al entrenar PaDiM después de PatchCore:** la función de entrenamiento libera la GPU al terminar cada modelo; si el error aparece igual, reiniciar el kernel, ejecutar las celdas iniciales y luego solo el modelo pendiente.
- **PaDiM con WideResNet-50:** no cabe en 6 GB de VRAM (requiere ~5 GB solo para las matrices de covarianza); por eso se usa ResNet-18.
- **Windows y `num_workers`:** se usa `num_workers=0` para evitar errores de multiprocesamiento en notebooks.

---

## 8. Referencias principales

- P. Bergmann et al., "The MVTec Anomaly Detection Dataset," *International Journal of Computer Vision*, 2021.
- K. Roth et al., "Towards Total Recall in Industrial Anomaly Detection," CVPR, 2022.
- T. Defard et al., "PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization," arXiv:2011.08785, 2020.
- S. Akcay et al., "Anomalib: A Deep Learning Library for Anomaly Detection," arXiv:2202.08341, 2022.
