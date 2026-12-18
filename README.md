# Detector de Partituras Musicales Simples (OMR)
**Procesamiento Digital de Imagenes — Universidad de Concepcion (2026)**

Sistema hibrido de reconocimiento optico de partituras musicales simples que integra:
1. **Procesamiento clasico (OpenCV):** binarizacion de Otsu, deteccion de pentagramas por proyeccion horizontal y remocion morfologica de lineas horizontales.
2. **Modelo avanzado preentrenado:** deteccion de simbolos musicales mediante **YOLOv8s** ajustado sobre un subconjunto de DeepScoresV2 (7 clases).
3. **Modelos secundarios entrenados:** comparacion entre una **MLP 1D** (12 descriptores geometricos y momentos invariantes de Hu) y una **CNN 2D** (parches ROI de 64x64 pixeles), mas estimacion de altura musical segun la clave activa.

## Ejecucion rapida de la interfaz (con pesos incluidos)
- Instalar dependencias: pip install -r requirements.txt
- Ejecutar aplicacion: streamlit run app.py
- Puedes probar la interfaz directamente con las partituras de ejemplo incluidas (lg-*.png).

## Reentrenamiento desde cero (opcional)
1. Descargar ds2_dense.tar.gz desde Zenodo (https://zenodo.org/records/4012193, record 4012193) y extraerlo en data/ds2_dense/.
2. Ejecutar python prepare_ds2.py para generar las particiones 70/20/10, los recortes YOLO y los arreglos 1D/2D.
3. Ejecutar python detector_yolo.py y python eval_item14.py para entrenar y evaluar los experimentos comparativos.
