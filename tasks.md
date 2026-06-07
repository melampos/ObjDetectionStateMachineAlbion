# Plan de Ejecución del Proyecto (Backlog)
- [x] **Fase 1: Dataset y Automatización de Augmentation.** Script de extracción (`src/data/capture.py`) y pipeline de aumentación aleatoria con Albumentations.
- [x] **Fase 2: Optimización del Modelo.** Exportación YOLOv8 a CoreML (ANE) y ONNX en `models/`.
- [x] **Fase 3: Motores de Control Avanzado.**
    - Implementar el generador de curvas de Bezier cúbicas para humanizar el mouse.
    - Implementar la clase del Controlador PID discreto para estabilizar la barra del minijuego.
- [x] **Fase 4: Máquina de Estados (FSM) e Integración.** Módulos en `src/capture/`, `src/inference/`, `src/peripheral/`, `src/safety/`, `src/fsm/` y loop principal en `src/main.py`.
