# Instrucciones del Sistema del Agente
Actúa según los roles definidos en 'agents.md' y ejecuta los requerimientos técnicos de 'project_scope.md'.

## Directrices Críticas de Código
- Desarrolla el software de forma modular. Separa la lógica matemática (PID y Bezier) de los módulos de captura de pantalla (`mss`) y automatización periférica.
- Diseña el código pensando en la máxima eficiencia en Apple Silicon; toda llamada de inferencia debe poder leer modelos optimizados.
- Implementa un hilo de ejecución prioritario (Fail-safe) nativo de macOS para que al presionar 'ESC' o 'Q' se detenga el control del hardware inmediatamente.