# Alcance del Proyecto: Bot de Pesca Avanzado (Albion Online)
## Contexto de Ejecución
- **Entorno:** macOS (MacBook Pro M1, 16GB RAM). Pantalla Retina (High DPI, requiere factor de escala x2 para clics).
- **Inferencia:** Local, acelerada mediante el Apple Neural Engine (ANE) utilizando formatos optimizados (CoreML / ONNX).

## Bloques de Ingeniería Avanzada

### A. Data Augmentation Automatizado
El sistema debe contar con un script independiente que tome las imágenes extraídas del juego y genere automáticamente versiones sintéticas modificando de forma aleatoria:
- Brillo y contraste (para simular el ciclo de día/noche y la iluminación de zonas oscuras).
- Ruido gaussiano y desenfoque por movimiento (para simular efectos climáticos como niebla y lluvia en el juego).

### B. Humanización del Mouse (Curvas de Bezier Cúbicas)
Queda estrictamente prohibido el movimiento del cursor en línea recta perfecta o con velocidad constante. Para mover el mouse hacia un `spot_pesca` en las coordenadas $(X_{spot}, Y_{spot})$, el sistema debe generar una curva paramétrica de Bezier utilizando dos puntos de control intermedios aleatorios ($P_1, P_2$) para simular la aceleración y los micro-temblores de una mano humana:
$$B(t) = (1-t)^3 P_0 + 3(1-t)^2 t P_1 + 3(1-t) t^2 P_2 + t^3 P_3, \quad t \in [0, 1]$$

### C. Estabilización por Controlador PID (Minijuego)
Para interactuar con la tensión de la barra del minijuego, se reemplazará la lógica básica por un algoritmo de control PID discreto. El objetivo es mantener el porcentaje de la posición de la boya de tensión en el valor de consigna (setpoint = 50%).
El error en el instante actual $k$ es: $e[k] = 50 - \text{PosicionX}_{\text{boya}}$.
La señal de control calculada determinará la duración exacta en milisegundos del pulso del clic:
$$u[k] = K_p e[k] + K_i \sum_{j=0}^{k} e[j] \Delta t + K_d \frac{e[k] - e[k-1]}{\Delta t}$$

## Máquina de Estados Finitos (FSM)
1. **BOOTSTRAP:** Si detecta la clase `boya_flotando`, va a `PESCANDO`. Si no, va a `IDLE`.
2. **IDLE:** Busca `spot_pesca`. Calcula distancia euclidiana desde el centro lógico, genera la curva de Bezier hacia el objetivo, y ejecuta un lanzamiento proporcional a la distancia. Cambia a `PESCANDO`.
3. **PESCANDO:** Monitorea la pantalla buscando la clase `boya_hundida`. Al detectarse, ejecuta el clic rápido y cambia a `MINIJUEGO`.
4. **MINIJUEGO:** Detecta `barra_minijuego` e inyecta la posición X de `boya_tension` en el bucle del Controlador PID. Si la barra desaparece por más de 1.5s, regresa a `IDLE`.