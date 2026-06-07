import random
import math
from typing import List, Tuple

class BezierGenerator:
    """
    Generates human-like mouse movements using Cubic Bezier Curves,
    non-linear velocity (easing), and micro-tremors (noise).
    """

    @staticmethod
    def _ease_in_out_cubic(t: float) -> float:
        """
        Cubic easing in/out function to simulate acceleration and deceleration.
        t in [0, 1] -> returned value in [0, 1]
        """
        if t < 0.5:
            return 4.0 * t * t * t
        else:
            return 1.0 - math.pow(-2.0 * t + 2.0, 3.0) / 2.0

    def generate_path(
        self,
        start: Tuple[float, float],
        end: Tuple[float, float],
        steps: int = 50,
        deviation: float = 0.15,
        tremble_amplitude: float = 0.5
    ) -> List[Tuple[float, float]]:
        """
        Generates a list of coordinates mapping a cubic Bezier curve from start to end.

        Args:
            start: Starting coordinates (x, y)
            end: Target coordinates (x, y)
            steps: Number of points to generate along the curve (minimum 2)
            deviation: Max percentage of the distance to deviate perpendicularly
            tremble_amplitude: Standard deviation of Gaussian noise added to simulate human hand tremors

        Returns:
            List of (x, y) coordinates representing the path.
        """
        if steps < 2:
            steps = 2

        x0, y0 = start
        x3, y3 = end

        # Distance between start and end
        dx = x3 - x0
        dy = y3 - y0
        distance = math.hypot(dx, dy)

        if distance == 0:
            return [start] * steps

        # Angle of the straight line
        angle = math.atan2(dy, dx)

        # Generate control points P1 and P2 along the trajectory
        # P1 is around 1/3 of the way, P2 is around 2/3 of the way
        d1 = distance * random.uniform(0.25, 0.45)
        d2 = distance * random.uniform(0.55, 0.75)

        # Perpendicular deviations
        dev_range = distance * deviation
        h1 = random.uniform(-dev_range, dev_range)
        h2 = random.uniform(-dev_range, dev_range)

        # Calculate P1 coordinates
        # Cos/Sin for segment direction, -Sin/Cos for perpendicular direction
        x1 = x0 + d1 * math.cos(angle) - h1 * math.sin(angle)
        y1 = y0 + d1 * math.sin(angle) + h1 * math.cos(angle)

        # Calculate P2 coordinates
        x2 = x0 + d2 * math.cos(angle) - h2 * math.sin(angle)
        y2 = y0 + d2 * math.sin(angle) + h2 * math.cos(angle)

        path = []
        for i in range(steps):
            # Normal linear progression from 0 to 1
            linear_t = i / (steps - 1)
            
            # Non-linear time step (easing)
            t = self._ease_in_out_cubic(linear_t)

            # Cubic Bezier interpolation formula
            # B(t) = (1-t)^3 * P0 + 3(1-t)^2 * t * P1 + 3(1-t) * t^2 * P2 + t^3 * P3
            mt = 1.0 - t
            mt2 = mt * mt
            mt3 = mt2 * mt
            t2 = t * t
            t3 = t2 * t

            x = mt3 * x0 + 3.0 * mt2 * t * x1 + 3.0 * mt * t2 * x2 + t3 * x3
            y = mt3 * y0 + 3.0 * mt2 * t * y1 + 3.0 * mt * t2 * y2 + t3 * y3

            # Apply micro-tremors (hand jitter), except for start and endpoints
            if 0 < i < steps - 1:
                x += random.gauss(0, tremble_amplitude)
                y += random.gauss(0, tremble_amplitude)

            path.append((x, y))

        # Ensure starting and ending points are exact to prevent target misalignment
        path[0] = start
        path[-1] = end

        return path
