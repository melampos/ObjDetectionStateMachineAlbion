from typing import Optional, Tuple

class DiscretePID:
    """
    Discrete PID Controller with anti-windup clamping, dynamic dt calculation,
    and derivative low-pass filtering.
    """

    def __init__(
        self,
        Kp: float,
        Ki: float,
        Kd: float,
        setpoint: float = 50.0,
        output_limits: Tuple[float, float] = (50.0, 600.0),
        alpha: float = 0.2
    ):
        """
        Args:
            Kp: Proportional gain
            Ki: Integral gain
            Kd: Derivative gain
            setpoint: Desired target value (e.g. 50% for fishing tension bar)
            output_limits: Minimum and maximum allowed control output (default 50ms to 600ms)
            alpha: Low-pass filter coefficient for derivative term (0.0 to 1.0, 1.0 means no filtering)
        """
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.setpoint = setpoint
        self.min_limit, self.max_limit = output_limits
        
        # Low-pass filter coefficient for derivative term
        self.alpha = max(0.0, min(alpha, 1.0))

        self.reset()

    def reset(self) -> None:
        """Resets the controller state, clearing accumulators and historical errors."""
        self._integral_accumulator = 0.0
        self._last_error: Optional[float] = None
        self._filtered_d = 0.0
        self._last_output: Optional[float] = None

    def update(self, current_value: float, dt: float) -> float:
        """
        Updates the PID controller with the current value and time elapsed since last update.

        Args:
            current_value: Measured process variable (e.g. tension bar X position)
            dt: Time elapsed in seconds since last update. Must be greater than 0.

        Returns:
            The control output (clamped between min_limit and max_limit).
        """
        error = self.setpoint - current_value

        # 1. Proportional term
        p_term = self.Kp * error

        # 2. Derivative term with low-pass filter
        d_term = 0.0
        if dt > 0.0 and self._last_error is not None:
            raw_d = (error - self._last_error) / dt
            self._filtered_d = self.alpha * raw_d + (1.0 - self.alpha) * self._filtered_d
            d_term = self.Kd * self._filtered_d
        elif dt > 0.0:
            # If it's the first step, initialize derivative tracking
            self._filtered_d = 0.0

        # 3. Integral term with Anti-Windup conditional integration (clamping)
        i_term_delta = self.Ki * error * dt
        potential_i_term = self._integral_accumulator + i_term_delta

        # Calculate potential output to check for saturation
        u_candidate = p_term + potential_i_term + d_term

        # Check if the previous output was saturated
        prev_saturated_high = (self._last_output is not None and self._last_output >= self.max_limit)
        prev_saturated_low = (self._last_output is not None and self._last_output <= self.min_limit)

        # Apply anti-windup:
        # If we were already saturated, or if the current candidate saturates,
        # freeze the accumulator if the integration delta would increase that saturation.
        if prev_saturated_high:
            # We are already saturated high, only freeze if we are trying to integrate positive
            prevent_integration = i_term_delta > 0
        elif prev_saturated_low:
            # We are already saturated low, only freeze if we are trying to integrate negative
            prevent_integration = i_term_delta < 0
        else:
            # Not previously saturated, freeze if current candidate saturates and delta increases it
            saturated_high = u_candidate > self.max_limit
            saturated_low = u_candidate < self.min_limit
            prevent_integration = (saturated_high and i_term_delta > 0) or (saturated_low and i_term_delta < 0)

        if not prevent_integration:
            self._integral_accumulator = potential_i_term

        # Save state for the next cycle
        self._last_error = error

        # Final control signal is the clamped candidate output
        u_final_clamped = max(self.min_limit, min(u_candidate, self.max_limit))
        self._last_output = u_final_clamped

        return u_final_clamped

