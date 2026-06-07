import unittest
from src.control.pid import DiscretePID

class TestDiscretePID(unittest.TestCase):
    def test_output_clamping(self):
        # PID with high gains to force saturation
        pid = DiscretePID(Kp=10.0, Ki=0.0, Kd=0.0, setpoint=50.0, output_limits=(50.0, 600.0))
        
        # Huge error: setpoint=50, current=0 -> error=50 -> output Kp*error = 500
        # Positive error: u = 500 (within limits)
        out1 = pid.update(current_value=0.0, dt=0.1)
        self.assertTrue(50.0 <= out1 <= 600.0)

        # Extreme error: setpoint=50, current=-100 -> error=150 -> output Kp*error = 1500 -> should clamp to 600
        out_saturated_high = pid.update(current_value=-100.0, dt=0.1)
        self.assertEqual(out_saturated_high, 600.0)

        # Opposite extreme error: setpoint=50, current=200 -> error=-150 -> output Kp*error = -1500 -> should clamp to 50
        out_saturated_low = pid.update(current_value=200.0, dt=0.1)
        self.assertEqual(out_saturated_low, 50.0)

    def test_anti_windup_clamping(self):
        # Set Kp=0, Ki=10, Kd=0 to test only integration
        pid = DiscretePID(Kp=0.0, Ki=10.0, Kd=0.0, setpoint=50.0, output_limits=(50.0, 600.0))

        # Huge error (50 - 0 = 50). Integrating over multiple steps:
        # Step 1: delta = 10 * 50 * 1 = 500. Output = 500 (no saturation yet)
        out1 = pid.update(current_value=0.0, dt=1.0)
        self.assertEqual(out1, 500.0)
        self.assertEqual(pid._integral_accumulator, 500.0)

        # Step 2: delta = 10 * 50 * 1 = 500. Total candidate = 1000. Clamps to 600.
        # It saturated, and error is positive (adding to saturation).
        # The accumulator should NOT accumulate this step's delta, meaning it stays at 500.
        out2 = pid.update(current_value=0.0, dt=1.0)
        self.assertEqual(out2, 600.0)
        self.assertEqual(pid._integral_accumulator, 500.0) # Frozen at 500.0!

        # Step 3: Now the error changes sign (50 - 100 = -50).
        # delta = 10 * -50 * 1 = -500.
        # Since it is moving OUT of saturation, the accumulator should update: 500 - 500 = 0.
        out3 = pid.update(current_value=100.0, dt=1.0)
        self.assertEqual(pid._integral_accumulator, 0.0)
        self.assertEqual(out3, 50.0) # P=0, I=0, D=0 -> 0.0, clamped to 50.0 limit.

    def test_derivative_filtering(self):
        # Kp=0, Ki=0, Kd=1, alpha=0.5
        pid = DiscretePID(Kp=0.0, Ki=0.0, Kd=1.0, setpoint=50.0, output_limits=(-1000.0, 1000.0), alpha=0.5)

        # First update initializes error, derivative is 0
        pid.update(current_value=50.0, dt=1.0)
        
        # Second update: error changes from 0 to 10 (current changes from 50 to 40)
        # raw_d = (10 - 0) / 1.0 = 10.0
        # filtered_d = 0.5 * 10.0 + 0.5 * 0.0 = 5.0
        # Output should be Kd * filtered_d = 5.0
        out2 = pid.update(current_value=40.0, dt=1.0)
        self.assertEqual(out2, 5.0)

    def test_reset(self):
        pid = DiscretePID(Kp=1.0, Ki=1.0, Kd=1.0, setpoint=50.0)
        pid.update(current_value=10.0, dt=0.5)
        
        self.assertIsNotNone(pid._last_error)
        self.assertNotEqual(pid._integral_accumulator, 0.0)

        pid.reset()
        self.assertIsNone(pid._last_error)
        self.assertEqual(pid._integral_accumulator, 0.0)
        self.assertEqual(pid._filtered_d, 0.0)

if __name__ == "__main__":
    unittest.main()
