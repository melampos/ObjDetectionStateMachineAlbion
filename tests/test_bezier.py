import unittest
import math
from src.control.bezier import BezierGenerator

class TestBezierGenerator(unittest.TestCase):
    def setUp(self):
        self.generator = BezierGenerator()

    def test_exact_start_and_end(self):
        start = (100.0, 150.0)
        end = (500.0, 600.0)
        steps = 30
        
        path = self.generator.generate_path(start, end, steps=steps)
        
        self.assertEqual(len(path), steps)
        self.assertAlmostEqual(path[0][0], start[0])
        self.assertAlmostEqual(path[0][1], start[1])
        self.assertAlmostEqual(path[-1][0], end[0])
        self.assertAlmostEqual(path[-1][1], end[1])

    def test_path_deviation(self):
        start = (0.0, 0.0)
        end = (100.0, 100.0)
        steps = 10
        
        # Deviation of 0.2 means control points deviate
        path = self.generator.generate_path(start, end, steps=steps, deviation=0.2, tremble_amplitude=0.0)
        
        # A straight line would have x == y for all points.
        # Check if at least one intermediate point deviates from x == y line
        has_deviation = False
        for x, y in path[1:-1]:
            if abs(x - y) > 0.001:
                has_deviation = True
                break
        
        self.assertTrue(has_deviation, "Generated Bezier path did not deviate from straight line segment.")

    def test_single_point_or_short_path(self):
        start = (50.0, 50.0)
        end = (50.0, 50.0)
        steps = 5
        
        path = self.generator.generate_path(start, end, steps=steps)
        self.assertEqual(len(path), steps)
        for point in path:
            self.assertEqual(point, start)

        # Steps parameter boundary check (steps < 2 should be set to 2)
        path_short = self.generator.generate_path((0.0, 0.0), (10.0, 10.0), steps=1)
        self.assertEqual(len(path_short), 2)

if __name__ == "__main__":
    unittest.main()
