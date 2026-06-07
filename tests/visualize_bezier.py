import cv2
import numpy as np
import os
from src.control.bezier import BezierGenerator

def main():
    generator = BezierGenerator()
    start = (50, 50)
    end = (450, 400)
    
    # Generate path with standard parameters
    path = generator.generate_path(start, end, steps=100, deviation=0.2, tremble_amplitude=0.8)
    
    # Create black canvas
    canvas = np.zeros((500, 500, 3), dtype=np.uint8)
    
    # Draw straight line for comparison (Red, thin)
    cv2.line(canvas, start, end, (0, 0, 150), 1)
    
    # Draw Bezier path points and connecting lines (Green)
    for i in range(len(path) - 1):
        pt1 = tuple(map(int, path[i]))
        pt2 = tuple(map(int, path[i+1]))
        cv2.line(canvas, pt1, pt2, (0, 255, 0), 2)
        
    # Draw start and end points (Blue circles)
    cv2.circle(canvas, start, 5, (255, 0, 0), -1)
    cv2.circle(canvas, end, 5, (255, 0, 0), -1)
    
    # Output path
    output_dir = "/Users/rodrigo.canales/.gemini/antigravity-ide/brain/50032b2e-c965-4f34-9a98-38e376403b77/scratch"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "bezier_path.png")
    
    cv2.imwrite(output_path, canvas)
    print(f"Bezier path visualization saved to: {output_path}")

if __name__ == "__main__":
    main()
