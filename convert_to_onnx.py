#!/usr/bin/env python3
"""
Convert YOLO model to ONNX format for faster inference
"""
import sys
import os

# Path adjustment (same as main.py)
conda_env_path = os.environ.get('CONDA_PREFIX')
if conda_env_path:
    conda_site_packages = os.path.join(conda_env_path, 'lib', 'python3.11', 'site-packages')
    if os.path.exists(conda_site_packages):
        if conda_site_packages in sys.path:
            sys.path.remove(conda_site_packages)
        sys.path.insert(0, conda_site_packages)

from ultralytics import YOLO

def convert_to_onnx():
    """Convert best.pt to best.onnx"""
    model_path = "./data/best.pt"
    output_path = "./data/best.onnx"
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found {model_path}")
        return False
    
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    print(f"Converting to ONNX format...")
    try:
        # Export to ONNX, use fixed input size for better performance
        model.export(
            format="onnx",
            imgsz=640,  # Input image size
            simplify=True,  # Simplify model
            opset=12,  # ONNX opset version
            dynamic=False,  # Fixed input size for better performance
        )
        
        # Check output file
        if os.path.exists(output_path):
            print(f"✓ Conversion successful! ONNX model saved to: {output_path}")
            return True
        else:
            # ultralytics may use different naming
            possible_paths = [
                "./best.onnx",
                "./data/best.onnx",
                model_path.replace(".pt", ".onnx")
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    import shutil
                    shutil.move(path, output_path)
                    print(f"✓ Conversion successful! ONNX model saved to: {output_path}")
                    return True
            
            print("Error: Generated ONNX file not found")
            return False
            
    except Exception as e:
        print(f"Conversion failed: {e}")
        return False

if __name__ == "__main__":
    success = convert_to_onnx()
    sys.exit(0 if success else 1)


