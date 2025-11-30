#!/usr/bin/env python3
"""
Quantize ONNX model to INT8 format to significantly reduce computation
"""
import sys
import os
import numpy as np

# Path adjustment (same as main.py)
conda_env_path = os.environ.get('CONDA_PREFIX')
if conda_env_path:
    conda_site_packages = os.path.join(conda_env_path, 'lib', 'python3.11', 'site-packages')
    if os.path.exists(conda_site_packages):
        if conda_site_packages in sys.path:
            sys.path.remove(conda_site_packages)
        sys.path.insert(0, conda_site_packages)

# Ensure system package paths exist
system_packages = [
    '/usr/lib/python3/dist-packages',
    '/usr/local/lib/python3.11/dist-packages',
    '/usr/lib/python3.11/dist-packages'
]
for pkg_path in system_packages:
    if os.path.exists(pkg_path) and pkg_path not in sys.path:
        sys.path.append(pkg_path)

try:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from onnxruntime.quantization import quantize_static, CalibrationDataReader
except ImportError:
    print("Error: onnxruntime quantization tools required")
    print("Please run: pip install onnxruntime")
    sys.exit(1)

class YOLODataReader(CalibrationDataReader):
    """Data reader for quantization"""
    def __init__(self, model_path, num_samples=100):
        import onnxruntime as ort
        self.model_path = model_path
        self.num_samples = num_samples
        self.input_name = None
        self.input_shape = None
        
        # Get model input information
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = session.get_inputs()[0].name
        self.input_shape = session.get_inputs()[0].shape
        print(f"Model input: {self.input_name}, shape: {self.input_shape}")
        
        self.current_index = 0
        
    def get_next(self):
        """Generate calibration data"""
        if self.current_index >= self.num_samples:
            return None
        
        # Generate random input data (simulate real input)
        # Input format: (1, 3, 640, 640), value range [0, 1]
        input_data = np.random.rand(*self.input_shape).astype(np.float32)
        self.current_index += 1
        
        return {self.input_name: input_data}

def quantize_to_int8_dynamic(model_path, output_path):
    """Use dynamic quantization (faster, but may have slightly lower accuracy)"""
    print(f"Converting model to INT8 using dynamic quantization...")
    print(f"Input model: {model_path}")
    print(f"Output model: {output_path}")
    
    try:
        quantize_dynamic(
            model_input=model_path,
            model_output=output_path,
            weight_type=QuantType.QInt8,  # Use INT8 weights
        )
        print(f"✓ Dynamic quantization successful! INT8 model saved to: {output_path}")
        return True
    except Exception as e:
        print(f"Dynamic quantization failed: {e}")
        return False

def quantize_to_int8_static(model_path, output_path):
    """Use static quantization (more accurate, but requires calibration data)"""
    print(f"Converting model to INT8 using static quantization...")
    print(f"Input model: {model_path}")
    print(f"Output model: {output_path}")
    
    try:
        # Create data reader
        data_reader = YOLODataReader(model_path, num_samples=100)
        
        quantize_static(
            model_input=model_path,
            model_output=output_path,
            calibration_data_reader=data_reader,
            quant_type=QuantType.QUInt8,
        )
        print(f"✓ Static quantization successful! INT8 model saved to: {output_path}")
        return True
    except Exception as e:
        print(f"Static quantization failed: {e}")
        print("Trying dynamic quantization...")
        return quantize_to_int8_dynamic(model_path, output_path)

def main():
    """Main function"""
    model_path = "./data/best.onnx"
    output_path = "./data/best_int8.onnx"
    
    if not os.path.exists(model_path):
        print(f"Error: ONNX model file not found {model_path}")
        print("Please run: python3 convert_to_onnx.py first")
        return False
    
    # Check file size
    original_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
    print(f"Original model size: {original_size:.2f} MB")
    
    # Try static quantization, fallback to dynamic quantization if it fails
    success = quantize_to_int8_dynamic(model_path, output_path)
    
    if success and os.path.exists(output_path):
        quantized_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
        print(f"\nQuantized model size: {quantized_size:.2f} MB")
        print(f"Model compression ratio: {original_size/quantized_size:.2f}x")
        print(f"Size reduction: {(1 - quantized_size/original_size)*100:.1f}%")
        return True
    else:
        print("Quantization failed")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

