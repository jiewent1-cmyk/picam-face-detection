#!/usr/bin/env python3
"""
ONNX Model Deep Optimization Script
Includes: model simplification, optimized quantization, graph optimization, etc.
"""

import os
import sys
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

def simplify_model(input_path, output_path):
    """Simplify model using onnxsim"""
    try:
        import onnxsim
        print(f"Simplifying model: {input_path}")
        model = onnx.load(input_path)
        model_simplified, check = onnxsim.simplify(model)
        if check:
            onnx.save(model_simplified, output_path)
            print(f"✓ Model simplification successful: {output_path}")
            return True
        else:
            print("✗ Model simplification failed: validation not passed")
            return False
    except ImportError:
        print("✗ onnxsim not installed, skipping simplification step")
        print("  Install command: pip install onnxsim")
        return False
    except Exception as e:
        print(f"✗ Model simplification failed: {e}")
        return False

def optimize_quantization(input_path, output_path):
    """Optimize INT8 quantization"""
    print(f"Optimizing INT8 quantization: {input_path}")
    try:
        quantize_dynamic(
            model_input=input_path,
            model_output=output_path,
            weight_type=QuantType.QInt8,
            optimize_model=True,  # Additional optimization
            per_channel=False,
            reduce_range=False
        )
        print(f"✓ Optimized quantization successful: {output_path}")
        return True
    except Exception as e:
        print(f"✗ Optimized quantization failed: {e}")
        return False

def optimize_with_onnxruntime(input_path, output_path):
    """Optimize model graph using ONNX Runtime"""
    print(f"Optimizing model with ONNX Runtime: {input_path}")
    try:
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.optimized_model_filepath = output_path
        
        # Create session to trigger optimization
        session = ort.InferenceSession(input_path, sess_options, providers=['CPUExecutionProvider'])
        
        # Optimized model has been saved to output_path
        if os.path.exists(output_path):
            print(f"✓ ONNX Runtime optimization successful: {output_path}")
            return True
        else:
            print("✗ Optimized model file not generated")
            return False
    except Exception as e:
        print(f"✗ ONNX Runtime optimization failed: {e}")
        return False

def compare_model_sizes(model_paths):
    """Compare model sizes"""
    print("\nModel Size Comparison:")
    print("-" * 60)
    for name, path in model_paths.items():
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"{name:30s}: {size_mb:6.2f} MB")
    print("-" * 60)

def main():
    base_model = "./data/best.onnx"
    int8_model = "./data/best_int8.onnx"
    
    if not os.path.exists(base_model):
        print(f"Error: Base model not found {base_model}")
        print("Please run: python3 convert_to_onnx.py first")
        sys.exit(1)
    
    print("=" * 60)
    print("ONNX Model Deep Optimization")
    print("=" * 60)
    
    # 1. Simplify model
    simplified_model = "./data/best_simplified.onnx"
    simplify_success = simplify_model(base_model, simplified_model)
    
    # 2. Optimize quantization (based on simplified model or original model)
    input_for_quant = simplified_model if simplify_success and os.path.exists(simplified_model) else base_model
    optimized_int8 = "./data/best_int8_optimized.onnx"
    quantize_success = optimize_quantization(input_for_quant, optimized_int8)
    
    # 3. ONNX Runtime optimization
    optimized_model = "./data/best_optimized.onnx"
    optimize_success = optimize_with_onnxruntime(base_model, optimized_model)
    
    # 4. Compare model sizes
    models_to_compare = {
        "Original Model": base_model,
        "INT8 Quantized": int8_model,
    }
    
    if simplify_success:
        models_to_compare["Simplified Model"] = simplified_model
    if quantize_success:
        models_to_compare["Optimized INT8"] = optimized_int8
    if optimize_success:
        models_to_compare["ONNX Runtime Optimized"] = optimized_model
    
    compare_model_sizes(models_to_compare)
    
    print("\nOptimization complete!")
    print(f"Recommended: {optimized_int8 if quantize_success else int8_model}")

if __name__ == "__main__":
    main()

