"""
Windows-compatible TensorFlow.js model converter
Converts tank_price_model.keras to TensorFlow.js format
"""

import os
import sys
import json
import numpy as np

# Set environment variable to disable TF Decision Forests before importing
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Import TensorFlow with minimal dependencies
import tensorflow as tf

# Prevent loading of decision forest ops
tf.config.set_visible_devices([], 'GPU')

def convert_keras_to_tfjs_manual(keras_model_path, output_dir):
    """
    Manually convert Keras model to TensorFlow.js format
    This bypasses the tensorflowjs converter which has Windows issues
    """
    
    print(f"Loading model from {keras_model_path}...")
    
    # Load the Keras model
    model = tf.keras.models.load_model(keras_model_path)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save in TensorFlow SavedModel format first
    temp_dir = os.path.join(output_dir, 'temp_saved_model')
    model.save(temp_dir, save_format='tf')
    
    print(f"Model saved in TensorFlow format at {temp_dir}")
    
    # Create model.json manually
    model_json = {
        "format": "layers-model",
        "generatedBy": "TensorFlow.js converter (manual)",
        "convertedBy": "Python script",
        "modelTopology": json.loads(model.to_json()),
        "weightsManifest": [{
            "paths": ["group1-shard1of1.bin"],
            "weights": []
        }]
    }
    
    # Extract weights
    weights_data = []
    weight_specs = []
    
    for layer in model.layers:
        for weight in layer.weights:
            weight_np = weight.numpy()
            weights_data.append(weight_np)
            
            weight_spec = {
                "name": weight.name,
                "shape": list(weight_np.shape),
                "dtype": str(weight_np.dtype)
            }
            weight_specs.append(weight_spec)
            model_json["weightsManifest"][0]["weights"].append(weight_spec)
    
    # Save model.json
    model_json_path = os.path.join(output_dir, 'model.json')
    with open(model_json_path, 'w') as f:
        json.dump(model_json, f, indent=2)
    
    print(f"Model topology saved to {model_json_path}")
    
    # Save weights as binary
    weights_bin_path = os.path.join(output_dir, 'group1-shard1of1.bin')
    with open(weights_bin_path, 'wb') as f:
        for weight_array in weights_data:
            f.write(weight_array.astype(np.float32).tobytes())
    
    print(f"Weights saved to {weights_bin_path}")
    
    # Clean up temporary directory
    import shutil
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    
    print(f"\n✓ Conversion complete! TensorFlow.js model saved in: {output_dir}")
    print(f"  - model.json (model structure)")
    print(f"  - group1-shard1of1.bin (model weights)")
    
    return True

def use_tensorflowjs_converter(keras_model_path, output_dir):
    """
    Attempt to use the official tensorflowjs converter
    This might work if you have the right package versions
    """
    try:
        import tensorflowjs as tfjs
        
        print("Using official TensorFlow.js converter...")
        model = tf.keras.models.load_model(keras_model_path)
        tfjs.converters.save_keras_model(model, output_dir)
        print(f"✓ Conversion successful! Model saved in: {output_dir}")
        return True
        
    except ImportError:
        print("tensorflowjs not installed. Install with: pip install tensorflowjs")
        return False
    except Exception as e:
        print(f"Official converter failed with error: {e}")
        print("Falling back to manual conversion...")
        return False

if __name__ == "__main__":
    # Configuration
    KERAS_MODEL_PATH = "tank_price_model.keras"
    OUTPUT_DIR = "tfjs_model"
    
    # Check if model file exists
    if not os.path.exists(KERAS_MODEL_PATH):
        print(f"Error: Model file '{KERAS_MODEL_PATH}' not found!")
        print("Make sure you've run train_model.py first.")
        sys.exit(1)
    
    # Try official converter first, fall back to manual if it fails
    success = use_tensorflowjs_converter(KERAS_MODEL_PATH, OUTPUT_DIR)
    
    if not success:
        print("\nUsing manual conversion method...")
        success = convert_keras_to_tfjs_manual(KERAS_MODEL_PATH, OUTPUT_DIR)
    
    if success:
        print("\n" + "="*50)
        print("NEXT STEPS:")
        print("1. Copy the 'tfjs_model' folder to your Electron app")
        print("2. Load the model in JavaScript with:")
        print("   const model = await tf.loadLayersModel('path/to/tfjs_model/model.json');")
        print("3. Make predictions with:")
        print("   const prediction = model.predict(inputTensor);")
        print("="*50)