"""
Test script to verify model loading and usage
"""

import os
import pickle
import numpy as np

def test_model_loading():
    """Test if model can be loaded and used for prediction"""
    print("Testing model loading...")

    # Check if model file exists
    model_file = 'height_model.pkl'
    if not os.path.isfile(model_file):
        print(f"❌ Model file '{model_file}' not found!")
        return False

    # Load model
    try:
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        print(f"✅ Model loaded successfully from {model_file}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

    # Check model properties
    print(f"Model type: {type(model).__name__}")
    print(f"Coefficients shape: {model.coef_.shape}")
    print(f"Intercept: {model.intercept_:.4f}")

    # Test prediction
    test_data = np.array([
        [165, 47, 33, 15],  # Person 1
        [180, 50, 36, 18],  # Person 2
        [155, 43, 30, 13],  # Person 3
    ])

    try:
        predictions = model.predict(test_data)
        print("\n✅ Model prediction test:")
        for i, pred in enumerate(predictions):
            print(f"  Test {i+1}: {pred:.2f} cm")
        return True
    except Exception as e:
        print(f"❌ Error making prediction: {e}")
        return False

def test_main_import():
    """Test importing main.py without running the main loop"""
    print("\nTesting main.py import...")

    try:
        # Import main but prevent it from running the main loop
        import sys
        original_argv = sys.argv
        sys.argv = ['main.py', '--test']  # Fake argument to prevent main loop

        import main

        # Check if model is loaded
        if hasattr(main, 'model') and main.model is not None:
            print("✅ Model is loaded in main.py")
            print(f"Model type: {type(main.model).__name__}")
            return True
        else:
            print("❌ Model is not loaded in main.py")
            return False

    except Exception as e:
        print(f"❌ Error importing main.py: {e}")
        return False
    finally:
        sys.argv = original_argv

if __name__ == "__main__":
    print("="*50)
    print("MODEL VERIFICATION TEST")
    print("="*50)

    success1 = test_model_loading()
    success2 = test_main_import()

    print("\n" + "="*50)
    if success1 and success2:
        print("🎉 ALL TESTS PASSED - Model is ready for use!")
        print("The ML model will be used for height estimation in main.py")
    else:
        print("❌ SOME TESTS FAILED - Check the issues above")
    print("="*50)