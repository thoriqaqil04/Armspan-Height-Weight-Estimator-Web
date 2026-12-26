"""
Machine Learning Models for Height and Weight Estimation
Gabungan dari train_model.py, train_weight_model.py, predict.py, dan predict_weight.py
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pickle

# ==========================================
# DATA LOADING FUNCTIONS
# ==========================================

def load_dataset(csv_file='dataset/dataset.csv'):
    """Load dataset from CSV file"""
    if not os.path.isfile(csv_file):
        print(f"Error: {csv_file} not found!")
        return None

    data_list = []
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                data_list.append({k: float(v) for k, v in row.items()})
            except ValueError as e:
                print(f"Warning: Skipping invalid row - {e}")
                continue

    return data_list

def load_height_dataset(csv_file='dataset/dataset.csv'):
    """Load dataset for height model (minimal 4 features)"""
    data_list = load_dataset(csv_file)
    if data_list and len(data_list) > 0:
        # Check if required columns exist
        sample = data_list[0]
        required_cols = ['armspan', 'torso', 'shoulder', 'hip', 'tinggi_asli']
        if all(col in sample for col in required_cols):
            return data_list
        else:
            print("Warning: Missing required columns for height model")
            return None
    return None

def load_weight_dataset(csv_file='dataset/dataset.csv'):
    """Load dataset for weight model (minimal 5 features + weight)"""
    data_list = load_dataset(csv_file)
    if data_list and len(data_list) > 0:
        # Check if weight column exists
        sample = data_list[0]
        required_cols = ['armspan', 'torso', 'shoulder', 'hip', 'tinggi_asli', 'berat_asli']
        if all(col in sample for col in required_cols):
            return data_list
        else:
            print("Warning: Missing 'berat_asli' column for weight model")
            return None
    return None

# ==========================================
# MODEL TRAINING FUNCTIONS
# ==========================================

def train_height_model(data_list=None, test_size=0.2, random_state=42):
    """Train linear regression model for height estimation

    Features: armspan, torso, shoulder, hip
    Target: tinggi_asli
    """
    if data_list is None:
        data_list = load_height_dataset()

    if not data_list or len(data_list) < 2:
        print(f"Error: Insufficient data. Need at least 2 samples, got {len(data_list) if data_list else 0}")
        return None, None

    # Extract features and target
    X = np.array([[d['armspan'], d['torso'], d['shoulder'], d['hip']] for d in data_list])
    y = np.array([d['tinggi_asli'] for d in data_list])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Calculate metrics
    mse_train = mean_squared_error(y_train, y_pred_train)
    mse_test = mean_squared_error(y_test, y_pred_test)
    rmse_train = np.sqrt(mse_train)
    rmse_test = np.sqrt(mse_test)
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)

    metrics = {
        'train': {'mse': mse_train, 'rmse': rmse_train, 'r2': r2_train, 'samples': len(X_train)},
        'test': {
            'mse': mse_test,
            'rmse': rmse_test,
            'r2': r2_test,
            'samples': len(X_test),
            'y_test': y_test,
            'y_pred': y_pred_test
        },
        'coefficients': {
            'armspan': model.coef_[0],
            'torso': model.coef_[1],
            'shoulder': model.coef_[2],
            'hip': model.coef_[3],
            'intercept': model.intercept_
        }
    }

    return model, metrics

def train_weight_model(data_list=None, test_size=0.2, random_state=42):
    """Train linear regression model for weight estimation

    Features: armspan, torso, shoulder, hip, tinggi_asli
    Target: berat_asli
    """
    if data_list is None:
        data_list = load_weight_dataset()

    if not data_list or len(data_list) < 2:
        print(f"Error: Insufficient data. Need at least 2 samples, got {len(data_list) if data_list else 0}")
        return None, None

    # Extract features and target
    X = np.array([[d['armspan'], d['torso'], d['shoulder'], d['hip'], d['tinggi_asli']] for d in data_list])
    y = np.array([d['berat_asli'] for d in data_list])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Calculate metrics
    mse_train = mean_squared_error(y_train, y_pred_train)
    mse_test = mean_squared_error(y_test, y_pred_test)
    rmse_train = np.sqrt(mse_train)
    rmse_test = np.sqrt(mse_test)
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)

    metrics = {
        'train': {'mse': mse_train, 'rmse': rmse_train, 'r2': r2_train, 'samples': len(X_train)},
        'test': {
            'mse': mse_test,
            'rmse': rmse_test,
            'r2': r2_test,
            'samples': len(X_test),
            'y_test': y_test,
            'y_pred': y_pred_test
        },
        'coefficients': {
            'armspan': model.coef_[0],
            'torso': model.coef_[1],
            'shoulder': model.coef_[2],
            'hip': model.coef_[3],
            'tinggi_asli': model.coef_[4],
            'intercept': model.intercept_
        }
    }

    return model, metrics

# ==========================================
# MODEL SAVING/LOADING FUNCTIONS
# ==========================================

def save_model(model, model_file):
    """Save trained model to pickle file"""
    try:
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)
        print(f"[OK] Model saved to {model_file}")
        return True
    except Exception as e:
        print(f"Error saving model: {e}")
        return False

def load_model(model_file):
    """Load trained model from pickle file"""
    if not os.path.isfile(model_file):
        print(f"[ERROR] Model file '{model_file}' not found!")
        return None

    try:
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        print(f"[OK] Model loaded from {model_file}")
        return model
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        return None

def load_height_model():
    """Load pre-trained height model"""
    return load_model('height_model.pkl')

def load_weight_model():
    """Load pre-trained weight model"""
    return load_model('weight_model.pkl')

# ==========================================
# PREDICTION FUNCTIONS
# ==========================================

def predict_height(armspan_cm, torso_cm, shoulder_cm, hip_cm, model=None):
    """Predict height using trained model

    Args:
        armspan_cm: Rentang lengan dalam cm
        torso_cm: Panjang torso dalam cm
        shoulder_cm: Lebar bahu dalam cm
        hip_cm: Lebar pinggul dalam cm
        model: Trained model (if None, will load from file)

    Returns:
        Predicted height in cm
    """
    if model is None:
        model = load_height_model()
        if model is None:
            return None

    # Prepare features
    features = np.array([[armspan_cm, torso_cm, shoulder_cm, hip_cm]])

    # Predict
    height_pred = model.predict(features)[0]

    return height_pred

def predict_weight(armspan_cm, torso_cm, shoulder_cm, hip_cm, height_cm, model=None):
    """Predict weight using trained model

    Args:
        armspan_cm: Rentang lengan dalam cm
        torso_cm: Panjang torso dalam cm
        shoulder_cm: Lebar bahu dalam cm
        hip_cm: Lebar pinggul dalam cm
        height_cm: Tinggi badan dalam cm
        model: Trained model (if None, will load from file)

    Returns:
        Predicted weight in kg
    """
    if model is None:
        model = load_weight_model()
        if model is None:
            return None

    # Prepare features
    features = np.array([[armspan_cm, torso_cm, shoulder_cm, hip_cm, height_cm]])

    # Predict
    weight_pred = model.predict(features)[0]

    return weight_pred

def predict_batch_height(data_list, model=None):
    """Predict height for multiple samples"""
    if model is None:
        model = load_height_model()
        if model is None:
            return None

    X = np.array([[d['armspan'], d['torso'], d['shoulder'], d['hip']] for d in data_list])
    predictions = model.predict(X)

    return predictions

def predict_batch_weight(data_list, model=None):
    """Predict weight for multiple samples"""
    if model is None:
        model = load_weight_model()
        if model is None:
            return None

    X = np.array([[d['armspan'], d['torso'], d['shoulder'], d['hip'], d['tinggi_asli']] for d in data_list])
    predictions = model.predict(X)

    return predictions

# ==========================================
# DISPLAY FUNCTIONS
# ==========================================

def print_height_results(data_list, metrics):
    """Print height training results"""
    print("\n" + "="*60)
    print("MODEL PELATIHAN - HEIGHT ESTIMATION")
    print("="*60)
    print(f"\nData Summary:")
    print(f"  Total samples: {len(data_list)}")
    print(f"  Training set: {metrics['train']['samples']} samples")
    print(f"  Test set: {metrics['test']['samples']} samples")

    print(f"\nModel Coefficients:")
    print(f"  Armspan:       {metrics['coefficients']['armspan']:8.4f}")
    print(f"  Torso:         {metrics['coefficients']['torso']:8.4f}")
    print(f"  Shoulder:      {metrics['coefficients']['shoulder']:8.4f}")
    print(f"  Hip:           {metrics['coefficients']['hip']:8.4f}")
    print(f"  Intercept:     {metrics['coefficients']['intercept']:8.4f}")

    print(f"\nTraining Performance:")
    print(f"  MSE:  {metrics['train']['mse']:8.4f}")
    print(f"  RMSE: {metrics['train']['rmse']:8.4f}")
    print(f"  R²:   {metrics['train']['r2']:8.4f}")

    print(f"\nTest Performance:")
    print(f"  MSE:  {metrics['test']['mse']:8.4f}")
    print(f"  RMSE: {metrics['test']['rmse']:8.4f}")
    print(f"  R²:   {metrics['test']['r2']:8.4f}")

    print("\n" + "="*60 + "\n")

def print_weight_results(data_list, metrics):
    """Print weight training results"""
    print("\n" + "="*60)
    print("MODEL PELATIHAN - WEIGHT ESTIMATION")
    print("="*60)
    print(f"\nData Summary:")
    print(f"  Total samples: {len(data_list)}")
    print(f"  Training set: {metrics['train']['samples']} samples")
    print(f"  Test set: {metrics['test']['samples']} samples")

    print(f"\nModel Coefficients:")
    print(f"  Armspan:       {metrics['coefficients']['armspan']:8.4f}")
    print(f"  Torso:         {metrics['coefficients']['torso']:8.4f}")
    print(f"  Shoulder:      {metrics['coefficients']['shoulder']:8.4f}")
    print(f"  Hip:           {metrics['coefficients']['hip']:8.4f}")
    print(f"  Height:        {metrics['coefficients']['tinggi_asli']:8.4f}")
    print(f"  Intercept:     {metrics['coefficients']['intercept']:8.4f}")

    print(f"\nTraining Performance:")
    print(f"  MSE:  {metrics['train']['mse']:8.4f}")
    print(f"  RMSE: {metrics['train']['rmse']:8.4f}")
    print(f"  R²:   {metrics['train']['r2']:8.4f}")

    print(f"\nTest Performance:")
    print(f"  MSE:  {metrics['test']['mse']:8.4f}")
    print(f"  RMSE: {metrics['test']['rmse']:8.4f}")
    print(f"  R²:   {metrics['test']['r2']:8.4f}")

    print("\n" + "="*60 + "\n")

# ==========================================
# PLOTTING FUNCTIONS
# ==========================================

def plot_scatter(data_list, x_feature, y_feature, title=None, xlabel=None, ylabel=None, save_file=None):
    """Plot scatter data and optionally save the figure."""
    if not data_list:
        print(f"Warning: Tidak ada data untuk plotting '{title}'")
        return

    x = [d[x_feature] for d in data_list]
    y = [d[y_feature] for d in data_list]

    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, c='tab:blue', alpha=0.7, edgecolors='w', s=80)
    plt.title(title or f"{xlabel or x_feature} vs {ylabel or y_feature}")
    plt.xlabel(xlabel or x_feature)
    plt.ylabel(ylabel or y_feature)
    plt.grid(True, linestyle='--', alpha=0.4)

    if save_file:
        plt.savefig(save_file, dpi=150, bbox_inches='tight')
        print(f"[OK] Plot saved to {save_file}")

    plt.show()
    plt.close()


def plot_height_data(data_list):
    """Plot dataset relationships relevant to height prediction."""
    plot_scatter(
        data_list,
        'armspan',
        'tinggi_asli',
        title='Armspan vs Tinggi Asli',
        xlabel='Armspan (cm)',
        ylabel='Tinggi Asli (cm)',
        save_file='height_armspan_vs_tinggi.png'
    )
    plot_scatter(
        data_list,
        'torso',
        'tinggi_asli',
        title='Torso vs Tinggi Asli',
        xlabel='Torso (cm)',
        ylabel='Tinggi Asli (cm)',
        save_file='height_torso_vs_tinggi.png'
    )


def plot_weight_data(data_list):
    """Plot dataset relationships relevant to weight prediction."""
    plot_scatter(
        data_list,
        'armspan',
        'berat_asli',
        title='Armspan vs Berat Asli',
        xlabel='Armspan (cm)',
        ylabel='Berat Asli (kg)',
        save_file='weight_armspan_vs_berat.png'
    )
    plot_scatter(
        data_list,
        'tinggi_asli',
        'berat_asli',
        title='Tinggi Asli vs Berat Asli',
        xlabel='Tinggi Asli (cm)',
        ylabel='Berat Asli (kg)',
        save_file='weight_tinggi_vs_berat.png'
    )


def plot_regression_evaluation(y_test, y_pred, title_prefix, save_prefix):
    """Plot regression evaluation metrics: predicted vs actual and residuals."""
    if y_test is None or y_pred is None:
        print(f"Warning: no evaluation data for {title_prefix}")
        return

    residuals = y_test - y_pred

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, c='tab:green', alpha=0.7, edgecolors='w', s=80)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
    plt.title(f'{title_prefix}: Predicted vs Actual')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.grid(True, linestyle='--', alpha=0.4)
    pred_actual_file = f'{save_prefix}_predicted_vs_actual.png'
    plt.savefig(pred_actual_file, dpi=150, bbox_inches='tight')
    print(f"[OK] Plot saved to {pred_actual_file}")
    plt.show()
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.hist(residuals, bins=20, color='tab:orange', edgecolor='k', alpha=0.8)
    plt.title(f'{title_prefix}: Residuals Distribution')
    plt.xlabel('Residual (Actual - Predicted)')
    plt.ylabel('Frequency')
    plt.grid(True, linestyle='--', alpha=0.4)
    residual_file = f'{save_prefix}_residuals_hist.png'
    plt.savefig(residual_file, dpi=150, bbox_inches='tight')
    print(f"[OK] Plot saved to {residual_file}")
    plt.show()
    plt.close()


def plot_regression_heatmap(y_test, y_pred, title_prefix, save_prefix, bins=10):
    """Plot actual vs predicted values as a heatmap matrix."""
    if y_test is None or y_pred is None:
        print(f"Warning: no heatmap data for {title_prefix}")
        return

    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)

    if len(y_test) == 0 or len(y_pred) == 0:
        print(f"Warning: no heatmap data for {title_prefix}")
        return

    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    edges = np.linspace(min_val, max_val, bins + 1)
    heatmap, xedges, yedges = np.histogram2d(y_test, y_pred, bins=[edges, edges])

    plt.figure(figsize=(8, 6))
    im = plt.imshow(
        heatmap.T,
        origin='lower',
        cmap='Blues',
        extent=[edges[0], edges[-1], edges[0], edges[-1]],
        aspect='auto'
    )
    plt.title(f'{title_prefix}: Actual vs Predicted Heatmap')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.colorbar(im, label='Count')
    plt.grid(False)

    heatmap_file = f'{save_prefix}_heatmap.png'
    plt.savefig(heatmap_file, dpi=150, bbox_inches='tight')
    print(f"[OK] Plot saved to {heatmap_file}")
    plt.show()
    plt.close()


def plot_height_evaluation(metrics):
    """Plot height regression evaluation."""
    plot_regression_evaluation(
        metrics['test']['y_test'],
        metrics['test']['y_pred'],
        'Height Model',
        'height_evaluation'
    )
    plot_regression_heatmap(
        metrics['test']['y_test'],
        metrics['test']['y_pred'],
        'Height Model',
        'height_evaluation'
    )


def plot_weight_evaluation(metrics):
    """Plot weight regression evaluation."""
    plot_regression_evaluation(
        metrics['test']['y_test'],
        metrics['test']['y_pred'],
        'Weight Model',
        'weight_evaluation'
    )
    plot_regression_heatmap(
        metrics['test']['y_test'],
        metrics['test']['y_pred'],
        'Weight Model',
        'weight_evaluation'
    )

# ==========================================
# MAIN TRAINING FUNCTIONS
# ==========================================

def train_all_models():
    """Train both height and weight models"""
    print("Training Height Model...")
    height_data = load_height_dataset()
    if height_data:
        height_model, height_metrics = train_height_model(height_data)
        if height_model and height_metrics:
            print_height_results(height_data, height_metrics)
            save_model(height_model, 'height_model.pkl')
            plot_height_data(height_data)
            plot_height_evaluation(height_metrics)

    print("\nTraining Weight Model...")
    weight_data = load_weight_dataset()
    if weight_data:
        weight_model, weight_metrics = train_weight_model(weight_data)
        if weight_model and weight_metrics:
            print_weight_results(weight_data, weight_metrics)
            save_model(weight_model, 'weight_model.pkl')
            plot_weight_data(weight_data)
            plot_weight_evaluation(weight_metrics)
    else:
        print("Weight data not available - skipping weight model training")

# ==========================================
# DEMO FUNCTIONS
# ==========================================

def demo_height_prediction():
    """Demo height prediction examples"""
    model = load_height_model()
    if model:
        print("\n" + "="*60)
        print("HEIGHT PREDICTION EXAMPLES")
        print("="*60 + "\n")

        examples = [
            {'name': 'Person 1', 'armspan': 165, 'torso': 47, 'shoulder': 33, 'hip': 15},
            {'name': 'Person 2', 'armspan': 180, 'torso': 50, 'shoulder': 36, 'hip': 18},
            {'name': 'Person 3', 'armspan': 155, 'torso': 43, 'shoulder': 30, 'hip': 13},
        ]

        for example in examples:
            pred = predict_height(
                example['armspan'],
                example['torso'],
                example['shoulder'],
                example['hip'],
                model
            )
            print(f"{example['name']}:")
            print(f"  Armspan: {example['armspan']:6.1f} cm")
            print(f"  Torso:   {example['torso']:6.1f} cm")
            print(f"  Shoulder:{example['shoulder']:6.1f} cm")
            print(f"  Hip:     {example['hip']:6.1f} cm")
            print(f"  → Predicted Height: {pred:.2f} cm\n")

        print("="*60 + "\n")

def demo_weight_prediction():
    """Demo weight prediction examples"""
    model = load_weight_model()
    if model:
        print("\n" + "="*60)
        print("WEIGHT PREDICTION EXAMPLES")
        print("="*60 + "\n")

        examples = [
            {'name': 'Person 1', 'armspan': 165, 'torso': 47, 'shoulder': 33, 'hip': 15, 'height': 165},
            {'name': 'Person 2', 'armspan': 180, 'torso': 50, 'shoulder': 36, 'hip': 18, 'height': 178},
            {'name': 'Person 3', 'armspan': 155, 'torso': 43, 'shoulder': 30, 'hip': 13, 'height': 154},
        ]

        for example in examples:
            pred = predict_weight(
                example['armspan'],
                example['torso'],
                example['shoulder'],
                example['hip'],
                example['height'],
                model
            )
            print(f"{example['name']}:")
            print(f"  Armspan:  {example['armspan']:6.1f} cm")
            print(f"  Torso:    {example['torso']:6.1f} cm")
            print(f"  Shoulder: {example['shoulder']:6.1f} cm")
            print(f"  Hip:      {example['hip']:6.1f} cm")
            print(f"  Height:   {example['height']:6.1f} cm")
            print(f"  → Predicted Weight: {pred:.2f} kg\n")

        print("="*60 + "\n")

if __name__ == "__main__":
    print("Training models...\n")

    # Train model
    train_all_models()

    # Demo prediksi
    print("\nDemo Predictions:")
    demo_height_prediction()
    demo_weight_prediction()                                                                                                                                                                                                                                                                                                                                                                                                                                                                            