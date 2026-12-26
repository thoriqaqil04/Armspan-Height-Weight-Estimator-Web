"""
HW Estimation System - Flask Web App
Konversi dari Tkinter + OpenCV ke Flask + Web Browser
"""

from flask import Flask, render_template, Response, request, jsonify, send_from_directory
import cv2
import mediapipe as mp
import cv2.aruco as aruco
import numpy as np
import base64
import csv
import os
import json
import threading
import time

from utils import calculate_distance, calculate_scale, estimate_height, extract_body_features
from ml_models import (
    load_height_model, load_weight_model,
    predict_height, predict_weight,
    train_height_model, train_weight_model,
    save_model, load_dataset
)
from marker_aruco.marker_config import MARKER_SIZE_CM

app = Flask(__name__)

@app.route('/bg.png')
def bg_image():
    return send_from_directory(os.path.dirname(__file__), 'bg.png')

# ── MediaPipe & ArUco Setup ──────────────────────────────────────────────────
mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils

aruco_dict  = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
parameters  = aruco.DetectorParameters()
detector    = aruco.ArucoDetector(aruco_dict, parameters)

# ── Model State ──────────────────────────────────────────────────────────────
height_model = None
weight_model = None

def load_models():
    global height_model, weight_model
    # Coba load dari file pkl dulu
    height_model = load_height_model()
    weight_model = load_weight_model()
    # Kalau tidak ada, train dari dataset
    if height_model is None and os.path.isfile('dataset/dataset.csv'):
        data = load_dataset('dataset/dataset.csv')
        if data and len(data) >= 2:
            height_model, _ = train_height_model(data)
            if height_model:
                save_model(height_model, 'height_model.pkl')
    if weight_model is None and os.path.isfile('dataset/dataset.csv'):
        data = load_dataset('dataset/dataset.csv')
        weight_data = [d for d in data if 'berat_asli' in d] if data else []
        if len(weight_data) >= 2:
            weight_model, _ = train_weight_model(weight_data)
            if weight_model:
                save_model(weight_model, 'weight_model.pkl')

load_models()

# ── Core Processing ──────────────────────────────────────────────────────────
def process_frame(frame):
    """
    Proses 1 frame: deteksi pose + ArUco + hitung armspan + estimasi TB/BB.
    Return: (annotated_frame, result_dict)
    """
    global height_model, weight_model

    holistic = mp_holistic.Holistic(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results   = holistic.process(image_rgb)
    holistic.close()

    frame_out = frame.copy()
    h, w, _   = frame.shape

    # Gambar skeleton
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame_out, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=3),
            mp_drawing.DrawingSpec(color=(255,255,255), thickness=1)
        )
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(frame_out, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(frame_out, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

    # Hitung armspan
    armspan_pixel = None
    p1 = p2 = None
    if results.left_hand_landmarks and results.right_hand_landmarks:
        l_tip = results.left_hand_landmarks.landmark[12]
        r_tip = results.right_hand_landmarks.landmark[12]
        p1 = (int(l_tip.x * w), int(l_tip.y * h))
        p2 = (int(r_tip.x * w), int(r_tip.y * h))
        armspan_pixel = calculate_distance(p1, p2)
    elif results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        p1 = (int(lm[mp_holistic.PoseLandmark.LEFT_WRIST].x * w),
              int(lm[mp_holistic.PoseLandmark.LEFT_WRIST].y * h))
        p2 = (int(lm[mp_holistic.PoseLandmark.RIGHT_WRIST].x * w),
              int(lm[mp_holistic.PoseLandmark.RIGHT_WRIST].y * h))
        armspan_pixel = calculate_distance(p1, p2)

    # ArUco marker
    corners, ids, _ = detector.detectMarkers(frame)
    marker_pixel = None
    if ids is not None:
        for corner in corners:
            pts = corner[0]
            marker_pixel = calculate_distance(pts[0], pts[1])
            cv2.polylines(frame_out, [pts.astype(int)], True, (0, 255, 255), 2)

    # Kalkulasi
    result = {
        'pose_detected':   results.pose_landmarks is not None,
        'marker_detected': marker_pixel is not None,
        'armspan_cm':      None,
        'torso_cm':        None,
        'shoulder_cm':     None,
        'hip_cm':          None,
        'height_cm':       None,
        'weight_kg':       None,
        'method':          'none',
    }

    if armspan_pixel and marker_pixel:
        scale      = calculate_scale(marker_pixel, MARKER_SIZE_CM)
        armspan_cm = armspan_pixel * scale
        result['armspan_cm'] = round(armspan_cm, 1)

        features = None
        torso = shoulder = hip = 0.0
        if results.pose_landmarks:
            features = extract_body_features(results.pose_landmarks, scale, frame.shape)
            torso    = features['torso_length']
            shoulder = features['shoulder_width']
            hip      = features['hip_width']
            result['torso_cm']    = round(torso, 1)
            result['shoulder_cm'] = round(shoulder, 1)
            result['hip_cm']      = round(hip, 1)

        # Estimasi tinggi
        if height_model and features and torso > 0 and shoulder > 0 and hip > 0:
            pred = height_model.predict(np.array([[armspan_cm, torso, shoulder, hip]]))
            estimated_height = pred[0]
            result['method'] = 'ML'
        else:
            estimated_height = estimate_height(armspan_pixel, scale, features)
            result['method'] = 'geometric'
        estimated_height += 3.0
        result['height_cm'] = round(estimated_height, 1)

        # Estimasi berat
        if weight_model and estimated_height > 0:
            try:
                w_pred = predict_weight(armspan_cm, torso, shoulder, hip, estimated_height, weight_model)
                result['weight_kg'] = round(w_pred - 5.0, 1)
            except Exception:
                pass

        # Gambar garis armspan
        if p1 and p2:
            cv2.line(frame_out, p1, p2, (255, 0, 0), 2)
            mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2 - 15)
            cv2.putText(frame_out, f"{armspan_cm:.1f} cm", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return frame_out, result


# ── Camera Stream ─────────────────────────────────────────────────────────────
camera_state = {
    'active': False,
    'cap': None,
    'latest_result': None,
    'lock': threading.Lock()
}

holistic_live = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def gen_frames():
    global camera_state, height_model, weight_model, holistic_live

    cap = cv2.VideoCapture(0)
    camera_state['cap'] = cap

    if not cap.isOpened():
        return

    camera_state['active'] = True

    while camera_state['active']:
        ret, frame = cap.read()
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results   = holistic_live.process(image_rgb)

        frame_out = frame.copy()
        h, w, _   = frame.shape

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame_out, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255,255,255), thickness=1)
            )
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(frame_out, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(frame_out, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        armspan_pixel = None
        p1 = p2 = None
        if results.left_hand_landmarks and results.right_hand_landmarks:
            l_tip = results.left_hand_landmarks.landmark[12]
            r_tip = results.right_hand_landmarks.landmark[12]
            p1 = (int(l_tip.x * w), int(l_tip.y * h))
            p2 = (int(r_tip.x * w), int(r_tip.y * h))
            armspan_pixel = calculate_distance(p1, p2)
        elif results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            p1 = (int(lm[mp_holistic.PoseLandmark.LEFT_WRIST].x * w),
                  int(lm[mp_holistic.PoseLandmark.LEFT_WRIST].y * h))
            p2 = (int(lm[mp_holistic.PoseLandmark.RIGHT_WRIST].x * w),
                  int(lm[mp_holistic.PoseLandmark.RIGHT_WRIST].y * h))
            armspan_pixel = calculate_distance(p1, p2)

        corners, ids, _ = detector.detectMarkers(frame)
        marker_pixel = None
        if ids is not None:
            for corner in corners:
                pts = corner[0]
                marker_pixel = calculate_distance(pts[0], pts[1])
                cv2.polylines(frame_out, [pts.astype(int)], True, (0,255,255), 2)

        live_result = {
            'pose_detected':   results.pose_landmarks is not None,
            'marker_detected': marker_pixel is not None,
            'armspan_cm': None, 'torso_cm': None,
            'shoulder_cm': None, 'hip_cm': None,
            'height_cm': None, 'weight_kg': None, 'method': 'none'
        }

        if armspan_pixel and marker_pixel:
            scale      = calculate_scale(marker_pixel, MARKER_SIZE_CM)
            armspan_cm = armspan_pixel * scale
            live_result['armspan_cm'] = round(armspan_cm, 1)

            features = None
            torso = shoulder = hip = 0.0
            if results.pose_landmarks:
                features = extract_body_features(results.pose_landmarks, scale, frame.shape)
                torso    = features['torso_length']
                shoulder = features['shoulder_width']
                hip      = features['hip_width']
                live_result['torso_cm']    = round(torso, 1)
                live_result['shoulder_cm'] = round(shoulder, 1)
                live_result['hip_cm']      = round(hip, 1)

            if height_model and features and torso > 0 and shoulder > 0 and hip > 0:
                pred = height_model.predict(np.array([[armspan_cm, torso, shoulder, hip]]))
                est_h = pred[0]
                live_result['method'] = 'ML'
            else:
                est_h = estimate_height(armspan_pixel, scale, features)
                live_result['method'] = 'geometric'
            est_h += 3.0
            live_result['height_cm'] = round(est_h, 1)

            if weight_model and est_h > 0:
                try:
                    w_pred = predict_weight(armspan_cm, torso, shoulder, hip, est_h, weight_model)
                    live_result['weight_kg'] = round(w_pred - 5.0, 1)
                except Exception:
                    pass

            if p1 and p2:
                cv2.line(frame_out, p1, p2, (255,0,0), 2)
                mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2 - 15)
                cv2.putText(frame_out, f"{armspan_cm:.1f} cm", mid,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        with camera_state['lock']:
            camera_state['latest_result'] = live_result

        _, buffer = cv2.imencode('.jpg', frame_out, [cv2.IMWRITE_JPEG_QUALITY, 80])
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()
    camera_state['active'] = False
    camera_state['cap'] = None


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/live_result')
def live_result():
    with camera_state['lock']:
        result = camera_state['latest_result'] or {}
    return jsonify(result)

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    camera_state['active'] = False
    if camera_state['cap']:
        camera_state['cap'].release()
    return jsonify({'status': 'stopped'})

@app.route('/analyze_image', methods=['POST'])
def analyze_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file  = request.files['image']
    npimg = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({'error': 'Invalid image'}), 400

    frame_out, result = process_frame(frame)

    _, buffer  = cv2.imencode('.jpg', frame_out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64    = base64.b64encode(buffer).decode('utf-8')
    result['annotated_image'] = img_b64

    return jsonify(result)

@app.route('/capture_frame', methods=['POST'])
def capture_frame():
    """Ambil snapshot dari live camera dan proses"""
    with camera_state['lock']:
        result = camera_state['latest_result']
    if result:
        return jsonify({'status': 'ok', 'result': result})
    return jsonify({'status': 'no_data', 'result': {}})

@app.route('/save_data', methods=['POST'])
def save_data():
    global height_model, weight_model
    data = request.json

    required = ['armspan_cm', 'torso_cm', 'shoulder_cm', 'hip_cm', 'tinggi_asli']
    if not all(k in data for k in required):
        return jsonify({'error': 'Data tidak lengkap'}), 400

    os.makedirs('dataset', exist_ok=True)
    csv_file    = 'dataset/dataset.csv'
    file_exists = os.path.isfile(csv_file)

    row = {
        'armspan':    float(data['armspan_cm']),
        'torso':      float(data['torso_cm']),
        'shoulder':   float(data['shoulder_cm']),
        'hip':        float(data['hip_cm']),
        'tinggi_asli': float(data['tinggi_asli'])
    }
    if data.get('berat_asli'):
        row['berat_asli'] = float(data['berat_asli'])

    fieldnames = list(row.keys())
    with open(csv_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists or os.path.getsize(csv_file) == 0:
            writer.writeheader()
        writer.writerow(row)

    # Retrain
    all_data = load_dataset(csv_file)
    if all_data and len(all_data) >= 2:
        height_model, _ = train_height_model(all_data)
        if height_model:
            save_model(height_model, 'height_model.pkl')

    weight_data = [d for d in (all_data or []) if 'berat_asli' in d]
    if len(weight_data) >= 2:
        weight_model, _ = train_weight_model(weight_data)
        if weight_model:
            save_model(weight_model, 'weight_model.pkl')

    # Count samples
    count = sum(1 for _ in open(csv_file)) - 1

    return jsonify({
        'status':       'saved',
        'sample_count': count,
        'height_model': height_model is not None,
        'weight_model': weight_model is not None
    })

@app.route('/status')
def status():
    count = 0
    csv_file = 'dataset/dataset.csv'
    if os.path.isfile(csv_file):
        try:
            count = sum(1 for _ in open(csv_file)) - 1
        except Exception:
            pass
    return jsonify({
        'height_model': height_model is not None,
        'weight_model': weight_model is not None,
        'sample_count': count,
        'marker_size_cm': MARKER_SIZE_CM
    })

if __name__ == '__main__':
    # host='0.0.0.0' agar bisa diakses dari HP di jaringan yang sama
    app.run(host='0.0.0.0', port=5000, debug=False)
