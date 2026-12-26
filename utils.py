import numpy as np

def calculate_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def calculate_scale(marker_pixel, marker_cm):
    return marker_cm / marker_pixel

def estimate_height(armspan_pixel, scale, features=None):
    armspan_cm = armspan_pixel * scale

    if features is None:
        return armspan_cm

    torso = features.get('torso_length', 0)
    shoulder = features.get('shoulder_width', 0)
    hip = features.get('hip_width', 0)

    if armspan_cm == 0:
        return 0

    torso_ratio = torso / armspan_cm
    shoulder_ratio = shoulder / armspan_cm
    hip_ratio = hip / armspan_cm

    height = armspan_cm
    height += (torso_ratio - 0.28) * 60
    height += (shoulder_ratio - 0.22) * 40
    height += (hip_ratio - 0.20) * 30

    return height

def extract_body_features(pose_landmarks, scale, frame_shape):
    """
    Extract body features from MediaPipe pose landmarks.
    Returns features in cm: shoulder_width, torso_length, hips_width.
    """
    h, w = frame_shape[:2]
    landmarks = pose_landmarks.landmark
    
    # Shoulder width: distance between left and right shoulder
    left_shoulder = landmarks[11]  # LEFT_SHOULDER
    right_shoulder = landmarks[12]  # RIGHT_SHOULDER
    shoulder_width_pixel = calculate_distance(
        (int(left_shoulder.x * w), int(left_shoulder.y * h)),
        (int(right_shoulder.x * w), int(right_shoulder.y * h))
    )
    shoulder_width_cm = shoulder_width_pixel * scale
    
    # Torso length: average distance from shoulders to hips
    left_hip = landmarks[23]  # LEFT_HIP
    right_hip = landmarks[24]  # RIGHT_HIP
    shoulder_center_px = (
        int((left_shoulder.x + right_shoulder.x) / 2 * w),
        int((left_shoulder.y + right_shoulder.y) / 2 * h)
    )

    hip_center_px = (
        int((left_hip.x + right_hip.x) / 2 * w),
        int((left_hip.y + right_hip.y) / 2 * h)
    )

    torso_length_pixel = calculate_distance(shoulder_center_px, hip_center_px)
    torso_length_cm = torso_length_pixel * scale

    # Hips width: distance between left and right hip
    hips_width_pixel = calculate_distance(
        (int(left_hip.x * w), int(left_hip.y * h)),
        (int(right_hip.x * w), int(right_hip.y * h))
    )
    hips_width_cm = hips_width_pixel * scale

    return {
        'shoulder_width': shoulder_width_cm,
        'torso_length': torso_length_cm,
        'hip_width': hips_width_cm   # <-- diubah
    }
