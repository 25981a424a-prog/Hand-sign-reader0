import numpy as np


def extract_landmarks(hand_landmarks):
    """
    Converts 21 MediaPipe hand landmarks into 42 wrist-relative,
    scale-normalized (x, y) coordinates.
    """
    coords = []
    base_x = hand_landmarks.landmark[0].x
    base_y = hand_landmarks.landmark[0].y

    for lm in hand_landmarks.landmark:
        coords.append(lm.x - base_x)
        coords.append(lm.y - base_y)

    max_val = max(abs(v) for v in coords) or 1.0
    normalized = [v / max_val for v in coords]
    return normalized


def flip_landmarks_x(coords):
    """
    Mirrors x-coordinates so right-hand samples also train left-hand recognition.
    """
    flipped = list(coords)
    for i in range(0, len(flipped), 2):
        flipped[i] = -flipped[i]
    return flipped
