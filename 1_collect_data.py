import csv
import os
import cv2
import mediapipe as mp
from utils import extract_landmarks

DATA_FILE = "hand_landmarks.csv"


def init_csv():
    if not os.path.exists(DATA_FILE):
        header = ["label"] + [
            f"{axis}{i}" for i in range(21) for axis in ("x", "y")
        ]
        with open(DATA_FILE, mode="w", newline="") as f:
            csv.writer(f).writerow(header)


def main():
    init_csv()
    label = input("Enter sign label (e.g., A, B, HELLO): ").strip().upper()
    if not label:
        print("Label cannot be empty.")
        return

    try:
        target_samples = int(input("Number of samples to capture (default 100): ") or 100)
    except ValueError:
        target_samples = 100

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    capturing = False
    collected = 0
    print("Webcam opened. Press 'S' to start capturing, 'Q' to quit.")

    with open(DATA_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)

        while collected < target_samples:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                hand_lms = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

                if capturing:
                    features = extract_landmarks(hand_lms)
                    writer.writerow([label] + features)
                    collected += 1

            status = (
                f"CAPTURING '{label}': {collected}/{target_samples}"
                if capturing
                else f"Ready for '{label}' - Press 'S' to start, 'Q' to quit"
            )
            color = (0, 255, 0) if capturing else (0, 200, 255)
            cv2.putText(frame, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            cv2.imshow("Hand-Sign Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                capturing = True
            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print(f"Saved {collected} samples for '{label}' to {DATA_FILE}.")


if __name__ == "__main__":
    main()
