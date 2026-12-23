import json
import os
import pickle
import time
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from utils import extract_landmarks

MODEL_FILE = "sign_model.pkl"

st.set_page_config(page_title="Hand-Sign to Text Translator", layout="wide")
st.title("Hand-Sign to Text Translator")
st.caption("Real-time sign recognition using MediaPipe Hands + Random Forest")

if "sentence" not in st.session_state:
    st.session_state.sentence = ""
if "speak_trigger" not in st.session_state:
    st.session_state.speak_trigger = False

if not os.path.exists(MODEL_FILE):
    st.error(
        f"`{MODEL_FILE}` not found. Run `python 1_collect_data.py` to record signs "
        "and `python 2_train_model.py` to train your model first."
    )
    st.stop()

with open(MODEL_FILE, "rb") as f:
    saved = pickle.load(f)
model = saved["model"]
labels = saved["labels"]

st.sidebar.header("Controls")
run_camera = st.sidebar.checkbox("Start Camera", value=False)
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.50, 0.95, 0.80, 0.05)
hold_seconds = st.sidebar.slider("Hold Time to Add Sign (sec)", 0.5, 2.5, 1.0, 0.1)

st.sidebar.markdown("---")
st.sidebar.subheader("Supported Signs")
st.sidebar.write(", ".join(f"`{lbl}`" for lbl in labels))

col_cam, col_out = st.columns([3, 2])

with col_cam:
    frame_placeholder = st.empty()

with col_out:
    st.subheader("Live Detection")
    metric_placeholder = st.empty()

    st.subheader("Translated Text")
    text_placeholder = st.empty()

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Space", use_container_width=True):
        st.session_state.sentence += " "
    if b2.button("Backspace", use_container_width=True):
        st.session_state.sentence = st.session_state.sentence[:-1]
    if b3.button("Clear", use_container_width=True):
        st.session_state.sentence = ""
    if b4.button("Speak", type="primary", use_container_width=True):
        st.session_state.speak_trigger = True

    if st.session_state.speak_trigger and st.session_state.sentence.strip():
        safe_text = json.dumps(st.session_state.sentence.strip())
        components.html(
            f"""
            <script>
                window.speechSynthesis.cancel();
                const msg = new SpeechSynthesisUtterance({safe_text});
                window.speechSynthesis.speak(msg);
            </script>
            """,
            height=0,
        )
        st.session_state.speak_trigger = False


def render_sentence():
    display_text = st.session_state.sentence or "Show a sign to start typing..."
    text_placeholder.markdown(
        f"""
        <div style="
            padding: 16px;
            border-radius: 8px;
            background-color: #1e293b;
            color: #f8fafc;
            font-size: 26px;
            min-height: 90px;
            letter-spacing: 1px;
            word-wrap: break-word;
        ">{display_text}</div>
        """,
        unsafe_allow_html=True,
    )


render_sentence()

if run_camera:
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    last_candidate = None
    hold_start = 0.0
    cooldown_until = 0.0

    try:
        while run_camera and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.warning("Could not read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            detected_label = "No Hand"
            confidence = 0.0
            now = time.time()

            if result.multi_hand_landmarks:
                hand_lms = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)

                features = np.array(extract_landmarks(hand_lms)).reshape(1, -1)
                probs = model.predict_proba(features)[0]
                best_idx = int(np.argmax(probs))
                confidence = float(probs[best_idx])
                candidate = model.classes_[best_idx]

                if confidence >= confidence_threshold:
                    detected_label = candidate
                    if now >= cooldown_until:
                        if candidate == last_candidate:
                            elapsed = now - hold_start
                            progress = min(elapsed / hold_seconds, 1.0)

                            bar_w = int(200 * progress)
                            cv2.rectangle(frame, (15, 65), (215, 85), (50, 50, 50), -1)
                            cv2.rectangle(frame, (15, 65), (15 + bar_w, 85), (0, 255, 120), -1)

                            if elapsed >= hold_seconds:
                                sep = " " if len(candidate) > 1 and st.session_state.sentence else ""
                                st.session_state.sentence += sep + candidate
                                render_sentence()
                                last_candidate = None
                                cooldown_until = now + 1.0
                        else:
                            last_candidate = candidate
                            hold_start = now
                else:
                    detected_label = "Low Confidence"
                    last_candidate = None
            else:
                last_candidate = None

            cv2.putText(
                frame,
                f"{detected_label} ({confidence * 100:.0f}%)",
                (15, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 120) if confidence >= confidence_threshold else (0, 180, 255),
                2,
            )

            frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
            metric_placeholder.metric("Detected Sign", detected_label, f"{confidence * 100:.1f}% confidence")
    finally:
        cap.release()
        hands.close()
else:
    frame_placeholder.info("Check **Start Camera** in the sidebar to begin live translation.")
    metric_placeholder.metric("Detected Sign", "Idle", "Camera off")
