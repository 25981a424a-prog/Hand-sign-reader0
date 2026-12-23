# Simple Hand-Sign to Text Translator (IGNITE 2026)

A real-time hand-sign translator using MediaPipe Hands (21 landmarks), Scikit-learn Random Forest, and Streamlit.

## Setup & Run

1. Install dependencies:
   pip install -r requirements.txt

2. Collect hand-sign samples (run once per sign, e.g., A, B, C, L, O, V, Y):
   python 1_collect_data.py

3. Train the model:
   python 2_train_model.py

4. Launch the web app:
   streamlit run 3_app.py
