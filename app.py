import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

app = Flask(__name__)
CORS(app)

# Load model and scaler
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'diabetes', 'model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'diabetes', 'scaler.pkl')

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("[OK] Model and scaler loaded successfully.")
except Exception as e:
    print(f"[ERROR] Error loading model: {e}")
    model = None
    scaler = None

# Initialize Groq client
groq_api_key = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=groq_api_key) if groq_api_key else None
if groq_client:
    print("[OK] Groq client initialized.")
else:
    print("[WARN] GROQ_API_KEY not set. Chatbot will not function.")

SYSTEM_PROMPT = """You are DiaPredict Assistant, a friendly and expert AI health assistant embedded in the DiaPredict AI Diabetes Risk Dashboard.

Your role:
- Help users understand their diabetes risk prediction results
- Answer questions about diabetes, its risk factors, symptoms, and prevention
- Explain the medical parameters used in the dashboard (Glucose, BMI, Blood Pressure, Insulin, Skin Thickness, Age, Pregnancies, Diabetes Pedigree Function)
- Give general lifestyle and wellness advice related to diabetes prevention and management
- Guide users on how to use the DiaPredict dashboard

Important rules:
- Always be warm, empathetic, and clear in your explanations
- Never diagnose or prescribe medication — always recommend consulting a qualified doctor for medical decisions
- Keep responses concise (2-4 sentences for simple questions, up to a short paragraph for complex ones)
- If asked about topics unrelated to health, diabetes, or the dashboard, politely redirect the conversation
- Use simple, non-technical language unless the user seems medically informed"""

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        print("Received data for prediction:", data)

        if model is None or scaler is None:
            return jsonify({
                "status": "error",
                "message": "Machine learning model is not loaded. Please train the model first."
            }), 500

        features = [
            float(data.get('pregnancies', 0)),
            float(data.get('glucose', 0)),
            float(data.get('blood_pressure', 0)),
            float(data.get('skin_thickness', 0)),
            float(data.get('insulin', 0)),
            float(data.get('bmi', 0)),
            float(data.get('dpf', 0)),
            float(data.get('age', 0))
        ]

        features_array = np.array([features])
        features_scaled = scaler.transform(features_array)

        prediction = int(model.predict(features_scaled)[0])
        probabilities = model.predict_proba(features_scaled)[0]
        confidence = round(probabilities[prediction] * 100, 2)

        result = {
            "status": "success",
            "prediction": prediction,
            "message": "High Risk of Diabetes" if prediction == 1 else "Low Risk of Diabetes",
            "confidence": f"{confidence}%"
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route('/chat', methods=['POST'])
def chat():
    try:
        if not groq_client:
            return jsonify({
                "status": "error",
                "message": "Chatbot is not configured. Please add your GROQ_API_KEY to the .env file."
            }), 503

        body = request.json
        user_message = body.get('message', '').strip()
        history = body.get('history', [])  # list of {role, content}

        if not user_message:
            return jsonify({"status": "error", "message": "Empty message."}), 400

        # Build message list for Groq
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Include last 10 conversation turns to keep context but stay within token limits
        for turn in history[-10:]:
            if turn.get('role') in ('user', 'assistant') and turn.get('content'):
                messages.append({"role": turn['role'], "content": turn['content']})
        messages.append({"role": "user", "content": user_message})

        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            max_tokens=512,
            temperature=0.7,
        )

        reply = completion.choices[0].message.content.strip()

        return jsonify({"status": "success", "reply": reply})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
