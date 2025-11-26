import os
import io
import base64
import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import requests
import tensorflow as tf
from tensorflow import keras

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app)

# Configuration
HF_API_TOKEN = os.getenv('HUGGINGFACE_API_TOKEN')
CHATBOT_MODEL_URL = "https://api-inference.huggingface.co/models/facebook/blenderbot-400M-distill"

# Emotion labels (must match training order)
EMOTION_LABELS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

# Load custom emotion model
MODEL_PATH = 'final_emotion_model.h5'
emotion_model = None

try:
    if os.path.exists(MODEL_PATH):
        emotion_model = keras.models.load_model(MODEL_PATH)
        print(f"Custom emotion model loaded from {MODEL_PATH}")
    else:
        print(f"WARNING: Model file {MODEL_PATH} not found!")
        print("Please place your trained model in the backend directory.")
except Exception as e:
    print(f"Error loading model: {e}")

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# Headers for Hugging Face API
headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}

def preprocess_face_for_model(face_img):
    """Preprocess face image for emotion model"""
    # Convert to grayscale
    if len(face_img.shape) == 3:
        face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    else:
        face_gray = face_img
    
    # Resize to 48x48 (FER-2013 input size)
    face_resized = cv2.resize(face_gray, (48, 48))
    
    # Normalize pixel values to [0, 1]
    face_normalized = face_resized / 255.0
    
    # Reshape for model input (batch_size, height, width, channels)
    face_input = face_normalized.reshape(1, 48, 48, 1)
    
    return face_input

def predict_emotion_local(face_img):
    """Predict emotion using local model"""
    try:
        # Preprocess image
        processed_face = preprocess_face_for_model(face_img)
        
        # Make prediction
        predictions = emotion_model.predict(processed_face, verbose=0)
        
        # Get top prediction
        emotion_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][emotion_idx])
        emotion_label = EMOTION_LABELS[emotion_idx]
        
        return {
            'emotion': emotion_label,
            'confidence': confidence,
            'all_predictions': {
                label: float(pred) 
                for label, pred in zip(EMOTION_LABELS, predictions[0])
            }
        }
    except Exception as e:
        return {'error': f'Prediction error: {str(e)}'}

def query_chatbot_model(payload):
    """Query the Hugging Face chatbot model"""
    max_retries = 5
    retry_delay = 3
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                CHATBOT_MODEL_URL,
                headers=headers,
                json=payload,
                timeout=60
            )
            
            if response.status_code == 503:
                if attempt < max_retries - 1:
                    time.sleep(retry_delay * (attempt + 1))
                    continue
                return {"error": "Chatbot model is loading. Please wait and try again."}
            
            if response.status_code == 401:
                return {"error": "Invalid API token."}
            
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                continue
            return {"error": f"Error: {str(e)}"}
    
    return {"error": "Failed after retries"}

@app.route('/predict', methods=['POST'])
def predict_emotion():
    """Predict emotion from image using custom model"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        if emotion_model is None:
            return jsonify({'error': 'Emotion model not loaded'}), 500
        
        # Decode base64 image
        image_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        image_bytes = base64.b64decode(image_data)
        
        # Convert to OpenCV format
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return jsonify({'error': 'Invalid image data'}), 400
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(50, 50)
        )
        
        if len(faces) == 0:
            return jsonify({'error': 'No face detected. Please ensure your face is clearly visible.'}), 400
        
        # Get the largest face
        largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
        x, y, w, h = largest_face
        
        # Crop face
        face_img = img[y:y+h, x:x+w]
        
        # Predict emotion using local model
        result = predict_emotion_local(face_img)
        
        if 'error' in result:
            return jsonify(result), 500
        
        return jsonify({
            'emotion': result['emotion'],
            'confidence': result['confidence']
        })
            
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """Chatbot endpoint"""
    try:
        data = request.get_json()
        
        if 'message' not in data:
            return jsonify({'error': 'No message provided'}), 400
        
        user_message = data['message']
        user_emotion = data.get('emotion', '')
        
        # Create context-aware prompt
        full_message = user_message
        if user_emotion and user_emotion.lower() not in ['neutral', '']:
            full_message = f"[User is feeling {user_emotion}] {user_message}"
        
        # Query chatbot
        payload = {
            "inputs": full_message,
            "parameters": {
                "max_length": 150,
                "min_length": 20,
                "do_sample": True,
                "temperature": 0.8,
                "top_p": 0.9
            }
        }
        
        result = query_chatbot_model(payload)
        
        if 'error' in result:
            # Fallback responses
            emotion_responses = {
                'sad': "I'm here for you. It's okay to feel sad sometimes. Would you like to talk about what's troubling you?",
                'angry': "I understand you're feeling frustrated. Take a deep breath. What's making you feel this way?",
                'fear': "It's natural to feel anxious. You're safe here. Would you like to share what's concerning you?",
                'happy': "I'm glad you're feeling good! What's bringing you joy today?",
                'surprise': "That sounds unexpected! Tell me more about what happened.",
                'disgust': "I understand that's uncomfortable. How can I help you feel better?",
            }
            bot_response = emotion_responses.get(
                user_emotion.lower(), 
                "I'm here to listen and support you. How can I help you today?"
            )
            return jsonify({'response': bot_response})
        
        # Extract response
        bot_response = ""
        if isinstance(result, list) and len(result) > 0:
            bot_response = result[0].get('generated_text', '')
        elif isinstance(result, dict):
            bot_response = result.get('generated_text', '')
        
        # Clean response
        if full_message in bot_response:
            bot_response = bot_response.replace(full_message, '').strip()
        
        if not bot_response:
            bot_response = "I'm here to listen. How can I support you?"
        
        return jsonify({'response': bot_response})
            
    except Exception as e:
        print(f"Chat error: {str(e)}")
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'Serene AI Backend is running',
        'custom_model_loaded': emotion_model is not None,
        'model_type': 'Custom FER-2013 CNN' if emotion_model else 'None'
    })

if __name__ == '__main__':
    # Verify required files
    if not os.path.exists('haarcascade_frontalface_default.xml'):
        print("ERROR: haarcascade_frontalface_default.xml not found!")
        exit(1)
    
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: {MODEL_PATH} not found!")
        print("Please train the model first and place it in the backend directory.")
        exit(1)
    
    if not HF_API_TOKEN:
        print("WARNING: HUGGINGFACE_API_TOKEN not set. Chatbot may not work.")
    
    print("\n" + "="*60)
    print("Serene AI Backend - Custom Model")
    print("="*60)
    print(f"Emotion Model: Custom FER-2013 CNN")
    print(f"Model Loaded: {emotion_model is not None}")
    print(f"Server: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, port=5000, host='0.0.0.0')