import os
import librosa
import numpy as np
from joblib import load
from twilio.rest import Client
from flask import Flask, request, jsonify, render_template
from io import BytesIO
from dotenv import load_dotenv
import sounddevice as sd
import queue
import threading
from datetime import datetime
import geocoder
import time

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Configuration
MODEL_PATH = 'models/help_detector.joblib'
THRESHOLD = 0.5  # Confidence threshold for help detection
SAMPLE_RATE = 22050
CHUNK_SIZE = 1024
BUFFER_SECONDS = 1.5  # Buffer duration in seconds

# Audio processing
audio_queue = queue.Queue()
is_listening = False
stream = None

# Location tracking
last_known_location = None
location_timestamp = None

# Load model
try:
    model_data = load(MODEL_PATH)
    model = model_data['model']
    scaler = model_data['scaler']
except Exception as e:
    raise RuntimeError(f"Failed to load model: {str(e)}")

# Initialize Twilio client if credentials exist
try:
    twilio_client = Client(os.getenv('TWILIO_ACCOUNT_SID'), os.getenv('TWILIO_AUTH_TOKEN'))
except:
    twilio_client = None
    print("Twilio credentials not configured")

def extract_features(audio):
    """Match the training feature extraction exactly"""
    audio = librosa.util.normalize(audio)
    features = []
    
    # 1. Amplitude features (3)
    features.extend([np.mean(audio), np.std(audio), np.median(np.abs(audio))])
    
    # 2. Spectral features (10)
    mfccs = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=10)
    features.extend(np.mean(mfccs, axis=1))
    
    # 3. Pitch features (2)
    pitches = librosa.yin(audio, fmin=50, fmax=2000, sr=SAMPLE_RATE)
    pitches = pitches[~np.isnan(pitches)]
    features.extend([
        np.mean(pitches) if len(pitches) > 0 else 0,
        np.std(pitches) if len(pitches) > 0 else 0
    ])
    
    # 4. Voice quality (1)
    spectral_flatness = librosa.feature.spectral_flatness(y=audio)
    features.append(np.mean(spectral_flatness))
    
    return np.array(features)  # 16 features total

def send_alert(latitude, longitude):
    """Send emergency alert with precise location"""
    if not twilio_client:
        print("Twilio not configured - simulated alert")
        return "simulated_alert"
        
    maps_url = f"https://www.google.com/maps?q={latitude},{longitude}"
    accuracy_note = ""
    
    if last_known_location and 'accuracy' in last_known_location:
        accuracy_meters = int(last_known_location['accuracy'])
        accuracy_note = f"\nLocation accuracy: ±{accuracy_meters}m"
        if accuracy_meters > 100:
            accuracy_note += " (may be approximate)"
    
    try:
        message = twilio_client.messages.create(
            body=f"🚨 EMERGENCY ALERT!\n"
                 f"Possible HELP call detected\n"
                 f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                 f"Exact location: {maps_url}{accuracy_note}",
            from_=os.getenv('TWILIO_PHONE'),
            to=os.getenv('YOUR_PHONE')
        )
        return message.sid
    except Exception as e:
        print(f"Twilio error: {str(e)}")
        return None

def audio_callback(indata, frames, time, status):
    """Called for each audio chunk from microphone"""
    if status:
        print(status)
    audio_queue.put(indata.copy())

def process_audio():
    """Continuously process audio from queue"""
    global is_listening
    audio_buffer = np.array([])
    
    while is_listening:
        try:
            # Get audio chunk from queue
            chunk = audio_queue.get_nowait()
            audio_buffer = np.append(audio_buffer, chunk.flatten())
            
            # Process when we have enough samples
            if len(audio_buffer) >= SAMPLE_RATE * BUFFER_SECONDS:
                # Extract features and predict
                features = extract_features(audio_buffer[:int(SAMPLE_RATE * 1.0)])
                features_scaled = scaler.transform([features])
                prob = model.predict_proba(features_scaled)[0][1]
                
                if prob > THRESHOLD:
                    print(f"HELP detected! Confidence: {prob:.2f}")
                    # Only send alert if confidence is high enough
                    if prob > 0.5:  # Higher threshold for actual alerts
                        location = get_location()
                        if location:
                            alert_id = send_alert(*location)
                            print(f"Alert sent with ID: {alert_id}")
                    else:
                        print(f"Low confidence detection ({prob:.2f}) - no alert sent")
                
                # Keep last 0.5 seconds for overlap
                audio_buffer = audio_buffer[-int(SAMPLE_RATE * 0.5):]
                
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Processing error: {str(e)}")

@app.route('/update_location', methods=['POST'])
def update_location():
    """Store the most recent GPS coordinates"""
    global last_known_location, location_timestamp
    
    data = request.get_json()
    last_known_location = {
        'latitude': data['lat'],
        'longitude': data['lng'],
        'accuracy': data['accuracy']
    }
    location_timestamp = time.time()
    
    return jsonify({"status": "success"})

def get_location():
    """Get current location with freshness check"""
    global last_known_location, location_timestamp
    
    if last_known_location and (time.time() - location_timestamp < 120):  # 2 minutes old max
        return (last_known_location['latitude'], last_known_location['longitude'])
    
    try:
        # Fallback to IP geolocation if no recent GPS
        g = geocoder.ip('me')
        if g.latlng:
            return (g.latlng[0], g.latlng[1])
    except:
        pass
    
    return (37.7749, -122.4194)  # Default fallback

@app.route('/get_current_location')
def get_current_location():
    """Endpoint for frontend to check stored location"""
    if last_known_location:
        return jsonify({
            "status": "success",
            "location": last_known_location,
            "fresh": (time.time() - location_timestamp) < 120
        })
    return jsonify({"status": "no_location"})

@app.route('/')
def home():
    """Serve the main interface"""
    return render_template('index.html')

@app.route('/start_listening', methods=['POST'])
def start_listening():
    """Start continuous listening"""
    global is_listening, stream
    
    if not is_listening:
        is_listening = True
        
        # Start audio processing thread
        processing_thread = threading.Thread(target=process_audio)
        processing_thread.daemon = True
        processing_thread.start()
        
        # Start audio stream
        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                callback=audio_callback,
                blocksize=CHUNK_SIZE
            )
            stream.start()
            
            return jsonify({
                "status": "success",
                "message": "Started listening",
                "sample_rate": SAMPLE_RATE,
                "chunk_size": CHUNK_SIZE
            })
        except Exception as e:
            is_listening = False
            return jsonify({
                "status": "error",
                "message": str(e)
            }), 500
            
    return jsonify({
        "status": "success",
        "message": "Already listening"
    })

@app.route('/stop_listening', methods=['POST'])
def stop_listening():
    """Stop continuous listening"""
    global is_listening, stream
    
    if is_listening and stream:
        is_listening = False
        stream.stop()
        stream.close()
        return jsonify({
            "status": "success",
            "message": "Stopped listening"
        })
    
    return jsonify({
        "status": "success",
        "message": "Not currently listening"
    })

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
