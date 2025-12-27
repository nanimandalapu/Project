from flask import Flask, render_template, request, Response, jsonify
import cv2
import numpy as np
import os
import time
from crash_detection import CrashDetectionSystem

app = Flask(__name__)

crash_system = CrashDetectionSystem()
camera = None

UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def generate_frames(source_type='webcam', video_path=None):
    global camera
    if source_type == 'webcam':
        camera = cv2.VideoCapture(0)
    elif source_type == 'video' and video_path:
        camera = cv2.VideoCapture(video_path)
    
    if not camera or not camera.isOpened():
        print("Error: Could not open video source")
        return
    
    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
            processed_frame = crash_system.process_frame(frame)
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                  b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    except Exception as e:
        print(f"Error in frame generation: {str(e)}")
    finally:
        if camera:
            camera.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_webcam')
def start_webcam():
    return Response(generate_frames(source_type='webcam'),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/upload_video', methods=['POST'])
def upload_video():
    print("Received upload request")
    if 'video' not in request.files:
        print("No video file in request")
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    print(f"File received: {file.filename}")
    if file.filename == '':
        print("No file selected")
        return jsonify({'error': 'No file selected'}), 400
    
    if file:
        filename = f"video_{int(time.time())}.mp4"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        print(f"Saving file to: {filepath}")
        try:
            file.save(filepath)
            print("File saved successfully")
            return jsonify({'message': 'Video uploaded successfully', 'path': filepath}), 200
        except Exception as e:
            print(f"Error saving file: {str(e)}")
            return jsonify({'error': f'Failed to save video: {str(e)}'}), 500

@app.route('/start_video/<path:video_path>')
def start_video(video_path):
    full_path = os.path.join(app.config['UPLOAD_FOLDER'], os.path.basename(video_path))
    if not os.path.exists(full_path):
        return jsonify({'error': 'Video file not found'}), 404
    return Response(generate_frames(source_type='video', video_path=full_path),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stop')
def stop():
    global camera
    if camera:
        camera.release()
        camera = None
    return jsonify({'message': 'Camera stopped'}), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)  # Changed to 5001