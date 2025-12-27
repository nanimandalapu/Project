import cv2
import numpy as np
import os
import time
import math
from itertools import combinations
import smtplib
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from ultralytics import YOLO

class CrashDetectionSystem:
    def __init__(self):
        # Email configuration
        self.sender_email = "surveillancealerts9@gmail.com"
        self.sender_password = "oaujkpyvvrejpyxn"
        self.recipient_email = "saipavan0032@gmail.com"  # Default recipient email
        
        # Load YOLOv8 model
        self.model = YOLO("yolov8n.pt")  # Using nano version for speed, can change to 'yolov8s.pt', 'yolov8m.pt', etc.
        
        # Initialize crash detection variables
        self.last_alert_time = 0
        self.alert_cooldown = 60  # seconds between alerts
    
    def send_alert(self, image_path):
        """Send email alert with crash image"""
        try:
            with open(image_path, 'rb') as f:
                img_data = f.read()
                
            msg = MIMEMultipart()
            msg['Subject'] = 'Vehicle Crash Alert!'
            msg['From'] = self.sender_email
            msg['To'] = self.recipient_email
            
            text = MIMEText("ALERT: Vehicle crash detected! Please check the attached image.")
            msg.attach(text)
            
            image = MIMEImage(img_data, name=os.path.basename(image_path))
            msg.attach(image)
            
            server = smtplib.SMTP('smtp.gmail.com', 587)
            server.starttls()
            server.login(self.sender_email, self.sender_password)
            server.sendmail(self.sender_email, self.recipient_email, msg.as_string())
            server.quit()
            
            print("✓ Crash alert sent successfully!")
            
        except Exception as e:
            print(f"✗ Error sending alert: {str(e)}")
    
    def detect_vehicles(self, frame):
        """Detect vehicles in frame using YOLOv8"""
        # Perform detection
        results = self.model(frame, classes=[2])  # Class 2 is 'car' in COCO dataset
        
        # Extract boxes and confidences
        boxes = []
        confidences = []
        
        for result in results:
            for box in result.boxes:
                if box.conf > 0.5:  # Confidence threshold
                    xyxy = box.xyxy[0].cpu().numpy()  # Convert to numpy array
                    x1, y1, x2, y2 = map(int, xyxy)
                    w = x2 - x1
                    h = y2 - y1
                    boxes.append([x1, y1, w, h])
                    confidences.append(float(box.conf))
        
        return boxes, confidences
    
    def check_collision(self, box1, box2):
        """Check if two boxes are colliding"""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        return not (x1 + w1 < x2 or x2 + w2 < x1 or
                   y1 + h1 < y2 or y2 + h2 < y1)
    
    def process_frame(self, frame):
        """Process frame and detect crashes"""
        # Detect vehicles
        boxes, confidences = self.detect_vehicles(frame)
        
        # Check for collisions
        collisions = []
        if len(boxes) > 1:
            for i, j in combinations(range(len(boxes)), 2):
                if self.check_collision(boxes[i], boxes[j]):
                    collisions.extend([i, j])
        
        # Draw boxes and handle collisions
        crash_detected = False
        for i in range(len(boxes)):
            x, y, w, h = boxes[i]
            color = (0, 0, 255) if i in collisions else (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            if i in collisions:
                crash_detected = True
        
        # Handle crash detection
        if crash_detected:
            current_time = time.time()
            if current_time - self.last_alert_time > self.alert_cooldown:
                # Save image and send alert
                os.makedirs('crashes', exist_ok=True)
                image_path = f"crashes/crash_{int(current_time)}.jpg"
                cv2.imwrite(image_path, frame)
                self.send_alert(image_path)
                self.last_alert_time = current_time
            
            cv2.putText(frame, "CRASH DETECTED!", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return frame
    
    def start_detection(self):
        """Start the crash detection system"""
        print("\nSelect video input source:")
        print("1. Webcam")
        print("2. Video File")
        choice = input("Enter your choice (1/2): ")
        
        if choice == '1':
            cap = cv2.VideoCapture(0)
        elif choice == '2':
            video_path = input("Enter the path to your video file: ")
            if not os.path.exists(video_path):
                print("Error: Video file not found!")
                return
            cap = cv2.VideoCapture(video_path)
        else:
            print("Invalid choice!")
            return
        
        if not cap.isOpened():
            print("Error: Could not open video source!")
            return
        
        print("\nStarting crash detection...")
        print("Press 'q' to quit")
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                processed_frame = self.process_frame(frame)
                cv2.imshow('Crash Detection System', processed_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nDetection stopped by user")
        finally:
            cap.release()
            cv2.destroyAllWindows()

def main():
    # Start detection system
    system = CrashDetectionSystem()
    system.start_detection()

if __name__ == "__main__":
    main()