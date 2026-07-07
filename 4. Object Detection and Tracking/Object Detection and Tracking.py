import os
import urllib.request
import cv2
from ultralytics import YOLO

print("--- Initializing Automated Object Tracking Pipeline ---")

# Dynamically locate the exact physical folder where this Python script is saved
script_dir = os.path.dirname(os.path.abspath(__file__))

# Force BOTH the video and the model weights to live exclusively in this folder
video_filename = os.path.join(script_dir, "sample_video.mp4")
model_filename = os.path.join(script_dir, "yolov8n.pt")
video_url = "https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4"

# 1. Automated Test Data Ingestion
if not os.path.exists(video_filename):
    print(f"[⚙️] No test footage found in target folder. Downloading...")
    try:
        urllib.request.urlretrieve(video_url, video_filename)
        print(f"[🟢] Testing footage downloaded successfully.")
    except Exception as e:
        raise RuntimeError(f"Failed to download test video. Check internet connection. Error: {e}")

# 2. Main Tracking Engine
def run_tracking_pipeline(source_path, weights_path):
    print(f"[⚙️] Loading YOLOv8 Neural Network and ByteTrack Algorithm...")
    # Initialize YOLO using the absolute path to force the download into the correct folder
    model = YOLO(weights_path)

    # Connect to the video source
    cap = cv2.VideoCapture(source_path)
    if not cap.isOpened():
        raise IOError(f"Failed to open video source: {source_path}. The file may be corrupt.")
        
    print(f"[🟢] Video Stream Active. Rendering frames to UI. Press 'q' to terminate.")

    # UI Configuration
    window_name = "YOLO Multi-Object Tracking Engine"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] End of video stream reached.")
            break

        # Execute tracking inference
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

        # Extract coordinate and identity data
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.int().cpu().tolist()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            class_indices = results[0].boxes.cls.int().cpu().tolist()
            class_names = results[0].names

            # Render visuals
            for box, track_id, class_idx in zip(boxes, track_ids, class_indices):
                x1, y1, x2, y2 = box
                label = f"{class_names[class_idx]} | ID: {track_id}"
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label background block
                cv2.rectangle(frame, (x1, y1 - 25), (x1 + 160, y1), (0, 255, 0), -1)
                
                # Draw text
                cv2.putText(frame, label, (x1 + 5, y1 - 7), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        # Output the annotated frame to your monitor
        cv2.imshow(window_name, frame)

        # Safety catch: Allow manual termination via the 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[🟢] User manually terminated the stream.")
            break

    # Release memory and hardware buffers
    cap.release()
    cv2.destroyAllWindows()
    print("--- Hardware capture channels released ---")

if __name__ == "__main__":
    # Execute the pipeline using the strictly defined absolute paths
    run_tracking_pipeline(video_filename, model_filename)