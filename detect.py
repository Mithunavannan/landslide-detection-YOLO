
import cv2
import time
from ultralytics import YOLO

# ---------------- CONFIGURATION ----------------
MODEL_PATH = "best.pt"
VIDEO_PATH = "videos/landslide.mp4"

CONFIDENCE = 0.35
IMGSZ = 416          # Lower resolution = faster CPU inference
WINDOW_NAME = "Landslide Detection - ThinkPad L430"

# ---------------- LOAD MODEL ----------------
print("[INFO] Loading YOLO model...")

model = YOLO(MODEL_PATH)

# CPU optimization
model.to("cpu")

print("[INFO] Model loaded successfully!")

# ---------------- VIDEO INPUT ----------------
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("[ERROR] Cannot open video!")
    exit()

# Reduce internal buffering
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Video properties
original_fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"[INFO] Video FPS: {original_fps:.2f}")
print(f"[INFO] Total frames: {total_frames}")

# ---------------- DISPLAY ----------------
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

# Fit window to laptop screen
cv2.resizeWindow(WINDOW_NAME, 1280, 720)

# ---------------- INFERENCE LOOP ----------------
frame_count = 0
start_time = time.time()

print("\n[INFO] Processing started")
print("[INFO] Press Q to exit")
print("[INFO] Press F for fullscreen toggle")

while True:

    ret, frame = cap.read()

    if not ret:
        print("[INFO] Video completed!")
        break

    frame_count += 1

    # YOLO inference
    results = model.predict(
        source=frame,
        conf=CONFIDENCE,
        imgsz=IMGSZ,
        device="cpu",
        verbose=False
    )

    # Draw detection boxes
    annotated_frame = results[0].plot(
        line_width=1,
        font_size=0.5
    )

    # Processing FPS
    elapsed = time.time() - start_time
    processing_fps = frame_count / elapsed if elapsed > 0 else 0

    # Display information
    cv2.putText(
        annotated_frame,
        f"FPS: {processing_fps:.1f}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Frame: {frame_count}/{total_frames}",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # Display
    cv2.imshow(WINDOW_NAME, annotated_frame)

    # Q = Exit | F = Fullscreen
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        print("[INFO] Exiting...")
        break

    elif key == ord('f'):
        current = cv2.getWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_FULLSCREEN
        )

        if current == cv2.WINDOW_FULLSCREEN:
            cv2.setWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_NORMAL
            )
        else:
            cv2.setWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN
            )

# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()

print("[INFO] Processing finished!")
