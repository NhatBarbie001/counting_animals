from flask import Flask, render_template, Response, request, redirect, url_for
from flask import send_from_directory
from werkzeug.utils import secure_filename
import cv2
import numpy as np
from PIL import Image, ImageDraw
import os

app = Flask(__name__, static_url_path='/static')

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

weights_path = os.path.join(BASE_DIR, 'yolov3.weights')
config_path = os.path.join(BASE_DIR, 'yolov3.cfg')
names_path = os.path.join(BASE_DIR, 'coco.names')

for path in (weights_path, config_path, names_path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")

# Load YOLOv3 model
yolo_net = cv2.dnn.readNet(weights_path, config_path)

# Load class labels
yolo_classes = []
with open(names_path, 'r') as f:
    yolo_classes = f.read().splitlines()

# Exclude the class label "person" if it exists
if "person" in yolo_classes:
    yolo_classes.remove("person")   
def detect_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Cannot read image")

    result_img = perform_yolo_detection(img)

    output_path = os.path.join(
        RESULT_FOLDER,
        "result_" + os.path.basename(image_path)
    )

    cv2.imwrite(output_path, result_img)

    return output_path
def perform_yolo_detection(img):
    height, width, _ = img.shape
    original_img = img.copy()

    # Preprocess image for YOLO
    blob = cv2.dnn.blobFromImage(
        original_img,
        1 / 255,
        (320, 320),
        (0, 0, 0),
        swapRB=True,
        crop=False,
    )
    yolo_net.setInput(blob)

    # Get YOLO output
    output_layers_names = yolo_net.getUnconnectedOutLayersNames()
    layer_outputs = yolo_net.forward(output_layers_names)

    # Parse YOLO output
    boxes = []
    confidences = []
    class_ids = []

    for output in layer_outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])

            if confidence > 0.7:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                x = max(0, int(center_x - w / 2))
                y = max(0, int(center_y - h / 2))

                boxes.append([x, y, w, h])
                confidences.append(confidence)
                class_ids.append(class_id)

    # Apply NMS once and use the result for both drawing and counting
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    if len(indexes) == 0:
        return original_img
    indexes = np.array(indexes).flatten()

    # Count objects using only the NMS-filtered detections
    object_counts = {}
    for i in indexes:
        label = str(yolo_classes[class_ids[i]])
        object_counts[label] = object_counts.get(label, 0) + 1

    # Draw bounding boxes and labels on the image
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 3

    for i in indexes:
        x, y, w, h = boxes[i]
        label = str(yolo_classes[class_ids[i]])
        confidence = str(round(confidences[i], 2))
        color = (0, 0, 255)

        cv2.rectangle(original_img, (x, y), (x + w, y + h), color, thickness)

        (label_width, label_height), baseline = cv2.getTextSize(
            label + " " + confidence,
            font,
            0.5,
            2,
        )

        pil_img = Image.fromarray(original_img)
        draw = ImageDraw.Draw(pil_img)
        draw.rounded_rectangle(
            (x + 3, y - 20, x + label_width + 3, y + 2),
            radius=5,
            fill=color,
            outline=color,
            width=3,
        )
        original_img = np.array(pil_img)

        cv2.putText(
            original_img,
            label + " " + confidence,
            (x, y - 5),
            font,
            0.5,
            (255, 255, 255),
            1,
        )

    # Draw counts on the image
    for idx, label in enumerate(object_counts.keys()):
        cv2.putText(
            original_img,
            f"{label}: {object_counts[label]}",
            (20, 80 + 30 * idx),
            font,
            1,
            (0, 0, 255),
            2,
        )

    return original_img





def gen_frames():  
    video_capture = cv2.VideoCapture(0)
    while True:
        ret, frame = video_capture.read()
        if not ret:
            break

        # Perform YOLO object detection on the frame
        yolo_detected_frame = perform_yolo_detection(frame)

        # Convert the frame to JPEG format
        ret, buffer = cv2.imencode('.jpg', yolo_detected_frame)
        frame_bytes = buffer.tobytes()

        # Yield the frame in bytes
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/') 
def index():
    return render_template('index.html')
@app.route('/results/<filename>')
def result_file(filename):
    return send_from_directory(
        RESULT_FOLDER,
        filename
    )
@app.route('/upload', methods=['GET', 'POST'])
def upload_image():

    if request.method == 'POST':

        if 'image' not in request.files:
            return "No file uploaded"

        file = request.files['image']

        if file.filename == '':
            return "No file selected"

        filename = secure_filename(file.filename)

        filepath = os.path.join(
            app.config['UPLOAD_FOLDER'],
            filename
        )

        file.save(filepath)

        result_path = detect_image(filepath)

        result_filename = os.path.basename(result_path)

        return render_template(
            'result.html',
            image_file=result_filename
        )

    return render_template('upload.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)





