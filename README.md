# YOLO11 Image Segmentation

## 1. Project Overview

This project uses YOLO11x Segmentation and Flask to detect and segment objects in uploaded images.

The application allows users to upload an image, process it using a YOLO11 model, and view the segmented output.

### Technologies Used

- Python
- Flask
- YOLO11
- OpenCV
- NumPy
- Pillow
- UUID

---

## 2. Import Libraries

```python
from flask import Flask, render_template, request, send_from_directory
from ultralytics import YOLO
import cv2
import os
import uuid
import numpy as np
from PIL import Image
import warnings
```

### What This Code Does

| Library | Purpose |
|---|---|
| Flask | Creates the web application. |
| render_template | Displays HTML pages. |
| request | Receives uploaded images. |
| send_from_directory | Serves generated output images. |
| YOLO | Loads and runs the YOLO model. |
| cv2 | Reads, resizes, and processes images. |
| os | Handles directories and file paths. |
| uuid | Generates unique filenames. |
| NumPy | Supports numerical operations. |
| PIL | Reads image dimensions. |
| warnings | Controls warning messages. |

```python
warnings.filterwarnings('ignore')
```

This hides warning messages during execution.

---

## 3. Create Flask Application

```python
app = Flask(__name__)
```

### Explanation

- Creates a Flask application.
- `__name__` identifies the current Python module.
- The application handles website requests and routes.

---

## 4. Project Configuration

```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_DIR = os.path.join(DATA_DIR, "images")
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "yolo11x-seg.pt")
```

### What This Code Does

1. `BASE_DIR` gets the directory containing the Python file.
2. `DATA_DIR` defines the main data directory.
3. `IMAGE_DIR` stores uploaded images.
4. `OUTPUT_DIR` stores segmented images.
5. `MODEL_DIR` stores the YOLO model.
6. `MODEL_PATH` defines the model file location.

### Create Directories Automatically

```python
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
```

- Creates the required directories if they do not exist.
- `exist_ok=True` prevents an error if a directory already exists.

---

## 5. Load YOLO11 Segmentation Model

```python
print("Loading YOLO11 segmentation model...")

if os.path.exists(MODEL_PATH):
    print(f"Loading model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
else:
    print("Model not found. Downloading YOLO11x segmentation model...")
    model = YOLO("yolo11x-seg.pt")
    print("YOLO11x model downloaded.")

print("YOLO11 segmentation model loaded successfully!")
```

### What This Code Does

1. Checks whether the model file exists.
2. If available, loads the local model.
3. If missing, asks Ultralytics to load the model by its model name.
4. Displays a message when loading finishes.

### Important

`yolo11x-seg.pt` contains pretrained model weights used for image segmentation.

---

## 6. Define Allowed Image Formats

```python
ALLOWED_IMAGE_EXTENSIONS = {
    "jpg", "jpeg", "png", "bmp", "webp", "tiff"
}
```

### Explanation

This variable defines which image formats users can upload.

It prevents unsupported file extensions from being accepted by the upload route.

---

## 7. Create File Validation Function

```python
def allowed_file(filename, allowed_extensions):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions
```

### What This Code Does

1. Receives the uploaded filename.
2. Checks whether the filename contains a dot.
3. Extracts the file extension.
4. Converts the extension to lowercase.
5. Checks whether it belongs to the allowed formats.
6. Returns `True` or `False`.

**Example:** `photo.JPG` is accepted because its extension becomes `jpg`.

---

## 8. Calculate Optimal Image Size

```python
def get_optimal_size(image_path):
    img = Image.open(image_path)
    width, height = img.size

    max_dimension = 1920

    if width > max_dimension or height > max_dimension:
        scale = min(max_dimension / width, max_dimension / height)

        new_width = int(width * scale)
        new_height = int(height * scale)

        return (new_width, new_height)
    else:
        return (width, height)
```

### What This Code Does

1. Opens the uploaded image using Pillow.
2. Gets its width and height.
3. Sets the maximum dimension to 1920 pixels.
4. Checks whether either dimension exceeds 1920.
5. Calculates a scaling factor.
6. Calculates new dimensions while maintaining the aspect ratio.
7. Returns the target dimensions.

**Purpose:** Helps manage large images before processing.

---

## 9. Resize Image Function

```python
def resize_image(image, target_size=None):
    if target_size is None:
        return image

    height, width = image.shape[:2]
    target_width, target_height = target_size

    if width > target_width or height > target_height:
        scale = min(target_width / width, target_height / height)

        new_width = int(width * scale)
        new_height = int(height * scale)

        return cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    return image
```

### What This Code Does

1. Receives an image and target dimensions.
2. Returns the original image if no target size is provided.
3. Reads the current image dimensions.
4. Checks whether resizing is necessary.
5. Calculates new dimensions while maintaining aspect ratio.
6. Resizes the image using OpenCV.
7. Returns the resized image.

`cv2.INTER_AREA` is used for image shrinking.

---

## 10. Process Segmentation Results

```python
def process_segmentation_result(result, original_image_path):

    original_img = cv2.imread(original_image_path)
    original_height, original_width = original_img.shape[:2]

    result_img = result.plot(
        conf=True,
        labels=True,
        boxes=True,
        masks=True
    )

    if result_img.shape[:2] != (original_height, original_width):
        result_img = cv2.resize(
            result_img,
            (original_width, original_height),
            interpolation=cv2.INTER_LANCZOS4
        )

    return result_img
```

### What This Code Does

1. Reads the original uploaded image.
2. Gets its original width and height.
3. Uses `result.plot()` to create a visual segmentation result.
4. Displays confidence scores.
5. Displays object labels.
6. Displays bounding boxes.
7. Displays segmentation masks.
8. Resizes the result to match the original image dimensions if necessary.
9. Returns the final segmented image.

---

## 11. Create Home Page Route

```python
@app.route("/")
def index():
    return render_template("index.html")
```

### Explanation

- `@app.route("/")` defines the website's home URL.
- `index()` runs when someone visits the home page.
- `render_template()` loads `index.html` from the Flask templates directory.

---

## 12. Create Image Segmentation Route

```python
@app.route("/segment-image", methods=["POST"])
def segment_image():
```

### Explanation

- Defines the `/segment-image` URL.
- Accepts POST requests.
- Handles image uploads and segmentation.

### Step 1: Check Uploaded File

```python
if "file" not in request.files:
    return "No image file selected", 400

file = request.files["file"]

if file.filename == "":
    return "No image file selected", 400
```

Checks whether the request contains an image and whether a filename was provided.

### Step 2: Validate Image Format

```python
if not allowed_file(file.filename, ALLOWED_IMAGE_EXTENSIONS):
    return "Invalid image format. Supported: jpg, jpeg, png, bmp, webp, tiff", 400
```

Uses the previously created validation function to reject unsupported formats.

### Step 3: Generate Unique Filename

```python
unique_id = str(uuid.uuid4())

extension = file.filename.rsplit(".", 1)[1].lower()

input_filename = f"image_{unique_id}.{extension}"
input_path = os.path.join(IMAGE_DIR, input_filename)
```

- Generates a unique ID.
- Extracts the original extension.
- Creates a unique filename.
- Defines the location where the uploaded image will be saved.

### Step 4: Save Uploaded Image

```python
file.save(input_path)

print(f"Processing image: {file.filename}")
```

Saves the uploaded image inside the images directory.

### Step 5: Calculate Optimal Dimensions

```python
optimal_size = get_optimal_size(input_path)

print(f"Optimal processing size: {optimal_size}")
```

Calculates the appropriate dimensions for image processing.

### Step 6: Read and Resize Image

```python
img = cv2.imread(input_path)

if img is None:
    return "Could not read the image file", 400

processed_img = resize_image(img, optimal_size)
```

- Reads the image using OpenCV.
- Checks whether it was successfully loaded.
- Resizes it when necessary.

### Step 7: Perform YOLO11 Segmentation

```python
results = model.predict(
    source=processed_img,
    conf=0.35,
    iou=0.45,
    imgsz=640,
    device="cpu",
    save=False,
    verbose=False,
    max_det=300
)
```

### Parameter Explanation

| Parameter | Purpose |
|---|---|
| source | Image given to the model. |
| conf | Minimum confidence threshold. |
| iou | Intersection over Union threshold. |
| imgsz | Model inference image size. |
| device | Runs inference on CPU. |
| save | Prevents automatic saving by YOLO. |
| verbose | Disables detailed prediction logs. |
| max_det | Limits detections to 300. |

### Step 8: Get Prediction Result

```python
result = results[0]
```

Gets the first prediction result returned by YOLO.

### Step 9: Check Detected Objects

```python
if result.masks is not None:
    print(f"Detected {len(result.masks)} objects:")

    for i, (box, mask) in enumerate(zip(result.boxes, result.masks)):
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        print(f"  {i + 1}. {class_name} ({confidence:.2f})")
else:
    print("No objects detected in the image")
```

### What This Code Does

1. Checks whether segmentation masks exist.
2. Counts detected objects.
3. Loops through detected bounding boxes and masks.
4. Gets the object's class ID.
5. Gets its confidence score.
6. Retrieves the class name.
7. Prints the detection information.

If there are no masks, it prints a message indicating that no objects were detected.

### Step 10: Generate Segmented Image

```python
segmented_img = process_segmentation_result(result, input_path)
```

Calls the previously created function to generate the visual segmentation output.

### Step 11: Save Output Image

```python
output_filename = f"segmented_{unique_id}.jpg"
output_path = os.path.join(OUTPUT_DIR, output_filename)

cv2.imwrite(
    output_path,
    segmented_img,
    [cv2.IMWRITE_JPEG_QUALITY, 95]
)
```

- Creates a unique output filename.
- Defines the output location.
- Saves the segmented image.
- Uses JPEG quality 95.

### Step 12: Display Result on Website

```python
return render_template(
    "index.html",
    image_result=output_filename,
    detections_count=len(result.masks) if result.masks is not None else 0
)
```

Sends the output filename and number of detected objects to `index.html`.

The HTML template can use these values to display the result.

### Step 13: Handle Errors

```python
except Exception as e:
    print(f"Error during segmentation: {str(e)}")
    return f"Error processing image: {str(e)}", 500
```

Catches unexpected errors, prints the error message, and returns an HTTP 500 response.

---

## 13. Serve Output Images

```python
@app.route("/outputs/<filename>")
def output_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)
```

### Explanation

- Creates a route for accessing output images.
- Receives the requested filename.
- Sends the corresponding image from the outputs directory.

---

## 14. Run Flask Application

```python
if __name__ == "__main__":
    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000,
        threaded=True
    )
```

### Parameter Explanation

| Parameter | Purpose |
|---|---|
| debug=True | Enables Flask debugging. |
| host="0.0.0.0" | Makes the server listen on available network interfaces. |
| port=5000 | Runs the application on port 5000. |
| threaded=True | Allows request handling with threads. |

---

## 15. Complete Project Workflow

1. User opens the Flask website.
2. Flask displays `index.html`.
3. User selects and uploads an image.
4. Flask validates the uploaded file.
5. The image is saved with a unique filename.
6. The application checks the image dimensions.
7. OpenCV resizes the image if necessary.
8. YOLO11 processes the image.
9. The model detects objects and generates segmentation masks.
10. The application creates a visual result.
11. The segmented image is saved.
12. Flask sends the result information to the HTML template.
13. The website displays the processed image.

---

## 16. Required Libraries

Install the required packages:

```bash
pip install flask ultralytics opencv-python numpy pillow
```

## 17. Important Project Files

| File/Folder | Purpose |
|---|---|
| app.py | Main Flask application. |
| models/yolo11x-seg.pt | YOLO11 segmentation model weights. |
| templates/index.html | Website interface. |
| data/images/ | Stores uploaded images. |
| data/outputs/ | Stores segmented images. |

**Important:** The uploaded `yolo11x-seg.pt` is a model weights file, not Python source code. Keep it as a separate `.pt` file in the `models` directory.

---

## Conclusion

This project combines Flask and YOLO11 segmentation to create a web-based image processing application. It demonstrates image uploading, file validation, image resizing, deep learning inference, object segmentation, and output generation.
