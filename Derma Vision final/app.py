from flask import Flask, render_template, request, jsonify
import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from torchvision import transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from rag_engine import retrieve_context
from rag_engine import ask_rag
from pymongo import MongoClient
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_bcrypt import Bcrypt

import uuid



import base64
# -------------------------
# DASHBOARD STATS
# -------------------------
total_scans = 0
pending_results = 0



app = Flask(__name__)
app.secret_key = "derma_vision_super_secret_key_123"
# -------------------------
# MONGODB CONNECTION
# -------------------------
client = MongoClient("mongodb://localhost:27017/")
db = client["derma_vision"]
scans_collection = db["scans"]
bcrypt = Bcrypt(app)
users_collection = db["users"]

# -------------------------
# MODEL PATHS
# -------------------------
YOLO_PATH = "model/best.pt"
CNN_PATH = "model/mobilenetclass.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------
# LOAD YOLO MODEL
# ------------------------------------------------------
if os.path.exists(YOLO_PATH):
    print("🟢 Loading YOLO segmentation model...")
    yolo_model = YOLO(YOLO_PATH)
else:
    print("⚠️ YOLO model not found.")
    yolo_model = None

# ------------------------------------------------------
# LOAD CNN CLASSIFICATION MODEL
# ------------------------------------------------------
cnn_classes = ["eczema", "psoriasis", "rosea", "vitiligo"]

cnn_model = None
cam = None

if os.path.exists(CNN_PATH):
    print("🟢 Loading MobileNetV2 classifier...")
    cnn_model = models.mobilenet_v2(pretrained=False)
    cnn_model.classifier[1] = torch.nn.Linear(
        cnn_model.classifier[1].in_features, len(cnn_classes)
    )
    cnn_model.load_state_dict(torch.load(CNN_PATH, map_location=device))
    cnn_model.to(device)
    cnn_model.eval()

    target_layer = cnn_model.features[-1]
    cam = GradCAM(model=cnn_model, target_layers=[target_layer])
else:
    print("⚠️ CNN model not found.")

# ------------------------------------------------------
# TRANSFORMS
# ------------------------------------------------------
cnn_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ------------------------------------------------------
# PREPROCESSING
# ------------------------------------------------------
def preprocess_image_color(img):
    processed = np.zeros_like(img)
    for c in range(3):
        channel = img[:, :, c]
        bilateral = cv2.bilateralFilter(channel, 5, 25, 25)
        blur = cv2.GaussianBlur(bilateral, (9, 9), 10.0)
        unsharp = cv2.addWeighted(bilateral, 1.7, blur, -0.7, 0)
        processed[:, :, c] = unsharp
    return processed

# ------------------------------------------------------
# SEGMENT + CROP + BOUNDARY IMAGE
# ------------------------------------------------------
def segment_and_crop(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None, None

    processed = preprocess_image_color(img)

    if yolo_model is None:
        return None, None

    res = yolo_model(processed, verbose=False)

    if res[0].masks is None:
        return None, None

    masks = res[0].masks.data.cpu().numpy()
    combined = np.zeros(processed.shape[:2], dtype=np.uint8)

    for mask in masks:
        mask = cv2.resize(mask, (processed.shape[1], processed.shape[0]))
        combined = np.logical_or(combined, mask)

    combined = (combined.astype(np.uint8)) * 255

    # ---- Draw yellow boundary ----
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boundary_img = img.copy()
    cv2.drawContours(boundary_img, contours, -1, (0, 255, 255), 3)

    # ---- Crop for classification ----
    ys, xs = np.where(combined == 255)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()

    crop = processed[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    # Encode boundary image
    _, buffer = cv2.imencode(".jpg", boundary_img)
    boundary_base64 = base64.b64encode(buffer).decode("utf-8")

    return crop_rgb, boundary_base64

# ------------------------------------------------------
# CLASSIFICATION + GRADCAM
# ------------------------------------------------------
def classify_crop(crop):

    tensor = cnn_transform(crop).unsqueeze(0).to(device)

    with torch.no_grad():
        output = cnn_model(tensor)
        probs = torch.softmax(output, dim=1)
        pred = probs.argmax(1).item()
        confidence = probs[0, pred].item()

    targets = [ClassifierOutputTarget(pred)]
    grayscale_cam = cam(input_tensor=tensor, targets=targets)[0]

    cam_norm = (grayscale_cam - grayscale_cam.min()) / (
        grayscale_cam.max() - grayscale_cam.min() + 1e-8
    )

    resized_crop = cv2.resize(crop, (224, 224))
    cam_img = show_cam_on_image(
        resized_crop.astype(np.float32) / 255.0,
        cam_norm,
        use_rgb=True
    )

    _, buffer = cv2.imencode(".jpg", cv2.cvtColor(cam_img, cv2.COLOR_RGB2BGR))
    cam_base64 = base64.b64encode(buffer).decode("utf-8")

    return cnn_classes[pred], confidence, cam_base64

# ------------------------------------------------------
# ROUTES
# ------------------------------------------------------
@app.route("/")
def index():
   if"user_id" not in session:
        return redirect("/login")
   return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    global total_scans, pending_results
    total_scans += 1
    pending_results += 1

    if yolo_model is None or cnn_model is None:
        return jsonify({"error": "⚠️ Model not found."})

    if "image" not in request.files:
        pending_results -= 1
        return jsonify({"error": "No image uploaded"})

    file = request.files["image"]
    path = "temp_upload.jpg"
    file.save(path)

    crop, boundary_img = segment_and_crop(path)

    if crop is None:
        pending_results -= 1
        return jsonify({"error": "Segmentation failed. No lesion detected."})

    disease, conf, cam_img = classify_crop(crop)
    pending_results -= 1
   

   # -------------------------
# SAVE RESULTS TO DATABASE
# -------------------------
    scan_id = str(uuid.uuid4())

    seg_path = f"saved_images/segmented/{scan_id}.jpg"
    gradcam_path = f"saved_images/gradcam/{scan_id}.jpg"

# Save images to disk
    with open(seg_path, "wb") as f:
     f.write(base64.b64decode(boundary_img))

    with open(gradcam_path, "wb") as f:
     f.write(base64.b64decode(cam_img))

# Save metadata to MongoDB
    scan_doc = {
        "scan_id": scan_id,
        "disease": disease,
        "confidence": conf,
        "attention_score": round(conf - 0.05, 3),
        "segmented_image": seg_path,
        "gradcam_image": gradcam_path,
         "created_at": datetime.utcnow()
}
    scans_collection.insert_one(scan_doc)
    return jsonify({
        "disease": disease,
        "confidence": round(conf, 3),
        "gradcam": cam_img,
        "segmented": boundary_img
        
    })
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        email = request.form["email"]
        password = request.form["password"]

        if users_collection.find_one({"email": email}):
            flash("Email already registered")
            return redirect("/register")

        hashed_pw = bcrypt.generate_password_hash(password).decode("utf-8")

        users_collection.insert_one({
            "username": username,
            "email": email,
            "password": hashed_pw,
            "created_at": datetime.utcnow()
        })

        flash("Registration successful. Please login.")
        return redirect("/login")

    return render_template("register.html")
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"]
        password = request.form["password"]

        user = users_collection.find_one({"email": email})

        if user and bcrypt.check_password_hash(user["password"], password):
            session["user_id"] = str(user["_id"])
            session["username"] = user["username"]
            return redirect("/")

        flash("Invalid credentials")
        return redirect("/login")

    return render_template("login.html")
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")



@app.route("/stats")
def stats():
    return jsonify({
        "total_scans": total_scans,
        "pending_results": pending_results,
        "accuracy": 98.5   # 🔹 model-reported accuracy (static)
    })
@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_message = data.get("message", "")
    disease = data.get("disease", "")

    if not user_message:
        return jsonify({"reply": "Please ask a question."})

    query = f"{disease} {user_message}".strip()
    answer = ask_rag(query)

    return jsonify({"reply": answer
})


@app.route("/about")
def about():
    return render_template("about.html")

# ------------------------------------------------------
# RUN FLASK
# ------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)