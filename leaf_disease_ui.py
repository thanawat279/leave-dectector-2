import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import cv2
import tensorflow as tf

# ---------------- CONFIG ---------------- #
MODEL_PATH = "plant_disease_model.h5"
IMG_SIZE = 224

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# ---------------- GUI ---------------- #
root = tk.Tk()
root.title("Plant Leaf Disease Detection")
root.geometry("500x600")

title = tk.Label(
    root,
    text="🏆 Plant Leaf Disease Detection",
    font=("Arial", 18, "bold")
)
title.pack(pady=10)

image_label = tk.Label(root)
image_label.pack(pady=10)

result_label = tk.Label(root, font=("Arial", 14, "bold"))
result_label.pack(pady=10)

confidence_label = tk.Label(root, font=("Arial", 12))
confidence_label.pack()

# ---------------- FUNCTIONS ---------------- #
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def select_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if not file_path:
        return

    # Show image in GUI
    img = Image.open(file_path)
    img.thumbnail((300, 300))
    img_tk = ImageTk.PhotoImage(img)
    image_label.config(image=img_tk)
    image_label.image = img_tk

    # Predict
    img_array = preprocess_image(file_path)
    pred = model.predict(img_array)[0][0]

    # Correct confidence logic
    if pred >= 0.5:
        label = "🌿 Diseased Leaf"
        confidence = pred * 100
        color = "red"
    else:
        label = "🍃 Healthy Leaf"
        confidence = (1 - pred) * 100
        color = "green"

    result_label.config(text=label, fg=color)
    confidence_label.config(
        text=f"Confidence: {confidence:.2f}%",
        fg=color
    )

# ---------------- BUTTON ---------------- #
btn = tk.Button(
    root,
    text="Select Image",
    command=select_image,
    font=("Arial", 12),
    width=20
)
btn.pack(pady=20)

root.mainloop()
