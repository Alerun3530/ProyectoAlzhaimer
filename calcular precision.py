# %%
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# %%
MODEL_PATH = r"C:\Users\aleco\Downloads\ModeloAlzhaimer1.keras"
DATA_DIR   = r"C:\Users\aleco\OneDrive\Escritorio\combined_images"  

# %%
model = load_model(MODEL_PATH, compile=False)
# %%
class_names = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
print("Clases detectadas:", class_names)

# %%
def predict_label(model, img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    predictions = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(predictions[0])
    predicted_label = class_names[predicted_class]
    return predicted_label
# %%
results = []

for cls in class_names:
    folder = os.path.join(DATA_DIR, cls)
    for fname in os.listdir(folder):
        if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
            img_path = os.path.join(folder, fname)

            pred_label = predict_label(model, img_path)
            true_label = cls

            # 1 si acertó, 0 si falló
            results.append(1 if pred_label == true_label else 0)

# %%
accuracy = np.mean(results)
print(f"\nPrecisión global del modelo: {accuracy:.4f} ({accuracy*100:.2f}%)")
# %%
