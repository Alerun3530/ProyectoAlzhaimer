# %%
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

model = load_model("C:/Users/aleco/Downloads/ModeloAlzhaimer1.keras", compile=False)
# Clases
# %%
class_names = ['Mild Demented', 'Moderate Demented', 'Non-Demented', 'Very Mild Demented']
# %%
from tensorflow.keras.preprocessing import image
def predict_and_show(model, img_path):
    # Cargar y procesar la imagen
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalización

    # Predicción
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    predicted_label = class_names[predicted_class]

    # Mostrar imagen con predicción
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Predicted class: {predicted_label}")
    plt.show()

    return predicted_label
# %%
predict_and_show(model, r"C:\Users\aleco\Downloads\OriginalDataset\ModerateDemented\moderateDem28.jpg" )
# %%
