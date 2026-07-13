import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# تحميل النموذج
model = load_model("keras_model.h5", compile=False)

# قراءة أسماء الفئات
with open("labels.txt", "r") as f:
    labels = [line.strip().split(" ", 1)[1] for line in f.readlines()]

# اسم الصورة التي تريد اختبارها
image = Image.open("test.jpg").convert("RGB")
image = image.resize((224, 224))

image_array = np.asarray(image).astype(np.float32) / 255.0
image_array = np.expand_dims(image_array, axis=0)

prediction = model.predict(image_array)
index = np.argmax(prediction)
confidence = prediction[0][index] * 100

print("Prediction:", labels[index])
print(f"Confidence: {confidence:.2f}%")