import torch
from transformers import AutoModelForObjectDetection, AutoImageProcessor
from PIL import Image
import requests
import cv2

# 1. Cargar el modelo y procesador
model_name = "RajatDave/soccer-ball-detection"
processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModelForObjectDetection.from_pretrained(model_name)

# 2. Cargar una imagen de prueba (puedes usar OpenCV o URL)
url = "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/bus.jpg"  # reemplázala con tu imagen
image = Image.open(requests.get(url, stream=True).raw)

# 3. Preprocesar imagen
inputs = processor(images=image, return_tensors="pt")

# 4. Hacer inferencia
with torch.no_grad():
    outputs = model(**inputs)

# 5. Postprocesamiento (detecciones con puntajes)
results = processor.post_process_object_detection(
    outputs,
    target_sizes=torch.tensor([image.size[::-1]]),  # (alto, ancho)
    threshold=0.3
)[0]

# 6. Dibujar las detecciones en OpenCV
cv2_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
    box = [round(i) for i in box.tolist()]
    cv2.rectangle(cv2_image, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
    cv2.putText(cv2_image, f"Ball {score:.2f}", (box[0], box[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

cv2.imshow("Soccer Ball Detection", cv2_image)
cv2.waitKey(0)
cv2.destroyAllWindows()