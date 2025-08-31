import socket
import json
import cv2
import mediapipe as mp

# Configuración del socket UDP
UDP_IP = "127.0.0.1"
UDP_PORT = 5065
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Inicialización de MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
cap = cv2.VideoCapture(0)

# Diccionario para mapear índices de landmarks a nombres de partes del cuerpo
landmark_names = {
    0: "NOSE",
    1: "LEFT_EYE_INNER",
    2: "LEFT_EYE",
    3: "LEFT_EYE_OUTER",
    4: "RIGHT_EYE_INNER",
    5: "RIGHT_EYE",
    6: "RIGHT_EYE_OUTER",
    7: "LEFT_EAR",
    8: "RIGHT_EAR",
    9: "MOUTH_LEFT",
    10: "MOUTH_RIGHT",
    11: "LEFT_SHOULDER",
    12: "RIGHT_SHOULDER",
    13: "LEFT_ELBOW",
    14: "RIGHT_ELBOW",
    15: "LEFT_WRIST",
    16: "RIGHT_WRIST",
    17: "LEFT_PINKY",
    18: "RIGHT_PINKY",
    19: "LEFT_INDEX",
    20: "RIGHT_INDEX",
    21: "LEFT_THUMB",
    22: "RIGHT_THUMB",
    23: "LEFT_HIP",
    24: "RIGHT_HIP",
    25: "LEFT_KNEE",
    26: "RIGHT_KNEE",
    27: "LEFT_ANKLE",
    28: "RIGHT_ANKLE",
    29: "LEFT_HEEL",
    30: "RIGHT_HEEL",
    31: "LEFT_FOOT_INDEX",
    32: "RIGHT_FOOT_INDEX"
}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo leer el frame de la cámara")
        break

    # Convertir la imagen a RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image)

    if results.pose_landmarks:
        # Crear una lista de landmarks con sus etiquetas
        landmarks = [
            {
                "name": landmark_names[i],
                "x": float(lm.x),
                "y": float(lm.y),
                "z": float(lm.z)
            } for i, lm in enumerate(results.pose_landmarks.landmark)
        ]
        
        if len(landmarks) > 0:
            # Convertir los datos a JSON
            message = json.dumps({"landmarks": landmarks}, ensure_ascii=True).encode('utf-8')
            if len(message) > 65507:
                print(f"Advertencia: Mensaje demasiado grande ({len(message)} bytes)")
            else:
                sock.sendto(message, (UDP_IP, UDP_PORT))
                print(f"Enviados {len(landmarks)} landmarks: {json.dumps({'landmarks': landmarks[:2]}, ensure_ascii=True)}...")
        else:
            print("Lista de landmarks vacía")
    else:
        print("No se detectaron landmarks")

    # Salir al presionar 'q'
    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

# Liberar recursos
cap.release()
sock.close()
pose.close()