import socket
import json
import cv2
import mediapipe as mp

# Configuración del socket UDP
UDP_IP = "127.0.0.1"
UDP_PORT = 5065
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Inicialización de MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
cap = cv2.VideoCapture(0)

# Diccionario para etiquetar los 21 landmarks de la mano
hand_landmark_names = {
    0: "WRIST",
    1: "THUMB_CMC",
    2: "THUMB_MCP",
    3: "THUMB_IP",
    4: "THUMB_TIP",
    5: "INDEX_FINGER_MCP",
    6: "INDEX_FINGER_PIP",
    7: "INDEX_FINGER_DIP",
    8: "INDEX_FINGER_TIP",
    9: "MIDDLE_FINGER_MCP",
    10: "MIDDLE_FINGER_PIP",
    11: "MIDDLE_FINGER_DIP",
    12: "MIDDLE_FINGER_TIP",
    13: "RING_FINGER_MCP",
    14: "RING_FINGER_PIP",
    15: "RING_FINGER_DIP",
    16: "RING_FINGER_TIP",
    17: "PINKY_MCP",
    18: "PINKY_PIP",
    19: "PINKY_DIP",
    20: "PINKY_TIP"
}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo leer el frame de la cámara")
        break

    # Convertir la imagen a RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)

    if results.multi_hand_landmarks:
        all_hands_landmarks = []
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            # Identificar si es mano izquierda o derecha (si está disponible)
            hand_label = results.multi_handedness[hand_idx].classification[0].label  # 'Left' o 'Right'
            landmarks = [
                {
                    "hand": hand_label,
                    "name": hand_landmark_names[i],
                    "x": float(lm.x),
                    "y": float(lm.y),
                    "z": float(lm.z)
                } for i, lm in enumerate(hand_landmarks.landmark)
            ]
            all_hands_landmarks.extend(landmarks)

        if len(all_hands_landmarks) > 0:
            # Convertir los datos a JSON
            message = json.dumps({"hand_landmarks": all_hands_landmarks}, ensure_ascii=True).encode('utf-8')
            if len(message) > 65507:
                print(f"Advertencia: Mensaje demasiado grande ({len(message)} bytes)")
            else:
                sock.sendto(message, (UDP_IP, UDP_PORT))
                print(f"Enviados {len(all_hands_landmarks)} landmarks de manos: {json.dumps({'hand_landmarks': all_hands_landmarks[:2]}, ensure_ascii=True)}...")
        else:
            print("Lista de landmarks de manos vacía")
    else:
        print("No se detectaron landmarks de manos")

    # Salir al presionar 'q'
    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

# Liberar recursos
cap.release()
sock.close()
hands.close()