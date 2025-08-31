import socket
import json
import cv2
import mediapipe as mp

# Configuración del socket UDP
UDP_IP = "127.0.0.1"
UDP_PORT = 5065
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Inicialización de MediaPipe
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
cap = cv2.VideoCapture(0)

# Diccionario para etiquetar los landmarks del cuerpo
pose_landmark_names = {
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

# Diccionario para etiquetar los landmarks de la mano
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

# Preguntar al usuario qué modelo(s) usar
print("Elige el modo de detección:")
print("1. Solo Pose (cuerpo)")
print("2. Solo Hands (manos)")
print("3. Ambos (Pose y Hands)")
mode = input("Ingresa el número del modo (1, 2 o 3): ")

# Validar la entrada
if mode not in ["1", "2", "3"]:
    print("Modo inválido. Usando ambos (Pose y Hands) por defecto.")
    mode = "3"

# Inicializar los modelos según el modo seleccionado
pose = None
hands = None
if mode in ["1", "3"]:
    pose = mp_pose.Pose()
if mode in ["2", "3"]:
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo leer el frame de la cámara")
        break

    # Convertir la imagen a RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    data = {}

    # Procesar Pose si está habilitado
    if pose:
        pose_results = pose.process(image)
        if pose_results.pose_landmarks:
            pose_landmarks = [
                {
                    "name": pose_landmark_names[i],
                    "x": float(lm.x),
                    "y": float(lm.y),
                    "z": float(lm.z)
                } for i, lm in enumerate(pose_results.pose_landmarks.landmark)
            ]
            data["pose_landmarks"] = pose_landmarks

    # Procesar Hands si está habilitado
    if hands:
        hand_results = hands.process(image)
        if hand_results.multi_hand_landmarks:
            all_hands_landmarks = []
            for hand_idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                hand_label = hand_results.multi_handedness[hand_idx].classification[0].label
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
            data["hand_landmarks"] = all_hands_landmarks

    if data:
        # Convertir los datos a JSON
        
        message = json.dumps(data, ensure_ascii=True).encode('utf-8')
        if len(message) > 65507:
            print(f"Advertencia: Mensaje demasiado grande ({len(message)} bytes)")
        else:
            sock.sendto(message, (UDP_IP, UDP_PORT))
            print(f"Enviados {len(data.get('pose_landmarks', []))} pose landmarks y {len(data.get('hand_landmarks', []))} hand landmarks")
    else:
        print("No se detectaron landmarks")

    # Salir al presionar 'q'
    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

# Liberar recursos
cap.release()
sock.close()
if pose:
    pose.close()
if hands:
    hands.close()