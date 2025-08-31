import socket
import json
import tkinter as tk
import numpy as np
import time
import cv2
import pyrealsense2 as rs
try:
    import mediapipe as mp
except ImportError:
    print("MediaPipe no está instalado. Instálalo con 'pip install mediapipe'.")
    exit(1)

# Configuración UDP
UDP_IP = "127.0.0.1"
PORT_TOUCH = 5066
UDP_PORT = PORT_TOUCH
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Obtener resolución de pantalla real
root = tk.Tk()
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
root.destroy()
screen_res = (screen_width, screen_height)

# Resolución del frame/ventana (wide, compatible)
frame_res = (640, 480)
frame_rate = 30

# Configurar MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils  # Para dibujar puntos clave

# Intentar conectar la cámara
pipeline = None
simulated = True
try:
    context = rs.context()
    devices = context.query_devices()
    if len(devices) == 0:
        raise RuntimeError("No se detectó ninguna cámara RealSense.")

    print(f"Cámara detectada: {devices[0].get_info(rs.camera_info.name)}")
    
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, frame_res[0], frame_res[1], rs.format.z16, frame_rate)
    config.enable_stream(rs.stream.color, frame_res[0], frame_res[1], rs.format.rgb8, frame_rate)

    try:
        pipeline.start(config)
        simulated = False
        print("Cámara RealSense conectada. Modo real activado.")
    except Exception as e:
        print(f"Error al iniciar el pipeline: {str(e)}")
        raise

except Exception as e:
    print(f"No se pudo conectar la cámara RealSense: {str(e)}")
    print("Activando modo simulado.")

if simulated:
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            data = {
                'x': x,
                'y': y,
                'resolution': frame_res,
                'screen_resolution': screen_res,
                'type': 'simulated'
            }
            message = json.dumps(data)
            sock.sendto(message.encode(), (UDP_IP, UDP_PORT))
            print(f"Enviado (simulado): {message}")

    cv2.namedWindow('Simulation')
    cv2.setMouseCallback('Simulation', mouse_callback)

    while True:
        img = np.zeros((frame_res[1], frame_res[0], 3), np.uint8)
        cv2.putText(img, "Haz clic para simular toque", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow('Simulation', img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

else:
    # Modo real: Detectar dedo con MediaPipe y profundidad
    try:
        cv2.namedWindow('RealSense Color', cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow('RealSense Depth', cv2.WINDOW_AUTOSIZE)

        is_touching = False  # Variable de estado para el toque

        while True:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            if not depth_frame or not color_frame:
                continue

            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            color_image_bgr = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
            color_image_rgb = cv2.cvtColor(color_image_bgr, cv2.COLOR_BGR2RGB)

            depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.3), cv2.COLORMAP_JET)

            results = hands.process(color_image_rgb)
            finger_is_close = False
            x, y, depth = 0, 0, 0

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    fingertip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                    x = int(fingertip.x * frame_res[0])
                    y = int(fingertip.y * frame_res[1])

                    if 0 <= x < frame_res[0] and 0 <= y < frame_res[1]:
                        depth = depth_image[y, x]
                        
                        # Umbral de profundidad para detectar el "toque"
                        touch_threshold_min = 90  # en milímetros
                        touch_threshold_max = 110 # en milímetros

                        if touch_threshold_min < depth < touch_threshold_max:
                            finger_is_close = True
                            # Dibujar círculo en la punta del dedo cuando "toca"
                            cv2.circle(color_image_bgr, (x, y), 5, (0, 255, 0), -1)
                            cv2.circle(depth_colormap, (x, y), 5, (0, 255, 0), -1)

            # Lógica para enviar el evento de toque solo una vez
            if finger_is_close and not is_touching:
                is_touching = True
                data = {
                    'x': int(x),
                    'y': int(y),
                    'resolution': frame_res,
                    'screen_resolution': screen_res,
                    'type': 'real_touch', # Nuevo tipo para diferenciar
                    'depth': int(depth)
                }
                message = json.dumps(data)
                sock.sendto(message.encode(), (UDP_IP, UDP_PORT))
                print(f"Toque detectado: {message}")
            
            # Resetear el estado de toque cuando el dedo se aleja
            elif not finger_is_close and is_touching:
                is_touching = False
                print("Toque finalizado.")


            # Mostrar imágenes
            cv2.imshow('RealSense Color', color_image_bgr)
            cv2.imshow('RealSense Depth', depth_colormap)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            time.sleep(0.01) # Reducido para una respuesta más rápida

    except Exception as e:
        print(f"Error durante la captura de frames: {str(e)}")
    finally:
        pipeline.stop()
        hands.close()
        cv2.destroyAllWindows()

sock.close()