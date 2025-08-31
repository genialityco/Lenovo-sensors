from constans import PORT_POSE_HAND
import pyrealsense2 as rs
import cv2
import numpy as np
import mediapipe as mp
import socket
import json
import time
import math
from typing import Dict, List, Optional, Tuple
import threading

class MotionCaptureSystem:
    def __init__(self, udp_host='127.0.0.1', udp_port=12345):
        # Configuración de RealSense
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.align = None
        
        # Configuración UDP
        self.udp_host = udp_host
        self.udp_port = udp_port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        
        # MediaPipe inicialización
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Modelos de detección
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            smooth_segmentation=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Variables de estado
        self.running = False
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.fps = 0
        self.mock_mode = False
        self.mock_time = 0
        
    def setup_camera(self, width=640, height=480, fps=30):
        """Configura la cámara RealSense"""
        try:
            # Configurar streams
            self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            
            # Iniciar pipeline
            profile = self.pipeline.start(self.config)
            
            # Configurar alineación
            align_to = rs.stream.color
            self.align = rs.align(align_to)
            
            # Obtener intrínsecos de la cámara
            color_profile = profile.get_stream(rs.stream.color)
            self.intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
            
            print(f"Cámara configurada: {width}x{height} @ {fps}fps")
            self.mock_mode = False
            return True
            
        except Exception as e:
            print(f"Error configurando cámara: {e}")
            print("Activando modo de datos simulados...")
            self.mock_mode = True
            return True  # Retornamos True para continuar con datos mockeados
    
    def generate_mock_pose_data(self):
        """Genera datos de pose simulados con movimiento natural"""
        t = self.mock_time * 2  # Factor de velocidad de animación
        
        # Movimiento base del cuerpo (respiración y balanceo sutil)
        base_y_offset = math.sin(t * 0.5) * 0.02
        sway_x = math.sin(t * 0.3) * 0.05
        
        # Movimiento de brazos más dinámico
        arm_wave = math.sin(t + 0.2) * 0.3
        arm_raise = (math.sin(t * 0.7) + 1) * 0.2
        
       

        pose_data = {
    # Cabeza y cara - ARRIBA de la imagen (Y pequeño en MediaPipe = arriba en imagen)
    'nose': {'x': 0.5 + sway_x, 'y': 0.1, 'z': 0.0, 'visibility': 1.0},
    'left_eye_inner': {'x': 0.48 + sway_x, 'y': 0.08, 'z': 0.0, 'visibility': 1.0},
    'left_eye': {'x': 0.47 + sway_x, 'y': 0.08, 'z': 0.0, 'visibility': 1.0},
    'left_eye_outer': {'x': 0.46 + sway_x, 'y': 0.08, 'z': 0.0, 'visibility': 1.0},
    'right_eye_inner': {'x': 0.52 + sway_x, 'y': 0.08, 'z': 0.0, 'visibility': 1.0},
    'right_eye': {'x': 0.53 + sway_x, 'y': 0.08, 'z': 0.0, 'visibility': 1.0},
    'right_eye_outer': {'x': 0.54 + sway_x, 'y': 0.08, 'z': 0.0, 'visibility': 1.0},
    'left_ear': {'x': 0.42 + sway_x, 'y': 0.1, 'z': -0.1, 'visibility': 1.0},
    'right_ear': {'x': 0.58 + sway_x, 'y': 0.1, 'z': -0.1, 'visibility': 1.0},
    'mouth_left': {'x': 0.48 + sway_x, 'y': 0.12, 'z': 0.0, 'visibility': 1.0},
    'mouth_right': {'x': 0.52 + sway_x, 'y': 0.12, 'z': 0.0, 'visibility': 1.0},
    
    # Torso - DEBAJO de la cabeza
    'left_shoulder': {'x': 0.4 + sway_x, 'y': 0.2, 'z': 0.0, 'visibility': 1.0},
    'right_shoulder': {'x': 0.6 + sway_x, 'y': 0.2, 'z': 0.0, 'visibility': 1.0},
    
    # Brazos - COLGANDO hacia abajo de forma natural
    'left_elbow': {'x': 0.35 + sway_x + arm_wave * 0.05, 'y': 0.35 + arm_raise * 0.1, 'z': 0.1, 'visibility': 1.0},
    'right_elbow': {'x': 0.65 + sway_x - arm_wave * 0.05, 'y': 0.35 + arm_raise * 0.1, 'z': 0.1, 'visibility': 1.0},
    'left_wrist': {'x': 0.38 + sway_x + arm_wave * 0.1, 'y': 0.5 + arm_raise * 0.15, 'z': 0.15, 'visibility': 1.0},
    'right_wrist': {'x': 0.62 + sway_x - arm_wave * 0.1, 'y': 0.5 + arm_raise * 0.15, 'z': 0.15, 'visibility': 1.0},
    
    # Dedos de las manos
    'left_pinky': {'x': 0.36 + sway_x + arm_wave * 0.1, 'y': 0.52 + arm_raise * 0.15, 'z': 0.2, 'visibility': 1.0},
    'right_pinky': {'x': 0.64 + sway_x - arm_wave * 0.1, 'y': 0.52 + arm_raise * 0.15, 'z': 0.2, 'visibility': 1.0},
    'left_index': {'x': 0.4 + sway_x + arm_wave * 0.1, 'y': 0.52 + arm_raise * 0.15, 'z': 0.2, 'visibility': 1.0},
    'right_index': {'x': 0.6 + sway_x - arm_wave * 0.1, 'y': 0.52 + arm_raise * 0.15, 'z': 0.2, 'visibility': 1.0},
    'left_thumb': {'x': 0.39 + sway_x + arm_wave * 0.1, 'y': 0.48 + arm_raise * 0.15, 'z': 0.18, 'visibility': 1.0},
    'right_thumb': {'x': 0.61 + sway_x - arm_wave * 0.1, 'y': 0.48 + arm_raise * 0.15, 'z': 0.18, 'visibility': 1.0},
    
    # Cadera - EN EL MEDIO del torso
    'left_hip': {'x': 0.45 + sway_x, 'y': 0.45, 'z': 0.0, 'visibility': 1.0},
    'right_hip': {'x': 0.55 + sway_x, 'y': 0.45, 'z': 0.0, 'visibility': 1.0},
    
    # Piernas - HACIA ABAJO desde las caderas
    'left_knee': {'x': 0.45 + sway_x + math.sin(t * 1.2) * 0.02, 'y': 0.65, 'z': 0.05, 'visibility': 1.0},
    'right_knee': {'x': 0.55 + sway_x - math.sin(t * 1.2) * 0.02, 'y': 0.65, 'z': 0.05, 'visibility': 1.0},
    'left_ankle': {'x': 0.45 + sway_x + math.sin(t * 1.2) * 0.03, 'y': 0.85, 'z': 0.1, 'visibility': 1.0},
    'right_ankle': {'x': 0.55 + sway_x - math.sin(t * 1.2) * 0.03, 'y': 0.85, 'z': 0.1, 'visibility': 1.0},
    'left_heel': {'x': 0.45 + sway_x + math.sin(t * 1.2) * 0.03, 'y': 0.88, 'z': 0.05, 'visibility': 1.0},
    'right_heel': {'x': 0.55 + sway_x - math.sin(t * 1.2) * 0.03, 'y': 0.88, 'z': 0.05, 'visibility': 1.0},
    'left_foot_index': {'x': 0.45 + sway_x + math.sin(t * 1.2) * 0.03, 'y': 0.88, 'z': 0.15, 'visibility': 1.0},
    'right_foot_index': {'x': 0.55 + sway_x - math.sin(t * 1.2) * 0.03, 'y': 0.88, 'z': 0.15, 'visibility': 1.0}
}
        
        return {
            'type': 'pose',
            'landmarks': pose_data,
            'timestamp': time.time()
        }
    
    def generate_mock_hand_data(self):
        """Genera datos de manos simulados con movimiento natural"""
        t = self.mock_time * 3
        
        hands_data = []
        
        # Mano izquierda
        left_base_x = -0.35 + math.sin(t) * 0.3
        left_base_y = -0.1 + (math.sin(t * 0.7) + 1) * 0.15
        left_base_z = 1.3
        
        # Mano derecha
        right_base_x = 0.35 - math.sin(t) * 0.3
        right_base_y = -0.1 + (math.sin(t * 0.7) + 1) * 0.15
        right_base_z = 1.3
        
        # Generar landmarks para ambas manos
        for hand_side, base_x, base_y, base_z in [('left', left_base_x, left_base_y, left_base_z), 
                                                   ('right', right_base_x, right_base_y, right_base_z)]:
            
            # Movimiento sutil de dedos
            finger_curl = math.sin(t * 2 + (1 if hand_side == 'left' else 0)) * 0.02
            
            hand_landmarks = {
                'wrist': {'x': base_x, 'y': base_y, 'z': base_z, 'visibility': 1.0},
                
                # Pulgar
                'thumb_cmc': {'x': base_x + (0.02 if hand_side == 'right' else -0.02), 'y': base_y + 0.01, 'z': base_z + 0.01, 'visibility': 1.0},
                'thumb_mcp': {'x': base_x + (0.03 if hand_side == 'right' else -0.03), 'y': base_y + 0.02, 'z': base_z + 0.02, 'visibility': 1.0},
                'thumb_ip': {'x': base_x + (0.04 if hand_side == 'right' else -0.04), 'y': base_y + 0.03, 'z': base_z + 0.025, 'visibility': 1.0},
                'thumb_tip': {'x': base_x + (0.045 if hand_side == 'right' else -0.045), 'y': base_y + 0.035, 'z': base_z + 0.03, 'visibility': 1.0},
                
                # Índice
                'index_mcp': {'x': base_x + (0.01 if hand_side == 'right' else -0.01), 'y': base_y + 0.04, 'z': base_z, 'visibility': 1.0},
                'index_pip': {'x': base_x + (0.015 if hand_side == 'right' else -0.015), 'y': base_y + 0.06 + finger_curl, 'z': base_z, 'visibility': 1.0},
                'index_dip': {'x': base_x + (0.02 if hand_side == 'right' else -0.02), 'y': base_y + 0.075 + finger_curl, 'z': base_z, 'visibility': 1.0},
                'index_tip': {'x': base_x + (0.025 if hand_side == 'right' else -0.025), 'y': base_y + 0.085 + finger_curl, 'z': base_z, 'visibility': 1.0},
                
                # Medio
                'middle_mcp': {'x': base_x, 'y': base_y + 0.045, 'z': base_z, 'visibility': 1.0},
                'middle_pip': {'x': base_x, 'y': base_y + 0.065 + finger_curl, 'z': base_z - 0.005, 'visibility': 1.0},
                'middle_dip': {'x': base_x, 'y': base_y + 0.08 + finger_curl, 'z': base_z - 0.005, 'visibility': 1.0},
                'middle_tip': {'x': base_x, 'y': base_y + 0.09 + finger_curl, 'z': base_z - 0.005, 'visibility': 1.0},
                
                # Anular
                'ring_mcp': {'x': base_x + (-0.01 if hand_side == 'right' else 0.01), 'y': base_y + 0.04, 'z': base_z, 'visibility': 1.0},
                'ring_pip': {'x': base_x + (-0.015 if hand_side == 'right' else 0.015), 'y': base_y + 0.06 + finger_curl, 'z': base_z, 'visibility': 1.0},
                'ring_dip': {'x': base_x + (-0.02 if hand_side == 'right' else 0.02), 'y': base_y + 0.075 + finger_curl, 'z': base_z, 'visibility': 1.0},
                'ring_tip': {'x': base_x + (-0.025 if hand_side == 'right' else 0.025), 'y': base_y + 0.085 + finger_curl, 'z': base_z, 'visibility': 1.0},
                
                # Meñique
                'pinky_mcp': {'x': base_x + (-0.02 if hand_side == 'right' else 0.02), 'y': base_y + 0.035, 'z': base_z, 'visibility': 1.0},
                'pinky_pip': {'x': base_x + (-0.025 if hand_side == 'right' else 0.025), 'y': base_y + 0.05 + finger_curl, 'z': base_z, 'visibility': 1.0},
                'pinky_dip': {'x': base_x + (-0.03 if hand_side == 'right' else 0.03), 'y': base_y + 0.06 + finger_curl, 'z': base_z, 'visibility': 1.0},
                'pinky_tip': {'x': base_x + (-0.035 if hand_side == 'right' else 0.035), 'y': base_y + 0.07 + finger_curl, 'z': base_z, 'visibility': 1.0}
            }
            
            hands_data.append({
                'hand': hand_side,
                'landmarks': hand_landmarks,
                'score': 0.95
            })
        
        return {
            'type': 'hands',
            'hands': hands_data,
            'timestamp': time.time()
        }
    
    def run_mock_mode(self):
        """Ejecuta el sistema en modo de datos simulados"""
        print("=== MODO DE DATOS SIMULADOS ACTIVADO ===")
        print(f"Enviando datos mockeados a {self.udp_host}:{self.udp_port}")
        print("Presiona Ctrl+C para salir")
        
        # Crear ventana de visualización simulada
        mock_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        try:
            while self.running:
                # Actualizar tiempo de simulación
                self.mock_time = time.time() % (2 * math.pi)  # Ciclo de 2π segundos
                
                # Generar y enviar datos de pose
                pose_data = self.generate_mock_pose_data()
                self.send_udp_data(pose_data)
                
                # Generar y enviar datos de manos
                hands_data = self.generate_mock_hand_data()
                self.send_udp_data(hands_data)
                
                # Mostrar imagen simulada con información
                mock_image.fill(30)  # Fondo gris oscuro
                
                # Agregar texto informativo
                cv2.putText(mock_image, 'MODO SIMULADO', (50, 50),
                          cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(mock_image, 'Enviando datos mockeados...', (50, 100),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Mostrar información de conexión
                cv2.putText(mock_image, f'UDP: {self.udp_host}:{self.udp_port}', (50, 130),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                
                # Calcular y mostrar FPS
                self.calculate_fps()
                cv2.putText(mock_image, f'FPS: {self.fps}', (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Indicador visual de envío de datos
                pulse = int((math.sin(self.mock_time * 4) + 1) * 127)
                cv2.circle(mock_image, (580, 50), 20, (0, pulse, 0), -1)
                cv2.putText(mock_image, 'TX', (570, 55),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                cv2.imshow('Motion Capture - MODO SIMULADO', mock_image)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # Controlar FPS (30 FPS simulados)
                time.sleep(1/30)
                
        except KeyboardInterrupt:
            print("\nInterrumpido por el usuario")
    
    def get_3d_coordinates(self, landmarks, depth_frame, color_frame):
        """Convierte landmarks 2D a coordenadas 3D usando información de profundidad"""
        landmarks_3d = []
        
        height, width = color_frame.shape[:2]
        
        for landmark in landmarks:
            # Coordenadas 2D normalizadas a píxeles
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            
            # Obtener profundidad (en metros)
            if 0 <= x < width and 0 <= y < height:
                depth = depth_frame.get_distance(x, y)
                
                # Convertir a coordenadas del mundo real
                if depth > 0:
                    # Usar intrínsecos para desprojectar
                    point_3d = rs.rs2_deproject_pixel_to_point(
                        self.intrinsics, [x, y], depth
                    )
                    landmarks_3d.append({
                        'x': point_3d[0],
                        'y': -point_3d[1],  # Invertir Y para Unity
                        'z': point_3d[2],
                        'visibility': landmark.visibility if hasattr(landmark, 'visibility') else 1.0
                    })
                else:
                    # Si no hay datos de profundidad, usar estimación
                    landmarks_3d.append({
                        'x': (landmark.x - 0.5) * 2.0,
                        'y': -(landmark.y - 0.5) * 2.0,
                        'z': 1.0,
                        'visibility': landmark.visibility if hasattr(landmark, 'visibility') else 0.5
                    })
            else:
                landmarks_3d.append({
                    'x': 0, 'y': 0, 'z': 0, 'visibility': 0
                })
                
        return landmarks_3d
    
    def process_pose_landmarks(self, landmarks, depth_frame, color_frame):
        """Procesa los landmarks del cuerpo"""
        if not landmarks:
            return None
            
        landmarks_3d = self.get_3d_coordinates(landmarks.landmark, depth_frame, color_frame)
        
        # Mapeo de landmarks de MediaPipe a nombres comprensibles
        pose_names = [
            'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer',
            'right_eye_inner', 'right_eye', 'right_eye_outer',
            'left_ear', 'right_ear', 'mouth_left', 'mouth_right',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_pinky', 'right_pinky',
            'left_index', 'right_index', 'left_thumb', 'right_thumb',
            'left_hip', 'right_hip', 'left_knee', 'right_knee',
            'left_ankle', 'right_ankle', 'left_heel', 'right_heel',
            'left_foot_index', 'right_foot_index'
        ]
        
        pose_data = {}
        for i, name in enumerate(pose_names):
            if i < len(landmarks_3d):
                pose_data[name] = landmarks_3d[i]
        
        return {
            'type': 'pose',
            'landmarks': pose_data,
            'timestamp': time.time()
        }
    
    def process_hand_landmarks(self, hand_landmarks_list, hand_world_landmarks_list, 
                              handedness_list, depth_frame, color_frame):
        """Procesa los landmarks de las manos"""
        hands_data = []
        
        for i, (landmarks, world_landmarks, handedness) in enumerate(
            zip(hand_landmarks_list, hand_world_landmarks_list or [], handedness_list)
        ):
            if landmarks:
                # Usar world landmarks si están disponibles, sino convertir de 2D
                if world_landmarks:
                    landmarks_3d = []
                    for landmark in world_landmarks.landmark:
                        landmarks_3d.append({
                            'x': landmark.x,
                            'y': -landmark.y,  # Invertir Y para Unity
                            'z': landmark.z,
                            'visibility': 1.0
                        })
                else:
                    landmarks_3d = self.get_3d_coordinates(landmarks.landmark, depth_frame, color_frame)
                
                # Nombres de los landmarks de la mano
                hand_names = [
                    'wrist', 'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',
                    'index_mcp', 'index_pip', 'index_dip', 'index_tip',
                    'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',
                    'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',
                    'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip'
                ]
                
                hand_data = {}
                for j, name in enumerate(hand_names):
                    if j < len(landmarks_3d):
                        hand_data[name] = landmarks_3d[j]
                
                hands_data.append({
                    'hand': handedness.classification[0].label.lower(),
                    'landmarks': hand_data,
                    'score': handedness.classification[0].score
                })
        
        if hands_data:
            return {
                'type': 'hands',
                'hands': hands_data,
                'timestamp': time.time()
            }
        return None
    
    def send_udp_data(self, data):
        """Envía datos por UDP a Unity"""
        try:
            json_data = json.dumps(data, separators=(',', ':'))
            self.sock.sendto(json_data.encode('utf-8'), (self.udp_host, self.udp_port))
        except Exception as e:
            print(f"Error enviando datos UDP: {e}")
    
    def calculate_fps(self):
        """Calcula FPS"""
        self.frame_count += 1
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count
            self.frame_count = 0
            self.last_fps_time = current_time
    
    def draw_landmarks(self, image, pose_results, hands_results):
        """Dibuja landmarks en la imagen para visualización"""
        # Dibujar pose
        if pose_results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                image, pose_results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
            )
        
        # Dibujar manos
        if hands_results.multi_hand_landmarks:
            for hand_landmarks in hands_results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    image, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
                    self.mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2)
                )
        
        return image
    
    def run(self, show_preview=True):
        """Función principal del sistema"""
        if not self.setup_camera():
            return
        
        # Si está en modo mock, ejecutar la función específica
        if self.mock_mode:
            self.running = True
            self.run_mock_mode()
            return
        
        self.running = True
        print(f"Sistema iniciado. Enviando datos a {self.udp_host}:{self.udp_port}")
        print("Presiona 'q' para salir")
        
        try:
            while self.running:
                # Obtener frames
                frames = self.pipeline.wait_for_frames()
                aligned_frames = self.align.process(frames)
                
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()
                
                if not depth_frame or not color_frame:
                    continue
                
                # Convertir a arrays numpy
                color_image = np.asanyarray(color_frame.get_data())
                
                # Procesar con MediaPipe
                rgb_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
                
                # Detectar pose y manos
                pose_results = self.pose.process(rgb_image)
                hands_results = self.hands.process(rgb_image)
                
                # Procesar y enviar datos de pose
                if pose_results.pose_landmarks:
                    pose_data = self.process_pose_landmarks(
                        pose_results.pose_landmarks, depth_frame, color_image
                    )
                    if pose_data:
                        self.send_udp_data(pose_data)
                
                # Procesar y enviar datos de manos
                if hands_results.multi_hand_landmarks:
                    hands_data = self.process_hand_landmarks(
                        hands_results.multi_hand_landmarks,
                        getattr(hands_results, 'multi_hand_world_landmarks', None),
                        hands_results.multi_handedness,
                        depth_frame, color_image
                    )
                    if hands_data:
                        self.send_udp_data(hands_data)
                
                # Mostrar preview si está habilitado
                if show_preview:
                    display_image = self.draw_landmarks(color_image, pose_results, hands_results)
                    
                    # Agregar información de FPS
                    self.calculate_fps()
                    cv2.putText(display_image, f'FPS: {self.fps}', (10, 30),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    cv2.imshow('Motion Capture - RealSense', display_image)
                    
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
        
        except KeyboardInterrupt:
            print("\nInterrumpido por el usuario")
        except Exception as e:
            print(f"Error en el bucle principal: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Limpia recursos"""
        self.running = False
        if self.pipeline and not self.mock_mode:
            self.pipeline.stop()
        self.sock.close()
        cv2.destroyAllWindows()
        print("Sistema detenido correctamente")

# Función para ejecutar el sistema
def main():
    # Configuración
    UDP_HOST = '127.0.0.1'  # Cambiar por la IP de Unity si está en otra máquina
    UDP_PORT = PORT_POSE_HAND        # Puerto que Unity debe escuchar
    
    # Crear y ejecutar el sistema
    motion_capture = MotionCaptureSystem(UDP_HOST, UDP_PORT)
    motion_capture.run(show_preview=True)

if __name__ == "__main__":
    main()