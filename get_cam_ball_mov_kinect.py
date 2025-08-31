import asyncio
import platform
import threading
import queue
import time
import numpy as np
import cv2
from collections import deque
import socket
import json
import warnings
import os
import math
from pykinect2024 import PyKinect2024
from pykinect2024.PyKinect2024 import *
from pykinect2024 import PyKinectRuntime
import ctypes

warnings.filterwarnings("ignore")

try:
    import torch
    from ultralytics import YOLO
    from huggingface_hub import hf_hub_url, cached_download
    ML_AVAILABLE = True
    print("YOLO y Hugging Face importados correctamente")
except ImportError as e:
    print(f"Error importando dependencias de YOLO/HuggingFace: {e}")
    ML_AVAILABLE = False

class WallImpactConfiguration:
    CAMERA_HEIGHT_FROM_GROUND = 2000
    CAMERA_DISTANCE_FROM_WALL = 2900
    WALL_HEIGHT = 2500
    WALL_WIDTH = 1200
    
    # Adjusted for Kinect's 1920x1080 color resolution
    WALL_AREA_2D = {
        'left': 510,   # Scaled from 170 * (1920/640)
        'right': 1311, # Scaled from 437 * (1920/640)
        'top': 0,
        'bottom': 1080 # Scaled from 480 * (1080/480)
    }
    
    WALL_DEPTH_MIN = 2700
    WALL_DEPTH_MAX = 2900
    WALL_DEPTH_CENTER = 2900
    DEPTH_TOLERANCE = 400
    BALL_PROXIMITY_THRESHOLD = 300
    MIN_FRAMES_FOR_IMPACT = 1
    MAX_FRAMES_NO_DETECTION = 2
    CONFIDENCE_THRESHOLD = 0.6
    IMPACT_COOLDOWN = 2.0
    MIN_VELOCITY_THRESHOLD = 100
    TRAJECTORY_SMOOTHING = 5
    MIN_BALL_SIZE = 20  # Diámetro mínimo en píxeles
    MAX_BALL_SIZE = 200 # Diámetro máximo en píxeles
    ALLOWED_CATEGORIES = [
        "sports ball", "frisbee", "tennis racket", "cup", "bottle", "wine glass",
        "bowl", "spoon", "banana", "apple", "orange", "donut", "cake", "clock",
        "vase", "toilet", "sink"
    ]
    
    @classmethod
    def is_impact_by_depth_and_proximity(cls, x_pixel, y_pixel, measured_depth):
        expected_wall_depth = cls.WALL_DEPTH_CENTER
        depth_difference = abs(measured_depth - expected_wall_depth)
        is_impact = (depth_difference <= cls.BALL_PROXIMITY_THRESHOLD and
                    cls.WALL_DEPTH_MIN <= measured_depth <= cls.WALL_DEPTH_MAX)
        return is_impact, expected_wall_depth, depth_difference
    
    @classmethod
    def is_close_to_wall(cls, x_pixel, y_pixel, measured_depth):
        expected_wall_depth = cls.WALL_DEPTH_CENTER
        depth_difference = abs(measured_depth - expected_wall_depth)
        is_close = depth_difference < cls.DEPTH_TOLERANCE
        return is_close, expected_wall_depth, depth_difference
    
    @classmethod
    def get_wall_coordinates(cls, x_pixel, y_pixel):
        wall_x = (x_pixel - cls.WALL_AREA_2D['left']) / (cls.WALL_AREA_2D['right'] - cls.WALL_AREA_2D['left'])
        wall_y = (y_pixel - cls.WALL_AREA_2D['top']) / (cls.WALL_AREA_2D['bottom'] - cls.WALL_AREA_2D['top'])
        return max(0.0, min(1.0, wall_x)), max(0.0, min(1.0, wall_y))
    
    @classmethod
    def get_real_wall_coordinates(cls, x_pixel, y_pixel):
        wall_x_norm, wall_y_norm = cls.get_wall_coordinates(x_pixel, y_pixel)
        x_real = wall_x_norm * cls.WALL_WIDTH
        y_real = (1.0 - wall_y_norm) * cls.WALL_HEIGHT
        return x_real, y_real
    
    @classmethod
    def get_impact_info(cls, x_pixel, y_pixel, measured_depth):
        is_impact, expected_depth, depth_diff = cls.is_impact_by_depth_and_proximity(x_pixel, y_pixel, measured_depth)
        wall_x_norm, wall_y_norm = cls.get_wall_coordinates(x_pixel, y_pixel)
        wall_x_real, wall_y_real = cls.get_real_wall_coordinates(x_pixel, y_pixel)
        return {
            'pixel_coordinates': (x_pixel, y_pixel),
            'wall_coordinates_normalized': (wall_x_norm, wall_y_norm),
            'wall_coordinates_real': (wall_x_real, wall_y_real),
            'measured_depth': measured_depth,
            'expected_depth': expected_depth,
            'depth_difference': depth_diff,
            'is_impact': is_impact,
            'status': 'IMPACTO!' if is_impact else 'NO_IMPACTO',
            'impact_zone': cls._get_wall_zone_name(wall_x_norm, wall_y_norm)
        }
    
    @classmethod
    def _get_wall_zone_name(cls, wall_x, wall_y):
        zones = []
        if wall_y < 0.33:
            zones.append("Inferior")
        elif wall_y < 0.67:
            zones.append("Medio")
        else:
            zones.append("Superior")
        if wall_x < 0.33:
            zones.append("Izquierda")
        elif wall_x < 0.67:
            zones.append("Centro")
        else:
            zones.append("Derecha")
        return " ".join(zones)

class KinectFrameCapture:
    def __init__(self):
        self.kinect = PyKinectRuntime.PyKinectRuntime(PyKinect2024.FrameSourceTypes_Color | PyKinect2024.FrameSourceTypes_Depth)
        self.frame_queue = queue.Queue(maxsize=5)
        self.running = False
        self.capture_thread = None
        self.frame_count = 0
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.current_fps = 0
        # Get depth intrinsics (approximate, may need calibration)
        self.depth_intrinsics = {
            'width': 512,
            'height': 424,
            'fx': 365.456,  # Approximate focal length (mm)
            'fy': 365.456,
            'cx': 256.0,    # Principal point x
            'cy': 212.0     # Principal point y
        }
        self.depth_scale = 0.001  # Kinect depth in millimeters, convert to meters

    def start(self):
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.capture_thread.start()
        
    def stop(self):
        self.running = False
        if self.capture_thread is not None:
            self.capture_thread.join(timeout=2.0)
        self.kinect.close()
        
    def _capture_frames(self):
        while self.running:
            try:
                if self.kinect.has_new_color_frame() and self.kinect.has_new_depth_frame():
                    # Get color frame (1920x1080)
                    color_frame = self.kinect.get_last_color_frame()
                    color_data = np.ctypeslib.as_array(color_frame, shape=(1080, 1920, 4))  # BGRA
                    color_image = cv2.cvtColor(color_data, cv2.COLOR_BGRA2BGR)
                    # Downscale to 640x480 for processing
                    color_image = cv2.resize(color_image, (640, 480))

                    # Get depth frame (512x424)
                    depth_frame = self.kinect.get_last_depth_frame()
                    depth_data = np.ctypeslib.as_array(depth_frame, shape=(424, 512)).astype(np.uint16)

                    if color_image.size > 0 and depth_data.size > 0:
                        frame_data = {
                            'color_frame': color_frame,
                            'depth_frame': depth_frame,
                            'color_image': color_image,
                            'depth_image': depth_data,
                            'timestamp': time.time()
                        }
                        try:
                            self.frame_queue.put_nowait(frame_data)
                            self.frame_count += 1
                            self._update_fps()
                        except queue.Full:
                            try:
                                self.frame_queue.get_nowait()
                                self.frame_queue.put_nowait(frame_data)
                            except queue.Empty:
                                pass
            except Exception as e:
                print(f"Error capturing Kinect frame: {e}")
                time.sleep(0.001)
                
    def get_frame(self, timeout=0.1):
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None
            
    def _update_fps(self):
        self.fps_counter += 1
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.last_fps_time = current_time
            
    def get_fps(self):
        return self.current_fps

class HuggingFaceBallDetector:
    def __init__(self, confidence_threshold=0.86):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = None
        self.model_loaded = False
        self.load_attempts = 0
        self.max_load_attempts = 3
        
        if ML_AVAILABLE:
            self.load_model()
        else:
            print("❌ No se pueden cargar modelos ML - dependencias no disponibles")
    
    def load_model(self, repo_id="RaghavRaahul/soccer_ball_detection", model_filename="checkpoint_5.pt"):
        if self.load_attempts >= self.max_load_attempts:
            print(f"❌ Máximo número de intentos de carga alcanzado ({self.max_load_attempts})")
            return False
            
        self.load_attempts += 1
        print(f"🔄 Intento {self.load_attempts}: Cargando modelo YOLO desde HF Hub...")
        
        try:
            if torch.cuda.is_available():
                self.device = "cuda"
                print("🚀 Usando GPU (CUDA)")
            else:
                self.device = "cpu"
                print("⚙️ Usando CPU")
            
            model_url = hf_hub_url(repo_id, model_filename)
            print(f"📥 URL del modelo: {model_url}")
            cached_model_path = cached_download(model_url)
            print(f"📁 Modelo descargado a: {cached_model_path}")
            
            if not cached_model_path.endswith('.pt'):
                new_cached_model_path = f"{cached_model_path}.pt"
                if os.path.exists(new_cached_model_path):
                    os.remove(new_cached_model_path)
                os.rename(cached_model_path, new_cached_model_path)
                cached_model_path = new_cached_model_path
            
            print(f"🔧 Cargando modelo YOLO desde: {cached_model_path}")
            self.model = YOLO(cached_model_path)
            
            if self.device == "cuda":
                self.model.to('cuda')
            
            print(f"✅ Modelo {repo_id} cargado exitosamente!")
            self.model_loaded = True
            
            print("🧪 Realizando prueba del modelo...")
            test_image_np = np.zeros((480, 640, 3), dtype=np.uint8)
            test_results = self.model.predict(test_image_np, verbose=False)
            print(f"✅ Prueba exitosa - Modelo listo para usar")
            return True
            
        except Exception as e:
            print(f"❌ Error general cargando modelo: {e}")
            print("💡 Posibles soluciones:")
            print("   1. Verificar conexión a internet")
            print("   2. Actualizar ultralytics: pip install --upgrade ultralytics")
            print("   3. Limpiar caché HF: rm -rf ~/.cache/huggingface/")
            print("   4. Verificar espacio en disco")
            return False
    
    def detect_ball(self, image):
        if not self.model_loaded or self.model is None:
            if self.load_attempts < self.max_load_attempts:
                print("🔄 Intentando recargar modelo...")
                if not self.load_model():
                    return []
            else:
                return []
        
        try:
            if image is None or image.size == 0:
                return []
            
            results = self.model(
                source=image,
                conf=self.confidence_threshold,
                device=self.device
            )
            
            detections = []
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy() if result.boxes.cls is not None else None
                    for i, box in enumerate(boxes):
                        confidence = confidences[i]
                        if confidence >= self.confidence_threshold:
                            x1, y1, x2, y2 = box.astype(int)
                            if x2 > x1 and y2 > y1:
                                width = x2 - x1
                                height = y2 - y1
                                cx = (x1 + x2) // 2
                                cy = (y1 + y2) // 2
                                size_ok = (20 <= width <= 200 and 20 <= height <= 200)
                                is_in_wall = (170 <= cx <= 437 and 0 <= cy <= 480)
                                if size_ok and is_in_wall:
                                    detection = {
                                        'box': (x1, y1, x2, y2),
                                        'confidence': float(confidence),
                                        'label': f'ball_{i}' if classes is None else f'class_{int(classes[i])}'
                                    }
                                    detections.append(detection)
            return detections
        except Exception as e:
            print(f"❌ Error en detección YOLO: {e}")
            if "CUDA" in str(e) or "memory" in str(e).lower():
                print("⚠️ Error de memoria/CUDA - cambiando a CPU")
                self.device = "cpu"
                if self.model is not None:
                    try:
                        self.model.to('cpu')
                    except:
                        self.model_loaded = False
                        self.model = None
            return []

    def is_model_ready(self):
        return self.model_loaded and self.model is not None
    
    def reload_model(self):
        self.model_loaded = False
        self.model = None
        self.load_attempts = 0
        return self.load_model()

class WallImpactDetector:
    def __init__(self):
        self.config = WallImpactConfiguration
        self.frame_capture = KinectFrameCapture()
        
        # Depth intrinsics from Kinect
        self.depth_intrinsics = self.frame_capture.depth_intrinsics
        self.depth_scale = self.frame_capture.depth_scale
        
        # Initialize detector
        self.ball_detector = HuggingFaceBallDetector(confidence_threshold=self.config.CONFIDENCE_THRESHOLD)
        
        self.trajectory_window_size = (800, 600)
        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
        self.trajectory_points = deque(maxlen=50)
        self.smoothed_positions = deque(maxlen=self.config.TRAJECTORY_SMOOTHING)
        self.last_coordinates = None
        self.ball_positions = deque(maxlen=20)
        self.impact_history = deque(maxlen=self.config.MIN_FRAMES_FOR_IMPACT)
        self.frames_no_detection = 0
        self.impact_count = 0
        self.impacts_detected = []
        self.last_impact_info = None
        self.last_impact_time = 0
        
        self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_target = ('localhost', 5070)
        self.sent_impacts = []
        
        self.processing_fps = 0
        self.processing_frame_count = 0
        self.last_processing_time = time.time()
        self.model_not_ready_printed = False

    def get_3d_coordinates(self, x, y, depth_frame):
        try:
            # Convert color coordinates (640x480) to depth coordinates (512x424)
            x_depth = int(x * 512 / 640)
            y_depth = int(y * 424 / 480)
            if x_depth < 0 or y_depth < 0 or x_depth >= 512 or y_depth >= 424:
                return None, None, None
            distance = depth_frame[y_depth, x_depth] * self.depth_scale  # Convert to meters
            if distance > 0:
                # Deproject pixel to 3D point
                fx, fy = self.depth_intrinsics['fx'], self.depth_intrinsics['fy']
                cx, cy = self.depth_intrinsics['cx'], self.depth_intrinsics['cy']
                x_3d = (x_depth - cx) * distance / fx
                y_3d = (y_depth - cy) * distance / fy
                z_3d = distance
                return x_3d * 1000, y_3d * 1000, z_3d * 1000  # Convert to millimeters
            return None, None, None
        except Exception as e:
            print(f"Error en get_3d_coordinates: {e}")
            return None, None, None
    
    def calculate_velocity(self, current_pos3d, current_time):
        if len(self.ball_positions) < 2:
            return 0.0
        prev_pos3d, _, prev_time = self.ball_positions[-1]
        dx = current_pos3d[0] - prev_pos3d[0]
        dy = current_pos3d[1] - prev_pos3d[1]
        dz = current_pos3d[2] - prev_pos3d[2]
        distance = math.sqrt(dx**2 + dy**2 + dz**2)
        time_diff = current_time - prev_time
        return distance / time_diff if time_diff > 0 else 0.0
    
    def is_in_wall_area(self, x, y):
        return (self.config.WALL_AREA_2D['left'] <= x <= self.config.WALL_AREA_2D['right'] and
                self.config.WALL_AREA_2D['top'] <= y <= self.config.WALL_AREA_2D['bottom'])
    
    def smooth_position(self, x, y):
        self.smoothed_positions.append((x, y))
        if len(self.smoothed_positions) < self.config.TRAJECTORY_SMOOTHING:
            return x, y
        x_sum = sum(pos[0] for pos in self.smoothed_positions)
        y_sum = sum(pos[1] for pos in self.smoothed_positions)
        return x_sum / len(self.smoothed_positions), y_sum / len(self.smoothed_positions)
    
    def check_trajectory_direction(self):
        if len(self.ball_positions) < 3:
            return False
        z_coords = [pos3d[2] for pos3d, _, _ in self.ball_positions]
        return all(z_coords[i] < z_coords[i + 1] for i in range(len(z_coords) - 1))
    
    def predict_impact_location(self):
        if len(self.ball_positions) < 3:
            return None
        ts = np.array([t for _, _, t in self.ball_positions])
        Xs = np.array([p[0] for p, _, _ in self.ball_positions])
        Ys = np.array([p[1] for p, _, _ in self.ball_positions])
        Zs = np.array([p[2] for p, _, _ in self.ball_positions])
        
        if np.std(ts) < 1e-6:
            return None
        
        z_coeffs = np.polyfit(ts, Zs, 1)
        z_slope, z_intercept = z_coeffs
        if z_slope <= 0:
            return None
        
        wall_z = self.config.WALL_DEPTH_CENTER
        t_impact = (wall_z - z_intercept) / z_slope
        if t_impact <= ts[-1]:
            return None
        
        x_coeffs = np.polyfit(ts, Xs, 1)
        y_coeffs = np.polyfit(ts, Ys, 1)
        x_pred = x_coeffs[0] * t_impact + x_coeffs[1]
        y_pred = y_coeffs[0] * t_impact + y_coeffs[1]
        
        # Project 3D point to 2D pixel (depth frame)
        fx, fy = self.depth_intrinsics['fx'], self.depth_intrinsics['fy']
        cx, cy = self.depth_intrinsics['cx'], self.depth_intrinsics['cy']
        x_pixel = int((x_pred / 1000.0) * fx / (wall_z / 1000.0) + cx)
        y_pixel = int((y_pred / 1000.0) * fy / (wall_z / 1000.0) + cy)
        
        # Convert depth pixel (512x424) to color pixel (640x480)
        x_pixel = int(x_pixel * 640 / 512)
        y_pixel = int(y_pixel * 480 / 424)
        
        if not (0 <= x_pixel < 640 and 0 <= y_pixel < 480):
            return None
        
        return x_pixel, y_pixel, wall_z, t_impact
    
    def detect_wall_proximity_impact(self, x_2d, y_2d, z_3d):
        current_time = time.time()
        if current_time - self.last_impact_time < self.config.IMPACT_COOLDOWN:
            return False, None
        
        is_close, expected_depth, depth_diff = self.config.is_close_to_wall(x_2d, y_2d, z_3d)
        if is_close:
            impact_info = self.config.get_impact_info(x_2d, y_2d, z_3d)
            self.impact_count += 1
            self.last_impact_time = current_time
            self.last_impact_info = impact_info
            canvas_x, canvas_y = self.map_coordinates_to_canvas(x_2d, y_2d)
            if canvas_x is not None and canvas_y is not None:
                self.impacts_detected.append((canvas_x, canvas_y))
            self.send_impact_udp(impact_info)
            return True, impact_info
        return False, None
    
    def detect_wall_impact(self, x_2d, y_2d, z_3d, velocity):
        if len(self.impact_history) < self.config.MIN_FRAMES_FOR_IMPACT:
            return False, None
        impact_info = self.config.get_impact_info(x_2d, y_2d, z_3d)
        recent_frames = list(self.impact_history)[-self.config.MIN_FRAMES_FOR_IMPACT:]
        proximity_detections = sum(1 for frame_x, frame_y, frame_z, frame_vel in recent_frames
                                  if self.config.get_impact_info(frame_x, frame_y, frame_z)['is_impact']
                                  and frame_vel > self.config.MIN_VELOCITY_THRESHOLD)
        threshold_frames = max(1, int(self.config.MIN_FRAMES_FOR_IMPACT * 0.5))
        current_time = time.time()
        is_moving_towards_wall = self.check_trajectory_direction()
        is_confirmed_impact = (proximity_detections >= threshold_frames and 
                              impact_info['is_impact'] and
                              velocity > self.config.MIN_VELOCITY_THRESHOLD and
                              current_time - self.last_impact_time >= self.config.IMPACT_COOLDOWN and
                              is_moving_towards_wall)
        if is_confirmed_impact:
            predicted = self.predict_impact_location()
            if predicted is not None:
                pred_x, pred_y, pred_z, _ = predicted
                impact_info = self.config.get_impact_info(pred_x, pred_y, pred_z)
                print("Usando coordenadas predichas para impacto")
            self.impact_history.clear()
            self.impact_count += 1
            self.last_impact_time = current_time
            self.last_impact_info = impact_info
            canvas_x, canvas_y = self.map_coordinates_to_canvas(impact_info['pixel_coordinates'][0], impact_info['pixel_coordinates'][1])
            if canvas_x is not None and canvas_y is not None:
                self.impacts_detected.append((canvas_x, canvas_y))
            self.send_impact_udp(impact_info)
        return is_confirmed_impact, impact_info
    
    def convert_coordinates_to_1080x1920(self, x_pixel, y_pixel):
        original_left = self.config.WALL_AREA_2D['left']
        original_right = self.config.WALL_AREA_2D['right']
        original_top = self.config.WALL_AREA_2D['top']
        original_bottom = self.config.WALL_AREA_2D['bottom']
        original_width = original_right - original_left
        original_height = original_bottom - original_top
        target_width = 1080
        target_height = 1920
        x_normalized = (x_pixel - original_left) / original_width
        y_normalized = (y_pixel - original_top) / original_height
        x_converted = int(x_normalized * target_width)
        y_converted = int(y_normalized * target_height)
        x_converted = max(0, min(target_width - 1, x_converted))
        y_converted = max(0, min(target_height - 1, y_converted))
        return x_converted, y_converted
    
    def send_impact_udp(self, impact_info):
        try:
            original_x, original_y = impact_info['pixel_coordinates']
            converted_x, converted_y = self.convert_coordinates_to_1080x1920(original_x, original_y)
            impact_data = {
                "pixel_coordinates": (converted_x, 1920 - converted_y),
            }
            message = json.dumps(impact_data)
            print(f"Enviando UDP - Original: ({original_x}, {original_y}) -> Convertido: ({converted_x}, {converted_y})")
            print(f"Mensaje UDP: {message}")
            self.udp_socket.sendto(message.encode('utf-8'), self.udp_target)
            self.sent_impacts.append(impact_data)
        except Exception as e:
            print(f"Error al enviar UDP: {e}")
    
    def map_coordinates_to_canvas(self, x_2d, y_2d):
        try:
            if x_2d is None or y_2d is None:
                return None, None
            x_range = (self.config.WALL_AREA_2D['left'], self.config.WALL_AREA_2D['right'])
            y_range = (self.config.WALL_AREA_2D['top'], self.config.WALL_AREA_2D['bottom'])
            canvas_x = int(np.interp(x_2d, x_range, [0, self.trajectory_window_size[0]]))
            canvas_y = int(np.interp(y_2d, y_range, [0, self.trajectory_window_size[1]]))
            return max(0, min(self.trajectory_window_size[0] - 1, canvas_x)), max(0, min(self.trajectory_window_size[1] - 1, canvas_y))
        except Exception:
            return None, None
    
    def draw_trajectory_and_impacts(self):
        self.trajectory_canvas = (self.trajectory_canvas.astype(np.float32) * 0.90).astype(np.uint8)
        self.draw_reference_info()
        self.draw_wall_area()
        if len(self.trajectory_points) > 1:
            points_list = list(self.trajectory_points)
            for i in range(1, len(points_list)):
                pt1 = points_list[i-1]
                pt2 = points_list[i]
                if isinstance(pt1, tuple) and len(pt1) == 2 and isinstance(pt2, tuple) and len(pt2) == 2:
                    intensity = i / len(points_list)
                    color_intensity = int(255 * intensity)
                    color = (color_intensity, 0, 255)
                    thickness = max(1, int(3 * intensity))
                    cv2.line(self.trajectory_canvas, pt1, pt2, color, thickness)
        if len(self.trajectory_points) > 0:
            current_point = self.trajectory_points[-1]
            cv2.circle(self.trajectory_canvas, current_point, 8, (0, 255, 255), -1)
            cv2.circle(self.trajectory_canvas, current_point, 8, (255, 255, 255), 2)
        for idx, impact_point in enumerate(self.impacts_detected):
            cv2.circle(self.trajectory_canvas, impact_point, 12, (0, 255, 0), -1)
            cv2.circle(self.trajectory_canvas, impact_point, 12, (255, 255, 255), 2)
            cv2.putText(self.trajectory_canvas, f"HIT #{idx+1}", (impact_point[0]-20, impact_point[1]-15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    def draw_wall_area(self):
        wall_rect = (50, 50, self.trajectory_window_size[0] - 100, self.trajectory_window_size[1] - 100)
        cv2.rectangle(self.trajectory_canvas, (wall_rect[0], wall_rect[1]), 
                     (wall_rect[0] + wall_rect[2], wall_rect[1] + wall_rect[3]), 
                     (255, 255, 255), 2)
        cv2.putText(self.trajectory_canvas, "PARED DE IMPACTO", (wall_rect[0], wall_rect[1] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        grid_cols, grid_rows = 3, 3
        cell_width = wall_rect[2] // grid_cols
        cell_height = wall_rect[3] // grid_rows
        for i in range(1, grid_cols):
            x = wall_rect[0] + i * cell_width
            cv2.line(self.trajectory_canvas, (x, wall_rect[1]), 
                    (x, wall_rect[1] + wall_rect[3]), (128, 128, 128), 1)
        for i in range(1, grid_rows):
            y = wall_rect[1] + i * cell_height
            cv2.line(self.trajectory_canvas, (wall_rect[0], y), 
                    (wall_rect[0] + wall_rect[2], y), (128, 128, 128), 1)
    
    def draw_reference_info(self):
        model_status = "✓ Activo" if self.ball_detector.is_model_ready() else "❌ No disponible"
        model_color = (0, 255, 0) if self.ball_detector.is_model_ready() else (0, 0, 255)
        cv2.putText(self.trajectory_canvas, f"Modelo: {model_status}", (10, 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, model_color, 1)
        cv2.putText(self.trajectory_canvas, f"IMPACTOS: {self.impact_count}", (10, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(self.trajectory_canvas, f"FPS: {self.processing_fps}", (10, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.putText(self.trajectory_canvas, "Coords: 640x480 -> 1080x1920", (10, 105),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        if self.last_coordinates is not None:
            x_3d, y_3d, z_3d = self.last_coordinates
            coord_text = f"Pelota: Z={z_3d:.0f}mm"
            cv2.putText(self.trajectory_canvas, coord_text, 
                       (10, self.trajectory_window_size[1] - 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        if self.last_impact_info is not None:
            info = self.last_impact_info
            wall_x, wall_y = info['wall_coordinates_real']
            impact_text = f"Ultimo impacto: ({wall_x:.0f}, {wall_y:.0f})mm - {info['impact_zone']}"
            cv2.putText(self.trajectory_canvas, impact_text, 
                       (10, self.trajectory_window_size[1] - 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            orig_x, orig_y = info['pixel_coordinates']
            conv_x, conv_y = self.convert_coordinates_to_1080x1920(orig_x, orig_y)
            coord_text = f"Coords: ({orig_x}, {orig_y}) -> ({conv_x}, {conv_y})"
            cv2.putText(self.trajectory_canvas, coord_text, 
                       (10, self.trajectory_window_size[1] - 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            norm_text = f"Coord. norm: ({info['wall_coordinates_normalized'][0]:.3f}, {info['wall_coordinates_normalized'][1]:.3f})"
            cv2.putText(self.trajectory_canvas, norm_text, 
                       (10, self.trajectory_window_size[1] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    def draw_wall_detection_area(self, image):
        cv2.rectangle(image, 
                     (self.config.WALL_AREA_2D['left'] // 3, self.config.WALL_AREA_2D['top']), 
                     (self.config.WALL_AREA_2D['right'] // 3, self.config.WALL_AREA_2D['bottom'] // 3), 
                     (0, 255, 255), 3)
        cv2.putText(image, "AREA DE PARED", 
                   (self.config.WALL_AREA_2D['left'] // 3, self.config.WALL_AREA_2D['top'] - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        status_text = "Modelo: OK" if self.ball_detector.is_model_ready() else "Modelo: ERROR"
        status_color = (0, 255, 0) if self.ball_detector.is_model_ready() else (0, 0, 255)
        cv2.putText(image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        cv2.putText(image, f"IMPACTOS: {self.impact_count}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(image, "Coords: 640x480 -> 1080x1920", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        depth_text = f"Pared: {self.config.WALL_DEPTH_CENTER}mm (+/-{self.config.BALL_PROXIMITY_THRESHOLD})"
        cv2.putText(image, depth_text, (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    def _update_processing_fps(self):
        self.processing_frame_count += 1
        current_time = time.time()
        if current_time - self.last_processing_time >= 1.0:
            self.processing_fps = self.processing_frame_count
            self.processing_frame_count = 0
            self.last_processing_time = current_time

    def process_frame(self, frame_data):
        try:
            if frame_data is None:
                print("Frame vacío recibido")
                return None
            color_frame = frame_data['color_frame']
            depth_frame = frame_data['depth_frame']
            color_image = frame_data['color_image'].copy()
            current_time = frame_data['timestamp']
            self._update_processing_fps()
            self.draw_wall_detection_area(color_image)
            if not self.ball_detector.is_model_ready():
                if not self.model_not_ready_printed:
                    print("Modelo no está listo")
                    self.model_not_ready_printed = True
                return color_image
            self.model_not_ready_printed = False
            detections = self.ball_detector.detect_ball(color_image)
            had_detection = False
            for detection in detections:
                box = detection['box']
                confidence = detection['confidence']
                label = detection['label']
                x1, y1, x2, y2 = box
                cx, cy = self.smooth_position(int((x1 + x2) / 2), int((y1 + y2) / 2))
                cv2.rectangle(color_image, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), 2)
                cv2.circle(color_image, (int(cx), int(cy)), 5, (0, 0, 255), -1)
                cv2.putText(color_image, f"{label}: {confidence:.2f}", 
                           (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
                x_3d, y_3d, z_3d = self.get_3d_coordinates(int(cx), int(cy), depth_frame)
                if x_3d is not None and y_3d is not None and z_3d is not None:
                    had_detection = True
                    pos3d = (x_3d, y_3d, z_3d)
                    velocity = self.calculate_velocity(pos3d, current_time)
                    self.ball_positions.append((pos3d, (cx, cy), current_time))
                    self.impact_history.append((cx, cy, z_3d, velocity))
                    cv2.putText(color_image, f"Z: {z_3d:.0f}mm", (int(cx) + 10, int(cy)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                    cv2.putText(color_image, f"Vel: {velocity:.0f}px/s", (int(cx) + 10, int(cy) + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                    
                    if self.is_in_wall_area(cx, cy):
                        is_close, expected_depth, depth_diff = self.config.is_close_to_wall(cx, cy, z_3d)
                        if is_close:
                            is_proximity_impact, proximity_impact_info = self.detect_wall_proximity_impact(cx, cy, z_3d)
                            if is_proximity_impact:
                                cv2.putText(color_image, f"IMPACTO PROXIMIDAD #{self.impact_count}!", (150, 150),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                                if proximity_impact_info:
                                    wall_x, wall_y = proximity_impact_info['wall_coordinates_real']
                                    cv2.putText(color_image, f"Pos: ({wall_x:.0f}, {wall_y:.0f})mm", 
                                               (150, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                    cv2.putText(color_image, f"Zona: {proximity_impact_info['impact_zone']}", 
                                               (150, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            else:
                                cv2.putText(color_image, "CERCA DE PARED", (int(cx) - 50, int(cy) - 30), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                        else:
                            is_impact, impact_info = self.detect_wall_impact(cx, cy, z_3d, velocity)
                            if is_impact:
                                cv2.putText(color_image, f"IMPACTO #{self.impact_count}!", (150, 150),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
                                if impact_info:
                                    wall_x, wall_y = impact_info['wall_coordinates_real']
                                    cv2.putText(color_image, f"Pos: ({wall_x:.0f}, {wall_y:.0f})mm", 
                                               (150, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                    cv2.putText(color_image, f"Zona: {impact_info['impact_zone']}", 
                                               (150, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    self.update_trajectory(cx, cy)
                    self.last_coordinates = (float(x_3d), float(y_3d), float(z_3d))
                    break
            
            if not had_detection:
                if self.frames_no_detection <= 3 and len(self.ball_positions) >= 3 and self.check_trajectory_direction():
                    predicted = self.predict_impact_location()
                    if predicted is not None:
                        pred_x, pred_y, pred_z, t_impact = predicted
                        if (t_impact - current_time) < 0.1:
                            velocity = self.calculate_velocity(self.ball_positions[-1][0], current_time)
                            is_impact, impact_info = self.detect_wall_impact(pred_x, pred_y, pred_z, velocity)
                            if is_impact:
                                cv2.putText(color_image, "IMPACTO PREDICHO!", (150, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
                                if impact_info:
                                    wall_x, wall_y = impact_info['wall_coordinates_real']
                                    cv2.putText(color_image, f"Pos: ({wall_x:.0f}, {wall_y:.0f})mm", 
                                               (150, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                                    cv2.putText(color_image, f"Zona: {impact_info['impact_zone']}", 
                                               (150, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                                had_detection = True
            
            if had_detection:
                self.frames_no_detection = 0
            else:
                self.frames_no_detection += 1
                if self.frames_no_detection > self.config.MAX_FRAMES_NO_DETECTION:
                    self.impact_history.clear()
                    self.ball_positions.clear()
                    self.frames_no_detection = 0
            
            return color_image
        except Exception as e:
            print(f"Error en process_frame: {e}")
            return color_image if 'color_image' in locals() else None

    def clear_data(self):
        self.trajectory_points.clear()
        self.impacts_detected.clear()
        self.impact_count = 0
        self.impact_history.clear()
        self.ball_positions.clear()
        self.smoothed_positions.clear()
        self.last_impact_info = None
        self.sent_impacts.clear()
        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
        self.last_coordinates = None
    
    def reset_detection(self):
        self.impact_history.clear()
        self.ball_positions.clear()
        self.smoothed_positions.clear()
        self.frames_no_detection = 0
        self.last_impact_info = None
    
    def reload_model(self):
        return self.ball_detector.reload_model()

    def run(self):
        window_name = 'Detector de Impactos en Pared (Kinect)'
        trajectory_window_name = 'Trayectoria e Impactos'
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(trajectory_window_name, cv2.WINDOW_AUTOSIZE)
        self.frame_capture.start()
        
        print("\n=== CONTROLES DEL TECLADO ===")
        print("q/ESC: Salir")
        print("c: Limpiar datos")
        print("r: Resetear detección")
        print("m: Recargar modelo")
        print("===============================\n")
        
        try:
            while True:
                frame_data = self.frame_capture.get_frame(timeout=0.1)
                if frame_data is not None:
                    processed_image = self.process_frame(frame_data)
                    if processed_image is not None:
                        capture_fps = self.frame_capture.get_fps()
                        fps_text = f"Cap: {capture_fps} FPS | Proc: {self.processing_fps} FPS"
                        cv2.putText(processed_image, fps_text, (10, processed_image.shape[0] - 20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        cv2.imshow(window_name, processed_image)
                self.draw_trajectory_and_impacts()
                if self.trajectory_canvas is not None and self.trajectory_canvas.size > 0:
                    cv2.imshow(trajectory_window_name, self.trajectory_canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord('c'):
                    print("Limpiando datos...")
                    self.clear_data()
                elif key == ord('r'):
                    print("Reseteando detección...")
                    self.reset_detection()
                elif key == ord('m'):
                    print("Recargando modelo...")
                    if self.reload_model():
                        print("Modelo recargado exitosamente")
                    else:
                        print("Error al recargar modelo")
        except KeyboardInterrupt:
            pass
        finally:
            self.cleanup()
    
    def cleanup(self):
        self.frame_capture.stop()
        self.udp_socket.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

def main():
    try:
        detector = WallImpactDetector()
        detector.run()
    except Exception as e:
        print(f"Error en main: {e}")

if __name__ == "__main__":
    main()