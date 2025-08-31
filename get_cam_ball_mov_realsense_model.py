import pyrealsense2 as rs
import numpy as np
import cv2
from collections import deque
import threading
import time
import queue
import warnings
import os
import math
import socket  # Added for UDP communication

# Suprimir advertencias de transformers
warnings.filterwarnings("ignore")

try:
    from ultralytics import YOLO
    from huggingface_hub import hf_hub_url, cached_download
    import torch
    from PIL import Image
    ML_AVAILABLE = True
    print("✓ YOLO, Hugging Face Hub y PyTorch disponibles")
except ImportError as e:
    print(f"⚠️ Error importando dependencias de ML: {e}")
    print("Instala las dependencias con:")
    print("pip install ultralytics torch torchvision")
    print("pip install huggingface_hub pillow")
    ML_AVAILABLE = False

class GoalFrameConfiguration:
    """
    Configuración del marco de gol con parámetros fácilmente modificables
    Todas las medidas están en mm a menos que se especifique lo contrario
    """
    
    # === CONFIGURACIÓN FÍSICA DE LA CÁMARA ===
    CAMERA_HEIGHT_FROM_GROUND = 2000  # Altura de la cámara sobre el suelo (mm)
    CAMERA_DISTANCE_FROM_WALL = 2100  # Distancia mínima entre cámara y pared (mm)
    
    # === DIMENSIONES DEL MARCO DE GOL EN PÍXELES (2D) ===
    GOAL_FRAME_2D = {
    'left': 199,    # Píxel izquierdo del marco
    'right': 441,   # Píxel derecho del marco
    'top': 50,     # Píxel superior del marco
    'bottom': 400   # Píxel inferior del marco
}
    
    # === DIMENSIONES REALES DEL MARCO DE GOL ===
    GOAL_REAL_WIDTH = 1800   # Ancho real del marco (mm)
    GOAL_REAL_HEIGHT = 1200  # Alto real del marco (mm)
    GOAL_REAL_DEPTH = 1500    # Profundidad real del marco (mm)
    
    # === CONFIGURACIÓN DE DETECCIÓN DE PROFUNDIDAD ===
    # Profundidades calculadas según geometría (mm desde la cámara)
    # Estas representan la distancia del plano del marco/pared
    BASE_DEPTH_TOP = None      # Se calculará automáticamente
    BASE_DEPTH_BOTTOM = None   # Se calculará automáticamente
    BASE_DEPTH_CENTER = None   # Se calculará automáticamente
    
    # === TOLERANCIAS Y MÁRGENES ===
    DEPTH_TOLERANCE = 1000 
    MAX_DEPTH_TOLERANCE = 1100    # Tolerancia en profundidad para detección de gol (mm)
    ANGLE_TOLERANCE = 5        # Tolerancia angular (grados)
    
    # === CONFIGURACIÓN DE DETECCIÓN ===
    MIN_FRAMES_FOR_GOAL = 30   # Frames mínimos para confirmar gol (reducido para mayor sensibilidad)
    MAX_FRAMES_NO_DETECTION = 30  # Frames máximos sin detección antes de reset
    CONFIDENCE_THRESHOLD = 0.4   # Umbral de confianza para detección ML (reducido)
    GOAL_COOLDOWN = 5.0        # Cooldown period for goals in seconds
    
    @classmethod
    def calculate_depth_profile(cls):
        """
        Calcula el perfil de profundidad variable según la geometría de la cámara
        
        La profundidad varía porque:
        - La parte superior del marco está más alejada angularmente
        - La parte inferior está más cerca angularmente
        - Necesitamos compensar por la perspectiva de la cámara
        """
        
        # Calcular ángulos de visión
        frame_height_px = cls.GOAL_FRAME_2D['bottom'] - cls.GOAL_FRAME_2D['top']
        frame_center_y = (cls.GOAL_FRAME_2D['top'] + cls.GOAL_FRAME_2D['bottom']) / 2
        
        # Asumir FOV vertical de ~60 grados (típico para RealSense D435)
        vertical_fov = 60  # grados
        camera_center_y = 240  # Centro de imagen 480px de alto
        
        # Calcular ángulo para cada posición Y del marco
        def calculate_angle_for_y(y_pixel):
            """Calcula el ángulo vertical para una posición Y en píxeles"""
            offset_from_center = y_pixel - camera_center_y
            angle_per_pixel = vertical_fov / 480  # grados por píxel
            angle = offset_from_center * angle_per_pixel
            return angle
        
        def calculate_depth_for_angle(angle_deg):
            """
            Calcula la profundidad requerida basada en el ángulo vertical
            
            Geometría:
            - Cámara a 2m de altura
            - Marco en el suelo (campo válido)
            - Distancia horizontal mínima de 3.5m
            """
            angle_rad = math.radians(angle_deg)
            
            # Distancia desde cámara hasta el punto en el suelo
            if abs(angle_deg) < 0.1:  # Evitar división por cero
                horizontal_distance = cls.CAMERA_DISTANCE_FROM_WALL
            else:
                # Usar trigonometría para calcular distancia
                horizontal_distance = cls.CAMERA_HEIGHT_FROM_GROUND / math.tan(abs(angle_rad))
                
                # Asegurar distancia mínima
                if horizontal_distance < cls.CAMERA_DISTANCE_FROM_WALL:
                    horizontal_distance = cls.CAMERA_DISTANCE_FROM_WALL
            
            # Calcular profundidad 3D total
            depth_3d = math.sqrt(
                horizontal_distance**2 + 
                cls.CAMERA_HEIGHT_FROM_GROUND**2
            )
            
            return depth_3d
        
        # Calcular profundidades para diferentes alturas del marco
        angle_top = calculate_angle_for_y(cls.GOAL_FRAME_2D['top'])
        angle_center = calculate_angle_for_y(frame_center_y)
        angle_bottom = calculate_angle_for_y(cls.GOAL_FRAME_2D['bottom'])
        
        cls.BASE_DEPTH_TOP = calculate_depth_for_angle(angle_top)
        cls.BASE_DEPTH_CENTER = calculate_depth_for_angle(angle_center)
        cls.BASE_DEPTH_BOTTOM = calculate_depth_for_angle(angle_bottom)
        
        print(f"📐 CÁLCULO DE PROFUNDIDADES GEOMÉTRICAS:")
        print(f"   Ángulo superior: {angle_top:.2f}° → Profundidad: {cls.BASE_DEPTH_TOP:.1f}mm")
        print(f"   Ángulo centro: {angle_center:.2f}° → Profundidad: {cls.BASE_DEPTH_CENTER:.1f}mm") 
        print(f"   Ángulo inferior: {angle_bottom:.2f}° → Profundidad: {cls.BASE_DEPTH_BOTTOM:.1f}mm")
    
    @classmethod
    def is_within_goal_frame(cls, x_pixel, y_pixel):
        """Verifica si las coordenadas están dentro del marco de fútbol en 2D"""
        return (cls.GOAL_FRAME_2D['left'] <= x_pixel <= cls.GOAL_FRAME_2D['right'] and
                cls.GOAL_FRAME_2D['top'] <= y_pixel <= cls.GOAL_FRAME_2D['bottom'])
    
    @classmethod
    def get_depth_threshold_for_position(cls, y_pixel):
        """
        Obtiene el umbral de profundidad variable según la posición Y en el marco
        
        Args:
            y_pixel: Posición Y en píxeles
            
        Returns:
            float: Umbral de profundidad en mm
        """
        if cls.BASE_DEPTH_TOP is None:
            cls.calculate_depth_profile()
        
        # Interpolar linealmente entre top y bottom
        frame_top = cls.GOAL_FRAME_2D['top']
        frame_bottom = cls.GOAL_FRAME_2D['bottom']
        
        # Normalizar posición Y (0 = top, 1 = bottom)
        if frame_bottom == frame_top:
            normalized_y = 0.5
        else:
            normalized_y = (y_pixel - frame_top) / (frame_bottom - frame_top)
            normalized_y = max(0.0, min(1.0, normalized_y))  # Clamp entre 0 y 1
        
        # Interpolar profundidad
        interpolated_depth = (
            cls.BASE_DEPTH_TOP * (1 - normalized_y) +
            cls.BASE_DEPTH_BOTTOM * normalized_y
        )
        
        return interpolated_depth
    
    @classmethod
    def is_goal_by_depth(cls, x_pixel, y_pixel, measured_depth):
        """
        Determina si es gol basado en la profundidad medida vs esperada y la posición 2D
        
        Args:
            x_pixel: Posición X del balón en píxeles
            y_pixel: Posición Y del balón en píxeles
            measured_depth: Profundidad medida por el sensor (mm)
            
        Returns:
            tuple: (is_goal, expected_depth, depth_difference)
        """
        expected_depth = cls.get_depth_threshold_for_position(y_pixel)
        depth_difference = measured_depth - expected_depth
        
        # Es gol si el balón está dentro del marco 2D y cruza el umbral de profundidad
        is_within_frame = cls.is_within_goal_frame(x_pixel, y_pixel)
        crosses_depth_threshold = measured_depth > cls.DEPTH_TOLERANCE and measured_depth < cls.MAX_DEPTH_TOLERANCE
        
        if is_within_frame and crosses_depth_threshold:
            is_goal = True  # Gol: dentro del marco y cruza el umbral
        else:
            is_goal = False  # No es gol: fuera del marco o no cruza el umbral
        
        return is_goal, expected_depth, depth_difference
    
    @classmethod
    def get_goal_coordinates_info(cls, x_pixel, y_pixel, measured_depth):
        """
        Obtiene información completa sobre las coordenadas del impacto
        
        Returns:
            dict: Información completa del impacto
        """
        is_goal, expected_depth, depth_diff = cls.is_goal_by_depth(x_pixel, y_pixel, measured_depth)
        
        # Calcular posición relativa en el marco (0-1)
        rel_x = (x_pixel - cls.GOAL_FRAME_2D['left']) / (cls.GOAL_FRAME_2D['right'] - cls.GOAL_FRAME_2D['left'])
        rel_y = (y_pixel - cls.GOAL_FRAME_2D['top']) / (cls.GOAL_FRAME_2D['bottom'] - cls.GOAL_FRAME_2D['top'])
        
        # Clamp valores
        rel_x = max(0.0, min(1.0, rel_x))
        rel_y = max(0.0, min(1.0, rel_y))
        
        # Determinar el estado: GOL si is_goal es True, FAIL si está fuera del marco pero cruza el umbral
        crosses_depth_threshold = measured_depth > cls.DEPTH_TOLERANCE
        status = 'GOL!' if is_goal else ('FAIL' if crosses_depth_threshold else 'NO IMPACT')
        
        return {
            'pixel_coordinates': (x_pixel, y_pixel),
            'is_goal': is_goal,
            'status': status,
            'impact_zone': cls._get_impact_zone_name(rel_x, rel_y),
            'relative_position': (rel_x, rel_y),
            'measured_depth': measured_depth,
            'expected_depth': expected_depth,
            'depth_difference': depth_diff
        }
    
    @classmethod
    def _get_impact_zone_name(cls, rel_x, rel_y):
        """Obtiene el nombre de la zona de impacto"""
        zones = []
        
        # Zona vertical
        if rel_y < 0.33:
            zones.append("Superior")
        elif rel_y < 0.67:
            zones.append("Centro")
        else:
            zones.append("Inferior")
        
        # Zona horizontal  
        if rel_x < 0.33:
            zones.append("Izquierda")
        elif rel_x < 0.67:
            zones.append("Centro")
        else:
            zones.append("Derecha")
        
        return " ".join(zones)
    
    @classmethod
    def print_configuration(cls):
        """Imprime la configuración actual"""
        if cls.BASE_DEPTH_TOP is None:
            cls.calculate_depth_profile()
            
        print("\n⚙️ CONFIGURACIÓN DEL MARCO DE GOL:")
        print("=" * 50)
        print(f"📹 Cámara altura: {cls.CAMERA_HEIGHT_FROM_GROUND}mm")
        print(f"📏 Distancia mín. a pared: {cls.CAMERA_DISTANCE_FROM_WALL}mm")
        print(f"🥅 Dimensiones marco: {cls.GOAL_REAL_WIDTH}x{cls.GOAL_REAL_HEIGHT}x{cls.GOAL_REAL_DEPTH}mm")
        print(f"📐 Marco 2D: X({cls.GOAL_FRAME_2D['left']}-{cls.GOAL_FRAME_2D['right']}) Y({cls.GOAL_FRAME_2D['top']}-{cls.GOAL_FRAME_2D['bottom']})")
        print(f"🎯 Profundidad superior: {cls.BASE_DEPTH_TOP:.1f}mm")
        print(f"🎯 Profundidad centro: {cls.BASE_DEPTH_CENTER:.1f}mm")
        print(f"🎯 Profundidad inferior: {cls.BASE_DEPTH_BOTTOM:.1f}mm")
        print(f"⚡ Tolerancia profundidad: ±{cls.DEPTH_TOLERANCE}mm")
        print(f"⏳ Cooldown de gol: {cls.GOAL_COOLDOWN}s")
        print("=" * 50)


class ThreadedFrameCapture:
    """Clase para capturar frames en un hilo separado"""
    def __init__(self, pipeline, align):
        self.pipeline = pipeline
        self.align = align
        self.frame_queue = queue.Queue(maxsize=5)
        self.running = False
        self.capture_thread = None
        self.frame_count = 0
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.current_fps = 0
        
    def start(self):
        """Inicia la captura de frames en hilo separado"""
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.capture_thread.start()
        print("Thread de captura iniciado")
        
    def stop(self):
        """Detiene la captura de frames"""
        self.running = False
        if self.capture_thread is not None:
            self.capture_thread.join(timeout=2.0)
        print("Thread de captura detenido")
        
    def _capture_frames(self):
        """Método que corre en el hilo de captura"""
        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=100)
                aligned_frames = self.align.process(frames)
                color_frame = aligned_frames.get_color_frame()
                depth_frame = aligned_frames.get_depth_frame()
                
                if color_frame and depth_frame:
                    color_image = np.asanyarray(color_frame.get_data())
                    depth_image = np.asanyarray(depth_frame.get_data())
                    
                    if color_image.size > 0 and depth_image.size > 0:
                        frame_data = {
                            'color_frame': color_frame,
                            'depth_frame': depth_frame,
                            'color_image': color_image,
                            'depth_image': depth_image,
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
                if self.running:
                    print(f"Error en captura de frame: {e}")
                time.sleep(0.001)
                
    def get_frame(self, timeout=0.1):
        """Obtiene el frame más reciente"""
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None
            
    def _update_fps(self):
        """Actualiza el contador de FPS"""
        self.fps_counter += 1
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter
            self.fps_counter = 0
            self.last_fps_time = current_time
            
    def get_fps(self):
        """Retorna el FPS actual de captura"""
        return self.current_fps


class HuggingFaceBallDetector:
    """Detector de balón usando YOLO desde Hugging Face Hub"""
    def __init__(self, confidence_threshold=None):
        if confidence_threshold is None:
            confidence_threshold = GoalFrameConfiguration.CONFIDENCE_THRESHOLD
        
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
    
    def load_model(self, repo_id="RajatDave/soccer-ball-detection", model_filename="best.pt"):
        """
        Carga un modelo YOLO desde Hugging Face Hub usando el método de referencia
        """
        if self.load_attempts >= self.max_load_attempts:
            print(f"❌ Máximo número de intentos de carga alcanzado ({self.max_load_attempts})")
            return False
            
        self.load_attempts += 1
        print(f"🔄 Intento {self.load_attempts}: Cargando modelo YOLO desde HF Hub...")
        
        try:
            # Configurar dispositivo
            if torch.cuda.is_available():
                self.device = "cuda"
                print("🚀 Usando GPU (CUDA)")
            else:
                self.device = "cpu"
                print("⚙️ Usando CPU")
            
            # Lista de modelos para probar
            repo_id = "RaghavRaahul/soccer_ball_detection"
            model_filename = "checkpoint_5.pt"
          
            try:
                print(f"🔍 Probando modelo: {repo_id}/{model_filename}")
                
                # Crear URL del modelo en Hugging Face Hub
                model_url = hf_hub_url(repo_id, model_filename)
                print(f"📥 URL del modelo: {model_url}")
                
                # Descargar y cachear el modelo
                cached_model_path = cached_download(model_url)
                print(f"📁 Modelo descargado a: {cached_model_path}")
                
                # Renombrar archivo para tener extensión .pt si es necesario
                if not cached_model_path.endswith('.pt'):
                    new_cached_model_path = f"{cached_model_path}.pt"
                    if os.path.exists(new_cached_model_path):
                        os.remove(new_cached_model_path)
                    os.rename(cached_model_path, new_cached_model_path)
                    cached_model_path = new_cached_model_path
                
                print(f"🔧 Cargando modelo YOLO desde: {cached_model_path}")
                
                # Cargar modelo YOLO
                self.model = YOLO(cached_model_path)
                
                # Configurar dispositivo
                if self.device == "cuda":
                    self.model.to('cuda')
                
                print(f"✅ Modelo {repo_id} cargado exitosamente!")
                self.model_loaded = True
                
                # Prueba simple
                print("🧪 Realizando prueba del modelo...")
                test_image_np = np.zeros((480, 640, 3), dtype=np.uint8)  # HWC format
                test_results = self.model.predict(test_image_np, verbose=False)
                print(f"✅ Prueba exitosa - Modelo listo para usar")
                
                return True
                
            except Exception as e:
                print(f"❌ Error con modelo {repo_id}: {e}")
                if "404" in str(e) or "not found" in str(e).lower():
                    print("   - Modelo no encontrado en HF Hub")
                elif "memory" in str(e).lower() or "cuda" in str(e).lower():
                    print("   - Error de memoria/CUDA - probando siguiente modelo")
                    if self.device == "cuda":
                        print("   - Cambiando a CPU...")
                        self.device = "cpu"
                
            
            # Si ningún modelo funcionó
            print("❌ No se pudo cargar ningún modelo YOLO")
            return False
            
        except Exception as e:
            print(f"❌ Error general cargando modelo: {e}")
            print("💡 Posibles soluciones:")
            print("   1. Verificar conexión a internet")
            print("   2. Actualizar ultralytics: pip install --upgrade ultralytics")
            print("   3. Limpiar caché HF: rm -rf ~/.cache/huggingface/")
            print("   4. Verificar espacio en disco")
            return False
    
    def detect_ball(self, image):
        """
        Detecta balones usando YOLO
        
        Args:
            image: Imagen en formato OpenCV (BGR)
            
        Returns:
            List of detections: [{'box': (x1, y1, x2, y2), 'confidence': float}]
        """
        if not self.model_loaded or self.model is None:
            # Intentar recargar si no está cargado
            if self.load_attempts < self.max_load_attempts:
                print("🔄 Intentando recargar modelo...")
                if not self.load_model():
                    return []
            else:
                return []
        
        try:
            # Verificar que la imagen no esté vacía
            if image is None or image.size == 0:
                return []
            
            # YOLO espera RGB, pero puede trabajar con BGR directamente
            # Realizar predicción con YOLO
            results = self.model(
                source=image,
                conf=self.confidence_threshold,
                device=self.device
            )
            
            detections = []
            
            # Procesar resultados
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                    confidences = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy() if result.boxes.cls is not None else None
                    for i, box in enumerate(boxes):
                        confidence = confidences[i]
                        
                        if confidence >= self.confidence_threshold:
                            x1, y1, x2, y2 = box.astype(int)
                            
                            # Validar coordenadas
                            if x2 > x1 and y2 > y1:
                                detection = {
                                    'box': (x1, y1, x2, y2),
                                    'confidence': float(confidence),
                                    'label': f'ball_{i}' if classes is None else f'class_{int(classes[i])}'
                                }
                                detections.append(detection)
            
            return detections
            
        except Exception as e:
            print(f"❌ Error en detección YOLO: {e}")
            # Si hay error persistente, marcar modelo como no cargado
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
        """Verifica si el modelo está listo para usar"""
        return self.model_loaded and self.model is not None
    
    def reload_model(self):
        """Recarga el modelo desde cero"""
        self.model_loaded = False
        self.model = None
        self.load_attempts = 0
        return self.load_model()


class BallDetector:
    def __init__(self):
        print("🎯 Inicializando detector de balón con geometría avanzada...")
        
        # Calcular configuración geométrica
        GoalFrameConfiguration.calculate_depth_profile()
        self.config = GoalFrameConfiguration
        self.res_multiply = 4
        # Inicializar RealSense
        self.pipeline = rs.pipeline()
        self.rs_config = rs.config()
        
        try:
            # Configurar streams
            self.rs_config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            self.rs_config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            
            # Iniciar pipeline
            self.profile = self.pipeline.start(self.rs_config)
            print("✓ RealSense inicializado correctamente")
            
        except Exception as e:
            print(f"❌ Error inicializando RealSense: {e}")
            raise
        
        # Configurar depth intrinsics
        depth_profile = rs.video_stream_profile(self.profile.get_stream(rs.stream.depth))
        self.depth_intrinsics = depth_profile.get_intrinsics()
        
        self.align = rs.align(rs.stream.color)
        self.frame_capture = ThreadedFrameCapture(self.pipeline, self.align)
        
        # Obtener escala de profundidad
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        # Inicializar detector ML
        self.hf_detector = HuggingFaceBallDetector()
        
        # Configuración de trayectoria
        self.trajectory_window_size = (800, 600)
        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
        self.trajectory_points = []
        self.max_trajectory_points = 100
        self.last_coordinates = None
        
        self.x_range = (self.config.GOAL_FRAME_2D['left'], self.config.GOAL_FRAME_2D['right'])
        self.y_range = (self.config.GOAL_FRAME_2D['top'], self.config.GOAL_FRAME_2D['bottom'])
        
        # Configuración de detección de goles
        self.goal_history = deque(maxlen=30)
        self.frames_no_detection = 0
        self.goal_count = 0
        self.goals_detected = []
        self.last_impact_info = None
        self.last_goal_time = 0  # Timestamp of last goal for cooldown
        
        # Configuración UDP
        self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_target = ('localhost', 5070)  # UDP target address and port
        self.sent_goals = []  # Store sent goals for logging
        
        # Contadores de rendimiento
        self.processing_fps = 0
        self.processing_frame_count = 0
        self.last_processing_time = time.time()
        
        # Verificar estado del modelo
        if not self.hf_detector.is_model_ready():
            print("⚠️ Modelo ML no está listo - continuando sin detección automática")
            print("Puedes intentar cargar el modelo manualmente presionando 'm' durante la ejecución")

    def get_3d_coordinates(self, x, y, depth_frame):
        """Convierte coordenadas 2D a 3D usando la información de profundidad"""
        try:
            if x < 0 or y < 0 or x >= depth_frame.get_width() or y >= depth_frame.get_height():
                return None, None, None
            
            distance = depth_frame.get_distance(x, y)
            
            if distance > 0:
                depth_point = rs.rs2_deproject_pixel_to_point(
                    self.depth_intrinsics, [x, y], distance
                )
                
                x_3d = depth_point[0] * 1000  # Convertir a mm
                y_3d = depth_point[1] * 1000
                z_3d = depth_point[2] * 1000
                return x_3d, y_3d, z_3d
            else:
                return None, None, None
        except Exception as e:
            print(f"Error obteniendo coordenadas 3D: {e}")
            return None, None, None
    
    def map_coordinates_to_canvas(self, x_2d, y_2d):
        """Mapea coordenadas 2D del marco a coordenadas de la ventana de trayectoria"""
        try:
            if x_2d is None or y_2d is None:
                return None, None
            
            canvas_x = int(np.interp(x_2d, self.x_range, [0, self.trajectory_window_size[0]]))
            canvas_y = int(np.interp(y_2d, self.y_range, [0, self.trajectory_window_size[1]]))
            
            canvas_x = max(0, min(self.trajectory_window_size[0] - 1, canvas_x))
            canvas_y = max(0, min(self.trajectory_window_size[1] - 1, canvas_y))
            
            return canvas_x, canvas_y
        except Exception as e:
            print(f"Error mapeando coordenadas: {e}")
            return None, None
    
    def update_trajectory(self, x_2d, y_2d):
        """Actualiza la trayectoria con un nuevo punto"""
        try:
            if x_2d is None or y_2d is None:
                return
            
            canvas_x, canvas_y = self.map_coordinates_to_canvas(x_2d, y_2d)
            if canvas_x is None or canvas_y is None:
                return
            
            self.trajectory_points.append((canvas_x, canvas_y))
            
            if len(self.trajectory_points) > self.max_trajectory_points:
                self.trajectory_points.pop(0)
        except Exception as e:
            print(f"Error actualizando trayectoria: {e}")
    
    def draw_trajectory(self):
        """Dibuja la trayectoria y los goles en el canvas"""
        try:
            # Fade effect
            self.trajectory_canvas = (self.trajectory_canvas.astype(np.float32) * 0.95).astype(np.uint8)
            
            self.draw_reference_grid()
            self.draw_goal_frame()
            
            # Dibujar líneas de trayectoria
            if len(self.trajectory_points) > 1:
                for i in range(1, len(self.trajectory_points)):
                    pt1 = self.trajectory_points[i-1]
                    pt2 = self.trajectory_points[i]
                    
                    if (isinstance(pt1, tuple) and len(pt1) == 2 and
                        isinstance(pt2, tuple) and len(pt2) == 2):
                        
                        intensity = i / len(self.trajectory_points)
                        color_intensity = int(255 * intensity)
                        color = (0, color_intensity, 255)
                        thickness = max(2, int(4 * intensity))
                        cv2.line(self.trajectory_canvas, pt1, pt2, color, thickness)
            
            # Dibujar posición actual
            if len(self.trajectory_points) > 0:
                current_point = self.trajectory_points[-1]
                cv2.circle(self.trajectory_canvas, current_point, 12, (0, 255, 255), -1)
                cv2.circle(self.trajectory_canvas, current_point, 12, (255, 255, 255), 2)
            
            # Dibujar goles
            for goal_point in self.goals_detected:
                cv2.circle(self.trajectory_canvas, goal_point, 15, (0, 255, 0), -1)
                cv2.circle(self.trajectory_canvas, goal_point, 15, (255, 255, 255), 3)
        
        except Exception as e:
            print(f"Error en draw_trajectory: {e}")
    
    def draw_goal_frame(self):
        """Dibuja el marco de fútbol en el canvas de trayectoria"""
        try:
            left_canvas, top_canvas = self.map_coordinates_to_canvas(self.config.GOAL_FRAME_2D['left'], self.config.GOAL_FRAME_2D['top'])
            right_canvas, bottom_canvas = self.map_coordinates_to_canvas(self.config.GOAL_FRAME_2D['right'], self.config.GOAL_FRAME_2D['bottom'])
            
            if all(coord is not None for coord in [left_canvas, top_canvas, right_canvas, bottom_canvas]):
                cv2.rectangle(self.trajectory_canvas, (left_canvas, top_canvas), 
                            (right_canvas, bottom_canvas), (255, 255, 255), 3)
                cv2.putText(self.trajectory_canvas, "MARCO DE FUTBOL", (left_canvas, top_canvas - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
        except Exception as e:
            print(f"Error dibujando marco de fútbol: {e}")
    
    def draw_reference_grid(self):
        """Dibuja información de referencia en el canvas"""
        try:
            # Estado del modelo
            model_status = "✓ Activo" if self.hf_detector.is_model_ready() else "❌ No disponible"
            model_color = (0, 255, 0) if self.hf_detector.is_model_ready() else (0, 0, 255)
            
            cv2.putText(self.trajectory_canvas, f"Modelo HF: {model_status}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, model_color, 2)
            cv2.putText(self.trajectory_canvas, f"GOLES: {self.goal_count}", (10, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(self.trajectory_canvas, f"Captura FPS: {self.frame_capture.get_fps()}", (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(self.trajectory_canvas, f"Proc. FPS: {self.processing_fps}", (10, 105),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            
            # Coordenadas actuales
            if self.last_coordinates is not None:
                x_3d, y_3d, z_3d = self.last_coordinates
                coord_text = f"Balon: X={x_3d:.1f}mm Y={y_3d:.1f}mm Z={z_3d:.1f}mm"
                cv2.putText(self.trajectory_canvas, coord_text, 
                           (10, self.trajectory_window_size[1] - 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            
            # Información del último impacto
            if self.last_impact_info is not None:
                info = self.last_impact_info
                status_color = (0, 255, 0) if info['is_goal'] else (0, 0, 255)
                
                impact_text = f"Impacto: {info['status']} - {info['impact_zone']}"
                cv2.putText(self.trajectory_canvas, impact_text, 
                           (10, self.trajectory_window_size[1] - 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1)
                    
        except Exception as e:
            print(f"Error en draw_reference_grid: {e}")
    
    def draw_goal_detection_zone(self, image):
        """Dibuja el marco de fútbol en la imagen principal con información de profundidad"""
        # Marco principal
        cv2.rectangle(image, 
                     (self.config.GOAL_FRAME_2D['left'], self.config.GOAL_FRAME_2D['top']), 
                     (self.config.GOAL_FRAME_2D['right'], self.config.GOAL_FRAME_2D['bottom']), 
                     (0, 255, 0), 3)
        
        # Dibujar líneas de referencia de profundidad variable
        frame_height = self.config.GOAL_FRAME_2D['bottom'] - self.config.GOAL_FRAME_2D['top']
        
        # Líneas cada 25% de altura para mostrar variación de profundidad
      
        # Estado del modelo en la imagen principal
        status_text = "HF Model: OK" if self.hf_detector.is_model_ready() else "HF Model: ERROR"
        status_color = (0, 255, 0) if self.hf_detector.is_model_ready() else (0, 0, 255)
        
        cv2.putText(image, status_text, (self.config.GOAL_FRAME_2D['left'], self.config.GOAL_FRAME_2D['top'] - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        cv2.putText(image, f"GOLES: {self.goal_count}", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    
    def is_in_goal_frame(self, x, y):
        """Verifica si las coordenadas están dentro del marco de fútbol"""
        return (self.config.GOAL_FRAME_2D['left'] <= x <= self.config.GOAL_FRAME_2D['right'] and
                self.config.GOAL_FRAME_2D['top'] <= y <= self.config.GOAL_FRAME_2D['bottom'])
    
    def send_goal_udp(self, impact_info):
        """Envía información del gol por UDP"""
        coordinates = (impact_info['pixel_coordinates'][0]*self.res_multiply, impact_info['pixel_coordinates'][1]*self.res_multiply)
        try:
            goal_data = {
                'goal_number': self.goal_count,
                'pixel_coordinates': coordinates,
                'is_goal': True,
                'status': 'GOAL',
            }
            print(f"send data: {goal_data}" )
            # Convertir a string JSON
            import json
            message = json.dumps(goal_data)
            
            # Enviar por UDP
            self.udp_socket.sendto(message.encode('utf-8'), self.udp_target)
            
            # Registrar el gol enviado
            self.sent_goals.append(goal_data)
            
            
        except Exception as e:
            print(f"❌ Error enviando gol por UDP: {e}")
    
    def detect_goal_advanced(self, x_2d, y_2d, z_3d):
        """
        Detección avanzada de gol usando geometría variable
        
        Returns:
            tuple: (is_goal, impact_info)
        """
        if len(self.goal_history) < self.config.MIN_FRAMES_FOR_GOAL:
            return False, None
        
        # Obtener información completa del impacto
        impact_info = self.config.get_goal_coordinates_info(x_2d, y_2d, z_3d)
        
        # Verificar consistencia en los últimos frames
        recent_frames = list(self.goal_history)[-self.config.MIN_FRAMES_FOR_GOAL:]
        goal_detections = 0
        
        for frame_data in recent_frames:
            frame_x, frame_y, frame_z = frame_data
            frame_impact = self.config.get_goal_coordinates_info(frame_x, frame_y, frame_z)
            if frame_impact['is_goal']:
                goal_detections += 1
        
        # Confirmar gol si la mayoría de frames recientes indican gol
        threshold_frames = max(1, int(self.config.MIN_FRAMES_FOR_GOAL * 0.6))
        current_time = time.time()
        is_confirmed_goal = (goal_detections >= threshold_frames and 
                           impact_info['is_goal'] and
                           current_time - self.last_goal_time >= self.config.GOAL_COOLDOWN)
        
        if is_confirmed_goal:
            # Limpiar historial y registrar gol
            self.goal_history.clear()
            canvas_x, canvas_y = self.map_coordinates_to_canvas(x_2d, y_2d)
            if canvas_x is not None and canvas_y is not None:
                self.goals_detected.append((canvas_x, canvas_y))
                self.goal_count += 1
                self.last_goal_time = current_time
            
            self.last_impact_info = impact_info
            
            # Enviar gol por UDP
            self.send_goal_udp(impact_info)
            
        
        return is_confirmed_goal, impact_info

    def _update_processing_fps(self):
        """Actualiza el contador de FPS de procesamiento"""
        self.processing_frame_count += 1
        current_time = time.time()
        if current_time - self.last_processing_time >= 1.0:
            self.processing_fps = self.processing_frame_count
            self.processing_frame_count = 0
            self.last_processing_time = current_time

    def process_frame(self, frame_data):
        """Procesa un frame con detección avanzada de balón"""
        try:
            if frame_data is None:
                return None
            
            color_frame = frame_data['color_frame']
            depth_frame = frame_data['depth_frame']
            color_image = frame_data['color_image'].copy()

            self._update_processing_fps()
            self.draw_goal_detection_zone(color_image)

            # Solo procesar si el modelo está disponible
            if not self.hf_detector.is_model_ready():
                cv2.putText(color_image, "MODELO NO DISPONIBLE - Presiona 'm' para recargar", 
                           (10, color_image.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                return color_image

            # Extraer región de interés
            goal_region = color_image[self.config.GOAL_FRAME_2D['top']:self.config.GOAL_FRAME_2D['bottom'],
                                    self.config.GOAL_FRAME_2D['left']:self.config.GOAL_FRAME_2D['right']]

            had_detection = False

            if goal_region.size > 0:
                # Detectar con Hugging Face
                hf_detections = self.hf_detector.detect_ball(goal_region)
                
                for detection in hf_detections:
                    box = detection['box']
                    confidence = detection['confidence']
                    
                    # Ajustar coordenadas al frame completo
                    x1, y1, x2, y2 = box
                    x1 += self.config.GOAL_FRAME_2D['left']
                    y1 += self.config.GOAL_FRAME_2D['top']
                    x2 += self.config.GOAL_FRAME_2D['left']
                    y2 += self.config.GOAL_FRAME_2D['top']
                    
                    # Centro del objeto detectado
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    
                    # Dibujar detección
                    cv2.rectangle(color_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
                    cv2.circle(color_image, (cx, cy), 5, (0, 0, 255), -1)
                    cv2.putText(color_image, f"Ball: {confidence:.2f}", 
                               (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                    # Obtener coordenadas 3D
                    x_3d, y_3d, z_3d = self.get_3d_coordinates(cx, cy, depth_frame)

                    if x_3d is not None and y_3d is not None and z_3d is not None:
                        had_detection = True
                        self.goal_history.append((cx, cy, z_3d))

                        # Obtener información de profundidad esperada
                        expected_depth = self.config.get_depth_threshold_for_position(cy)
                        
                        # Mostrar información de profundidad
                        cv2.putText(color_image, f"Z: {z_3d:.1f}mm", (cx + 10, cy),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                        cv2.putText(color_image, f"Esp: {expected_depth:.1f}mm", (cx + 10, cy + 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

                        # Verificar gol con sistema avanzado
                        if self.is_in_goal_frame(cx, cy):
                            is_goal, impact_info = self.detect_goal_advanced(cx, cy, z_3d)
                            
                            if is_goal:
                                cv2.putText(color_image, "GOOOOOL!", (200, 200),
                                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4)
                                
                                # Mostrar información del gol en pantalla
                                if impact_info:
                                    info_y = 250
                                    cv2.putText(color_image, f"Zona: {impact_info['impact_zone']}", 
                                               (200, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                                    cv2.putText(color_image, f"Diff: {impact_info['depth_difference']:.1f}mm", 
                                               (200, info_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                            else:
                                # Mostrar información del fallo o no impacto
                                if impact_info:
                                    status_text = f"{impact_info['status']} - {impact_info['impact_zone']}"
                                    cv2.putText(color_image, status_text, 
                                               (cx - 50, cy - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                        self.update_trajectory(cx, cy)
                        self.last_coordinates = (float(x_3d), float(y_3d), float(z_3d))
                        
                        break  # Solo procesar la primera detección válida

            # Manejo de frames sin detección
            if had_detection:
                self.frames_no_detection = 0
            else:
                self.frames_no_detection += 1
                if self.frames_no_detection > self.config.MAX_FRAMES_NO_DETECTION:
                    self.goal_history.clear()
                    self.frames_no_detection = 0

            return color_image

        except Exception as e:
            print(f"Error en process_frame: {e}")
            return color_image if 'color_image' in locals() else None

    def run(self):
        """Ejecuta el bucle principal de detección de balón"""
        print("\n🎯 DETECTOR DE BALÓN AVANZADO INICIADO")
        print("=" * 60)
        
        # Mostrar configuración
        self.config.print_configuration()
        
        print(f"\nModelo ML: {'✓ Cargado' if self.hf_detector.is_model_ready() else '❌ No disponible'}")
        print("\nCONTROLES:")
        print("  q - Salir")
        print("  c - Limpiar trayectoria y goles")
        print("  r - Reiniciar detección")
        print("  m - Recargar modelo ML")
        print("  g - Mostrar configuración geométrica")
        print("  d - Recalcular profundidades")
        print("  l - Mostrar log de goles enviados")
        print("=" * 60)
        
        window_name = 'Detector Avanzado de Balón'
        trajectory_window_name = 'Trayectoria y Análisis'
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(trajectory_window_name, cv2.WINDOW_AUTOSIZE)
        
        self.frame_capture.start()
        
        try:
            while True:
                frame_data = self.frame_capture.get_frame(timeout=0.1)
                
                if frame_data is not None:
                    processed_image = self.process_frame(frame_data)
                    
                    if processed_image is not None:
                        # Agregar información de FPS
                        capture_fps = self.frame_capture.get_fps()
                        fps_text = f"Cap: {capture_fps} FPS | Proc: {self.processing_fps} FPS"
                        cv2.putText(processed_image, fps_text, (10, processed_image.shape[0] - 20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        
                        cv2.imshow(window_name, processed_image)
                
                # Actualizar ventana de trayectoria
                try:
                    self.draw_trajectory()
                    if self.trajectory_canvas is not None and self.trajectory_canvas.size > 0:
                        cv2.imshow(trajectory_window_name, self.trajectory_canvas)
                except Exception as e:
                    print(f"Error mostrando trayectoria: {e}")
                
                # Manejo de teclas
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' o ESC para salir
                    break
                elif key == ord('c'):  # Limpiar datos
                    self.clear_data()
                elif key == ord('r'):  # Reiniciar detección
                    self.reset_detection()
                elif key == ord('m'):  # Recargar modelo
                    self.reload_model()
                elif key == ord('g'):  # Mostrar configuración
                    self.config.print_configuration()
                elif key == ord('d'):  # Recalcular profundidades
                    self.recalculate_depths()
                elif key == ord('l'):  # Mostrar log de goles
                    self.show_sent_goals_log()
                        
        except KeyboardInterrupt:
            print("\n🛑 Interrupción por teclado")
        except Exception as e:
            print(f"❌ Error en bucle principal: {e}")
        
        finally:
            self.cleanup()
    
    def show_sent_goals_log(self):
        """Muestra el log de todos los goles enviados por UDP"""
        print("\n📜 LOG DE GOLES ENVIADOS:")
        print("=" * 50)
        if not self.sent_goals:
            print("No se han enviado goles aún")
        else:
            for goal in self.sent_goals:
                print(f"GOL #{goal['goal_number']}:")
                print(f"   📍 Coordenadas: ({goal['x_pixel']}, {goal['y_pixel']})")
                print(f"   📏 Posición relativa: ({goal['relative_x']:.2f}, {goal['relative_y']:.2f})")
                print(f"   🎯 Zona: {goal['zone']}")
                print(f"   📐 Profundidad: {goal['depth']:.1f}mm")
                print(f"   ⏰ Timestamp: {goal['timestamp']:.2f}")
                print("-" * 50)
    
    def clear_data(self):
        """Limpia trayectoria y goles"""
        try:
            self.trajectory_points.clear()
            self.goals_detected.clear()
            self.goal_count = 0
            self.goal_history.clear()
            self.last_impact_info = None
            self.sent_goals.clear()  # Clear sent goals log
            self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
            self.last_coordinates = None
            print("🧹 Datos limpiados")
        except Exception as e:
            print(f"❌ Error limpiando datos: {e}")
    
    def reset_detection(self):
        """Reinicia la detección"""
        try:
            self.goal_history.clear()
            self.frames_no_detection = 0
            self.last_impact_info = None
            print("🔄 Detección reiniciada")
        except Exception as e:
            print(f"❌ Error reiniciando: {e}")
    
    def reload_model(self):
        """Recarga el modelo de Hugging Face"""
        print("🔄 Recargando modelo YOLO...")
        return self.hf_detector.reload_model()
    
    def recalculate_depths(self):
        """Recalcula las profundidades geométricas"""
        print("📐 Recalculando profundidades geométricas...")
        self.config.calculate_depth_profile()
        print("✅ Profundidades recalculadas")
    
    def cleanup(self):
        """Limpia recursos"""
        print("🧹 Limpiando recursos...")
        try:
            self.frame_capture.stop()
        except Exception as e:
            print(f"Error deteniendo captura: {e}")
            
        try:
            self.pipeline.stop()
        except Exception as e:
            print(f"Error deteniendo pipeline: {e}")
            
        try:
            self.udp_socket.close()
        except Exception as e:
            print(f"Error cerrando socket UDP: {e}")
            
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("✅ Cleanup completado")


def check_dependencies():
    """Verifica las dependencias necesarias"""
    print("🔍 Verificando dependencias...")
    
    missing_deps = []
    
    try:
        import pyrealsense2 as rs
        print("✓ pyrealsense2")
    except ImportError:
        missing_deps.append("pyrealsense2")
        print("❌ pyrealsense2")
    
    try:
        import cv2
        print("✓ opencv-python")
    except ImportError:
        missing_deps.append("opencv-python")
        print("❌ opencv-python")
    
    try:
        import numpy as np
        print("✓ numpy")
    except ImportError:
        missing_deps.append("numpy")
        print("❌ numpy")
    
    try:
        from ultralytics import YOLO
        from huggingface_hub import hf_hub_url, cached_download
        print("✓ ultralytics")
        print("✓ huggingface_hub")
    except ImportError:
        missing_deps.extend(["ultralytics", "huggingface_hub"])
        print("❌ ultralytics/huggingface_hub")
    
    try:
        import json
        print("✓ json")
    except ImportError:
        missing_deps.append("json")
        print("❌ json")
    
    if not ML_AVAILABLE:
        missing_deps.extend(["torch", "torchvision", "Pillow"])
        print("❌ torch/PIL")
    else:
        print("✓ torch/PIL")
    
    if missing_deps:
        print(f"\n⚠️ Dependencias faltantes: {', '.join(missing_deps)}")
        print("Instala con:")
        print("pip install pyrealsense2 opencv-python numpy")
        print("pip install ultralytics huggingface_hub torch torchvision Pillow")
        return False
    
    print("✅ Todas las dependencias están disponibles")
    return True


def main():
    """Función principal"""
    print("🚀 INICIANDO DETECTOR AVANZADO DE BALÓN CON GEOMETRÍA VARIABLE")
    print("=" * 70)
    
    # Verificar dependencias
    if not check_dependencies():
        print("❌ Dependencias faltantes. Instala las dependencias necesarias.")
        return
    
    try:
        # Verificar dispositivo RealSense
        print("\n📹 Verificando RealSense...")
        ctx = rs.context()
        devices = ctx.query_devices()
        if len(devices) == 0:
            print("❌ No se encontró ningún dispositivo RealSense")
            print("Asegúrate de que:")
            print("  - El RealSense D435 esté conectado")
            print("  - Los drivers estén instalados")
            print("  - El dispositivo no esté siendo usado por otra aplicación")
            return
        
        device = devices[0]
        print(f"✓ RealSense encontrado: {device.get_info(rs.camera_info.name)}")
        
        # Inicializar detector
        detector = BallDetector()
        detector.run()
        
    except Exception as e:
        print(f"❌ Error inicializando el detector: {e}")
        print("\n🔧 SOLUCIONES POSIBLES:")
        print("1. Verificar conexión del RealSense D435")
        print("2. Actualizar drivers de RealSense")
        print("3. Cerrar otras aplicaciones que usen la cámara")
        print("4. Verificar que tienes permisos de acceso a la cámara")
        print("5. Probar con otro puerto USB")
        print("6. Verificar conexión a internet (para descarga de modelo)")


if __name__ == "__main__":
    main()