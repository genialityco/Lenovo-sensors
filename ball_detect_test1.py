import pyrealsense2 as rs
import numpy as np
import cv2
from collections import deque
import threading
import time
import queue
import warnings
import os
from scipy import stats
import math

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

class CircularityFilter:
    """Clase para filtrar objetos basándose en su circularidad y características geométricas"""
    def __init__(self, min_circularity=0.6, min_area=100, max_area=50000, 
                 aspect_ratio_tolerance=0.3, size_consistency_threshold=0.4):
        self.min_circularity = min_circularity
        self.min_area = min_area
        self.max_area = max_area
        self.aspect_ratio_tolerance = aspect_ratio_tolerance  # Tolerancia para relación de aspecto (1.0 = círculo perfecto)
        self.size_consistency_threshold = size_consistency_threshold
        self.previous_sizes = deque(maxlen=10)  # Historial de tamaños para consistencia
        
    def calculate_circularity(self, contour):
        """Calcula la circularidad de un contorno (0-1, donde 1 es círculo perfecto)"""
        try:
            area = cv2.contourArea(contour)
            if area == 0:
                return 0.0
            
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                return 0.0
            
            # Fórmula de circularidad: 4π * área / perímetro²
            circularity = 4 * math.pi * area / (perimeter * perimeter)
            return min(circularity, 1.0)  # Limitar a máximo 1.0
        except:
            return 0.0
    
    def calculate_aspect_ratio(self, bbox):
        """Calcula la relación de aspecto de una bounding box"""
        try:
            x1, y1, x2, y2 = bbox
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            if height == 0:
                return float('inf')
            return width / height
        except:
            return float('inf')
    
    def check_size_consistency(self, current_size):
        """Verifica si el tamaño actual es consistente con tamaños previos"""
        if len(self.previous_sizes) < 3:
            self.previous_sizes.append(current_size)
            return True
        
        # Calcular tamaño promedio reciente
        avg_size = np.mean(list(self.previous_sizes))
        size_ratio = current_size / avg_size if avg_size > 0 else 1.0
        
        # El tamaño no debe cambiar dramáticamente
        is_consistent = (1.0 - self.size_consistency_threshold) <= size_ratio <= (1.0 + self.size_consistency_threshold)
        
        if is_consistent:
            self.previous_sizes.append(current_size)
        
        return is_consistent
    
    def analyze_detection(self, image, bbox, confidence):
        """Analiza una detección para verificar si es realmente circular (balón)"""
        try:
            x1, y1, x2, y2 = bbox
            
            # Validar bbox
            if x2 <= x1 or y2 <= y1:
                return False, "Bounding box inválida"
            
            # Extraer ROI
            roi = image[y1:y2, x1:x2]
            if roi.size == 0:
                return False, "ROI vacía"
            
            # Convertir a escala de grises
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
            
            # Aplicar filtro gaussiano para reducir ruido
            blurred = cv2.GaussianBlur(gray_roi, (5, 5), 0)
            
            # Detección de bordes adaptativa
            mean_intensity = np.mean(blurred)
            threshold1 = max(50, int(mean_intensity * 0.5))
            threshold2 = min(200, int(mean_intensity * 1.5))
            edges = cv2.Canny(blurred, threshold1, threshold2)
            
            # Encontrar contornos
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return False, "No se encontraron contornos"
            
            # Encontrar el contorno más grande
            largest_contour = max(contours, key=cv2.contourArea)
            contour_area = cv2.contourArea(largest_contour)
            
            # Filtro de área
            if not (self.min_area <= contour_area <= self.max_area):
                return False, f"Área fuera de rango: {contour_area}"
            
            # Calcular circularidad
            circularity = self.calculate_circularity(largest_contour)
            if circularity < self.min_circularity:
                return False, f"Baja circularidad: {circularity:.3f}"
            
            # Verificar relación de aspecto de la bounding box
            aspect_ratio = self.calculate_aspect_ratio(bbox)
            if not (1.0 - self.aspect_ratio_tolerance <= aspect_ratio <= 1.0 + self.aspect_ratio_tolerance):
                return False, f"Relación aspecto incorrecta: {aspect_ratio:.3f}"
            
            # Verificar consistencia de tamaño
            current_size = (x2 - x1) * (y2 - y1)
            if not self.check_size_consistency(current_size):
                return False, f"Tamaño inconsistente: {current_size}"
            
            # Test adicional: verificar si se puede ajustar un círculo al contorno
            (center_x, center_y), radius = cv2.minEnclosingCircle(largest_contour)
            circle_area = math.pi * radius * radius
            area_ratio = contour_area / circle_area if circle_area > 0 else 0
            
            if area_ratio < 0.5:  # El contorno debería llenar al menos 60% del círculo
                return False, f"Ratio área/círculo bajo: {area_ratio:.3f}"
            
            # Test de compacidad (otra medida de circularidad)
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            compactness = contour_area / hull_area if hull_area > 0 else 0
            
            if compactness < 0.7:  # Debería ser bastante convexo
                return False, f"Baja compacidad: {compactness:.3f}"
            
            # Si pasa todas las pruebas
            analysis_info = {
                'circularity': circularity,
                'area': contour_area,
                'aspect_ratio': aspect_ratio,
                'area_circle_ratio': area_ratio,
                'compactness': compactness,
                'radius': radius
            }
            
            return True, analysis_info
            
        except Exception as e:
            return False, f"Error en análisis: {e}"
    
    def reset(self):
        """Reinicia el filtro"""
        self.previous_sizes.clear()


class DepthFilter:
    """Clase para filtrar mediciones de profundidad erróneas"""
    def __init__(self, window_size=5, outlier_threshold=2.5, max_change_threshold=500):
        self.window_size = window_size
        self.outlier_threshold = outlier_threshold  # Múltiplo de desviación estándar
        self.max_change_threshold = max_change_threshold  # mm, cambio máximo permitido entre frames
        self.depth_history = deque(maxlen=window_size)
        self.last_valid_depth = None
        self.last_depth_time = None
        
    def add_measurement(self, depth, timestamp=None):
        """Añade una nueva medición de profundidad y retorna la profundidad filtrada"""
        if timestamp is None:
            timestamp = time.time()
            
        # Filtro 1: Verificar si la profundidad está en un rango razonable
        if not self._is_depth_in_valid_range(depth):
            return self._get_fallback_depth()
        
        # Filtro 2: Detectar cambios demasiado abruptos
        if self._is_depth_change_too_abrupt(depth, timestamp):
            return self._get_fallback_depth()
        
        # Filtro 3: Usar filtro estadístico si tenemos suficiente historial
        if len(self.depth_history) >= 3:
            if self._is_statistical_outlier(depth):
                return self._get_fallback_depth()
        
        # La medición pasó todos los filtros, añadirla al historial
        self.depth_history.append(depth)
        self.last_valid_depth = depth
        self.last_depth_time = timestamp
        
        # Retornar promedio móvil para suavizar
        return self._get_filtered_depth()
    
    def _is_depth_in_valid_range(self, depth):
        """Verifica si la profundidad está en un rango válido para un balón de fútbol"""
        # Un balón de fútbol típicamente estará entre 50cm y 8m de la cámara
        min_depth = 1000.0  # mm
        max_depth = 3000.0  # mm
        return min_depth <= depth <= max_depth
    
    def _is_depth_change_too_abrupt(self, depth, timestamp):
        """Detecta cambios de profundidad demasiado abruptos"""
        if self.last_valid_depth is None or self.last_depth_time is None:
            return False
        
        depth_change = abs(depth - self.last_valid_depth)
        time_change = timestamp - self.last_depth_time
        
        # Si el tiempo entre mediciones es muy pequeño, el cambio máximo debe ser menor
        if time_change > 0:
            max_speed = 3000  # mm/s - velocidad máxima esperada del balón
            max_allowed_change = max_speed * time_change
            return depth_change > min(self.max_change_threshold, max_allowed_change)
        
        return depth_change > self.max_change_threshold
    
    def _is_statistical_outlier(self, depth):
        """Detecta outliers usando análisis estadístico"""
        if len(self.depth_history) < 3:
            return False
        
        recent_depths = list(self.depth_history)
        mean_depth = np.mean(recent_depths)
        std_depth = np.std(recent_depths)
        
        # Si la desviación estándar es muy pequeña, usar un valor mínimo
        if std_depth < 50:  # mm
            std_depth = 50
        
        z_score = abs(depth - mean_depth) / std_depth
        return z_score > self.outlier_threshold
    
    def _get_fallback_depth(self):
        """Retorna una profundidad de respaldo cuando la medición actual es inválida"""
        if self.last_valid_depth is not None:
            return self.last_valid_depth
        elif len(self.depth_history) > 0:
            return np.median(list(self.depth_history))
        else:
            return None
    
    def _get_filtered_depth(self):
        """Calcula la profundidad filtrada usando el historial"""
        if len(self.depth_history) == 0:
            return None
        elif len(self.depth_history) == 1:
            return self.depth_history[0]
        elif len(self.depth_history) <= 3:
            # Con pocos datos, usar promedio
            return np.mean(list(self.depth_history))
        else:
            # Con más datos, usar mediana para ser más robusto a outliers
            depths = list(self.depth_history)
            return np.median(depths)
    
    def reset(self):
        """Reinicia el filtro"""
        self.depth_history.clear()
        self.last_valid_depth = None
        self.last_depth_time = None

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
    """Detector de balón usando YOLO desde Hugging Face Hub con filtros de circularidad"""
    def __init__(self, confidence_threshold=0.5):
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.device = None
        self.model_loaded = False
        self.load_attempts = 0
        self.max_load_attempts = 3
        
        # Inicializar filtro de circularidad
        self.circularity_filter = CircularityFilter(
            min_circularity=0.7,  # Mayor exigencia de circularidad
            min_area=200,          # Área mínima
            max_area=10000,        # Área máxima
            aspect_ratio_tolerance=0.65,  # Más exigente con la relación de aspecto
            size_consistency_threshold=1.2  # Tolerancia de variación de tamaño
        )
        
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
        Detecta balones usando YOLO con filtros de circularidad mejorados
        
        Args:
            image: Imagen en formato OpenCV (BGR)
            
        Returns:
            List of detections: [{'box': (x1, y1, x2, y2), 'confidence': float, 'circularity_info': dict}]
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
                        
                        if confidence >= 0.3:  # Umbral mínimo más bajo, dejaremos que los filtros geométricos hagan el trabajo
                            x1, y1, x2, y2 = box.astype(int)
                            
                            # Validar coordenadas
                            if x2 > x1 and y2 > y1:
                                # Aplicar filtro de circularidad
                                is_circular, analysis_result = self.circularity_filter.analyze_detection(
                                    image, (x1, y1, x2, y2), confidence
                                )
                                
                                if is_circular:
                                    detection = {
                                        'box': (x1, y1, x2, y2),
                                        'confidence': float(confidence),
                                        'label': f'ball_{i}' if classes is None else f'class_{int(classes[i])}',
                                        'circularity_info': analysis_result,
                                        'is_validated': True
                                    }
                                    detections.append(detection)
                                else:
                                    # Opcionalmente, mantener detecciones rechazadas para debug
                                    if confidence > 0.7:  # Solo para detecciones muy confiadas
                                        detection = {
                                            'box': (x1, y1, x2, y2),
                                            'confidence': float(confidence),
                                            'label': f'rejected_{i}',
                                            'rejection_reason': analysis_result,
                                            'is_validated': False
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
        self.circularity_filter.reset()  # También reiniciar el filtro
        return self.load_model()


class BallDetector:
    def __init__(self):
        print("🎯 Inicializando detector de balón con filtros circulares...")
        
        # Inicializar RealSense
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        try:
            # Configurar streams
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            
            # Iniciar pipeline
            self.profile = self.pipeline.start(self.config)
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
        
        # Inicializar detector ML con filtros mejorados
        self.hf_detector = HuggingFaceBallDetector(confidence_threshold=0.7)  # Umbral más bajo, filtros harán el trabajo
        
        # Inicializar filtro de profundidad
        self.depth_filter = DepthFilter(
            window_size=8,  # Ventana más grande para mejor filtrado
            outlier_threshold=2.0,  # Menos restrictivo
            max_change_threshold=400  # mm - cambio máximo permitido entre frames
        )
        
        # Configuración del marco de gol
        self.goal_frame = {
            'left': 150,
            'right': 490,
            'top': 100,
            'bottom': 350
        }
        
        # Configuración de trayectoria
        self.trajectory_window_size = (800, 600)
        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
        self.trajectory_points = []
        self.max_trajectory_points = 100
        self.last_coordinates = None
        
        self.x_range = (self.goal_frame['left'], self.goal_frame['right'])
        self.y_range = (self.goal_frame['top'], self.goal_frame['bottom'])
        
        # Configuración de detección de goles
        self.goal_history = deque(maxlen=30)
        self.goal_threshold_depth = 2000.0  # mm
        self.min_frames_for_goal = 10
        self.frames_no_detection = 0
        self.max_frames_no_detection = 15
        self.goal_count = 0
        self.goals_detected = []
        
        # Contadores de rendimiento
        self.processing_fps = 0
        self.processing_frame_count = 0
        self.last_processing_time = time.time()
        
        # Variables para mostrar información del filtro
        self.filter_stats = {
            'raw_depth': None,
            'filtered_depth': None,
            'filter_active': False,
            'outliers_rejected': 0
        }
        
        # Estadísticas de filtros de circularidad
        self.circularity_stats = {
            'total_detections': 0,
            'validated_detections': 0,
            'rejected_detections': 0,
            'last_circularity': 0.0,
            'last_analysis': None
        }
        
        # Verificar estado del modelo
        if not self.hf_detector.is_model_ready():
            print("⚠️ Modelo ML no está listo - continuando sin detección automática")
            print("Puedes intentar cargar el modelo manualmente presionando 'm' durante la ejecución")

    def get_3d_coordinates_with_filtering(self, x, y, depth_frame, timestamp=None):
        """Convierte coordenadas 2D a 3D con filtrado de profundidad mejorado"""
        try:
            if x < 0 or y < 0 or x >= depth_frame.get_width() or y >= depth_frame.get_height():
                return None, None, None
            
            # Obtener múltiples mediciones de profundidad en una pequeña región
            region_size = 3  # Región de 3x3 píxeles alrededor del punto
            depth_values = []
            
            for dx in range(-region_size, region_size + 1):
                for dy in range(-region_size, region_size + 1):
                    px = max(0, min(depth_frame.get_width() - 1, x + dx))
                    py = max(0, min(depth_frame.get_height() - 1, y + dy))
                    
                    distance = depth_frame.get_distance(px, py)
                    if distance > 0:  # Solo valores válidos
                        depth_values.append(distance * 1000)  # Convertir a mm
            
            if not depth_values:
                return None, None, None
            
            # Usar la mediana de los valores válidos como medición más robusta
            raw_depth = np.median(depth_values)
            
            # Aplicar filtro de profundidad
            filtered_depth = self.depth_filter.add_measurement(raw_depth, timestamp)
            
            # Actualizar estadísticas para mostrar
            self.filter_stats['raw_depth'] = raw_depth
            self.filter_stats['filtered_depth'] = filtered_depth
            self.filter_stats['filter_active'] = abs(raw_depth - filtered_depth) > 50 if filtered_depth else False
            
            if filtered_depth is None:
                self.filter_stats['outliers_rejected'] += 1
                return None, None, None
            
            # Convertir de vuelta a metros para la proyección 3D
            distance_m = filtered_depth / 1000.0
            
            depth_point = rs.rs2_deproject_pixel_to_point(
                self.depth_intrinsics, [x, y], distance_m
            )
            
            x_3d = depth_point[0] * 1000  # Convertir a mm
            y_3d = depth_point[1] * 1000
            z_3d = filtered_depth  # Ya está en mm
            
            return x_3d, y_3d, z_3d
            
        except Exception as e:
            print(f"Error obteniendo coordenadas 3D filtradas: {e}")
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
            left_canvas, top_canvas = self.map_coordinates_to_canvas(self.goal_frame['left'], self.goal_frame['top'])
            right_canvas, bottom_canvas = self.map_coordinates_to_canvas(self.goal_frame['right'], self.goal_frame['bottom'])
            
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
            
            # Estadísticas de filtros circulares
            if self.circularity_stats['total_detections'] > 0:
                validation_rate = self.circularity_stats['validated_detections'] / self.circularity_stats['total_detections']
                cv2.putText(self.trajectory_canvas, f"Validacion: {validation_rate:.1%}", (10, 125),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 128, 0), 1)
                cv2.putText(self.trajectory_canvas, f"Circularidad: {self.circularity_stats['last_circularity']:.2f}", (10, 145),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Información del filtro de profundidad
            filter_info_y = 170
            if self.filter_stats['raw_depth'] is not None and self.filter_stats['filtered_depth'] is not None:
                filter_color = (0, 0, 255) if self.filter_stats['filter_active'] else (0, 255, 0)
                cv2.putText(self.trajectory_canvas, f"Filtro: {'ACTIVO' if self.filter_stats['filter_active'] else 'OK'}", 
                           (10, filter_info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, filter_color, 1)
                cv2.putText(self.trajectory_canvas, f"Raw: {self.filter_stats['raw_depth']:.0f}mm", 
                           (10, filter_info_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.putText(self.trajectory_canvas, f"Filt: {self.filter_stats['filtered_depth']:.0f}mm", 
                           (10, filter_info_y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                cv2.putText(self.trajectory_canvas, f"Outliers: {self.filter_stats['outliers_rejected']}", 
                           (10, filter_info_y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Coordenadas actuales
            if self.last_coordinates is not None:
                x_3d, y_3d, z_3d = self.last_coordinates
                coord_text = f"Balon: X={x_3d:.1f}mm Y={y_3d:.1f}mm Z={z_3d:.1f}mm"
                cv2.putText(self.trajectory_canvas, coord_text, 
                           (10, self.trajectory_window_size[1] - 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                    
        except Exception as e:
            print(f"Error en draw_reference_grid: {e}")
    
    def draw_goal_detection_zone(self, image):
        """Dibuja el marco de fútbol en la imagen principal con información mejorada"""
        cv2.rectangle(image, 
                     (self.goal_frame['left'], self.goal_frame['top']), 
                     (self.goal_frame['right'], self.goal_frame['bottom']), 
                     (0, 255, 0), 3)
        
        # Estado del modelo en la imagen principal
        status_text = "HF Model: OK" if self.hf_detector.is_model_ready() else "HF Model: ERROR"
        status_color = (0, 255, 0) if self.hf_detector.is_model_ready() else (0, 0, 255)
        
        cv2.putText(image, status_text, (self.goal_frame['left'], self.goal_frame['top'] - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        cv2.putText(image, f"GOLES: {self.goal_count}", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        # Estadísticas de filtros circulares
        if self.circularity_stats['total_detections'] > 0:
            validation_rate = self.circularity_stats['validated_detections'] / self.circularity_stats['total_detections']
            cv2.putText(image, f"Validacion Circular: {validation_rate:.1%}", (10, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 2)
        
        # Mostrar información del filtro en la imagen principal
        if self.filter_stats['raw_depth'] is not None and self.filter_stats['filtered_depth'] is not None:
            filter_text = f"Depth Filter: {'ACTIVE' if self.filter_stats['filter_active'] else 'OK'}"
            filter_color = (0, 0, 255) if self.filter_stats['filter_active'] else (0, 255, 0)
            cv2.putText(image, filter_text, (10, image.shape[0] - 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, filter_color, 2)
            
            depth_info = f"Raw: {self.filter_stats['raw_depth']:.0f}mm -> Filtered: {self.filter_stats['filtered_depth']:.0f}mm"
            cv2.putText(image, depth_info, (10, image.shape[0] - 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def is_in_goal_frame(self, x, y):
        """Verifica si las coordenadas están dentro del marco de fútbol"""
        return (self.goal_frame['left'] <= x <= self.goal_frame['right'] and
                self.goal_frame['top'] <= y <= self.goal_frame['bottom'])
    
    def detect_goal(self, x_2d, y_2d, z):
        """Detecta si el balón ha entrado en el marco (gol)"""
        if len(self.goal_history) < self.min_frames_for_goal:
            return False
        
        recent_zs = [p[2] for p in list(self.goal_history)[-self.min_frames_for_goal:]]
        
        if any(z_val > self.goal_threshold_depth for z_val in recent_zs):
            self.goal_history.clear()
            canvas_x, canvas_y = self.map_coordinates_to_canvas(x_2d, y_2d)
            if canvas_x is not None and canvas_y is not None:
                self.goals_detected.append((canvas_x, canvas_y))
                self.goal_count += 1
            return True
        return False

    def _update_processing_fps(self):
        """Actualiza el contador de FPS de procesamiento"""
        self.processing_frame_count += 1
        current_time = time.time()
        if current_time - self.last_processing_time >= 1.0:
            self.processing_fps = self.processing_frame_count
            self.processing_frame_count = 0
            self.last_processing_time = current_time

    def process_frame(self, frame_data):
        """Procesa un frame con detección de balón y filtrado mejorado de circularidad"""
        try:
            if frame_data is None:
                return None
            
            color_frame = frame_data['color_frame']
            depth_frame = frame_data['depth_frame']
            color_image = frame_data['color_image'].copy()
            timestamp = frame_data['timestamp']

            self._update_processing_fps()
            self.draw_goal_detection_zone(color_image)

            # Solo procesar si el modelo está disponible
            if not self.hf_detector.is_model_ready():
                cv2.putText(color_image, "MODELO NO DISPONIBLE - Presiona 'm' para recargar", 
                           (10, color_image.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                return color_image

            # Extraer región de interés
            goal_region = color_image[self.goal_frame['top']:self.goal_frame['bottom'],
                                    self.goal_frame['left']:self.goal_frame['right']]

            had_detection = False

            if goal_region.size > 0:
                # Detectar con Hugging Face (ahora incluye filtros de circularidad)
                hf_detections = self.hf_detector.detect_ball(goal_region)
                
                # Actualizar estadísticas
                self.circularity_stats['total_detections'] += len([d for d in hf_detections if 'is_validated' in d])
                
                # Procesar detecciones validadas y rechazadas
                validated_detections = [d for d in hf_detections if d.get('is_validated', False)]
                rejected_detections = [d for d in hf_detections if not d.get('is_validated', True)]
                
                self.circularity_stats['validated_detections'] += len(validated_detections)
                self.circularity_stats['rejected_detections'] += len(rejected_detections)
                
                # Mostrar detecciones rechazadas en rojo (para debug)
                for detection in rejected_detections:
                    box = detection['box']
                    confidence = detection['confidence']
                    
                    # Ajustar coordenadas al frame completo
                    x1, y1, x2, y2 = box
                    x1 += self.goal_frame['left']
                    y1 += self.goal_frame['top']
                    x2 += self.goal_frame['left']
                    y2 += self.goal_frame['top']
                    
                    # Dibujar en rojo como detección rechazada
                    cv2.rectangle(color_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
                    cv2.putText(color_image, f"REJECTED: {confidence:.2f}", 
                               (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                    
                    # Mostrar razón del rechazo
                    if isinstance(detection.get('rejection_reason'), str):
                        cv2.putText(color_image, detection['rejection_reason'][:20], 
                                   (int(x1), int(y1) + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
                
                # Seleccionar la mejor detección validada (mayor confianza)
                best_detection = None
                best_confidence = 0
                
                for detection in validated_detections:
                    if detection['confidence'] > best_confidence:
                        best_detection = detection
                        best_confidence = detection['confidence']
                
                if best_detection:
                    box = best_detection['box']
                    confidence = best_detection['confidence']
                    circularity_info = best_detection.get('circularity_info', {})
                    
                    # Actualizar estadísticas de circularidad
                    self.circularity_stats['last_circularity'] = circularity_info.get('circularity', 0.0)
                    self.circularity_stats['last_analysis'] = circularity_info
                    
                    # Ajustar coordenadas al frame completo
                    x1, y1, x2, y2 = box
                    x1 += self.goal_frame['left']
                    y1 += self.goal_frame['top']
                    x2 += self.goal_frame['left']
                    y2 += self.goal_frame['top']
                    
                    # Centro del objeto detectado
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    
                    # Dibujar detección validada en verde/amarillo
                    cv2.rectangle(color_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                    cv2.circle(color_image, (cx, cy), 8, (0, 255, 255), -1)
                    cv2.putText(color_image, f"BALL: {confidence:.2f}", 
                               (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # Mostrar información de circularidad
                    if circularity_info:
                        info_text = f"Circ: {circularity_info.get('circularity', 0):.2f}"
                        cv2.putText(color_image, info_text, (int(x1), int(y1) - 30), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                        
                        if 'radius' in circularity_info:
                            radius_text = f"R: {circularity_info['radius']:.1f}px"
                            cv2.putText(color_image, radius_text, (int(x1), int(y1) - 50), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

                    # Obtener coordenadas 3D con filtrado mejorado
                    x_3d, y_3d, z_3d = self.get_3d_coordinates_with_filtering(cx, cy, depth_frame, timestamp)

                    if x_3d is not None and y_3d is not None and z_3d is not None:
                        had_detection = True
                        self.goal_history.append((cx, cy, z_3d))

                        # Mostrar información de profundidad con colores indicativos
                        depth_color = (0, 255, 0)  # Verde por defecto
                        if self.filter_stats['filter_active']:
                            depth_color = (0, 165, 255)  # Naranja si el filtro está activo
                        
                        cv2.putText(color_image, f"Z: {z_3d:.1f}mm", (cx + 10, cy),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, depth_color, 2)

                        # Verificar gol
                        if self.is_in_goal_frame(cx, cy) and self.detect_goal(cx, cy, z_3d):
                            cv2.putText(color_image, "GOOOOOL!", (200, 200),
                                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4)
                            print(f"¡GOL #{self.goal_count} detectado! Pos: ({cx}, {cy}) Z: {z_3d:.1f}mm")
                            print(f"  Circularidad: {circularity_info.get('circularity', 'N/A'):.3f}")
                            print(f"  Confianza: {confidence:.3f}")

                        self.update_trajectory(cx, cy)
                        self.last_coordinates = (float(x_3d), float(y_3d), float(z_3d))

            # Manejo de frames sin detección
            if had_detection:
                self.frames_no_detection = 0
            else:
                self.frames_no_detection += 1
                if self.frames_no_detection > self.max_frames_no_detection:
                    self.goal_history.clear()
                    self.frames_no_detection = 0
                    # Reiniciar filtro si no hay detecciones por mucho tiempo
                    self.depth_filter.reset()

            return color_image

        except Exception as e:
            print(f"Error en process_frame: {e}")
            return color_image if 'color_image' in locals() else None

    def run(self):
        """Ejecuta el bucle principal de detección de balón"""
        print("\n🎯 DETECTOR DE BALÓN CON FILTROS CIRCULARES INICIADO")
        print("=" * 60)
        print(f"Modelo ML: {'✓ Cargado' if self.hf_detector.is_model_ready() else '❌ No disponible'}")
        print(f"Marco de fútbol: X({self.goal_frame['left']}-{self.goal_frame['right']}) Y({self.goal_frame['top']}-{self.goal_frame['bottom']})")
        print(f"Umbral gol: {self.goal_threshold_depth}mm")
        print(f"Filtro de profundidad: ✓ Activado")
        print(f"Filtros de circularidad: ✓ Activados")
        print(f"  - Circularidad mínima: {self.hf_detector.circularity_filter.min_circularity:.2f}")
        print(f"  - Área válida: {self.hf_detector.circularity_filter.min_area}-{self.hf_detector.circularity_filter.max_area} px²")
        print(f"  - Tolerancia aspecto: ±{self.hf_detector.circularity_filter.aspect_ratio_tolerance:.2f}")
        print("\nCONTROLES:")
        print("  q - Salir")
        print("  c - Limpiar trayectoria y goles")
        print("  r - Reiniciar detección y filtros")
        print("  m - Recargar modelo ML")
        print("  g - Mostrar parámetros del marco")
        print("  f - Reiniciar filtros")
        print("  s - Mostrar estadísticas de filtros")
        print("=" * 60)
        
        window_name = 'Detección de Balón - Filtros Circulares'
        trajectory_window_name = 'Trayectoria del Balón'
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
                    self.show_goal_config()
                elif key == ord('f'):  # Reiniciar filtros
                    self.reset_filters()
                elif key == ord('s'):  # Mostrar estadísticas
                    self.show_filter_stats()
                        
        except KeyboardInterrupt:
            print("\n🛑 Interrupción por teclado")
        except Exception as e:
            print(f"❌ Error en bucle principal: {e}")
        
        finally:
            self.cleanup()
    
    def clear_data(self):
        """Limpia trayectoria y goles"""
        try:
            self.trajectory_points.clear()
            self.goals_detected.clear()
            self.goal_count = 0
            self.goal_history.clear()
            self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
            self.last_coordinates = None
            self.filter_stats['outliers_rejected'] = 0
            # Reiniciar estadísticas de circularidad
            self.circularity_stats = {
                'total_detections': 0,
                'validated_detections': 0,
                'rejected_detections': 0,
                'last_circularity': 0.0,
                'last_analysis': None
            }
            print("🧹 Datos limpiados")
        except Exception as e:
            print(f"❌ Error limpiando datos: {e}")
    
    def reset_detection(self):
        """Reinicia la detección y filtros"""
        try:
            self.goal_history.clear()
            self.frames_no_detection = 0
            self.depth_filter.reset()
            self.filter_stats['outliers_rejected'] = 0
            print("🔄 Detección y filtros reiniciados")
        except Exception as e:
            print(f"❌ Error reiniciando: {e}")
    
    def reset_filters(self):
        """Reinicia todos los filtros"""
        try:
            self.depth_filter.reset()
            if hasattr(self.hf_detector, 'circularity_filter'):
                self.hf_detector.circularity_filter.reset()
            self.filter_stats['outliers_rejected'] = 0
            self.circularity_stats['rejected_detections'] = 0
            print("🔧 Todos los filtros reiniciados")
        except Exception as e:
            print(f"❌ Error reiniciando filtros: {e}")
    
    def reload_model(self):
        """Recarga el modelo de Hugging Face"""
        print("🔄 Recargando modelo YOLO...")
        return self.hf_detector.reload_model()
    
    def show_goal_config(self):
        """Muestra la configuración del marco y filtros"""
        print("\n⚙️ CONFIGURACIÓN DEL SISTEMA:")
        print(f"   Marco - Izquierda: {self.goal_frame['left']}, Derecha: {self.goal_frame['right']}")
        print(f"   Marco - Arriba: {self.goal_frame['top']}, Abajo: {self.goal_frame['bottom']}")
        print(f"   Umbral gol: {self.goal_threshold_depth}mm")
        print(f"   Filtro Profundidad - Ventana: {self.depth_filter.window_size} frames")
        print(f"   Filtro Profundidad - Umbral outlier: {self.depth_filter.outlier_threshold} σ")
        print(f"   Filtro Profundidad - Cambio máximo: {self.depth_filter.max_change_threshold}mm")
        if hasattr(self.hf_detector, 'circularity_filter'):
            cf = self.hf_detector.circularity_filter
            print(f"   Filtro Circularidad - Min circularidad: {cf.min_circularity:.2f}")
            print(f"   Filtro Circularidad - Área válida: {cf.min_area}-{cf.max_area} px²")
            print(f"   Filtro Circularidad - Tolerancia aspecto: ±{cf.aspect_ratio_tolerance:.2f}")
            print(f"   Filtro Circularidad - Consistencia tamaño: ±{cf.size_consistency_threshold:.2f}")
        print("   Modifica estos valores en el código según tu configuración\n")
    
    def show_filter_stats(self):
        """Muestra estadísticas detalladas de los filtros"""
        print("\n📊 ESTADÍSTICAS DE FILTROS:")
        print(f"   Detecciones totales procesadas: {self.circularity_stats['total_detections']}")
        print(f"   Detecciones validadas: {self.circularity_stats['validated_detections']}")
        print(f"   Detecciones rechazadas: {self.circularity_stats['rejected_detections']}")
        if self.circularity_stats['total_detections'] > 0:
            validation_rate = self.circularity_stats['validated_detections'] / self.circularity_stats['total_detections']
            print(f"   Tasa de validación: {validation_rate:.1%}")
        print(f"   Outliers de profundidad rechazados: {self.filter_stats['outliers_rejected']}")
        if self.circularity_stats['last_analysis']:
            analysis = self.circularity_stats['last_analysis']
            print(f"   Última detección válida:")
            print(f"     - Circularidad: {analysis.get('circularity', 'N/A'):.3f}")
            print(f"     - Área: {analysis.get('area', 'N/A'):.0f} px²")
            print(f"     - Relación aspecto: {analysis.get('aspect_ratio', 'N/A'):.3f}")
            print(f"     - Compacidad: {analysis.get('compactness', 'N/A'):.3f}")
            print(f"     - Radio estimado: {analysis.get('radius', 'N/A'):.1f} px")
        print()
    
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
        from scipy import stats
        print("✓ scipy")
    except ImportError:
        missing_deps.append("scipy")
        print("❌ scipy")
    
    try:
        from ultralytics import YOLO
        from huggingface_hub import hf_hub_url, cached_download
        print("✓ ultralytics")
        print("✓ huggingface_hub")
    except ImportError:
        missing_deps.extend(["ultralytics", "huggingface_hub"])
        print("❌ ultralytics/huggingface_hub")
    
    if not ML_AVAILABLE:
        missing_deps.extend(["torch", "torchvision", "Pillow"])
        print("❌ torch/PIL")
    else:
        print("✓ torch/PIL")
    
    if missing_deps:
        print(f"\n⚠️ Dependencias faltantes: {', '.join(missing_deps)}")
        print("Instala con:")
        print("pip install pyrealsense2 opencv-python numpy scipy")
        print("pip install ultralytics huggingface_hub torch torchvision Pillow")
        return False
    
    print("✅ Todas las dependencias están disponibles")
    return True


def main():
    """Función principal"""
    print("🚀 DETECTOR DE BALÓN MEJORADO CON FILTROS CIRCULARES")
    print("=" * 75)
    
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