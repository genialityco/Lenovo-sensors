import pyrealsense2 as rs
import numpy as np
import cv2
from collections import deque
import threading
import time
import queue

class ThreadedFrameCapture:
    """Clase para capturar frames en un hilo separado"""
    def __init__(self, pipeline, align):
        self.pipeline = pipeline
        self.align = align
        self.frame_queue = queue.Queue(maxsize=5)  # Buffer limitado para evitar lag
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
                # Capturar frames con timeout
                frames = self.pipeline.wait_for_frames(timeout_ms=100)
                aligned_frames = self.align.process(frames)
                color_frame = aligned_frames.get_color_frame()
                depth_frame = aligned_frames.get_depth_frame()
                
                if color_frame and depth_frame:
                    # Convertir a arrays numpy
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
                        
                        # Agregar al queue, descartando frames antiguos si está lleno
                        try:
                            self.frame_queue.put_nowait(frame_data)
                            self.frame_count += 1
                            self._update_fps()
                        except queue.Full:
                            # Descartar frame más antiguo y agregar el nuevo
                            try:
                                self.frame_queue.get_nowait()
                                self.frame_queue.put_nowait(frame_data)
                            except queue.Empty:
                                pass
                                
            except Exception as e:
                if self.running:  # Solo imprimir si no estamos deteniendo
                    print(f"Error en captura de frame: {e}")
                time.sleep(0.001)  # Pequeña pausa para evitar busy waiting
                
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

class DepthObjectDetector:
    def __init__(self):
        # Configuración del filtro de outliers
        self.outlier_filter = OutlierFilter(
            history_size=10,      
            max_distance=50.0,   # Ajusta según tu caso
            min_history=3        
        )
        
        # Configuración de RealSense
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        # Configurar streams
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        
        # Iniciar pipeline
        self.profile = self.pipeline.start(self.config)
        
        # Obtener parámetros intrínsecos de la cámara
        depth_profile = rs.video_stream_profile(self.profile.get_stream(rs.stream.depth))
        self.depth_intrinsics = depth_profile.get_intrinsics()
        
        # Alineador para sincronizar depth y color
        self.align = rs.align(rs.stream.color)
        
        # Inicializar captura con threading
        self.frame_capture = ThreadedFrameCapture(self.pipeline, self.align)
        
        # Obtener escala de profundidad
        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        # Parámetros para detección basada en profundidad
        self.delta_depth_m = 0.05  # 50mm en metros
        self.min_area = 100  # Área mínima del contorno
        self.min_aspect = 2.0  # Relación de aspecto mínima para objeto alargado
        
        # Configuración para la ventana de trayectoria
        self.trajectory_window_size = (800, 600)
        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
        self.trajectory_points = []
        self.max_trajectory_points = 400  # Máximo número de puntos en la trayectoria
        self.last_coordinates = None  # Inicializar coordenadas anteriores
        
        # Rangos para mapear coordenadas 3D a la ventana de trayectoria (INTERCAMBIADOS)
        self.x_range = (100, 660)      # mm (ahora para Y transformada, era y_range)
        self.y_range = (340, 850)      # mm (ahora para X transformada, era x_range)
        
        # Configuración para detección de clicks
        self.click_history = deque(maxlen=10)  # Historia de posiciones recientes (aprox. 0.33s a 30fps)
        self.click_threshold_xy = 50.0  # mm, desplazamiento máximo en X o Y
        self.click_threshold_z = 80.0  # mm, incremento mínimo en Z
        self.min_frames_for_click = 5   # Mínimo de frames para detectar un click
        self.frames_no_detection = 0    # Contador de frames sin detección
        self.max_frames_no_detection = 5  # Máximo frames sin detección antes de limpiar historia
        self.click_points = []           # Lista para almacenar posiciones de clicks
        self.click_count = 0     
        
        # Estadísticas de rendimiento
        self.processing_fps = 0
        self.processing_frame_count = 0
        self.last_processing_time = time.time()
        
    def get_3d_coordinates(self, x, y, depth_frame):
        """Convierte coordenadas 2D a 3D usando la información de profundidad"""
        try:
            # Verificar que las coordenadas están dentro de los límites
            if x < 0 or y < 0 or x >= depth_frame.get_width() or y >= depth_frame.get_height():
                return None, None, None
            
            # Obtener la distancia en el punto específico
            distance = depth_frame.get_distance(x, y)
            
            if distance > 0:  # Removido el límite superior de 10.0
                # Convertir a coordenadas 3D
                depth_point = rs.rs2_deproject_pixel_to_point(
                    self.depth_intrinsics, [x, y], distance
                )
                
                # Coordenadas originales en mm
                original_x = depth_point[0] * 1000
                original_y = depth_point[1] * 1000
                original_z = depth_point[2] * 1000
                
                # TRANSFORMACIONES MODIFICADAS:
                # 1. Z se convierte en X
                # 2. Transformar rango de -400 a 400 mm a 0 a 800 mm para la coordenada Y
                # 3. Y se mantiene como Y
                
                # Z original se convierte en X (sin transformación de rango)
                transformed_x = original_z
                
                # Transformar Z original (ahora será Y) de [-400, 400] a [0, 800]
                transformed_y = self.transform_coordinate_range(original_x, -400, 400, 0, 800)
                
                # Y original se mantiene como Y (sin transformación de rango)
                transformed_z = original_y

                print(f"Debug: Coordenadas obtenidas - X:{transformed_x:.1f}, Y:{transformed_y:.1f}, Z:{transformed_z:.1f}")  # Debug
                
                return transformed_x, transformed_y, transformed_z
            else:
                print("Debug: Distancia inválida (0)")  # Debug
                return None, None, None
        except Exception as e:
            print(f"Error obteniendo coordenadas 3D: {e}")
            return None, None, None
    
    def transform_coordinate_range(self, value, old_min, old_max, new_min, new_max):
        """Transforma un valor de un rango a otro"""
        old_range = old_max - old_min
        new_range = new_max - new_min
        transformed_value = (((value - old_min) * new_range) / old_range) + new_min
        return transformed_value
    
    def map_coordinates_to_canvas(self, x_3d, y_3d):
        """Mapea coordenadas 3D a coordenadas de la ventana de trayectoria - COORDENADAS INTERCAMBIADAS"""
        try:
            if x_3d is None or y_3d is None:
                return None, None
            
            # INTERCAMBIO: Usar Y_3D para el eje horizontal del canvas (X del canvas)
            canvas_x = int(np.interp(y_3d, self.x_range, [self.trajectory_window_size[0], 0]))
            
            # INTERCAMBIO: Usar X_3D para el eje vertical del canvas (Y del canvas)
            canvas_y = int(np.interp(x_3d, self.y_range, [0, self.trajectory_window_size[1]]))
            
            # Asegurar que las coordenadas estén dentro de los límites
            canvas_x = max(0, min(self.trajectory_window_size[0] - 1, canvas_x))
            canvas_y = max(0, min(self.trajectory_window_size[1] - 1, canvas_y))
            
            return canvas_x, canvas_y
        except Exception as e:
            print(f"Error mapeando coordenadas: {e}")
            return None, None
    
    def update_trajectory(self, x_3d, y_3d):
        """Actualiza la trayectoria con un nuevo punto"""
        try:
            if x_3d is None or y_3d is None:
                return
            
            canvas_x, canvas_y = self.map_coordinates_to_canvas(x_3d, y_3d)
            if canvas_x is None or canvas_y is None:
                return
            
            # Agregar nuevo punto
            self.trajectory_points.append((canvas_x, canvas_y))
            
            # Mantener solo los últimos max_trajectory_points
            if len(self.trajectory_points) > self.max_trajectory_points:
                self.trajectory_points.pop(0)
        except Exception as e:
            print(f"Error actualizando trayectoria: {e}")
    
    def draw_trajectory(self):
        """Dibuja la trayectoria y los clicks en el canvas"""
        try:
            # Limpiar canvas de manera más segura
            self.trajectory_canvas = (self.trajectory_canvas.astype(np.float32) * 0.98).astype(np.uint8)
            
            # Dibujar grid de referencia
            self.draw_reference_grid()
            
            # Dibujar trayectoria
            if len(self.trajectory_points) > 1:
                for i in range(1, min(len(self.trajectory_points), self.max_trajectory_points)):
                    try:
                        pt1 = self.trajectory_points[i-1]
                        pt2 = self.trajectory_points[i]
                        
                        if (isinstance(pt1, tuple) and len(pt1) == 2 and
                            isinstance(pt2, tuple) and len(pt2) == 2 and
                            all(isinstance(coord, (int, np.integer)) for coord in pt1 + pt2)):
                            
                            intensity = i / len(self.trajectory_points)
                            color_intensity = int(255 * intensity)
                            color = (color_intensity, color_intensity, 255)
                            thickness = max(1, int(3 * intensity))
                            cv2.line(self.trajectory_canvas, pt1, pt2, color, thickness)
                    
                    except Exception as e:
                        print(f"Error dibujando línea de trayectoria: {e}")
                        continue
            
            # Dibujar punto actual
            if len(self.trajectory_points) > 0:
                try:
                    current_point = self.trajectory_points[-1]
                    if (isinstance(current_point, tuple) and len(current_point) == 2 and
                        all(isinstance(coord, (int, np.integer)) for coord in current_point)):
                        cv2.circle(self.trajectory_canvas, current_point, 8, (0, 255, 255), -1)
                        cv2.circle(self.trajectory_canvas, current_point, 8, (255, 255, 255), 2)
                except Exception as e:
                    print(f"Error dibujando punto actual: {e}")
            
            # Dibujar puntos de click
            for click_point in self.click_points:
                try:
                    if (isinstance(click_point, tuple) and len(click_point) == 2 and
                        all(isinstance(coord, (int, np.integer)) for coord in click_point)):
                        cv2.circle(self.trajectory_canvas, click_point, 12, (0, 0, 255), -1)  # Círculo rojo para clicks
                        cv2.circle(self.trajectory_canvas, click_point, 12, (255, 255, 255), 2)  # Borde blanco
                except Exception as e:
                    print(f"Error dibujando punto de click: {e}")
        
        except Exception as e:
            print(f"Error general en draw_trajectory: {e}")
            self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
    
    def draw_reference_grid(self):
        """Dibuja una grilla de referencia en el canvas - ETIQUETAS ACTUALIZADAS"""
        try:
            if self.trajectory_canvas is None or self.trajectory_canvas.size == 0:
                self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
                return
            
            # Título y información básica
            cv2.putText(self.trajectory_canvas, "Trayectoria Y-X del Objeto Alargado (Intercambiada)", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(self.trajectory_canvas, f"Eje horizontal (Y): {self.x_range[0]} - {self.x_range[1]}mm", (10, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            cv2.putText(self.trajectory_canvas, f"Eje vertical (X): {self.y_range[0]} - {self.y_range[1]}mm", (10, 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            # Mostrar contador de clicks
            cv2.putText(self.trajectory_canvas, f"Clicks totales: {self.click_count}", (10, 95),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            
            # Mostrar FPS
            capture_fps = self.frame_capture.get_fps()
            cv2.putText(self.trajectory_canvas, f"Captura FPS: {capture_fps}", (10, 115),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(self.trajectory_canvas, f"Proc. FPS: {self.processing_fps}", (10, 135),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            
            # Líneas de referencia
            center_x = self.trajectory_window_size[0] // 2
            cv2.line(self.trajectory_canvas, (center_x, 0), (center_x, self.trajectory_window_size[1]), (100, 100, 100), 1)
            center_y = self.trajectory_window_size[1] // 2
            cv2.line(self.trajectory_canvas, (0, center_y), (self.trajectory_window_size[0], center_y), (100, 100, 100), 1)
            
            # Mostrar coordenadas actuales
            if self.last_coordinates is not None:
                try:
                    x_3d, y_3d = self.last_coordinates
                    if (isinstance(x_3d, (int, float, np.number)) and 
                        isinstance(y_3d, (int, float, np.number)) and 
                        not np.isnan(x_3d) and not np.isnan(y_3d)):
                        coord_text = f"Actual: Horiz(Y)={y_3d:.1f}mm Vert(X)={x_3d:.1f}mm"
                        cv2.putText(self.trajectory_canvas, coord_text, 
                                   (10, self.trajectory_window_size[1] - 15), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                    else:
                        cv2.putText(self.trajectory_canvas, "Coordenadas inválidas", 
                                   (10, self.trajectory_window_size[1] - 15), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                except Exception as e:
                    print(f"Error mostrando coordenadas actuales: {e}")
                    cv2.putText(self.trajectory_canvas, "Error en coordenadas", 
                               (10, self.trajectory_window_size[1] - 15), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    
        except Exception as e:
            print(f"Error en draw_reference_grid: {e}")
            self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
    
    def draw_detection_zone(self, image):
        """Dibuja la línea divisoria y la zona de detección"""
        h, w, _ = image.shape
        middle_y = h // 2
        
        cv2.line(image, (0, middle_y), (w, middle_y), (0, 0, 255), 3)
        cv2.putText(image, "ZONA NO DETECTADA", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(image, "ZONA DE DETECCION", (10, middle_y + 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    def is_in_detection_zone(self, tip_y, image_height):
        """Verifica si la punta del objeto está en la zona de detección (mitad inferior)"""
        middle_y = image_height // 2
        return tip_y > middle_y
    
    def draw_tip_info(self, image, tip_x, tip_y, x_3d, y_3d, z_3d):
        """Dibuja la información de la punta del objeto en la imagen"""
        try:
            h, w, _ = image.shape
            
            if 0 <= tip_x < w and 0 <= tip_y < h:
                
                if not self.is_in_detection_zone(tip_y, h):
                    return
                
                cv2.circle(image, (tip_x, tip_y), 20, (255, 0, 0), -1)
                cv2.circle(image, (tip_x, tip_y), 20, (255, 255, 255), 3)
                
                if x_3d is not None and y_3d is not None and z_3d is not None:
                    coord_text = f"X: {x_3d:.1f}mm Y: {y_3d:.1f}mm Z: {z_3d:.1f}mm"
                    text_x = max(10, min(tip_x - 150, w - 450))
                    text_y = max(40, tip_y - 40)
                    text_size = cv2.getTextSize(coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                    cv2.rectangle(image, (text_x-5, text_y-30), (text_x+text_size[0]+5, text_y+5), (0, 0, 0), -1)
                    cv2.putText(image, coord_text, (text_x, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(image, coord_text, (text_x, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 1)
                else:
                    coord_text = "Sin coordenadas 3D"
                    text_x = max(10, min(tip_x - 100, w - 300))
                    text_y = max(40, tip_y - 40)
                    text_size = cv2.getTextSize(coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                    cv2.rectangle(image, (text_x-5, text_y-30), (text_x+text_size[0]+5, text_y+5), (0, 0, 0), -1)
                    cv2.putText(image, coord_text, (text_x, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(image, coord_text, (text_x, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
                
                label_x = max(10, min(tip_x - 50, w - 150))
                label_y = min(tip_y + 60, h - 15)
                label_size = cv2.getTextSize("PUNTA", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                cv2.rectangle(image, (label_x-5, label_y-25), (label_x+label_size[0]+5, label_y+5), (0, 0, 0), -1)
                cv2.putText(image, "PUNTA", (label_x, label_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(image, "PUNTA", (label_x, label_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 1)
        except Exception as e:
            print(f"Error dibujando información de la punta: {e}")
    
    def get_filtered_3d_coordinates(self, x, y, depth_frame):
        original_x, original_y, original_z = self.get_3d_coordinates(x, y, depth_frame)
        if original_x is None or original_y is None:
            return None, None, None
        filtered_x, filtered_y, is_outlier = self.outlier_filter.add_coordinate(original_x, original_y)
        return filtered_x, filtered_y, original_z

    def detect_click(self, x_3d, y_3d):
        """Detecta si se cumple la condición de click en la historia reciente"""
        if len(self.click_history) < self.min_frames_for_click:
            return False
        
        recent = list(self.click_history)
        xs = [p[0] for p in recent]
        ys = [p[1] for p in recent]
        zs = [p[2] for p in recent]
        
        max_dx = max(xs) - min(xs)
        max_dy = max(ys) - min(ys)
        dz = zs[-1] - zs[0]
        
        if max_dx < self.click_threshold_xy and max_dy < self.click_threshold_xy and dz > self.click_threshold_z:
            self.click_history.clear()
            # Almacenar el punto del click
            canvas_x, canvas_y = self.map_coordinates_to_canvas(x_3d, y_3d)
            if canvas_x is not None and canvas_y is not None:
                self.click_points.append((canvas_x, canvas_y))
                self.click_count += 1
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
        """Procesa un frame con detección mejorada para dedos/lápices"""
        try:
            if frame_data is None:
                return None
                
            color_frame = frame_data['color_frame']
            depth_frame = frame_data['depth_frame']
            color_image = frame_data['color_image'].copy()  # Hacer copia para thread safety
            depth_image = frame_data['depth_image'].copy()
            
            self._update_processing_fps()
            
            self.draw_detection_zone(color_image)
            
            # Aplicar filtros para reducir ruido en profundidad
            depth_filtered = cv2.medianBlur(depth_image.astype(np.uint16), 5)
            
            h, w = depth_filtered.shape
            detection_zone_depth = depth_filtered[h//2:, :]
            detection_zone_color = color_image[h//2:, :]
            valid_depths = detection_zone_depth[detection_zone_depth > 0]
            
            had_detection = False
            
            if valid_depths.size > 0:
                min_raw = np.min(valid_depths)
                delta_raw = self.delta_depth_m / self.depth_scale
                threshold_raw = min_raw + delta_raw
                
                # 1. DETECCIÓN POR PROFUNDIDAD (mejorada)
                depth_mask = np.zeros_like(detection_zone_depth, dtype=np.uint8)
                zone_mask = ((detection_zone_depth > 0) & 
                            (detection_zone_depth < threshold_raw))
                depth_mask = zone_mask.astype(np.uint8) * 255
                
                # Operaciones morfológicas para limpiar la máscara
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                depth_mask = cv2.morphologyEx(depth_mask, cv2.MORPH_CLOSE, kernel)
                depth_mask = cv2.morphologyEx(depth_mask, cv2.MORPH_OPEN, kernel)
                
                # 2. DETECCIÓN POR COLOR (para piel)
                color_mask = self.detect_skin_color(detection_zone_color)
                
                # 3. DETECCIÓN POR CONTORNOS (para lápices)
                contour_mask = self.detect_pen_like_objects(detection_zone_color)
                
                # Combinar máscaras
                combined_mask = cv2.bitwise_or(
                    cv2.bitwise_and(depth_mask, color_mask),  # Dedo
                    cv2.bitwise_and(depth_mask, contour_mask)  # Lápiz
                )
                
                # Encontrar contornos en la máscara combinada
                contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                if contours:
                    # Evaluar cada contorno
                    best_contour = None
                    best_score = 0
                    
                    for contour in contours:
                        if cv2.contourArea(contour) < self.min_area:
                            continue
                        
                        # Calcular características del contorno
                        score = self.evaluate_finger_pen_contour(contour, detection_zone_color)
                        
                        if score > best_score and score > 0.3:  # Umbral de confianza
                            best_score = score
                            best_contour = contour
                    
                    if best_contour is not None:
                        # Ajustar coordenadas al frame completo
                        best_contour[:, :, 1] += h//2
                        
                        # Dibujar contorno
                        cv2.drawContours(color_image, [best_contour], -1, (0, 255, 0), 2)
                        
                        # Encontrar la punta (punto más cercano)
                        tip_x, tip_y = self.find_tip_point(best_contour, depth_image)
                        
                        if self.is_in_detection_zone(tip_y, h):
                            x_3d, y_3d, z_3d = self.get_filtered_3d_coordinates(tip_x, tip_y, depth_frame)
                            
                            if x_3d is not None and y_3d is not None and z_3d is not None:
                                had_detection = True
                                self.click_history.append((x_3d, y_3d, z_3d))
                                
                                # Mostrar confianza de detección
                                confidence_text = f"Confianza: {best_score:.2f}"
                                cv2.putText(color_image, confidence_text, (50, 100), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                                
                                if self.detect_click(x_3d, y_3d):
                                    cv2.putText(color_image, "CLICK DETECTADO!", (50, 50), 
                                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                                    print(f"Click detectado #{self.click_count} en ({x_3d:.1f}, {y_3d:.1f}) - Conf: {best_score:.2f}")
                                
                                try:
                                    if (x_3d is not None and y_3d is not None and 
                                        isinstance(x_3d, (int, float, np.number)) and 
                                        isinstance(y_3d, (int, float, np.number)) and
                                        not np.isnan(x_3d) and not np.isnan(y_3d)):
                                        self.update_trajectory(x_3d, y_3d)
                                        self.last_coordinates = (float(x_3d), float(y_3d))
                                except Exception as e:
                                    print(f"Error actualizando trayectoria: {e}")
                                
                                self.draw_tip_info(color_image, tip_x, tip_y, x_3d, y_3d, z_3d)
                                
                                if hasattr(self, '_frame_count') and self._frame_count % 30 == 0:
                                    print(f"Objeto detectado - X: {x_3d:.1f}mm, Y: {y_3d:.1f}mm, Z: {z_3d:.1f}mm - Conf: {best_score:.2f}")
            
            # Gestión de pérdida de detección
            if had_detection:
                self.frames_no_detection = 0
            else:
                self.frames_no_detection += 1
                if self.frames_no_detection > self.max_frames_no_detection:
                    self.click_history.clear()
                    self.frames_no_detection = 0
            
            if not hasattr(self, '_frame_count'):
                self._frame_count = 0
            self._frame_count += 1
            
            return color_image
            
        except Exception as e:
            print(f"Error en process_frame: {e}")
            return None

    def detect_skin_color(self, color_region):
        """Detecta colores similares a la piel"""
        # Convertir a HSV para mejor detección de piel
        hsv = cv2.cvtColor(color_region, cv2.COLOR_BGR2HSV)
        
        # Rangos de color de piel en HSV
        lower_skin1 = np.array([0, 20, 70])
        upper_skin1 = np.array([20, 255, 255])
        lower_skin2 = np.array([160, 20, 70])
        upper_skin2 = np.array([180, 255, 255])
        
        # Crear máscaras para ambos rangos de piel
        mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
        mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
        skin_mask = cv2.bitwise_or(mask1, mask2)
        
        # Suavizar la máscara
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        
        return skin_mask

    def detect_pen_like_objects(self, color_region):
        """Detecta objetos tipo lápiz usando detección de bordes y forma"""
        gray = cv2.cvtColor(color_region, cv2.COLOR_BGR2GRAY)
        
        # Aplicar filtro Gaussian para reducir ruido
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Detección de bordes
        edges = cv2.Canny(blurred, 50, 150)
        
        # Operaciones morfológicas para conectar bordes
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        return edges

    def evaluate_finger_pen_contour(self, contour, color_region):
        """Evalúa qué tan probable es que el contorno sea un dedo o lápiz"""
        score = 0.0
        
        # 1. Evaluar relación de aspecto
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h
        if aspect_ratio > 0.5:  # El índice es más delgado
            score *= 0.5
        
        if 2.0 <= aspect_ratio <= 8.0:  # Objetos alargados
            score += 0.3
        elif aspect_ratio > 8.0:  # Muy alargado (posible lápiz)
            score += 0.4
        
        # 2. Evaluar área
        area = cv2.contourArea(contour)
        if self.min_area <= area <= self.min_area * 10:  # Tamaño razonable
            score += 0.2
        
        # 3. Evaluar solidez (relación área/área del hull convexo)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solidity = area / hull_area
            if 0.7 <= solidity <= 0.95:  # Objetos relativamente sólidos
                score += 0.2
        
        # 4. Evaluar circularidad (para descartar formas muy irregulares)
        perimeter = cv2.arcLength(contour, True)
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if 0.1 <= circularity <= 0.6:  # No muy circular (descarta ruido)
                score += 0.2
        
        # 5. Evaluar orientación (objetos verticales son más probables)
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            angle = ellipse[2]
            # Normalizar ángulo para que 0° sea vertical
            angle_from_vertical = min(abs(angle - 90), abs(angle + 90), abs(angle - 270))
            if angle_from_vertical <= 30:  # Dentro de 30° de la vertical
                score += 0.1
        
        return min(score, 1.0)  # Limitar score a máximo 1.0

    def find_tip_point(self, contour, depth_image):
        """Encuentra el punto de la punta del objeto"""
        # Crear máscara del contorno
        mask = np.zeros(depth_image.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        
        # Encontrar puntos del contorno con profundidad válida
        ys, xs = np.where(mask > 0)
        valid_depths = depth_image[ys, xs]
        valid_mask = valid_depths > 0
        
        if np.sum(valid_mask) == 0:
            # Fallback: usar centroide del contour
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                return cx, cy
            return None, None
        
        # Filtrar solo puntos válidos
        valid_ys = ys[valid_mask]
        valid_xs = xs[valid_mask]
        valid_depths = valid_depths[valid_mask]
        
        # Encontrar el punto más cercano (menor profundidad)
        min_idx = np.argmin(valid_depths)
        tip_x = valid_xs[min_idx]
        tip_y = valid_ys[min_idx]
        
        return tip_x, tip_y
    
    def run(self):
        """Ejecuta el bucle principal de detección con threading"""
        print("Iniciando detección de objeto alargado basado en profundidad...")
        print("MODO THREADED: Captura y procesamiento separados")
        print("Solo se detectará en la mitad inferior de la imagen")
        print("Coordenadas transformadas:")
        print("  - Z original → X transformada")
        print("  - X original → Y transformada (rango -400 a 400mm → 0 a 800mm)")
        print("  - Y original → Z transformada")
        print("TRACKING INTERCAMBIADO:")
        print("  - Eje horizontal del canvas = Coordenada Y transformada")
        print("  - Eje vertical del canvas = Coordenada X transformada")
        print("Controles:")
        print("  - Presiona 'q' para salir")
        print("  - Presiona 'c' para limpiar la trayectoria y clicks")
        print("  - Presiona 'r' para reiniciar el filtro de outliers")
        
        window_name = 'Detección de Objeto Alargado - RealSense D435 (Threaded)'
        trajectory_window_name = 'Trayectoria Y-X del Objeto Alargado (Intercambiada)'
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(trajectory_window_name, cv2.WINDOW_AUTOSIZE)
        
        # Iniciar captura en hilo separado
        self.frame_capture.start()
        
        try:
            last_frame_time = time.time()
            frame_timeout_threshold = 0.5  # 500ms sin frames
            
            while True:
                # Obtener frame más reciente
                frame_data = self.frame_capture.get_frame(timeout=0.1)
                
                if frame_data is not None:
                    last_frame_time = time.time()
                    
                    # Procesar frame
                    processed_image = self.process_frame(frame_data)
                    
                    if processed_image is not None:
                        # Mostrar FPS en la imagen principal
                        capture_fps = self.frame_capture.get_fps()
                        fps_text = f"Cap: {capture_fps} FPS | Proc: {self.processing_fps} FPS"
                        cv2.putText(processed_image, fps_text, (10, processed_image.shape[0] - 20), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        
                        # Mostrar buffer status
                        buffer_size = self.frame_capture.frame_queue.qsize()
                        buffer_text = f"Buffer: {buffer_size}/5"
                        cv2.putText(processed_image, buffer_text, (10, processed_image.shape[0] - 45), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                        
                        cv2.imshow(window_name, processed_image)
                else:
                    # Verificar timeout de frames
                    current_time = time.time()
                    if current_time - last_frame_time > frame_timeout_threshold:
                        print("Advertencia: No se han recibido frames por más de 500ms")
                        last_frame_time = current_time
                
                # Actualizar ventana de trayectoria
                try:
                    self.draw_trajectory()
                    if (self.trajectory_canvas is not None and 
                        self.trajectory_canvas.size > 0 and 
                        len(self.trajectory_canvas.shape) == 3):
                        cv2.imshow(trajectory_window_name, self.trajectory_canvas)
                    else:
                        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
                except Exception as e:
                    print(f"Error mostrando ventana de trayectoria: {e}")
                    self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
                
                # Manejar entrada de teclado
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord('c'):
                    try:
                        self.trajectory_points.clear()
                        self.click_points.clear()
                        self.click_count = 0
                        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
                        self.last_coordinates = None
                        print("Trayectoria y clicks limpiados")
                    except Exception as e:
                        print(f"Error limpiando trayectoria y clicks: {e}")
                elif key == ord('r'):
                    try:
                        self.outlier_filter.reset()
                        print("Filtro de outliers reiniciado")
                    except Exception as e:
                        print(f"Error reiniciando filtro: {e}")
                        
                # Verificar si las ventanas siguen abiertas
                try:
                    main_window_visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1
                    trajectory_window_visible = cv2.getWindowProperty(trajectory_window_name, cv2.WND_PROP_VISIBLE) >= 1
                    if not main_window_visible or not trajectory_window_visible:
                        break
                except Exception as e:
                    print(f"Error verificando ventanas: {e}")
                    pass
                    
        except KeyboardInterrupt:
            print("\nDeteniendo...")
        except Exception as e:
            print(f"Error en el bucle principal: {e}")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Limpia recursos"""
        print("Cerrando threads, cámara y ventanas...")
        try:
            # Detener captura de frames
            self.frame_capture.stop()
        except:
            pass
            
        try:
            # Detener pipeline
            self.pipeline.stop()
        except:
            pass
            
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("Cleanup completado")


class OutlierFilter:
    def __init__(self, history_size=5, max_distance=50.0, min_history=3, 
                 valid_x_range=(100, 900), valid_y_range=(0, 800), 
                 tracking_timeout=30, smoothing_factor=0.3):
        self.history_size = history_size
        self.max_distance = max_distance
        self.min_history = min_history
        self.valid_x_range = valid_x_range
        self.valid_y_range = valid_y_range
        self.tracking_timeout = tracking_timeout
        self.smoothing_factor = smoothing_factor  # Controls EMA responsiveness (0 to 1)
        self.coordinate_history = deque(maxlen=history_size)
        self.filtered_history = deque(maxlen=history_size)
        self.initialization_attempts = 0
        self.max_initialization_attempts = 10
        self.frames_without_data = 0
        self.is_tracking = False
        self.last_valid_coordinate = None
        self.ema_x = None  # EMA state for x-coordinate
        self.ema_y = None  # EMA state for y-coordinate
        
        # Thread safety
        self._lock = threading.Lock()
        
    def add_coordinate(self, x, y):
        with self._lock:
            self.frames_without_data = 0
            self.is_tracking = True
            current_coord = (x, y)
            is_in_valid_space = self._is_in_valid_space(x, y)
            
            if len(self.filtered_history) < self.min_history:
                self.initialization_attempts += 1
                if is_in_valid_space:
                    self.coordinate_history.append(current_coord)
                    self.filtered_history.append(current_coord)
                    self.last_valid_coordinate = current_coord
                    self.ema_x = x if self.ema_x is None else self.ema_x
                    self.ema_y = y if self.ema_y is None else self.ema_y
                    print(f"Punto de inicialización válido agregado: ({x:.1f}, {y:.1f}) - Progreso: {len(self.filtered_history)}/{self.min_history}")
                    return x, y, False
                else:
                    print(f"Punto de inicialización RECHAZADO - fuera del espacio válido: ({x:.1f}, {y:.1f})")
                    if self.initialization_attempts > self.max_initialization_attempts:
                        print("Demasiados intentos fallidos, aceptando punto para continuar inicialización")
                        self.coordinate_history.append(current_coord)
                        self.filtered_history.append(current_coord)
                        self.last_valid_coordinate = current_coord
                        self.ema_x = x if self.ema_x is None else self.ema_x
                        self.ema_y = y if self.ema_y is None else self.ema_y
                        return x, y, True
                    if self.last_valid_coordinate is not None:
                        return self.last_valid_coordinate[0], self.last_valid_coordinate[1], True
                    elif len(self.filtered_history) > 0:
                        last_valid = self.filtered_history[-1]
                        return last_valid[0], last_valid[1], True
                    else:
                        default_x = (self.valid_x_range[0] + self.valid_x_range[1]) / 2
                        default_y = (self.valid_y_range[0] + self.valid_y_range[1]) / 2
                        return default_x, default_y, True
            
            frames_since_init = len(self.filtered_history) - self.min_history
            relaxed_max_distance = self.max_distance * 2.0 if frames_since_init < 3 else self.max_distance
            if frames_since_init < 3:
                print(f"Modo de recuperación activo - distancia máxima relajada: {relaxed_max_distance}")
            
            predicted_x, predicted_y = self._predict_next_position()
            distance = np.sqrt((x - predicted_x)**2 + (y - predicted_y)**2)
            is_distance_outlier = distance > relaxed_max_distance
            is_space_outlier = not is_in_valid_space
            is_outlier = is_distance_outlier or is_space_outlier
            
            if is_outlier:
                if is_distance_outlier and not is_space_outlier:
                    if frames_since_init < 3:
                        print(f"Modo recuperación: Aceptando punto con suavizado - Original({x:.1f}, {y:.1f})")
                        filtered_x, filtered_y = x, y
                    else:
                        interpolation_factor = min(0.7, 30.0 / distance)
                        filtered_x = predicted_x + (x - predicted_x) * interpolation_factor
                        filtered_y = predicted_y + (y - predicted_y) * interpolation_factor
                        print(f"Outlier por distancia (interpolado {interpolation_factor:.2f}): Original({x:.1f}, {y:.1f}) -> "
                              f"Filtrado({filtered_x:.1f}, {filtered_y:.1f}), Distancia: {distance:.1f}")
                elif is_space_outlier and not is_distance_outlier:
                    filtered_x, filtered_y = self._ensure_in_valid_space(x, y)
                    print(f"Outlier espacial (clampeado): Original({x:.1f}, {y:.1f}) -> "
                          f"Filtrado({filtered_x:.1f}, {filtered_y:.1f})")
                else:
                    if self._is_in_valid_space(predicted_x, predicted_y):
                        filtered_x, filtered_y = predicted_x, predicted_y
                        print(f"Outlier mixto (predicción): Original({x:.1f}, {y:.1f}) -> "
                              f"Filtrado({filtered_x:.1f}, {filtered_y:.1f}), Distancia: {distance:.1f}")
                    else:
                        if len(self.filtered_history) > 0:
                            last_valid = self.filtered_history[-1]
                            filtered_x, filtered_y = last_valid[0], last_valid[1]
                            print(f"Outlier mixto (último válido): Original({x:.1f}, {y:.1f}) -> "
                                  f"Filtrado({filtered_x:.1f}, {filtered_y:.1f})")
                        else:
                            filtered_x = (self.valid_x_range[0] + self.valid_x_range[1]) / 2
                            filtered_y = (self.valid_y_range[0] + self.valid_y_range[1]) / 2
                            print(f"Outlier mixto (centro): Original({x:.1f}, {y:.1f}) -> "
                                  f"Filtrado({filtered_x:.1f}, {filtered_y:.1f})")
            else:
                filtered_x, filtered_y = x, y
                self.last_valid_coordinate = current_coord
            
            # Apply EMA to the filtered coordinates
            self.ema_x = filtered_x if self.ema_x is None else self.smoothing_factor * filtered_x + (1 - self.smoothing_factor) * self.ema_x
            self.ema_y = filtered_y if self.ema_y is None else self.smoothing_factor * filtered_y + (1 - self.smoothing_factor) * self.ema_y
            
            self.coordinate_history.append(current_coord)
            self.filtered_history.append((self.ema_x, self.ema_y))
            return self.ema_x, self.ema_y, is_outlier
    
    def report_tracking_lost(self):
        with self._lock:
            self.frames_without_data += 1
            if self.tracking_timeout > 0 and self.frames_without_data >= self.tracking_timeout:
                if self.is_tracking:
                    print(f"Tracking perdido por {self.tracking_timeout} frames - Reseteando filtro")
                    self._reset_tracking()
                    return True
            return False
    
    def _reset_tracking(self):
        self.coordinate_history.clear()
        self.filtered_history.clear()
        self.initialization_attempts = 0
        self.frames_without_data = 0
        self.is_tracking = False
        self.last_valid_coordinate = None
        self.ema_x = None
        self.ema_y = None
        print("Filtro completamente reseteado - Iniciando nueva fase de inicialización")
    
    def get_tracking_status(self):
        with self._lock:
            return {
                'is_tracking': self.is_tracking,
                'frames_without_data': self.frames_without_data,
                'history_size': len(self.filtered_history),
                'is_initialized': len(self.filtered_history) >= self.min_history,
                'last_valid_coordinate': self.last_valid_coordinate,
                'ema_position': (self.ema_x, self.ema_y) if self.ema_x is not None else None
            }
    
    def _is_in_valid_space(self, x, y):
        return (self.valid_x_range[0] <= x <= self.valid_x_range[1] and 
                self.valid_y_range[0] <= y <= self.valid_y_range[1])
    
    def _ensure_in_valid_space(self, x, y):
        clamped_x = max(self.valid_x_range[0], min(self.valid_x_range[1], x))
        clamped_y = max(self.valid_y_range[0], min(self.valid_y_range[1], y))
        if x != clamped_x or y != clamped_y:
            print(f"DEBUG: Clamping aplicado - Original({x:.1f}, {y:.1f}) -> Clamped({clamped_x:.1f}, {clamped_y:.1f})")
        return clamped_x, clamped_y
    
    def _predict_next_position(self):
        if len(self.filtered_history) < 2:
            return self.filtered_history[-1] if self.filtered_history else (0, 0)
        
        points = list(self.filtered_history)[-min(3, len(self.filtered_history)):]
        velocities = []
        weights = [1.0, 0.8, 0.6][:len(points)-1]  # Weight recent velocities more
        for i in range(1, len(points)):
            vx = points[i][0] - points[i-1][0]
            vy = points[i][1] - points[i-1][1]
            velocities.append((vx, vy))
        
        total_weight = sum(weights)
        avg_vx = sum(v[0] * w for v, w in zip(velocities, weights)) / total_weight
        avg_vy = sum(v[1] * w for v, w in zip(velocities, weights)) / total_weight
        
        last_point = self.filtered_history[-1]
        predicted_x = last_point[0] + avg_vx
        predicted_y = last_point[1] + avg_vy
        return predicted_x, predicted_y
    
    def get_smoothed_position(self):
        with self._lock:
            if len(self.filtered_history) == 0 or self.ema_x is None:
                return None, None
            return self.ema_x, self.ema_y
    
    def reset(self):
        with self._lock:
            self._reset_tracking()

def main():
    try:
        detector = DepthObjectDetector()
        detector.run()
    except Exception as e:
        print(f"Error inicializando el detector: {e}")
        print("Asegúrate de que:")
        print("1. El RealSense D435 esté conectado")
        print("2. Tengas instalados: pyrealsense2, opencv-python, numpy")
        print("3. Los drivers de RealSense estén actualizados")

if __name__ == "__main__":
    main()