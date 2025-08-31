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

class BallDetector:
    def __init__(self):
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
        
        # Definir marco de fútbol (coordenadas en píxeles - ajustar según tu configuración)
        self.goal_frame = {
            'left': 150,     # X izquierda del marco
            'right': 490,    # X derecha del marco  
            'top': 100,      # Y superior del marco
            'bottom': 350    # Y inferior del marco
        }

        #Definir color del balon
        self.ballLower = (0, 120, 70)    # verde bajo
        self.ballUpper = (10, 255, 255)
        
        # Configuración para la ventana de trayectoria del balón
        self.trajectory_window_size = (800, 600)
        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
        self.trajectory_points = []
        self.max_trajectory_points = 100  # Menos puntos para el balón
        self.last_coordinates = None
        
        # Rangos para mapear coordenadas del marco a la ventana de trayectoria
        self.x_range = (self.goal_frame['left'], self.goal_frame['right'])
        self.y_range = (self.goal_frame['top'], self.goal_frame['bottom'])
        
        # Configuración para detección de goles
        self.goal_history = deque(maxlen=30)  # Historia de posiciones recientes (1 segundo a 30fps)
        self.goal_threshold_depth = 2000.0  # mm - umbral en z para considerar "gol" (ajustar según la profundidad del marco)
        self.min_frames_for_goal = 10      # Mínimo de frames para detectar un gol
        self.frames_no_detection = 0       # Contador de frames sin detección
        self.max_frames_no_detection = 15  # Máximo frames sin detección antes de limpiar historia
        self.goal_count = 0
        self.goals_detected = []           # Lista para almacenar posiciones de goles
        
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
            
            if distance > 0:
                # Convertir a coordenadas 3D
                depth_point = rs.rs2_deproject_pixel_to_point(
                    self.depth_intrinsics, [x, y], distance
                )
                
                # Coordenadas en mm (sin transformación ya que la cámara está al frente)
                x_3d = depth_point[0] * 1000  # X horizontal
                y_3d = depth_point[1] * 1000  # Y vertical  
                z_3d = depth_point[2] * 1000  # Z profundidad

                print(f"Debug: Coordenadas obtenidas - X:{x_3d:.1f}, Y:{y_3d:.1f}, Z:{z_3d:.1f}")
                
                return x_3d, y_3d, z_3d
            else:
                print("Debug: Distancia inválida (0)")
                return None, None, None
        except Exception as e:
            print(f"Error obteniendo coordenadas 3D: {e}")
            return None, None, None
    
    def map_coordinates_to_canvas(self, x_2d, y_2d):
        """Mapea coordenadas 2D del marco a coordenadas de la ventana de trayectoria"""
        try:
            if x_2d is None or y_2d is None:
                return None, None
            
            # Mapear coordenadas del marco a la ventana de trayectoria
            canvas_x = int(np.interp(x_2d, self.x_range, [0, self.trajectory_window_size[0]]))
            canvas_y = int(np.interp(y_2d, self.y_range, [0, self.trajectory_window_size[1]]))
            
            # Asegurar que las coordenadas estén dentro de los límites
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
            
            # Agregar nuevo punto
            self.trajectory_points.append((canvas_x, canvas_y))
            
            # Mantener solo los últimos max_trajectory_points
            if len(self.trajectory_points) > self.max_trajectory_points:
                self.trajectory_points.pop(0)
        except Exception as e:
            print(f"Error actualizando trayectoria: {e}")
    
    def draw_trajectory(self):
        """Dibuja la trayectoria y los goles en el canvas"""
        try:
            # Limpiar canvas gradualmente
            self.trajectory_canvas = (self.trajectory_canvas.astype(np.float32) * 0.95).astype(np.uint8)
            
            # Dibujar grid de referencia
            self.draw_reference_grid()
            
            # Dibujar marco de fútbol en el canvas
            self.draw_goal_frame()
            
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
                            color = (0, color_intensity, 255)  # Rojo para el balón
                            thickness = max(2, int(4 * intensity))
                            cv2.line(self.trajectory_canvas, pt1, pt2, color, thickness)
                    
                    except Exception as e:
                        print(f"Error dibujando línea de trayectoria: {e}")
                        continue
            
            # Dibujar posición actual del balón
            if len(self.trajectory_points) > 0:
                try:
                    current_point = self.trajectory_points[-1]
                    if (isinstance(current_point, tuple) and len(current_point) == 2 and
                        all(isinstance(coord, (int, np.integer)) for coord in current_point)):
                        cv2.circle(self.trajectory_canvas, current_point, 12, (0, 255, 255), -1)  # Amarillo
                        cv2.circle(self.trajectory_canvas, current_point, 12, (255, 255, 255), 2)  # Borde blanco
                except Exception as e:
                    print(f"Error dibujando posición actual: {e}")
            
            # Dibujar puntos de gol
            for goal_point in self.goals_detected:
                try:
                    if (isinstance(goal_point, tuple) and len(goal_point) == 2 and
                        all(isinstance(coord, (int, np.integer)) for coord in goal_point)):
                        cv2.circle(self.trajectory_canvas, goal_point, 15, (0, 255, 0), -1)  # Verde para goles
                        cv2.circle(self.trajectory_canvas, goal_point, 15, (255, 255, 255), 3)  # Borde blanco
                except Exception as e:
                    print(f"Error dibujando punto de gol: {e}")
        
        except Exception as e:
            print(f"Error general en draw_trajectory: {e}")
            self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
    
    def draw_goal_frame(self):
        """Dibuja el marco de fútbol en el canvas de trayectoria"""
        try:
            # Convertir coordenadas del marco a coordenadas del canvas
            left_canvas, top_canvas = self.map_coordinates_to_canvas(self.goal_frame['left'], self.goal_frame['top'])
            right_canvas, bottom_canvas = self.map_coordinates_to_canvas(self.goal_frame['right'], self.goal_frame['bottom'])
            
            if all(coord is not None for coord in [left_canvas, top_canvas, right_canvas, bottom_canvas]):
                # Dibujar marco de fútbol
                cv2.rectangle(self.trajectory_canvas, (left_canvas, top_canvas), 
                            (right_canvas, bottom_canvas), (255, 255, 255), 3)
                
                # Etiqueta del marco
                cv2.putText(self.trajectory_canvas, "MARCO DE FUTBOL", (left_canvas, top_canvas - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
        except Exception as e:
            print(f"Error dibujando marco de fútbol: {e}")
    
    def draw_reference_grid(self):
        """Dibuja información de referencia en el canvas"""
        try:
            if self.trajectory_canvas is None or self.trajectory_canvas.size == 0:
                self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
                return
            
            # Título y información básica
            cv2.putText(self.trajectory_canvas, "Deteccion de Balon en Marco de Futbol", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(self.trajectory_canvas, f"Marco: X({self.x_range[0]}-{self.x_range[1]}) Y({self.y_range[0]}-{self.y_range[1]})", (10, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Mostrar contador de goles
            cv2.putText(self.trajectory_canvas, f"GOLES: {self.goal_count}", (10, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Mostrar FPS
            capture_fps = self.frame_capture.get_fps()
            cv2.putText(self.trajectory_canvas, f"Captura FPS: {capture_fps}", (10, 105),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(self.trajectory_canvas, f"Proc. FPS: {self.processing_fps}", (10, 125),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            
            # Mostrar coordenadas actuales
            if self.last_coordinates is not None:
                try:
                    x_3d, y_3d, z_3d = self.last_coordinates
                    if (all(isinstance(coord, (int, float, np.number)) for coord in [x_3d, y_3d, z_3d]) and 
                        all(not np.isnan(coord) for coord in [x_3d, y_3d, z_3d])):
                        coord_text = f"Balon: X={x_3d:.1f}mm Y={y_3d:.1f}mm Z={z_3d:.1f}mm"
                        cv2.putText(self.trajectory_canvas, coord_text, 
                                   (10, self.trajectory_window_size[1] - 15), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                except Exception as e:
                    print(f"Error mostrando coordenadas actuales: {e}")
                    
        except Exception as e:
            print(f"Error en draw_reference_grid: {e}")
    
    def draw_goal_detection_zone(self, image):
        """Dibuja el marco de fútbol en la imagen principal"""
        # Dibujar marco de fútbol
        cv2.rectangle(image, 
                     (self.goal_frame['left'], self.goal_frame['top']), 
                     (self.goal_frame['right'], self.goal_frame['bottom']), 
                     (0, 255, 0), 3)
        
        # Etiquetas
        cv2.putText(image, "MARCO DE FUTBOL", (self.goal_frame['left'], self.goal_frame['top'] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(image, f"GOLES: {self.goal_count}", (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    
    def is_in_goal_frame(self, x, y):
        """Verifica si las coordenadas están dentro del marco de fútbol"""
        return (self.goal_frame['left'] <= x <= self.goal_frame['right'] and
                self.goal_frame['top'] <= y <= self.goal_frame['bottom'])
    
    def detect_goal(self, x_2d, y_2d, z):
        """Detecta si el balón ha entrado en el marco (gol) basado en umbral de z"""
        if len(self.goal_history) < self.min_frames_for_goal:
            return False
        
        recent = list(self.goal_history)
        zs = [p[2] for p in recent]
        
        # Verificar si el balón ha cruzado el umbral de profundidad del gol
        if any(z_val > self.goal_threshold_depth for z_val in zs[-self.min_frames_for_goal:]):
            self.goal_history.clear()
            # Almacenar el punto del gol en coordenadas del canvas
            canvas_x, canvas_y = self.map_coordinates_to_canvas(recent[-1][0], recent[-1][1])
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
        """Procesa un frame con detección de balón"""
        try:
            if frame_data is None:
                return None
            
            color_frame = frame_data['color_frame']
            depth_frame = frame_data['depth_frame']
            color_image = frame_data['color_image'].copy()
            depth_image = frame_data['depth_image'].copy()

            self._update_processing_fps()

            # Dibujar marco de fútbol
            self.draw_goal_detection_zone(color_image)

            # Extraer región del marco de fútbol
            goal_region = color_image[self.goal_frame['top']:self.goal_frame['bottom'],
                                    self.goal_frame['left']:self.goal_frame['right']]

            had_detection = False

            if goal_region.size > 0:
                # ==============================
                # PIPELINE DE DETECCIÓN DE BALÓN
                # ==============================
                # 1. Preprocesado
                blurred = cv2.GaussianBlur(goal_region, (11, 11), 0)
                hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

                # 2. Umbrales de color (ajústalos a tu balón real)
                # ⚽ Si tu balón es verde usa este rango, si es rojo/blanco ajusta
                # verde alto

                mask = cv2.inRange(hsv, self.ballLower, self.ballUpper)
                mask = cv2.erode(mask, None, iterations=2)
                mask = cv2.dilate(mask, None, iterations=2)

                # 3. Contornos
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                center = None

                if contours:
                    # Contorno más grande
                    c = max(contours, key=cv2.contourArea)
                    ((x, y), radius) = cv2.minEnclosingCircle(c)
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
                    else:
                        center = None

                    if radius > 10 and center is not None:
                        # Ajustar coordenadas al frame completo
                        cx, cy = center
                        cx += self.goal_frame['left']
                        cy += self.goal_frame['top']

                        # Dibujar círculo y centro
                        cv2.circle(color_image, (int(cx), int(cy)), int(radius), (0, 255, 255), 2)
                        cv2.circle(color_image, (cx, cy), 5, (0, 0, 255), -1)

                        # Coordenadas 3D desde profundidad
                        x_3d, y_3d, z_3d = self.get_3d_coordinates(cx, cy, depth_frame)

                        if x_3d is not None and y_3d is not None and z_3d is not None:
                            had_detection = True
                            self.goal_history.append((cx, cy, z_3d))

                            # Dibujar texto
                            cv2.putText(color_image, f"Z: {z_3d:.1f}mm", (cx + 10, cy),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                            # Detectar gol
                            if self.is_in_goal_frame(cx, cy) and self.detect_goal(cx, cy, z_3d):
                                cv2.putText(color_image, "GOOOOOL!", (200, 200),
                                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4)
                                print(f"¡GOL #{self.goal_count} detectado! Pos: ({cx}, {cy}) Z: {z_3d:.1f}mm")

                            # Actualizar trayectoria
                            self.update_trajectory(cx, cy)
                            self.last_coordinates = (float(x_3d), float(y_3d), float(z_3d))

            # Gestión de pérdida de detección
            if had_detection:
                self.frames_no_detection = 0
            else:
                self.frames_no_detection += 1
                if self.frames_no_detection > self.max_frames_no_detection:
                    self.goal_history.clear()
                    self.frames_no_detection = 0

            if not hasattr(self, '_frame_count'):
                self._frame_count = 0
            self._frame_count += 1

            return color_image

        except Exception as e:
            print(f"Error en process_frame: {e}")
            return None


    def run(self):
        """Ejecuta el bucle principal de detección de balón"""
        print("Iniciando detección de balón en marco de fútbol...")
        print("CONFIGURACIÓN:")
        print(f"  - Marco de fútbol: X({self.goal_frame['left']}-{self.goal_frame['right']}) Y({self.goal_frame['top']}-{self.goal_frame['bottom']})")
        print(f"  - Umbral gol: {self.goal_threshold_depth}mm de profundidad")
        print("Controles:")
        print("  - Presiona 'q' para salir")
        print("  - Presiona 'c' para limpiar trayectoria y goles")
        print("  - Presiona 'r' para reiniciar detección")
        print("  - Presiona 'g' para ajustar parámetros del marco")
        
        window_name = 'Detección de Balón - Marco de Fútbol'
        trajectory_window_name = 'Trayectoria del Balón en Marco'
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(trajectory_window_name, cv2.WINDOW_AUTOSIZE)
        
        # Iniciar captura en hilo separado
        self.frame_capture.start()
        
        try:
            last_frame_time = time.time()
            frame_timeout_threshold = 0.5
            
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
                
                # Manejar entrada de teclado
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord('c'):
                    try:
                        self.trajectory_points.clear()
                        self.goals_detected.clear()
                        self.goal_count = 0
                        self.goal_history.clear()
                        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
                        self.last_coordinates = None
                        print("Trayectoria y goles limpiados")
                    except Exception as e:
                        print(f"Error limpiando datos: {e}")
                elif key == ord('r'):
                    try:
                        self.goal_history.clear()
                        print("Detección reiniciada")
                    except Exception as e:
                        print(f"Error reiniciando: {e}")
                elif key == ord('g'):
                    print("Ajuste de parámetros del marco:")
                    print(f"Marco actual: izq={self.goal_frame['left']}, der={self.goal_frame['right']}, arriba={self.goal_frame['top']}, abajo={self.goal_frame['bottom']}")
                    print("Puedes modificar estos valores en el código según tu configuración")
                        
                # Verificar si las ventanas siguen abiertas
                try:
                    main_window_visible = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1
                    trajectory_window_visible = cv2.getWindowProperty(trajectory_window_name, cv2.WND_PROP_VISIBLE) >= 1
                    if not main_window_visible or not trajectory_window_visible:
                        break
                except Exception as e:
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
            self.frame_capture.stop()
        except:
            pass
            
        try:
            self.pipeline.stop()
        except:
            pass
            
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("Cleanup completado")

def main():
    try:
        detector = BallDetector()
        detector.run()
    except Exception as e:
        print(f"Error inicializando el detector: {e}")
        print("Asegúrate de que:")
        print("1. El RealSense D435 esté conectado")
        print("2. Tengas instalados: pyrealsense2, opencv-python, numpy")
        print("3. Los drivers de RealSense estén actualizados")
        print("4. La cámara esté posicionada frente al marco de fútbol")

if __name__ == "__main__":
    main()