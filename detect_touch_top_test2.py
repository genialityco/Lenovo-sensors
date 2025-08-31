import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp
from collections import deque

class IndexFingerDetector:
    def __init__(self):
        # Configuración de MediaPipe para detección de manos
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.outlier_filter = OutlierFilter(
            history_size=10,      
            max_distance=50.0,   # Ajusta según tu caso
            min_history=3        
        )
        # Configuración de MediaPipe
        self.hands = self.mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.1,    # Reducir para detectar más
        min_tracking_confidence=0.1,     # Reducir para seguir mejor
        model_complexity=1  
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
        
        # Configuración para la ventana de trayectoria
        self.trajectory_window_size = (800, 600)
        self.trajectory_canvas = np.zeros((self.trajectory_window_size[1], self.trajectory_window_size[0], 3), dtype=np.uint8)
        self.trajectory_points = []
        self.max_trajectory_points = 500  # Máximo número de puntos en la trayectoria
        self.last_coordinates = None  # Inicializar coordenadas anteriores
        
        # Rangos para mapear coordenadas 3D a la ventana de trayectoria (INTERCAMBIADOS)
        self.x_range = (100, 660)      # mm (ahora para Y transformada, era y_range)
        self.y_range = (340, 850)      # mm (ahora para X transformada, era x_range)
        
        # Configuración para detección de clicks
        self.click_history = deque(maxlen=10)  # Historia de posiciones recientes (aprox. 0.33s a 30fps)
        self.click_threshold_xy = 40.0  # mm, desplazamiento máximo en X o Y
        self.click_threshold_z = 100.0  # mm, incremento mínimo en Z
        self.min_frames_for_click = 5   # Mínimo de frames para detectar un click
        self.frames_no_detection = 0    # Contador de frames sin detección
        self.max_frames_no_detection = 5  # Máximo frames sin detección antes de limpiar historia
        self.click_points = []           # Lista para almacenar posiciones de clicks
        self.click_count = 0     
        
        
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
                #transformed_z = abs(original_y - transformed_y+original_x)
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
            cv2.putText(self.trajectory_canvas, "Trayectoria Y-X del Dedo Indice (Intercambiada)", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(self.trajectory_canvas, f"Eje horizontal (Y): {self.x_range[0]} - {self.x_range[1]}mm", (10, 55), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            cv2.putText(self.trajectory_canvas, f"Eje vertical (X): {self.y_range[0]} - {self.y_range[1]}mm", (10, 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            # Mostrar contador de clicks
            cv2.putText(self.trajectory_canvas, f"Clicks totales: {self.click_count}", (10, 95),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            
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
        """Verifica si la punta del dedo está en la zona de detección (mitad inferior)"""
        middle_y = image_height // 2
        return tip_y > middle_y
    
    def draw_index_finger_info(self, image, hand_landmarks, x_3d, y_3d, z_3d):
        """Dibuja únicamente la información del dedo índice en la imagen"""
        try:
            if len(hand_landmarks.landmark) < 21:
                return
            
            index_tip = hand_landmarks.landmark[8]
            index_pip = hand_landmarks.landmark[6]
            index_mcp = hand_landmarks.landmark[5]
            
            h, w, _ = image.shape
            tip_x = int(index_tip.x * w)
            tip_y = int(index_tip.y * h)
            pip_x = int(index_pip.x * w)
            pip_y = int(index_pip.y * h)
            mcp_x = int(index_mcp.x * w)
            mcp_y = int(index_mcp.y * h)
            
            if (0 <= tip_x < w and 0 <= tip_y < h and 
                0 <= pip_x < w and 0 <= pip_y < h and 
                0 <= mcp_x < w and 0 <= mcp_y < h):
                
                if not self.is_in_detection_zone(tip_y, h):
                    return
                
                cv2.circle(image, (tip_x, tip_y), 20, (255, 0, 0), -1)
                cv2.circle(image, (tip_x, tip_y), 20, (255, 255, 255), 3)
                cv2.circle(image, (pip_x, pip_y), 8, (255, 0, 0), -1)
                cv2.circle(image, (mcp_x, mcp_y), 8, (255, 0, 0), -1)
                cv2.line(image, (mcp_x, mcp_y), (pip_x, pip_y), (255, 0, 0), 8)
                cv2.line(image, (pip_x, pip_y), (tip_x, tip_y), (255, 0, 0), 8)
                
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
                label_size = cv2.getTextSize("INDICE", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                cv2.rectangle(image, (label_x-5, label_y-25), (label_x+label_size[0]+5, label_y+5), (0, 0, 0), -1)
                cv2.putText(image, "INDICE", (label_x, label_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(image, "INDICE", (label_x, label_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 1)
        except Exception as e:
            print(f"Error dibujando información del dedo índice: {e}")
    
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

    def process_frame(self):
        """Procesa un frame con detección robusta usando múltiples puntos de referencia"""
        try:
            if not self.pipeline:
                return None
                
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            aligned_frames = self.align.process(frames)
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            
            if not color_frame or not depth_frame:
                return None
            
            color_image = np.asanyarray(color_frame.get_data())
            if color_image.size == 0:
                return None
            
            self.draw_detection_zone(color_image)
            rgb_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_image)
            
            had_detection = False
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    try:
                        if len(hand_landmarks.landmark) < 21:
                            continue
                        
                        h, w, _ = color_image.shape
                        
                        # Obtener múltiples candidatos para el índice
                        candidates = self._get_index_candidates(hand_landmarks, w, h, color_image)
                        
                        # Seleccionar el mejor candidato
                        best_position = self._select_best_candidate(candidates, hand_landmarks, w, h)
                        
                        if best_position:
                            tip_x, tip_y = best_position
                            
                            if 0 <= tip_x < w and 0 <= tip_y < h:
                                if not self.is_in_detection_zone(tip_y, h):
                                    continue
                                
                                x_3d, y_3d, z_3d = self.get_filtered_3d_coordinates(tip_x, tip_y, depth_frame)
                                
                                if x_3d is not None and y_3d is not None and z_3d is not None:
                                    had_detection = True
                                    self.click_history.append((x_3d, y_3d, z_3d))
                                    
                                    if self.detect_click(x_3d, y_3d):
                                        cv2.putText(color_image, "CLICK DETECTADO!", (50, 50), 
                                                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                                        print(f"Click detectado #{self.click_count} en ({x_3d:.1f}, {y_3d:.1f})")
                                    
                                    try:
                                        if (x_3d is not None and y_3d is not None and 
                                            isinstance(x_3d, (int, float, np.number)) and 
                                            isinstance(y_3d, (int, float, np.number)) and
                                            not np.isnan(x_3d) and not np.isnan(y_3d)):
                                            self.update_trajectory(x_3d, y_3d)
                                            self.last_coordinates = (float(x_3d), float(y_3d))
                                    except Exception as e:
                                        print(f"Error actualizando trayectoria: {e}")
                                    
                                    self.draw_index_finger_info(color_image, hand_landmarks, x_3d, y_3d, z_3d)
                                    
                                    if hasattr(self, '_frame_count') and self._frame_count % 30 == 0:
                                        print(f"Índice detectado - X: {x_3d:.1f}mm, Y: {y_3d:.1f}mm, Z: {z_3d:.1f}mm")
                    
                    except Exception as e:
                        print(f"Error procesando landmarks: {e}")
                        continue
            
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

    def _get_index_candidates(self, hand_landmarks, w, h, color_image):
        """Obtiene múltiples candidatos para la posición del índice"""
        candidates = []
        
        # Candidato 1: Landmark directo del índice
        try:
            index_tip = hand_landmarks.landmark[8]
            tip_x = int(index_tip.x * w)
            tip_y = int(index_tip.y * h)
            confidence = getattr(index_tip, 'visibility', 0.8)
            candidates.append(('direct', (tip_x, tip_y), confidence))
        except:
            pass
        
        # Candidato 2: Promedio ponderado de articulaciones del índice
        try:
            index_joints = [5, 6, 7, 8]  # MCP, PIP, DIP, TIP
            if all(i < len(hand_landmarks.landmark) for i in index_joints):
                # Pesos: más peso a las articulaciones más cercanas a la punta
                weights = [0.1, 0.2, 0.3, 0.4]
                
                avg_x = sum(hand_landmarks.landmark[i].x * weights[j] for j, i in enumerate(index_joints))
                avg_y = sum(hand_landmarks.landmark[i].y * weights[j] for j, i in enumerate(index_joints))
                
                tip_x = int(avg_x * w)
                tip_y = int(avg_y * h)
                candidates.append(('weighted_avg', (tip_x, tip_y), 0.7))
        except:
            pass
        
        # Candidato 3: Extrapolación lineal desde MCP
        try:
            mcp = hand_landmarks.landmark[5]
            pip = hand_landmarks.landmark[6]
            
            mcp_x, mcp_y = int(mcp.x * w), int(mcp.y * h)
            pip_x, pip_y = int(pip.x * w), int(pip.y * h)
            
            # Vector de MCP a PIP
            dx, dy = pip_x - mcp_x, pip_y - mcp_y
            length = np.sqrt(dx**2 + dy**2)
            
            if length > 0:
                # Extrapolar 1.5 veces la distancia MCP-PIP para llegar a la punta
                factor = 2.5
                tip_x = int(mcp_x + dx * factor)
                tip_y = int(mcp_y + dy * factor)
                candidates.append(('extrapolation', (tip_x, tip_y), 0.6))
        except:
            pass
        
        # Candidato 4: Basado en la posición relativa a otros dedos
        try:
            middle_tip = hand_landmarks.landmark[12]  # Punta del medio
            thumb_tip = hand_landmarks.landmark[4]    # Punta del pulgar
            
            middle_x, middle_y = int(middle_tip.x * w), int(middle_tip.y * h)
            thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
            
            # El índice suele estar entre el pulgar y el medio, pero más cerca del medio
            tip_x = int(middle_x * 0.7 + thumb_x * 0.3)
            tip_y = int(middle_y * 0.7 + thumb_y * 0.3)
            candidates.append(('relative', (tip_x, tip_y), 0.5))
        except:
            pass
        
        # Candidato 5: Buscar el punto más alto (más cerca del borde superior)
        try:
            finger_landmarks = [4, 8, 12, 16, 20]  # Puntas de todos los dedos
            highest_point = None
            min_y = float('inf')
            
            for landmark_idx in finger_landmarks:
                if landmark_idx < len(hand_landmarks.landmark):
                    landmark = hand_landmarks.landmark[landmark_idx]
                    y = int(landmark.y * h)
                    if y < min_y:
                        min_y = y
                        highest_point = (int(landmark.x * w), y)
            
            if highest_point:
                candidates.append(('highest', highest_point, 0.4))
        except:
            pass
        
        return candidates

    def _select_best_candidate(self, candidates, hand_landmarks, w, h):
        """Selecciona el mejor candidato basado en múltiples criterios"""
        if not candidates:
            return None
        
        scored_candidates = []
        
        for method, position, base_confidence in candidates:
            try:
                # Calcular puntuación basada en múltiples factores
                score = base_confidence
                
                # Factor 1: Distancia razonable desde la muñeca
                wrist = hand_landmarks.landmark[0]
                wrist_x, wrist_y = int(wrist.x * w), int(wrist.y * h)
                distance = np.sqrt((position[0] - wrist_x)**2 + (position[1] - wrist_y)**2)
                
                # Distancia ideal entre 80-200 píxeles
                if 80 <= distance <= 200:
                    score += 0.2
                elif distance > 200:
                    score -= 0.3
                
                # Factor 2: Posición relativa al MCP del índice
                try:
                    index_mcp = hand_landmarks.landmark[5]
                    mcp_x, mcp_y = int(index_mcp.x * w), int(index_mcp.y * h)
                    
                    # La punta debe estar más lejos de la muñeca que el MCP
                    mcp_distance = np.sqrt((mcp_x - wrist_x)**2 + (mcp_y - wrist_y)**2)
                    tip_distance = np.sqrt((position[0] - wrist_x)**2 + (position[1] - wrist_y)**2)
                    
                    if tip_distance > mcp_distance:
                        score += 0.15
                    else:
                        score -= 0.2
                except:
                    pass
                
                # Factor 3: Consistencia con detección anterior
                if hasattr(self, 'last_coordinates') and self.last_coordinates:
                    last_x, last_y = self.last_coordinates
                    # Convertir coordenadas 3D a 2D aproximadas para comparar
                    consistency_distance = np.sqrt((position[0] - w/2)**2 + (position[1] - h/2)**2)
                    if consistency_distance < 50:  # Cerca de la posición anterior
                        score += 0.1
                
                # Factor 4: Evitar posiciones en los bordes
                margin = 20
                if (margin < position[0] < w - margin and 
                    margin < position[1] < h - margin):
                    score += 0.1
                else:
                    score -= 0.2
                
                scored_candidates.append((score, method, position))
                
            except Exception as e:
                print(f"Error evaluando candidato {method}: {e}")
                continue
        
        if scored_candidates:
            # Ordenar por puntuación y tomar el mejor
            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            best_score, best_method, best_position = scored_candidates[0]
            
            # Solo aceptar si la puntuación es razonablemente buena
            if best_score > 0.3:
                return best_position
        
        return None

    
    def run(self):
        """Ejecuta el bucle principal de detección"""
        print("Iniciando detección de dedo índice...")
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
        
        window_name = 'Detección de Dedo Índice - RealSense D435 (Zona Limitada)'
        trajectory_window_name = 'Trayectoria Y-X del Dedo Índice (Intercambiada)'
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(trajectory_window_name, cv2.WINDOW_AUTOSIZE)
        
        try:
            while True:
                image = self.process_frame()
                
                if image is not None:
                    cv2.imshow(window_name, image)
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
                        continue
                else:
                    try:
                        self.draw_trajectory()
                        if (self.trajectory_canvas is not None and self.trajectory_canvas.size > 0):
                            cv2.imshow(trajectory_window_name, self.trajectory_canvas)
                    except Exception as e:
                        print(f"Error en trayectoria sin imagen principal: {e}")
                    print("No se pudo obtener frame de la cámara")
                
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
        print("Cerrando cámara y ventanas...")
        try:
            self.pipeline.stop()
        except:
            pass
        cv2.destroyAllWindows()
        cv2.waitKey(1)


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
        
    def add_coordinate(self, x, y):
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
        if len(self.filtered_history) == 0 or self.ema_x is None:
            return None, None
        return self.ema_x, self.ema_y
    
    def reset(self):
        self._reset_tracking()

def main():
    try:
        detector = IndexFingerDetector()
        detector.run()
    except Exception as e:
        print(f"Error inicializando el detector: {e}")
        print("Asegúrate de que:")
        print("1. El RealSense D435 esté conectado")
        print("2. Tengas instalados: pyrealsense2, opencv-python, mediapipe")
        print("3. Los drivers de RealSense estén actualizados")

if __name__ == "__main__":
    main()