import pyrealsense2 as rs
import numpy as np
import cv2
import mediapipe as mp

class IndexFingerDetector:
    def __init__(self):
        # Configuración de MediaPipe para detección de manos
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Configuración de MediaPipe
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.6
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
        
    def get_3d_coordinates(self, x, y, depth_frame):
        """Convierte coordenadas 2D a 3D usando la información de profundidad"""
        try:
            # Verificar que las coordenadas están dentro de los límites
            if x < 0 or y < 0 or x >= depth_frame.get_width() or y >= depth_frame.get_height():
                return None, None, None
            
            # Obtener la distancia en el punto específico
            distance = depth_frame.get_distance(x, y)
            
            if distance > 0 and distance < 10.0:  # Limitar a 10 metros máximo
                # Convertir a coordenadas 3D
                depth_point = rs.rs2_deproject_pixel_to_point(
                    self.depth_intrinsics, [x, y], distance
                )
                
                # Coordenadas originales en mm
                original_x = depth_point[0] * 1000
                original_y = depth_point[1] * 1000
                original_z = depth_point[2] * 1000
                
                # TRANSFORMACIONES:
                # 1. X se convierte en Y
                # 2. Transformar rango de -400 a 400 mm a 0 a 800 mm
                # 3. Z se convierte en X
                # 4. INVERTIR valores de X y Y transformados
                
                # Transformar X original (ahora será Y) de [-400, 400] a [0, 800]
                transformed_y = self.transform_coordinate_range(original_x, -400, 400, 0, 800)
                
                # Z original se convierte en X (sin transformación de rango)
                transformed_x = original_z
                
                # Y original se mantiene como Z (sin transformación de rango)
                transformed_z = original_y
                
                # INVERTIR los valores de X y Y transformados
                transformed_x = 1200- transformed_x  # Invertir X
                transformed_y = 800 - transformed_y  # Invertir Y (800 es el máximo del rango transformado)
                
                return transformed_x, transformed_y, transformed_z
            else:
                return None, None, None
        except Exception as e:
            print(f"Error obteniendo coordenadas 3D: {e}")
            return None, None, None
    
    def transform_coordinate_range(self, value, old_min, old_max, new_min, new_max):
        """Transforma un valor de un rango a otro"""
        # Limitar el valor al rango original
        value = max(old_min, min(old_max, value))
        
        # Aplicar transformación lineal
        old_range = old_max - old_min
        new_range = new_max - new_min
        transformed_value = (((value - old_min) * new_range) / old_range) + new_min
        
        return transformed_value
    
    def draw_detection_zone(self, image):
        """Dibuja la línea divisoria y la zona de detección"""
        h, w, _ = image.shape
        middle_y = h // 2
        
        # Dibujar línea divisoria en rojo
        cv2.line(image, (0, middle_y), (w, middle_y), (0, 0, 255), 3)
        
        # Agregar texto indicando las zonas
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
            # Verificar que tenemos todos los landmarks necesarios
            if len(hand_landmarks.landmark) < 21:
                return
            
            # Obtener coordenadas 2D del dedo índice
            index_tip = hand_landmarks.landmark[8]   # Punta del índice
            index_pip = hand_landmarks.landmark[6]   # Articulación media del índice
            index_mcp = hand_landmarks.landmark[5]   # Base del índice
            
            h, w, _ = image.shape
            tip_x = int(index_tip.x * w)
            tip_y = int(index_tip.y * h)
            pip_x = int(index_pip.x * w)
            pip_y = int(index_pip.y * h)
            mcp_x = int(index_mcp.x * w)
            mcp_y = int(index_mcp.y * h)
            
            # Verificar que las coordenadas están dentro de los límites
            if (0 <= tip_x < w and 0 <= tip_y < h and 
                0 <= pip_x < w and 0 <= pip_y < h and 
                0 <= mcp_x < w and 0 <= mcp_y < h):
                
                # NUEVA VERIFICACIÓN: Solo dibujar si está en la zona de detección
                if not self.is_in_detection_zone(tip_y, h):
                    return  # No dibujar si está en la mitad superior
                
                # Dibujar círculo grande en la punta del índice
                cv2.circle(image, (tip_x, tip_y), 20, (255, 0, 0), -1)  # Círculo azul relleno
                cv2.circle(image, (tip_x, tip_y), 20, (255, 255, 255), 3)  # Borde blanco
                
                # Dibujar círculos en las articulaciones
                cv2.circle(image, (pip_x, pip_y), 8, (255, 0, 0), -1)
                cv2.circle(image, (mcp_x, mcp_y), 8, (255, 0, 0), -1)
                
                # Dibujar línea del dedo índice completo (más gruesa)
                cv2.line(image, (mcp_x, mcp_y), (pip_x, pip_y), (255, 0, 0), 8)
                cv2.line(image, (pip_x, pip_y), (tip_x, tip_y), (255, 0, 0), 8)
                
                # Mostrar coordenadas 3D transformadas con fondo para mejor legibilidad
                if x_3d is not None and y_3d is not None and z_3d is not None:
                    coord_text = f"X: {x_3d:.1f}mm Y: {y_3d:.1f}mm Z: {z_3d:.1f}mm"
                    # Ajustar posición del texto para que no salga de la imagen
                    text_x = max(10, min(tip_x - 150, w - 450))
                    text_y = max(40, tip_y - 40)
                    
                    # Fondo semi-transparente para el texto
                    text_size = cv2.getTextSize(coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                    cv2.rectangle(image, (text_x-5, text_y-30), (text_x+text_size[0]+5, text_y+5), (0, 0, 0), -1)
                    
                    cv2.putText(image, coord_text, (text_x, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(image, coord_text, (text_x, text_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 1)
                
                # Etiqueta "INDICE" con fondo
                label_x = max(10, min(tip_x - 50, w - 150))
                label_y = min(tip_y + 60, h - 15)
                
                # Fondo para la etiqueta
                label_size = cv2.getTextSize("INDICE", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                cv2.rectangle(image, (label_x-5, label_y-25), (label_x+label_size[0]+5, label_y+5), (0, 0, 0), -1)
                
                cv2.putText(image, "INDICE", (label_x, label_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(image, "INDICE", (label_x, label_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 1)
        except Exception as e:
            print(f"Error dibujando información del dedo índice: {e}")
    
    def process_frame(self):
        """Procesa un frame y detecta el pulgar"""
        try:
            # Verificar si hay frames disponibles
            if not self.pipeline:
                return None
                
            # Capturar frames con timeout
            frames = self.pipeline.wait_for_frames(timeout_ms=1000)
            aligned_frames = self.align.process(frames)
            
            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()
            
            if not color_frame or not depth_frame:
                return None
            
            # Convertir a arrays numpy
            color_image = np.asanyarray(color_frame.get_data())
            
            # Verificar que la imagen no esté vacía
            if color_image.size == 0:
                return None
            
            # Dibujar la zona de detección PRIMERO
            self.draw_detection_zone(color_image)
            
            # Convertir BGR a RGB para MediaPipe
            rgb_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            
            # Procesar con MediaPipe
            results = self.hands.process(rgb_image)
            
            # Dibujar detecciones
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    try:
                        # Verificar que tenemos todos los landmarks
                        if len(hand_landmarks.landmark) < 21:
                            continue
                        
                        # Obtener coordenadas 2D de la punta del dedo índice (landmark 8)
                        index_tip = hand_landmarks.landmark[8]
                        h, w, _ = color_image.shape
                        tip_x = int(index_tip.x * w)
                        tip_y = int(index_tip.y * h)
                        
                        # Verificar que las coordenadas están dentro de los límites
                        if 0 <= tip_x < w and 0 <= tip_y < h:
                            # NUEVA VERIFICACIÓN: Solo procesar si está en la zona de detección
                            if not self.is_in_detection_zone(tip_y, h):
                                continue  # Saltar esta mano si no está en la zona
                            
                            # Obtener coordenadas 3D
                            x_3d, y_3d, z_3d = self.get_3d_coordinates(tip_x, tip_y, depth_frame)
                            
                            # Dibujar información del dedo índice
                            self.draw_index_finger_info(color_image, hand_landmarks, x_3d, y_3d, z_3d)
                            
                            # Imprimir coordenadas transformadas en consola (menos frecuente)
                            if x_3d is not None and hasattr(self, '_frame_count'):
                                if self._frame_count % 30 == 0:  # Cada 30 frames
                                    print(f"Índice detectado en zona activa - X: {x_3d:.1f}mm, Y: {y_3d:.1f}mm, Z: {z_3d:.1f}mm (Transformadas)")
                    
                    except (IndexError, AttributeError) as e:
                        print(f"Error procesando landmarks de la mano: {e}")
                        continue
            
            # Contador de frames
            if not hasattr(self, '_frame_count'):
                self._frame_count = 0
            self._frame_count += 1
            
            return color_image
            
        except RuntimeError as e:
            if "timeout" in str(e).lower():
                print("Timeout esperando frame de la cámara")
                return None
            else:
                print(f"Error RuntimeError: {e}")
                return None
        except Exception as e:
            print(f"Error procesando frame: {e}")
            return None
    
    def run(self):
        """Ejecuta el bucle principal de detección"""
        print("Iniciando detección de dedo índice...")
        print("Solo se detectará en la mitad inferior de la imagen")
        print("Coordenadas transformadas:")
        print("  - X original → Y transformada (rango -400 a 400mm → 0 a 800mm) INVERTIDA")
        print("  - Z original → X transformada (1200mm = 0, aumenta al acercarse a 0)")
        print("  - Y original → Z transformada")
        print("Presiona 'q' para salir")
        
        # Crear ventana una sola vez
        window_name = 'Detección de Dedo Índice - RealSense D435 (Zona Limitada)'
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        
        try:
            while True:
                # Procesar frame
                image = self.process_frame()
                
                if image is not None:
                    # Mostrar imagen en la ventana existente
                    cv2.imshow(window_name, image)
                else:
                    print("No se pudo obtener frame de la cámara")
                    break
                
                # Verificar tecla presionada
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' o ESC
                    break
                elif cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    # La ventana fue cerrada
                    break
                    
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
        # Esperar un poco para asegurar que las ventanas se cierren
        cv2.waitKey(1)

# Función principal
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