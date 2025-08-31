import socket
import json
import tkinter as tk
import numpy as np
import time

from constans import PORT_TOUCH

# Para RealSense
try:
    import pyrealsense2 as rs
except ImportError:
    print("pyrealsense2 no está instalado. Instálalo con 'pip install pyrealsense2'.")
    exit(1)

# Para simulación y procesamiento de imagen
try:
    import cv2
except ImportError:
    print("OpenCV no está instalado. Instálalo con 'pip install opencv-python'.")
    exit(1)

# Configuración UDP
UDP_IP = "127.0.0.1"
UDP_PORT = PORT_TOUCH
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Obtener resolución de pantalla real
root = tk.Tk()
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
root.destroy()
screen_res = (screen_width, screen_height)

class FingerTipDetectionSystem:
    def __init__(self):
        self.pipeline = None
        self.config = None
        self.align = None
        self.intrinsics = None
        self.frame_res = (848, 480)  # Resolución RealSense 16:9 soportada
        self.mock_mode = False
        self.running = False
        
        # Variables para detección de punta de dedo
        self.finger_tip_detector = FingerTipDetector()
        
    def setup_camera(self, width=None, height=None, fps=30):
        """Configura la cámara RealSense con detección de resoluciones soportadas"""
        # Resoluciones 16:9 para probar en orden de preferencia
        resolutions_16_9 = [
            (848, 480),   # Más común en RealSense
            (640, 360),   # Más básica 16:9
            (424, 240),   # Compacta 16:9
            (1280, 720),  # HD si está soportada
        ]
        
        # Si no se especifica resolución, usar detección automática
        if width is None or height is None:
            for test_width, test_height in resolutions_16_9:
                if self._test_resolution(test_width, test_height, fps):
                    width, height = test_width, test_height
                    break
            else:
                print("⚠ Ninguna resolución 16:9 soportada, usando 640x480 (4:3)")
                width, height = 640, 480

        try:
            # Inicializar pipeline y configuración
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            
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
            
            # Determinar si es 16:9
            aspect_ratio = width / height
            is_16_9 = abs(aspect_ratio - 16/9) < 0.1
            ratio_text = "16:9" if is_16_9 else f"{width/height:.2f}:1"
            
            print(f"✓ Cámara RealSense conectada: {width}x{height} @ {fps}fps ({ratio_text})")
            self.frame_res = (width, height)
            self.mock_mode = False
            return True
            
        except Exception as e:
            print(f"✗ Error configurando cámara RealSense: {e}")
            print("Activando modo simulado...")
            self.mock_mode = True
            self.frame_res = (848, 480)  # Simulación en 16:9
            return True
    
    def _test_resolution(self, width, height, fps):
        """Prueba si una resolución específica está soportada"""
        try:
            test_pipeline = rs.pipeline()
            test_config = rs.config()
            test_config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            test_config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            
            # Probar inicialización
            test_profile = test_pipeline.start(test_config)
            test_pipeline.stop()
            print(f"  ✓ Resolución {width}x{height} soportada")
            return True
        except Exception:
            print(f"  ✗ Resolución {width}x{height} no soportada")
            return False
        
    def cleanup(self):
        """Limpia recursos"""
        self.running = False
        if self.pipeline and not self.mock_mode:
            try:
                self.pipeline.stop()
                print("Pipeline detenido correctamente")
            except Exception as e:
                print(f"Error deteniendo pipeline: {e}")
        cv2.destroyAllWindows()
    
    def run_simulation_mode(self):
        """Ejecuta el modo simulado con detección de punta de dedo"""
        print("=== MODO SIMULADO - DETECCIÓN DE PUNTA DE DEDO ===")
        print(f"Enviando datos a {UDP_IP}:{UDP_PORT}")
        print("Haz clic en la ventana para simular toques")
        print("Presiona 'q' para salir")
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                data = {
                    'x': x,
                    'y': y,
                    'resolution': self.frame_res,
                    'screen_resolution': screen_res,
                    'type': 'simulated_fingertip',
                    'detection_method': 'mouse_click'
                }
                message = json.dumps(data)
                sock.sendto(message.encode(), (UDP_IP, UDP_PORT))
                print(f"Punta de dedo simulada: x={x}, y={y}")

        cv2.namedWindow('Finger Tip Simulation', cv2.WINDOW_RESIZABLE)
        cv2.setMouseCallback('Finger Tip Simulation', mouse_callback)

        while self.running:
            # Crear imagen de simulación
            img = np.zeros((self.frame_res[1], self.frame_res[0], 3), np.uint8)
            
            # Texto informativo
            cv2.putText(img, "SIMULACION - DETECCION PUNTA DE DEDO", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(img, "Haz clic para simular punta de dedo", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(img, f"UDP: {UDP_IP}:{UDP_PORT}", (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            cv2.putText(img, f"Resolucion: {self.frame_res[0]}x{self.frame_res[1]} (16:9)", (10, 140), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.putText(img, "Presiona 'q' para salir", (10, self.frame_res[1] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Indicador visual con forma de dedo
            pulse = int((np.sin(time.time() * 4) + 1) * 127)
            center = (self.frame_res[0] - 60, 60)
            cv2.circle(img, center, 20, (0, pulse, 0), -1)
            cv2.circle(img, (center[0], center[1]-15), 8, (0, pulse//2, 0), -1)  # Punta
            cv2.putText(img, 'FINGER', (self.frame_res[0] - 90, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            
            cv2.imshow('Finger Tip Simulation', img)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    def run_real_mode(self):
        """Ejecuta el modo real con detección de punta de dedo"""
        print("=== MODO REAL - DETECCIÓN DE PUNTA DE DEDO ===")
        print(f"Enviando datos a {UDP_IP}:{UDP_PORT}")
        print("Acerca tu dedo para detectar la punta")
        print("Presiona Ctrl+C para salir")
        
        # Variables para filtrado y detección
        last_touch_time = 0
        touch_cooldown = 0.4  # 400ms entre toques
        frame_count = 0
        baseline_depth = None
        
        # Umbrales para detección de dedo
        touch_threshold_mm = 120   # Debe estar 120mm más cerca que línea base
        min_touch_depth = 150      # Mínimo 15cm de la cámara
        max_touch_depth = 800      # Máximo 80cm de la cámara
        
        # Variables específicas para punta de dedo
        finger_area_min = 10       # Área mínima del dedo en píxeles
        finger_area_max = 200      # Área máxima del dedo en píxeles
        stability_frames = 2       # Menos frames para respuesta más rápida
        current_stability = 0
        
        try:
            # Calibración inicial
            print("Calibrando sistema para detección de dedos...")
            baseline_depths = []
            
            print("Mantén las manos fuera del campo de visión (3 segundos)...")
            for i in range(90):  # 3 segundos a 30fps
                frames = self.pipeline.wait_for_frames()
                aligned_frames = self.align.process(frames)
                depth_frame = aligned_frames.get_depth_frame()
                
                if depth_frame and i > 30:  # Empezar después de 1 segundo
                    depth_image = np.asanyarray(depth_frame.get_data())
                    h, w = depth_image.shape
                    margin_h = h // 6
                    margin_w = w // 8
                    center_region = depth_image[margin_h:h-margin_h, margin_w:w-margin_w]
                    
                    valid_depths = center_region[(center_region > min_touch_depth) & 
                                               (center_region < max_touch_depth)]
                    
                    if len(valid_depths) > 300:
                        baseline_depths.append(np.percentile(valid_depths, 5))
                        
                print(f"Calibración: {i+1}/90", end='\r')
            
            if len(baseline_depths) > 15:
                baseline_depth = int(np.mean(baseline_depths))
                baseline_std = int(np.std(baseline_depths))
                baseline_depth = baseline_depth - baseline_std
                
                print(f"\n✓ Línea base para dedos: {baseline_depth}mm")
                print(f"  Umbral de detección: {baseline_depth - touch_threshold_mm}mm")
            else:
                print("\n⚠ Usando detección básica de dedos")
                baseline_depth = None
            
            print("\n👆 Acerca tu dedo para detectar la punta")
            
            while self.running:
                frames = self.pipeline.wait_for_frames()
                aligned_frames = self.align.process(frames)
                
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()
                
                if not depth_frame or not color_frame:
                    continue
                
                depth_image = np.asanyarray(depth_frame.get_data())
                color_image = np.asanyarray(color_frame.get_data())
                
                # Detectar punta de dedo
                finger_tip = self.finger_tip_detector.detect_finger_tip(
                    depth_image, color_image, baseline_depth, 
                    touch_threshold_mm, min_touch_depth, max_touch_depth,
                    finger_area_min, finger_area_max
                )
                
                if finger_tip is not None:
                    current_stability += 1
                    if current_stability >= stability_frames:
                        current_time = time.time()
                        
                        if current_time - last_touch_time > touch_cooldown:
                            x, y, depth, confidence = finger_tip
                            
                            # Convertir a coordenadas 3D
                            depth_in_meters = depth / 1000.0
                            point_3d = rs.rs2_deproject_pixel_to_point(
                                self.intrinsics, [x, y], depth_in_meters
                            )
                            
                            data = {
                                'x': int(x),
                                'y': int(y),
                                'resolution': self.frame_res,
                                'screen_resolution': screen_res,
                                'type': 'fingertip',
                                'depth': int(depth),
                                'world_coords': {
                                    'x': float(point_3d[0]),
                                    'y': float(point_3d[1]),
                                    'z': float(point_3d[2])
                                },
                                'confidence': float(confidence),
                                'detection_method': 'fingertip_analysis'
                            }
                            message = json.dumps(data)
                            sock.sendto(message.encode(), (UDP_IP, UDP_PORT))
                            print(f"👆 PUNTA DE DEDO: x={x}, y={y}, prof={depth}mm, conf={confidence:.2f}")
                            
                            last_touch_time = current_time
                            current_stability = 0
                else:
                    current_stability = max(0, current_stability - 1)
                
                # Visualización
                frame_count += 1
                if frame_count % 2 == 0:
                    display_image = color_image.copy()
                    
                    # Información del sistema
                    cv2.putText(display_image, "DETECCION PUNTA DE DEDO - MODO REAL", (10, 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                    
                    # Mostrar información de detección
                    if finger_tip is not None:
                        x, y, depth, confidence = finger_tip
                        # Dibujar círculo en la punta del dedo detectada
                        cv2.circle(display_image, (int(x), int(y)), 8, (0, 255, 0), 2)
                        cv2.circle(display_image, (int(x), int(y)), 3, (0, 255, 0), -1)
                        
                        # Información de la detección
                        info_text = f"Dedo: {depth}mm, conf:{confidence:.2f}"
                        cv2.putText(display_image, info_text, (10, 50),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    
                    # Mostrar estabilidad
                    cv2.putText(display_image, f"Estabilidad: {current_stability}/{stability_frames}", 
                               (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    
                    # Indicador de estado
                    if current_stability >= stability_frames:
                        status_color = (0, 255, 0)
                        status_text = "FINGER!"
                    elif current_stability > 0:
                        status_color = (0, 255, 255)
                        status_text = f"DET {current_stability}"
                    else:
                        status_color = (0, 0, 255)
                        status_text = "READY"
                    
                    cv2.circle(display_image, (self.frame_res[0] - 50, 50), 15, status_color, -1)
                    cv2.putText(display_image, status_text, (self.frame_res[0] - 80, 55),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    
                    # Zona activa
                    h, w = self.frame_res[1], self.frame_res[0]
                    margin_h = h // 6
                    margin_w = w // 8
                    cv2.rectangle(display_image, (margin_w, margin_h), (w-margin_w, h-margin_h), (100, 255, 100), 1)
                    
                    cv2.imshow('Finger Tip Detection - RealSense', display_image)
                    
                    if cv2.waitKey(5) & 0xFF == ord('q'):
                        break
        
        except KeyboardInterrupt:
            print("\nInterrumpido por el usuario")
        except Exception as e:
            print(f"Error en modo real: {e}")
    
    def run(self, show_preview=True):
        """Función principal del sistema"""
        if not self.setup_camera():
            return
        
        self.running = True
        
        try:
            if self.mock_mode:
                self.run_simulation_mode()
            else:
                self.run_real_mode()
        except Exception as e:
            print(f"Error en sistema principal: {e}")
        finally:
            self.cleanup()


class FingerTipDetector:
    """Clase especializada para detectar puntas de dedos"""
    
    def __init__(self):
        self.last_detections = []  # Historial para filtrado
        self.max_history = 5
    
    def detect_finger_tip(self, depth_image, color_image, baseline_depth, 
                         touch_threshold_mm=50, min_depth=100, max_depth=1000,
                         min_area=50, max_area=1000):
        """
        Detecta la punta del dedo usando análisis de profundidad y forma
        
        Args:
            depth_image: Imagen de profundidad (numpy array)
            color_image: Imagen RGB (numpy array)
            baseline_depth: Profundidad de referencia (mm)
            touch_threshold_mm: Umbral de cercanía (mm)
            min_depth, max_depth: Rango válido de profundidad (mm)
            min_area, max_area: Rango válido de área del contorno (píxeles)
        
        Returns:
            tuple: (x, y, depth, confidence) o None si no se detecta
        """
        # Suavizar imagen de profundidad
        depth_image = cv2.GaussianBlur(depth_image, (5, 5), 0)
        
        # Filtrar rango de profundidad válido
        valid_mask = (depth_image > min_depth) & (depth_image < max_depth)
        if not np.any(valid_mask):
            return None
        
        # Determinar umbral de detección
        detection_threshold = baseline_depth - touch_threshold_mm if baseline_depth is not None else 300
        
        # Crear máscara de objetos cercanos
        close_mask = (depth_image < detection_threshold) & valid_mask
        if not np.any(close_mask):
            return None
        
        # Limpiar máscara con morfología
        close_binary = (close_mask * 255).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)
        close_binary = cv2.morphologyEx(close_binary, cv2.MORPH_OPEN, kernel)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(close_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_finger_tip = None
        best_confidence = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue
            
            # Filtrar por relación de aspecto
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            if not (0.2 < aspect_ratio < 5.0):
                continue
            
            # Encontrar punto más alto del contorno (punta del dedo)
            tip_idx = np.argmin(contour[:, :, 1])
            tip_x, tip_y = contour[tip_idx][0]
            tip_depth = depth_image[tip_y, tip_x]
            
            # Calcular confianza
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            
            compactness = 4 * np.pi * area / (perimeter * perimeter)
            depth_factor = max(0, (detection_threshold - tip_depth) / touch_threshold_mm)
            optimal_area = (min_area + max_area) / 2
            size_factor = 1 - abs(area - optimal_area) / optimal_area
            confidence = (depth_factor * 0.5 + size_factor * 0.3 + (1-compactness) * 0.2)
            confidence = max(0, min(1, confidence))
            
            if confidence > best_confidence and confidence > 0.2:
                best_finger_tip = (tip_x, tip_y, tip_depth, confidence)
                best_confidence = confidence
        
        # Visualización para depuración
        debug_image = color_image.copy()
        cv2.drawContours(debug_image, contours, -1, (0, 255, 0), 2)
        if best_finger_tip is not None:
            x, y, _, _ = best_finger_tip
            cv2.circle(debug_image, (int(x), int(y)), 5, (0, 0, 255), -1)
        cv2.imshow("Debug", debug_image)
        cv2.waitKey(1)
        
        # Suavizado con historial
        if best_finger_tip is not None:
            self.last_detections.append(best_finger_tip)
            if len(self.last_detections) > self.max_history:
                self.last_detections.pop(0)
            
            if len(self.last_detections) >= 2:
                alpha = 0.7
                prev_x, prev_y, prev_depth, prev_conf = self.last_detections[-2]
                avg_x = alpha * prev_x + (1 - alpha) * best_finger_tip[0]
                avg_y = alpha * prev_y + (1 - alpha) * best_finger_tip[1]
                avg_depth = alpha * prev_depth + (1 - alpha) * best_finger_tip[2]
                avg_conf = alpha * prev_conf + (1 - alpha) * best_finger_tip[3]
                return (avg_x, avg_y, avg_depth, avg_conf)
            return best_finger_tip
        else:
            self.last_detections.clear()
            return None


# Función principal
def main():
    print("=== SISTEMA DE DETECCIÓN DE PUNTA DE DEDO ===")
    print("Intentando conectar cámara RealSense...")
    
    # Crear sistema de detección
    finger_system = FingerTipDetectionSystem()
    
    # Ejecutar sistema
    finger_system.run(show_preview=True)
    
    print("Sistema terminado.")

if __name__ == "__main__":
    main()