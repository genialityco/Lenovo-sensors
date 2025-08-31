import numpy as np
import cv2
from fastapi import FastAPI, WebSocket
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import json
import threading
import time
import random

app = FastAPI()
clients = set()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

latest_frame = None
latest_touch_points = []

# ---------------------------
# Simulación de "toques"
# ---------------------------
def simulate_touches(frame_w, frame_h, num_touches=3):
    touches = []
    for i in range(num_touches):
        x = random.randint(50, frame_w - 50)
        y = random.randint(50, frame_h - 50)
        radius = random.randint(10, 30)
        touches.append({
            "id": i,
            "x": round((x - frame_w // 2) / 100, 3),  # coordenadas simuladas
            "y": 0.0,
            "z": round((y - frame_h // 2) / 100, 3),
            "radius": radius,
            "px": x,  # píxeles para mostrar en pantalla
            "py": y
        })
    return touches

# ---------------------------
# Simulador de cámara
# ---------------------------
def start_camera_simulation():
    global latest_frame, latest_touch_points
    width, height = 640, 480

    while True:
        # Fondo azul oscuro
        color_image = np.zeros((height, width, 3), dtype=np.uint8)
        color_image[:] = (40, 40, 100)

        # Generar "toques"
        touches = simulate_touches(width, height, num_touches=2)
        latest_touch_points = touches

        # Dibujar en la imagen
        for t in touches:
            cv2.circle(color_image, (t["px"], t["py"]), t["radius"], (0, 0, 255), -1)
            cv2.putText(color_image,
                        f"ID:{t['id']} (x:{t['x']}, y:{t['y']}, z:{t['z']})",
                        (t["px"] + 10, t["py"] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Mostrar en ventana local
        cv2.imshow("Simulacion Toques", color_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Codificar a JPEG para streaming
        _, buffer = cv2.imencode('.jpg', color_image)
        latest_frame = buffer.tobytes()

        time.sleep(0.05)  # ~20 FPS

    cv2.destroyAllWindows()

# Lanzar simulación en un hilo aparte
threading.Thread(target=start_camera_simulation, daemon=True).start()

# ---------------------------
# Streaming de video
# ---------------------------
def gen_frames():
    global latest_frame
    while True:
        if latest_frame:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
        time.sleep(0.03)

@app.get("/video")
def video_feed():
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

# ---------------------------
# WebSocket con toques
# ---------------------------
@app.websocket("/ws/touches")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.add(websocket)
    try:
        while True:
            await asyncio.sleep(0.033)
            if latest_touch_points:
                await websocket.send_text(json.dumps(latest_touch_points))
    except:
        clients.remove(websocket)
