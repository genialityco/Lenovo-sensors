import socket
import json
import sys

UDP_IP = "127.0.0.1"
UDP_PORT = 5065

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))

print(f"Escuchando en {UDP_IP}:{UDP_PORT}...", flush=True)

while True:
    try:
        data, _ = sock.recvfrom(65535)
        landmarks = json.loads(data.decode('utf-8'))
        print("Primer punto:", landmarks[0], "Último punto:", landmarks[-1], flush=True)
    except KeyboardInterrupt:
        print("\nListener detenido por el usuario.", flush=True)
        break