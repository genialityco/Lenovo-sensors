import _bleio
import adafruit_ble
from adafruit_ble.advertising.standard import Advertisement
from adafruit_ble.services.standard.device_info import DeviceInfoService
from adafruit_ble_berrymed_pulse_oximeter import BerryMedPulseOximeterService
import socket
import json
import time
import multiprocessing

# --- Configuración Bluetooth Low Energy (BLE) ---
DEVICE_MAC_ADDRESS = "00:A0:50:5C:AE:2B"  # Dirección MAC del oxímetro

# --- Configuración UDP ---
UDP_IP = "127.0.0.1"
UDP_PORT = 5067
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# CircuitPython <6 usa su propio tipo ConnectionError
connection_error = ConnectionError
if hasattr(_bleio, "ConnectionError"):
    connection_error = _bleio.ConnectionError

# Inicializar la radio BLE
ble = adafruit_ble.BLERadio()

# Función para enviar datos vía UDP
def send_udp_data(data):
    message = json.dumps(data)
    sock.sendto(message.encode(), (UDP_IP, UDP_PORT))
    print("Enviado (UDP):", message)

# --- Función para escanear dummy y mantener dispositivo activo ---
def dummy_scanner(mac):
    import _bleio
    import adafruit_ble
    from adafruit_ble.advertising.standard import Advertisement
    
    connection_error = ConnectionError
    if hasattr(_bleio, "ConnectionError"):
        connection_error = _bleio.ConnectionError
    
    ble_dummy = adafruit_ble.BLERadio()
    print("🛡️ Dummy scanner started")
    
    while True:
        try:
            print("🛡️ Dummy scanning...")
            for adv in ble_dummy.start_scan(Advertisement, timeout=5):
                if adv.address.string.lower() == mac.lower():
                    print("🛡️ Dummy found device, attempting connect...")
                    try:
                        conn = ble_dummy.connect(adv)
                        time.sleep(1)  # Conexión breve para activar
                        conn.disconnect()
                        print("🛡️ Dummy disconnected successfully")
                        break
                    except Exception as e:
                        print(f"🛡️ Dummy connection error: {e}")
            ble_dummy.stop_scan()
            time.sleep(2)  # Esperar antes del próximo escaneo
            
        except Exception as e:
            print(f"🛡️ Dummy scanner error: {e}")
            time.sleep(2)

# --- Modo de conectividad Bluetooth principal ---
def main_bluetooth_connection():
    print("🚀 Starting main Bluetooth connection loop...")
    
    # Iniciar el dummy scanner en segundo plano
    dummy_process = multiprocessing.Process(target=dummy_scanner, args=(DEVICE_MAC_ADDRESS,))
    dummy_process.daemon = True  # Se cerrará cuando el proceso principal termine
    dummy_process.start()
    
    while True:
        pulse_ox_connection = None
        print("🔍 Starting main device scan...")
        
        try:
            # Escanear y conectar al dispositivo principal
            for adv in ble.start_scan(Advertisement, timeout=15):
                if adv.address.string.lower() == DEVICE_MAC_ADDRESS.lower():
                    print("📡 Found main device, attempting connection...")
                    try:
                        pulse_ox_connection = ble.connect(adv)
                        if pulse_ox_connection and pulse_ox_connection.connected:
                            print("✅ Successfully connected to main device")
                            break
                    except Exception as e:
                        print(f"❌ Connection attempt failed: {e}")
                        continue
            
            ble.stop_scan()
            
            if not pulse_ox_connection or not pulse_ox_connection.connected:
                print("❌ Could not connect to main device, retrying...")
                time.sleep(2)
                continue
            
            # Procesar datos mientras esté conectado
            try:
                if BerryMedPulseOximeterService in pulse_ox_connection:
                    pulse_ox_service = pulse_ox_connection[BerryMedPulseOximeterService]
                    
                    while pulse_ox_connection.connected:
                        try:
                            values = pulse_ox_service.values
                            if values:
                                pulse_rate = getattr(values, "pulse_rate", None)
                                spo2 = getattr(values, "spo2", None)
                                valid = getattr(values, "valid", False)
                                finger_present = getattr(values, "finger_present", False)
                                
                                if valid and pulse_rate not in (None, 255) and finger_present:
                                    data = {
                                        "bpm": pulse_rate,
                                        "spo2": spo2,
                                        # "finger_present": finger_present,
                                        "beat_interval": 60/float(pulse_rate) if pulse_rate else 1.0
                                    }
                                    send_udp_data(data)
                                else:
                                    print("⚠️ Waiting for finger or valid data...")
                                    time.sleep(1)
                            else:
                                print("⚠️ No data received")
                                time.sleep(1)
                                
                        except Exception as e:
                            print(f"⚠️ Error reading data: {e}")
                            time.sleep(1)
                
            except Exception as e:
                print(f"❌ Error in data processing: {e}")
            
        except Exception as e:
            print(f"❌ Error in main connection loop: {e}")
        
        finally:
            # Limpiar conexión si existe
            if pulse_ox_connection:
                try:
                    pulse_ox_connection.disconnect()
                    print("🔌 Disconnected from main device")
                except:
                    pass
            
            print("🔄 Reconnecting in 3 seconds...")
            time.sleep(3)

# --- Lógica principal ---
if __name__ == "__main__":
    try:
        print("🚀 Iniciando Monitor de Pulso Cardiaco (Modo Bluetooth Perpetuo)...")
        main_bluetooth_connection()
    except KeyboardInterrupt:
        print("\n⏹️ Programa interrumpido por el usuario.")
    except Exception as e:
        print(f"❌ Error inesperado: {e}")
    finally:
        try:
            sock.close()
            print("🔌 Conexión UDP cerrada.")
        except:
            pass