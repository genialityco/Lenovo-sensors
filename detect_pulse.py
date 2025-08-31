import _bleio
import adafruit_ble
from adafruit_ble.advertising.standard import Advertisement
from adafruit_ble.services.standard.device_info import DeviceInfoService
from adafruit_ble_berrymed_pulse_oximeter import BerryMedPulseOximeterService
import socket
import json
import time
import random
import sys
import os
import multiprocessing

# --- Configuración Bluetooth Low Energy (BLE) ---
DEVICE_MAC_ADDRESS = "00:A0:50:5C:AE:2B"  # Dirección MAC del oxímetro

# --- Configuración UDP ---
UDP_IP = "127.0.0.1"
UDP_PORT = 5067
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# CircuitPython <6 uses its own ConnectionError type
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

# Función para reiniciar el programa
def restart_program():
    print("\n" + "="*50)
    print("🔄 REINICIANDO PROGRAMA...")
    print("="*50)
    time.sleep(1)
    sock.close()
    python = sys.executable
    os.execl(python, python, *sys.argv)

# Función para mostrar el menú principal
def show_main_menu():
    print("\n" + "="*50)
    print("🫀 MONITOR DE PULSO CARDIACO")
    print("="*50)
    print("1. Modo Simulación")
    print("2. Modo Bluetooth")
    print("R. Reiniciar programa completo")
    print("S. Salir")
    print("="*50)

# --- Modo de simulación de pulsos ---
def menu_select_bpm():
    while True:
        print("\n" + "="*40)
        print("📊 MODO SIMULACIÓN - Configuración BPM")
        print("="*40)
        print("1. BPM fijo (ingresar valor)")
        print("2. BPM aleatorio (70-90)")
        print("3. Volver al menú principal")
        print("R. Reiniciar programa completo")
        print("S. Salir")
        print("="*40)
        
        choice = input("➤ Selecciona una opción: ").strip().upper()
        
        if choice == "1":
            try:
                bpm = int(input("➤ Introduce el valor de BPM: "))
                if bpm <= 0:
                    print("❌ El BPM debe ser mayor que 0.")
                    continue
                return bpm, False
            except ValueError:
                print("❌ Valor no válido. Debe ser un número entero.")
        elif choice == "2":
            return None, True
        elif choice == "3":
            return "back", None
        elif choice == "R":
            restart_program()
        elif choice == "S":
            print("👋 Saliendo...")
            sock.close()
            raise SystemExit
        else:
            print("❌ Opción no válida. Intenta de nuevo.")

def simulate_pulses():
    while True:
        bpm, random_mode = menu_select_bpm()
        
        if bpm == "back":
            print("🔙 Volviendo al menú principal...")
            return
            
        if random_mode:
            bpm = random.randint(70, 90)
            print("🎲 Iniciando simulación aleatoria: BPM =", bpm)
        else:
            print("📌 Iniciando simulación fija: BPM =", bpm)
        
        beat_interval = 60.0 / bpm
        data = {'bpm': bpm, 'beat_interval': beat_interval, 'spo2': bpm}
        send_udp_data(data)

        try:
            while True:
                time.sleep(5)
                if random_mode:
                    bpm = random.randint(70, 90)
                    print("🔄 Nuevo BPM aleatorio:", bpm)
                
                beat_interval = 60.0 / bpm
                data = {'bpm': bpm, 'beat_interval': beat_interval}
                send_udp_data(data)
                
        except KeyboardInterrupt:
            print("\n⏹️ Simulación interrumpida por el usuario.")
            print("Presiona Enter para continuar...")
            input()
            break

# --- Función para escanear en paralelo y despertar dispositivo ---
def dummy_scan(mac):
    import _bleio
    import adafruit_ble
    from adafruit_ble.advertising.standard import Advertisement
    import time
    
    connection_error = ConnectionError
    if hasattr(_bleio, "ConnectionError"):
        connection_error = _bleio.ConnectionError
    
    ble2 = adafruit_ble.BLERadio()
    print("🛡️ Dummy scan started to wake up device...")
    try:
        for adv in ble2.start_scan(Advertisement, timeout=10):
            if adv.address.string.lower() == mac.lower():
                print("🛡️ Dummy found device, attempting connect...")
                conn = ble2.connect(adv)
                time.sleep(2)  # Hold to "wake" services
                conn.disconnect()
                print("🛡️ Dummy disconnected")
                break
    except Exception as e:
        print("🛡️ Dummy error:", e)
    finally:
        ble2.stop_scan()
        print("🛡️ Dummy scan ended")

# --- Modo de conectividad Bluetooth ---
def bluetooth_mode():
    pulse_ox_connection = None
    attempt = 0
    dummy_started = False
    dummy_process = None
    while pulse_ox_connection is None:
        attempt += 1
        print(f"🔍 Main scan for {DEVICE_MAC_ADDRESS} (attempt #{attempt})...")
        try:
            for adv in ble.start_scan(Advertisement, timeout=10):
                if adv.address.string.lower() == DEVICE_MAC_ADDRESS.lower():
                    print("📡 Found device, attempting connection...")
                    pulse_ox_connection = ble.connect(adv)
                    if pulse_ox_connection is None:
                        print("❌ Connection returned None, retrying...")
                        continue
                    print("✅ Main connected to", DEVICE_MAC_ADDRESS)
                    break
            ble.stop_scan()
            print("Escaneo detenido")
            if pulse_ox_connection is None:
                if not dummy_started and attempt >= 1:  # Start dummy after first main scan fails
                    print("🔄 Starting dummy subprocess to wake up the device...")
                    dummy_process = multiprocessing.Process(target=dummy_scan, args=(DEVICE_MAC_ADDRESS,))
                    dummy_process.start()
                    dummy_started = True
                    time.sleep(3)  # Give dummy time to wake device
                print("❌ No device found. Retrying in 2 seconds...")
                time.sleep(2)
        except connection_error as e:
            print("⚠️ Connection error during scan:", e)
            time.sleep(2)
        except Exception as e:
            print("❌ Scan error:", e)
            time.sleep(2)
    
    # Terminate dummy if still running
    if dummy_started and dummy_process.is_alive():
        dummy_process.terminate()
        print("🛡️ Dummy subprocess terminated")
    
    try:
        if pulse_ox_connection and pulse_ox_connection.connected:
            print("✅ Fetching connection")
            if DeviceInfoService in pulse_ox_connection:
                dis = pulse_ox_connection[DeviceInfoService]
                try:
                    manufacturer = dis.manufacturer
                except AttributeError:
                    manufacturer = "(Manufacturer Not specified)"
                try:
                    model_number = dis.model_number
                except AttributeError:
                    model_number = "(Model number not specified)"
                print("Device:", manufacturer, model_number)
            else:
                print("No device information")
            
            # Verify service is available
            if BerryMedPulseOximeterService not in pulse_ox_connection:
                print("❌ BerryMedPulseOximeterService not found in connection")
                raise Exception("Service not available")
            
            pulse_ox_service = pulse_ox_connection[BerryMedPulseOximeterService]
            if pulse_ox_service is None:
                print("❌ pulse_ox_service is None")
                raise Exception("Failed to initialize pulse oximeter service")
            
            while pulse_ox_connection.connected:
                try:
                    values = pulse_ox_service.values
                    if values is None:
                        print("⚠️ Empty packet (values is None)")
                        time.sleep(1)
                        continue

                    print("📦 Received data:", values)

                    valid = getattr(values, "valid", None)
                    spo2 = getattr(values, "spo2", None)
                    pulse_rate = getattr(values, "pulse_rate", 60)
                    pleth = getattr(values, "pleth", None)
                    finger_present = getattr(values, "finger_present", None)

                    if valid and pulse_rate not in (None, 255) and spo2 not in (None, 127):
                        data = {
                            "bpm": pulse_rate,
                           'beat_interval': 60/int(pulse_rate),
                           'spo2': spo2
                        }
                        send_udp_data(data)
                    else:
                        print("⚠️ Invalid data or no finger detected")

                    time.sleep(1)

                except Exception as e:
                    print("⚠️ Error reading data:", e)
                    time.sleep(1)
    except connection_error:
        print("❌ Connection lost")
    except Exception as e:
        print("❌ Error in Bluetooth mode:", e)
    finally:
        if pulse_ox_connection:
            try:
                pulse_ox_connection.disconnect()
            except connection_error:
                pass
        pulse_ox_connection = None
        print("🔌 Disconnected from oximeter")
    
    print("🔄 Switching to simulation mode...")
    simulate_pulses()

# --- Función del menú principal ---
def main_menu():
    while True:
        show_main_menu()
        choice = input("➤ Selecciona una opción: ").strip().upper()
        
        if choice == "1":
            print("🎯 Entrando al modo simulación...")
            simulate_pulses()
        elif choice == "2":
            print("📱 Intentando modo Bluetooth...")
            bluetooth_mode()
        elif choice == "R":
            restart_program()
        elif choice == "S":
            print("👋 Saliendo del programa...")
            sock.close()
            raise SystemExit
        else:
            print("❌ Opción no válida. Intenta de nuevo.")

# --- Lógica principal ---
try:
    print("🚀 Iniciando Monitor de Pulso Cardiaco...")
    main_menu()
except KeyboardInterrupt:
    print("\n⏹️ Programa interrumpido por el usuario.")
except Exception as e:
    print("❌ Error inesperado:", e)
    print("🔄 Reiniciando programa...")
    restart_program()
finally:
    try:
        sock.close()
        print("🔌 Conexión UDP cerrada.")
    except:
        pass