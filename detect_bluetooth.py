import asyncio
import platform
from bleak import BleakClient, BleakScanner, BleakError

DEVICE_MAC_ADDRESS = "00:A0:50:5C:AE:2B"  # Tu MAC address
SERVICE_UUID = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"
PULSE_CHARACTERISTIC_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

async def scan_for_device():
    """Escanea y verifica si el dispositivo está disponible"""
    print("🔍 Escaneando dispositivos BLE disponibles...")
    
    try:
        devices = await BleakScanner.discover(timeout=10)
        print(f"📡 Encontrados {len(devices)} dispositivos:")
        
        target_device = None
        for device in devices:
            print(f"  - {device.name or 'Sin nombre'} [{device.address}] RSSI: {device.rssi}")
            if device.address.upper() == DEVICE_MAC_ADDRESS.upper():
                target_device = device
                print(f"  ✅ ¡Dispositivo objetivo encontrado!")
        
        return target_device
    except Exception as e:
        print(f"❌ Error durante el escaneo: {e}")
        return None

async def test_connection_detailed():
    """Prueba de conexión con diagnósticos detallados"""
    print(f"🖥️  Sistema: {platform.system()} {platform.release()}")
    print(f"🔍 Intentando conectar a {DEVICE_MAC_ADDRESS}...")
    
    # Primero escanear para verificar disponibilidad
    device = await scan_for_device()
    if not device:
        print(f"⚠️  Dispositivo {DEVICE_MAC_ADDRESS} no encontrado en el escaneo")
        print("💡 Posibles soluciones:")
        print("   - Verifica que el dispositivo esté encendido y en modo emparejamiento")
        print("   - Comprueba que la MAC address sea correcta")
        print("   - Asegúrate de estar dentro del rango de alcance")
        return False
    
    # Intentar conexión con diferentes timeouts
    for timeout in [10, 20, 30]:
        print(f"\n🔄 Intento de conexión con timeout de {timeout}s...")
        try:
            async with BleakClient(device.address, timeout=timeout) as client:
                print(f"✅ ¡Conectado exitosamente a {device.name or 'Dispositivo'}!")
                
                # Verificar si está realmente conectado
                is_connected = client.is_connected
                print(f"📶 Estado de conexión: {'Conectado' if is_connected else 'Desconectado'}")
                
                if is_connected:
                    # Listar servicios
                    print("\n📋 Servicios disponibles:")
                    services = await client.get_services()
                    
                    for service in services:
                        print(f"  🔧 Servicio: {service.uuid}")
                        if str(service.uuid).lower() == SERVICE_UUID.lower():
                            print(f"      ✅ ¡Servicio objetivo encontrado!")
                        
                        for char in service.characteristics:
                            print(f"    📡 Característica: {char.uuid}")
                            print(f"        Propiedades: {char.properties}")
                            if str(char.uuid).lower() == PULSE_CHARACTERISTIC_UUID.lower():
                                print(f"        ✅ ¡Característica de pulso encontrada!")
                    
                    return True
                    
        except BleakError as e:
            print(f"❌ Error BLE (timeout {timeout}s): {e}")
            if "not found" in str(e).lower():
                print("💡 El dispositivo no se encuentra - verifica que esté encendido")
            elif "timeout" in str(e).lower():
                print("💡 Timeout de conexión - el dispositivo puede estar ocupado")
            elif "access" in str(e).lower() or "permission" in str(e).lower():
                print("💡 Problema de permisos - ejecuta como administrador si es necesario")
        except asyncio.TimeoutError:
            print(f"⏰ Timeout después de {timeout}s")
        except Exception as e:
            print(f"❌ Error inesperado (timeout {timeout}s): {type(e).__name__}: {e}")
    
    return False

async def check_bluetooth_adapter():
    """Verifica el estado del adaptador Bluetooth"""
    print("\n🔧 Verificando adaptador Bluetooth...")
    try:
        # Intentar escanear brevemente para verificar que BLE funciona
        devices = await BleakScanner.discover(timeout=3)
        print(f"✅ Adaptador Bluetooth funcionando - {len(devices)} dispositivos detectados")
        return True
    except Exception as e:
        print(f"❌ Problema con adaptador Bluetooth: {e}")
        print("💡 Posibles soluciones:")
        print("   - Verifica que Bluetooth esté habilitado")
        print("   - Reinicia el servicio de Bluetooth")
        print("   - Verifica drivers del adaptador Bluetooth")
        return False

async def main():
    """Función principal con diagnósticos completos"""
    print("🚀 Iniciando diagnóstico de conexión Bluetooth BLE")
    print("=" * 50)
    
    # Verificar adaptador
    adapter_ok = await check_bluetooth_adapter()
    if not adapter_ok:
        return
    
    # Intentar conexión
    success = await test_connection_detailed()
    
    if not success:
        print("\n❌ No se pudo establecer la conexión")
        print("\n🔧 Soluciones adicionales a intentar:")
        print("1. Reiniciar el dispositivo BLE")
        print("2. Limpiar cache de Bluetooth (Windows: Administrador de dispositivos)")
        print("3. Verificar que no hay otras aplicaciones conectadas al dispositivo")
        print("4. Probar desde más cerca del dispositivo")
        print("5. En Linux: sudo systemctl restart bluetooth")
        print("6. En Windows: Reiniciar servicio 'Bluetooth Support Service'")
    else:
        print("\n✅ ¡Conexión exitosa!")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n⏹️  Operación cancelada por el usuario")
    except Exception as e:
        print(f"\n💥 Error crítico: {type(e).__name__}: {e}")
        print("💡 Intenta ejecutar el script como administrador")