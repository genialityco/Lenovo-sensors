import asyncio
from berry_oximeter import BerryOximeter

MAC_ADDRESS = "00:A0:50:5C:AE:2B"  # 👈 coloca aquí la MAC de tu BerryMed

async def run():
    while True:
        try:
            print(f"Intentando conectar a {MAC_ADDRESS} ...")
            oximeter = BerryOximeter()   # Inicializar sin argumentos
            await oximeter.connect(MAC_ADDRESS)  # Conexión directa por MAC
            print("✅ Conectado correctamente al BerryMed")

            async for measurement in oximeter:
                print(f"SpO₂: {measurement.spo2}%  |  Pulso: {measurement.pulse_rate} bpm")

        except Exception as e:
            print(f"❌ Error de conexión: {e}")
            print("Reintentando en 3 segundos...\n")
            await asyncio.sleep(3)  # Espera y reintenta conexión

if __name__ == "__main__":
    asyncio.run(run())
