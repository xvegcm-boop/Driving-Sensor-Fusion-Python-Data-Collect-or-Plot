import threading
import time
import queue
import datetime
import csv
import board
import busio
import adafruit_lsm9ds1
import serial
import adafruit_gps
from geopy.distance import geodesic
import adafruit_bmp3xx
import copy
import sys
sys.path.append('/home/xvegcm/Desktop/python')
from ICM20948_SPI import ICM20948
#import adafruit_icm20x

TOTAL_TIME = 60*40
#=== Shared objects ===
data_queue = queue.Queue()
stop_event = threading.Event()
 
# === Sensor Thread ===
class SensorThread(threading.Thread):
    def __init__(self, name, interval, read_func):
        super().__init__()
        self.name = name
        self.interval = interval
        self.read_func = read_func
        self.start_time = time.time()

    def run(self):
        print(f"[{self.name}] thread started.")
        while not stop_event.is_set():
            try:
                timestamp = time.time() - self.start_time
                data = self.read_func()
                if data is not None:
                    data_queue.put((self.name, [timestamp] + list(data)))
                time.sleep(self.interval)
            except Exception as e:
                print(f"[{self.name}] Error: {e}")
        print(f"[{self.name}] thread stopped.")

# === CSV Writer Thread ===
def write_data_to_csv(file_prefix, data_queue, headers_dict, stop_event_writer):
    file_handles = {}
    csv_writers = {}
    for name, header in headers_dict.items():
        f = open(f"{file_prefix}{name}_log.csv", "w", newline="")
        file_handles[name] = f
        csv_writers[name] = csv.writer(f)
        csv_writers[name].writerow(["timestamp"] + header)

    print("[Writer] started.")
    try:
        while not stop_event_writer.is_set() or not data_queue.empty():
            try:
                sensor_name, row = data_queue.get(timeout=0.1)
                if sensor_name in csv_writers:
                    csv_writers[sensor_name].writerow(row)
                    file_handles[sensor_name].flush()
                data_queue.task_done()
            except queue.Empty:
                time.sleep(0.01)
    finally:
        for f in file_handles.values():
            f.close()
        print("[Writer] finished.")

# === GPS Updater Thread ===
def gps_updater_thread(gps_sensor, gps_data, gps_data_lock, origin, stop_event_gps, gps_update_interval=0.1):
    print("GPS updater thread started.")
    last_gps_update_time = time.time()
    while not stop_event_gps.is_set():
        current_time = time.time()
        if current_time - last_gps_update_time >= gps_update_interval:
            gps_sensor.update()
            with gps_data_lock:
                gps_data['has_fix'] = gps_sensor.has_fix
                if gps_sensor.has_fix:
                    gps_data['lat'] = gps_sensor.latitude
                    gps_data['lon'] = gps_sensor.longitude
                    gps_data['speed'] = gps_sensor.speed_knots
                    gps_data['track_angle'] = gps_sensor.track_angle_deg
                    if origin[0] is not None and origin[1] is not None:
                        current_pos = (gps_data['lat'], gps_data['lon'])
                        gps_data['x'] = geodesic(origin, (origin[0], current_pos[1])).meters
                        gps_data['x'] *= -1 if current_pos[1] < origin[1] else 1
                        gps_data['y'] = geodesic(origin, (current_pos[0], origin[1])).meters
                        gps_data['y'] *= -1 if current_pos[0] < origin[0] else 1
                else:
                    gps_data.update({k: None for k in ['lat', 'lon', 'x', 'y', 'speed', 'track_angle']})
                gps_data['timestamp'] = current_time
            last_gps_update_time = current_time
        time.sleep(0.005)
    print("GPS updater thread stopped.")

# === Sensor Initialization ===
i2c = busio.I2C(board.SCL, board.SDA)
imu1 = adafruit_lsm9ds1.LSM9DS1_I2C(i2c)
imu2 = ICM20948(accel_odr=100, gyro_odr=100)
bmp = adafruit_bmp3xx.BMP3XX_I2C(i2c)
uart = serial.Serial("/dev/serial0", baudrate=9600, timeout=10)
gps_sensor = adafruit_gps.GPS(uart, debug=False)
gps_sensor.send_command(b'PMTK220,100')
gps_sensor.send_command(b'PMTK314,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0')

# === MAG2 (AK09916 via ICM-20948) helpers ===
mag2_guard = {
    "zero_streak": 0,
    "ready": False,
    "last_ok_ts": 0.0,
}

def init_mag2(max_retry=3):
    """Put AK09916 into continuous mode via ICM-20948's internal I2C master, and sanity check stream."""
    ok = False
    for attempt in range(1, max_retry+1):
        try:
            # 1) soft reset (if available in your driver)
            if hasattr(imu2, "ak_soft_reset"):
                imu2.ak_soft_reset()
            else:
                # fallback: write CNTL3=1 if driver exposes it
                if hasattr(imu2, "ak_write_cntl3"):
                    imu2.ak_write_cntl3(0x01)
            time.sleep(0.1)

            # 2) set continuous 100Hz: CNTL2 = 0x08
            if hasattr(imu2, "ak_write_cntl2"):
                imu2.ak_write_cntl2(0x08)

            time.sleep(0.02)
            m = imu2.ak_read_cntl2()
            print(f"[mag2/init] CNTL2=0x{m:02X} (attempt {attempt})")

            # 3) optional: prime stream (read 1 frame: ST1+6 data+ST2)
            if hasattr(imu2, "ak_read_frame_once"):
                blk = imu2.ak_read_frame_once()  # 9 bytes
                print("[mag2/init] frame_once len:", len(blk))
            ok = (m & 0x0F) != 0  # 非 power-down 視為 ok
            if ok:
                mag2_guard.update({"zero_streak": 0, "ready": True, "last_ok_ts": time.time()})
                print("[mag2/init] ready ✓")
                break
        except Exception as e:
            print(f"[mag2/init] error: {e}")
            time.sleep(0.1)
    if not ok:
        print("[mag2/init] failed to configure AK09916 after retries.")
    return ok


# === GPS Shared State ===
latest_gps_data = {'lat': None, 'lon': None, 'x': None, 'y': None, 'speed': None,
                   'track_angle': None, 'has_fix': False, 'timestamp': 0.0}
gps_data_lock = threading.Lock()
origin = [None, None]



# === Sensor Read Functions ===
def read_accel1(): return imu1.acceleration
def read_accel2(): r = imu2.read_accel_gyro(); return r["ax"], r["ay"], r["az"]
def read_gyro(): return imu1.gyro
def read_gyro2(): r = imu2.read_accel_gyro(); return r["gx"], r["gy"], r["gz"]
def read_mag():
    # LSM9DS1 returns magnetic data in Gauss, convert to µT
    raw = imu1.magnetic
    if raw is not None:
        return tuple(x * 100 for x in raw)  # Convert to µT
    return (0.0, 0.0, 0.0)

# === MAG2 (AK09916 via ICM-20948) helpers ===
# 3D_data_thread_update.py
last_m = None
bad_count = 0

def read_mag2():
    global last_m, bad_count
    m = imu2.read_mag()
    if m is None:
        bad_count += 1
    else:
        # 檢查是否卡住（向量變化極小）
        if last_m and abs(m["mx"]-last_m["mx"])<0.2 and abs(m["my"]-last_m["my"])<0.2 and abs(m["mz"]-last_m["mz"])<0.2:
            bad_count += 1
        else:
            bad_count = 0
        last_m = m

    if bad_count >= 10:
        print("[mag2/watchdog] re-init…")
        init_mag2_stable(imu2)
        bad_count = 0
        return None  # 這次不記錄
    return None if m is None else (m["mx"], m["my"], m["mz"])



def read_temp(): return (imu1.temperature,)
def read_bmp(): return (bmp.temperature, bmp.pressure, bmp.altitude)
'''
def read_gps():
    with gps_data_lock:
        d = copy.deepcopy(latest_gps_data)
    return (d['lat'], d['lon'], d['x'], d['y'], d['speed'], d['track_angle'])
'''
def read_gps():
    with gps_data_lock:
        if not latest_gps_data['has_fix']:
            return None  # Skip logging if no fix
        d = copy.deepcopy(latest_gps_data)
    return (d['lat'], d['lon'], d['x'], d['y'], d['speed'], d['track_angle'])

# 3D_data_thread_update.py（或包進 driver 也行）
def init_mag2_stable(imu2, tries=5):
    # 0) 確保 I2C master 開啟
    try:
        imu2._enable_i2c_master()
    except Exception as e:
        print("[mag2/init] _enable_i2c_master err:", e)
    time.sleep(0.05)

    # 1) soft reset + power-down
    try:
        imu2._mag_write_reg(0x32, 0x01)  # CNTL3
    except Exception as e:
        print("[mag2/init] CNTL3 err:", e)
    time.sleep(0.1)
    imu2._mag_write_reg(imu2.AK09916_CNTL2, 0x00)
    time.sleep(0.01)

    # 2) 多次嘗試設 0x08，讀回驗證
    for k in range(1, tries+1):
        imu2._mag_write_reg(imu2.AK09916_CNTL2, imu2.AK09916_MODE_CONT_100HZ)  # 0x08
        time.sleep(0.05)
        v = imu2.ak_read_cntl2()
        if v == imu2.AK09916_MODE_CONT_100HZ:
            print(f"[mag2/init] CNTL2=0x08 OK (try {k})")
            break
        print(f"[mag2/init] CNTL2=0x{v:02X} (try {k}) retry...")
        time.sleep(0.05)
    else:
        print("[mag2/init] FAIL: CNTL2沒進連續模式")
        return False

    # 3) 設 SLV0 串流（若你已在 driver 內加過 config_slave0_read）
    try:
        imu2.config_slave0_read(start_reg=0x10, length=8, ak_addr=0x0C)
    except AttributeError:
        pass
    time.sleep(0.02)

    # 4) 資料就緒 quick check（避免起頭舊值）
    ok = False
    for _ in range(20):
        m = imu2.read_mag()
        if m is not None:
            ok = True
            break
        time.sleep(0.02)
    print("[mag2/init] stream ready" if ok else "[mag2/init] stream not ready")
    return ok



# === Sensor Configs ===
sensor_configs = {
    "accel": {"interval": 1/50, "func": read_accel1, "headers": ["ax", "ay", "az"]},
    "accel2": {"interval": 1/100, "func": read_accel2, "headers": ["ax2", "ay2", "az2"]},
    "gyro": {"interval": 1/50, "func": read_gyro, "headers": ["gx", "gy", "gz"]},
    "gyro2":  {"interval": 1/100, "func": read_gyro2, "headers": ["gx2", "gy2", "gz2"]},
    "mag": {"interval": 1/20, "func": read_mag, "headers": ["mx", "my", "mz"]},
    "temp": {"interval": 1, "func": read_temp, "headers": ["temp"]},
    "bmp": {"interval": 1/10, "func": read_bmp, "headers": ["temperature", "pressure", "altitude"]},
    "gps": {"interval": 1/10, "func": read_gps, "headers": ["lat", "lon", "x", "y", "speed_knots", "heading_deg"]}
}

sensor_configs["mag2"] = {
    "interval": 1/20,
    "func": lambda: (lambda r: (r["mx"], r["my"], r["mz"]))(imu2.read_mag()),
    "headers": ["mx2", "my2", "mz2"],
}


# === Main ===
def main():
    file_prefix = datetime.datetime.today().strftime('%Y-%m-%d_%H-%M-%S') + "_"
    sensor_threads = []

    writer = threading.Thread(target=write_data_to_csv,
                              args=(file_prefix, data_queue,
                                    {k: v["headers"] for k, v in sensor_configs.items()},
                                    stop_event))
    writer.start()

    gps_thread = threading.Thread(target=gps_updater_thread,
                                  args=(gps_sensor, latest_gps_data, gps_data_lock,
                                        origin, stop_event, sensor_configs["gps"]["interval"]))
    gps_thread.start()

    for name, cfg in sensor_configs.items():
        t = SensorThread(name, cfg["interval"], cfg["func"])
        t.start()
        sensor_threads.append(t)

    try:
        print("[Main] Logging started.")
        start = time.time()
        printed_after_60s = False

        while time.time() - start < TOTAL_TIME:
            elapsed = time.time() - start

            if not printed_after_60s and elapsed >= 60:
                print("\n⏱️  60s collection done. You may begin your main action now.\n")
                printed_after_60s = True

            with gps_data_lock:
                if not origin[0] and latest_gps_data['has_fix']:
                    origin[0], origin[1] = latest_gps_data['lat'], latest_gps_data['lon']
                    print(f"[Main] GPS origin set at {origin}")
            time.sleep(1)
    except KeyboardInterrupt:
        print("[Main] Interrupted.")
    finally:
        print("[Main] Logging ended or interrupted. Continuing extra 60 seconds of measurement...")

        extra_start_time = time.time()
        EXTRA_TIME = 60

        try:
            while time.time() - extra_start_time < EXTRA_TIME:
                with gps_data_lock:
                    if not origin[0] and latest_gps_data['has_fix']:
                        origin[0], origin[1] = latest_gps_data['lat'], latest_gps_data['lon']
                        print(f"[Main] GPS origin set during extra period at {origin}")
                time.sleep(1)
        except KeyboardInterrupt:
            print("[Main] Extra 60s measurement interrupted manually.")

        # 停止所有 threads
        stop_event.set()
        for t in sensor_threads:
            t.join()
        data_queue.join()
        writer.join()
        gps_thread.join()

        if uart.is_open:
            uart.close()

        # 嗶嗶提示
        print("[Main] Post measurement end.")

        # 寫入事件紀錄（仍是同個 prefix）
        with open(f"{file_prefix}event_log.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["event", "timestamp"])
            writer.writerow(["Measurement End After Extra 60s", datetime.datetime.now().isoformat()])

        print("[Main] Logging finished after extra 60s.")


if __name__ == "__main__":
    main()
