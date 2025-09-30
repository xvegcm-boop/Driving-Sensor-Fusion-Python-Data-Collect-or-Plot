import spidev
import time
import struct
import math

class ICM20948:
    # ===== AK09916 / I2C master constants =====
    AK09916_I2C_ADDR = 0x0C
    AK09916_WIA      = 0x00   # who-am-I (有些版本拆成 WIA1/WIA2)
    AK09916_ST1      = 0x10
    AK09916_HXL      = 0x11
    AK09916_ST2      = 0x18
    AK09916_CNTL2    = 0x31
    AK09916_MODE_CONT_100HZ = 0x08  # 100 Hz 連續模式

    # ----- Bank 0 -----
    REG_BANK_SEL   = 0x7F
    REG_USER_CTRL  = 0x03
    BIT_I2C_MST_EN = 0x20
    BIT_I2C_IF_DIS = 0x10

    # 外部感測資料窗（bank0）
    REG_EXT_SENS_DATA_00 = 0x3B  # .. 0x60

    # ----- Bank 2（加速度/陀螺設定） -----
    # 用時再切 bank 寫入

    # ----- Bank 3（I2C master / slave 設定） -----
    REG_I2C_MST_CTRL  = 0x01
    REG_I2C_SLV0_ADDR = 0x03
    REG_I2C_SLV0_REG  = 0x04
    REG_I2C_SLV0_CTRL = 0x05
    REG_I2C_SLV0_DO   = 0x06

    def __init__(self, spi_bus=0, spi_device=0, speed=1_000_000, accel_odr=100, gyro_odr=0):
        self.spi = spidev.SpiDev()
        self.spi.open(spi_bus, spi_device)
        self.spi.max_speed_hz = speed
        self.spi.mode = 0b11  # 若板子要求 mode0，改為 0b00
        self.accel_odr = accel_odr
        self.gyro_odr  = gyro_odr
        self.initialize()

    # -------- low-level helpers --------
    def _set_bank(self, bank):
        self.spi.xfer2([self.REG_BANK_SEL & 0x7F, (bank << 4)])

    def _write(self, reg, val, bank=0):
        self._set_bank(bank)
        self.spi.xfer2([reg & 0x7F, val & 0xFF])

    def _read(self, reg, length=1, bank=0):
        self._set_bank(bank)
        data = self.spi.xfer2([reg | 0x80] + [0x00]*length)
        return data[1:] if length > 1 else data[1]

    # -------- init --------
    def initialize(self):
        # reset / clock select（bank0）
        self._write(0x06, 0x01, bank=0); time.sleep(0.1)
        self._write(0x06, 0x01, bank=0); time.sleep(0.01)
        self._write(0x10, 0x01, bank=0); time.sleep(0.01)

        # gyro/accel ODR（bank2）
        self._set_bank(2)
        self._write(0x01, 0x00)  # gyro config
        gyro_div = max(0, int((1125 / self.gyro_odr) - 1)) if self.gyro_odr > 0 else 255
        self._write(0x00, gyro_div)

        self._write(0x14, 0x00)  # accel config
        accel_div = max(0, int((1125 / self.accel_odr) - 1)) if self.accel_odr > 0 else 255
        self._write(0x10, (accel_div >> 8) & 0xFF)
        self._write(0x11, accel_div & 0xFF)

        self._set_bank(2)
        self._write(0x14, 0x00)  # ACCEL_CONFIG ±2g
        self._write(0x01, 0x00)  # GYRO_CONFIG ±250 dps
        self.accel_range_g = 2.0
        self.gyro_range_dps = 250

        # 啟用 I2C master 後
        self._enable_i2c_master()

        # 正確切換：Power-down → Continuous 100 Hz
        # Power-down → Continuous 20 Hz
        self._mag_write_reg(self.AK09916_CNTL2, 0x00)
        time.sleep(0.01)
        self._mag_write_reg(self.AK09916_CNTL2, 0x04)  # 連續 20 Hz（常見設定）
        time.sleep(0.05)
        _ = self.ak_read_frame_once()
        self.ak_stream_setup_from_st1()


        # ★ 清掉前一筆殘留框架，然後啟用「從 ST1 起始的 9 bytes 串流」
        _ = self.ak_read_frame_once()   # 丟掉一筆完整 ST1..ST2
        self.ak_stream_setup_from_st1() # 開啟 9 bytes 串流



    # 一次性讀滿 9 bytes（ST1..ST2），清掉前一次未完成的框架（避免 DOR）
    def ak_read_frame_once(self):
        # one-shot 9 bytes from ST1
        self._write(self.REG_I2C_SLV0_ADDR, (self.AK09916_I2C_ADDR | 0x80) & 0xFF, bank=3)
        self._write(self.REG_I2C_SLV0_REG,  0x10, bank=3)
        self._write(self.REG_I2C_SLV0_CTRL, 0x80 | 9, bank=3)
        time.sleep(0.005)
        b = self._read(self.REG_EXT_SENS_DATA_00, 9, bank=0)
        return b if isinstance(b, list) else [b]
        

    # -------- I2C master + mag setup --------
    def _enable_i2c_master(self):
        self._write(self.REG_USER_CTRL, self.BIT_I2C_IF_DIS | self.BIT_I2C_MST_EN, bank=0)
        self._write(self.REG_I2C_MST_CTRL, 0x07, bank=3)  # ~345 kHz
        try:
            self._write(0x00, 0x07, bank=3)  # I2C_MST_ODR_CONFIG（部分晶片需要）
        except Exception:
            pass
        time.sleep(0.01)


    def _mag_write_reg(self, reg, val):
        # SLV0 單次寫入 AK09916
        self._write(self.REG_I2C_SLV0_ADDR, self.AK09916_I2C_ADDR & 0x7F, bank=3)  # write
        self._write(self.REG_I2C_SLV0_REG, reg & 0xFF, bank=3)
        self._write(self.REG_I2C_SLV0_DO,  val & 0xFF, bank=3)
        self._write(self.REG_I2C_SLV0_CTRL, 0x81, bank=3)  # enable, len=1
        time.sleep(0.002)

    def _mag_read_setup(self, start_reg, length):
        # SLV0 連續讀 AK09916
        self._write(self.REG_I2C_SLV0_ADDR, (self.AK09916_I2C_ADDR | 0x80) & 0xFF, bank=3)  # read
        self._write(self.REG_I2C_SLV0_REG,  start_reg & 0xFF, bank=3)
        self._write(self.REG_I2C_SLV0_CTRL, 0x80 | (length & 0x0F), bank=3)  # enable + len
        time.sleep(0.002)

    def _mag_init_streaming(self):
        # 舊版流程：若你想改回從 HXL 讀 7 bytes 用這個
        self._mag_write_reg(self.AK09916_CNTL2, self.AK09916_MODE_CONT_100HZ)
        self._mag_read_setup(self.AK09916_HXL, 7)

    # ===== Debug helpers for AK09916 via SLV0 =====
    def _ak_read_once(self, reg, length):
        self._write(self.REG_I2C_SLV0_ADDR, (self.AK09916_I2C_ADDR | 0x80) & 0xFF, bank=3)
        self._write(self.REG_I2C_SLV0_REG,  reg & 0xFF, bank=3)
        self._write(self.REG_I2C_SLV0_CTRL, 0x80 | (length & 0x0F), bank=3)
        time.sleep(0.005)
        out = self._read(self.REG_EXT_SENS_DATA_00, length, bank=0)
        if length == 1 and isinstance(out, int):
            return [out]
        return out

    def ak_read_xyz_once(self):
        # 直接讀 HXL..HZH（6 bytes），不經由串流快取
        b = self._ak_read_once(0x11, 6)
        hx = int.from_bytes(bytes(b[0:2]), 'little', signed=True)
        hy = int.from_bytes(bytes(b[2:4]), 'little', signed=True)
        hz = int.from_bytes(bytes(b[4:6]), 'little', signed=True)
        return hx, hy, hz


    def ak_who_am_i(self):
        # 嘗試讀兩個位元組（有些資料表 WIA1/WIA2）
        try:
            b = self._ak_read_bytes_once(self.AK09916_WIA, 2)
            return tuple(b)
        except Exception as e:
            return ("ERR", str(e))
    
    def _ak_read_bytes_once(self, reg, length):
        self._write(self.REG_I2C_SLV0_ADDR, (self.AK09916_I2C_ADDR | 0x80) & 0xFF, bank=3)
        self._write(self.REG_I2C_SLV0_REG, reg & 0xFF, bank=3)
        self._write(self.REG_I2C_SLV0_CTRL, 0x80 | (length & 0x0F), bank=3)
        time.sleep(0.005)
        out = self._read(self.REG_EXT_SENS_DATA_00, length, bank=0)
        if length == 1 and isinstance(out, int):
            return [out]
        return out

    def ak_read_cntl2(self):
        b = self._ak_read_bytes_once(self.AK09916_CNTL2, 1)
        return b[0]


    def ak_set_mode_cont_100hz(self):
        self._mag_write_reg(self.AK09916_CNTL2, self.AK09916_MODE_CONT_100HZ)
        time.sleep(0.01)
        return self.ak_read_cntl2()

    def ak_stream_disable(self):
        # 關閉 SLV0，避免舊設定殘留
        self._write(self.REG_I2C_SLV0_CTRL, 0x00, bank=3)

    # -------- data reads --------
    def read_accel_gyro(self, in_mps2=True, in_rad=True):
        """
        Read and convert accelerometer and gyroscope data.

        Parameters:
            in_mps2 (bool): If True, return acceleration in m/s². Else, in g.
            in_rad (bool): If True, return angular velocity in rad/s. Else, in deg/s.

        Returns:
            dict: Converted sensor readings.
        """
        raw = self._read(0x2D, 12, bank=0)
        ax, ay, az, gx, gy, gz = struct.unpack(">hhhhhh", bytearray(raw))

        # Scale factors based on ±2g accel and ±250 dps gyro settings
        accel_g_per_lsb = 2.0 / 32768.0
        gyro_dps_per_lsb = 250.0 / 32768.0

        # Unit conversion constants
        g_to_mps2 = 9.80665
        deg_to_rad = math.pi / 180.0

        # Convert acceleration
        ax *= accel_g_per_lsb
        ay *= accel_g_per_lsb
        az *= accel_g_per_lsb
        if in_mps2:
            ax *= g_to_mps2
            ay *= g_to_mps2
            az *= g_to_mps2

        # Convert gyroscope
        gx *= gyro_dps_per_lsb
        gy *= gyro_dps_per_lsb
        gz *= gyro_dps_per_lsb
        if in_rad:
            gx *= deg_to_rad
            gy *= deg_to_rad
            gz *= deg_to_rad

        return {
            "ax": ax, "ay": ay, "az": az,
            "gx": gx, "gy": gy, "gz": gz
        }

    def read_mag(self):

        b = self.read_mag_raw_block()  # 9 bytes: [ST1, HXL, HXH, HYL, HYH, HZL, HZH, 0x17, ST2]
        hx = int.from_bytes(bytes(b[1:3]), 'little', signed=True)
        hy = int.from_bytes(bytes(b[3:5]), 'little', signed=True)
        hz = int.from_bytes(bytes(b[5:7]), 'little', signed=True)

        return {"mx": 0.15*hx, "my": 0.15*hy, "mz": 0.15*hz}


    def close(self):
        self.spi.close()

    def ak_soft_reset(self):
    # CNTL3 (0x32) soft reset = 0x01
        self._mag_write_reg(0x32, 0x01)
        time.sleep(0.01)
    
    def read_mag_raw_block(self):
        # 一定要讀 9 bytes，把 ST2 一起讀掉，否則資料會卡住
        b = self._read(self.REG_EXT_SENS_DATA_00, 9, bank=0)
        if isinstance(b, int):
            b = [b]
        return b
    
    def ak_stream_setup_from_st1(self):
        # 從 ST1(0x10) 起連續讀 9 bytes：ST1,HXL,HXH,HYL,HYH,HZL,HZH,0x17,ST2
        self._write(self.REG_I2C_SLV0_CTRL, 0x00, bank=3)  # 先關掉，避免殘留
        self._write(self.REG_I2C_SLV0_ADDR, (self.AK09916_I2C_ADDR | 0x80) & 0xFF, bank=3)  # read
        self._write(self.REG_I2C_SLV0_REG,  0x10, bank=3)  # ST1
        self._write(self.REG_I2C_SLV0_CTRL, 0x80 | 9, bank=3)  # enable + len=9
        time.sleep(0.003)
    
    def write_u8(self, reg, val, bank=0):
        """Write one byte to a register"""
        self._set_bank(bank)
        self.spi.xfer2([reg & 0x7F, val])

    def read_u8(self, reg, bank=0):
        """Read one byte from a register"""
        self._set_bank(bank)
        resp = self.spi.xfer2([reg | 0x80, 0x00])
        return resp[1]

