import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pandas as pd
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import csv


# === File naming ===
file_start = '2025-09-29_15-11-10'
file_middle = ['_accel', '_accel2', '_gyro','_gyro2', '_mag','_mag2','_temp', '_gps','_bmp']
file_end = '_log.csv'

# === Load CSVs ===
accel = pd.read_csv(file_start + file_middle[0] + file_end)
accel2 = pd.read_csv(file_start + file_middle[1] + file_end)
gyro = pd.read_csv(file_start + file_middle[2] + file_end)
gyro2 = pd.read_csv(file_start + file_middle[3] + file_end)
mag = pd.read_csv(file_start + file_middle[4] + file_end)
mag2 = pd.read_csv(file_start + file_middle[5] + file_end)
temp = pd.read_csv(file_start + file_middle[6] + file_end)
gps = pd.read_csv(file_start + file_middle[7] + file_end)
bmp = pd.read_csv(file_start + file_middle[8] + file_end)

# convert im2 the enu system
R_acc_gyro = np.array([[1,0,0],
                       [0,-1,0],
                       [0,0,1]])

R_mag = np.array([[-1,0,0],
                  [ 0,1,0],
                  [ 0,0,-1]])

def to_enu(acc2, gyro2, mag2):
    acc_enu  = R_acc_gyro @ acc2
    gyro_enu = R_acc_gyro @ gyro2
    mag_enu  = R_mag @ mag2
    return acc_enu, gyro_enu, mag_enu


# Transformation matrix for accel/gyro (flip Y)
R_acc_gyro = np.array([[1, 0, 0],
                       [0, -1, 0],
                       [0, 0, 1]])

# Transformation matrix for mg (flip Y)
R_mag = np.array([[-1,0,0],
                  [ 0,1,0],
                  [ 0,0,-1]])


# Apply transform
accel2_value = accel2[["ax2", "ay2", "az2"]].values
accel2_enu = (R_acc_gyro @ accel2_value.T).T

gyro2_value = gyro2[["gx2", "gy2", "gz2"]].values
gyro2_enu = (R_acc_gyro @ gyro2_value.T).T

mag2_value = mag2[["mx2", "my2", "mz2"]].values
mag2_enu = (R_mag @ mag2_value.T).T

# Create output DataFrame
out_accel2 = pd.DataFrame({
    "timestamp": accel2["timestamp"],
    "ax": accel2_enu[:, 0],
    "ay": accel2_enu[:, 1],
    "az": accel2_enu[:, 2]
})

out_gyro2 = pd.DataFrame({
    "timestamp": gyro2["timestamp"],
    "gx": gyro2_enu[:, 0],
    "gy": gyro2_enu[:, 1],
    "gz": gyro2_enu[:, 2]
})

out_mag2 = pd.DataFrame({
    "timestamp": mag2["timestamp"],
    "mx": mag2_enu[:, 0],
    "my": mag2_enu[:, 1],
    "mz": mag2_enu[:, 2]
})

# Write to CSV
out_accel2.to_csv(f"{file_start}_accel2_log_enu.csv", index=False)
out_gyro2.to_csv(f"{file_start}_gyro2_log_enu.csv", index=False)
out_mag2.to_csv(f"{file_start}_mag2_log_enu.csv", index=False)



# === Plot 1: Accelerometer ===
plt.figure(figsize=(20,12))
plt.subplot(4,2,1)
plt.gca().set_title('Accelerometer')
plt.plot(accel['timestamp'], accel['ax'], label='ax')
plt.plot(accel['timestamp'], accel['ay'], label='ay')
plt.plot(accel['timestamp'], accel['az'], label='az')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (m/s^2)')
plt.legend()
plt.grid(True)

# === Plot 2: Accelerometer2 ===
plt.subplot(4,2,2)
plt.gca().set_title('Accelerometer1')
plt.plot(out_accel2['timestamp'], out_accel2['ax'], label='ax2')
plt.plot(out_accel2['timestamp'], out_accel2['ay'], label='ay2')
plt.plot(out_accel2['timestamp'], out_accel2['az'], label='az2')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (m/s^2)')
plt.legend()
plt.grid(True)

# === Plot 3: Gyroscope ===
plt.subplot(4,2,3)
plt.gca().set_title('Gyroscope')
plt.plot(gyro['timestamp'], gyro['gx'], label='gx')
plt.plot(gyro['timestamp'], gyro['gy'], label='gy')
plt.plot(gyro['timestamp'], gyro['gz'], label='gz')
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.legend()
plt.grid(True)

# === Plot 4: Gyroscope 2 ===
plt.subplot(4,2,4)
plt.gca().set_title('Gyroscope2')
plt.plot(out_gyro2['timestamp'], out_gyro2['gx'], label='gx2')
plt.plot(out_gyro2['timestamp'], out_gyro2['gy'], label='gy2')
plt.plot(out_gyro2['timestamp'], out_gyro2['gz'], label='gz2')
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.legend()
plt.grid(True)

# === Plot 5: Magnetometer ===
plt.subplot(4,2,5)
plt.gca().set_title('Magnetometer')
plt.plot(mag['timestamp'], mag['mx'], label='mx')
plt.plot(mag['timestamp'], mag['my'], label='my')
plt.plot(mag['timestamp'], mag['mz'], label='mz')
plt.xlabel('Time (s)')
plt.ylabel('Magnetic Field (uT)')
plt.legend()
plt.grid(True)

# === Plot 6: Magnetometer2 ===
plt.subplot(4,2,6)
plt.gca().set_title('Magnetometer2')
plt.plot(out_mag2['timestamp'], out_mag2['mx'], label='mx2')
plt.plot(out_mag2['timestamp'], out_mag2['my'], label='my2')
plt.plot(out_mag2['timestamp'], out_mag2['mz'], label='mz2')
plt.xlabel('Time (s)')
plt.ylabel('Magnetic Field (uT)')
plt.legend()
plt.grid(True)

# === Plot 7: Altimeter ===
plt.subplot(4,2,7)
plt.gca().set_title('Altimeter')
#plt.plot(temp['timestamp'], temp['temp'], label='Temperature (�C)', color='orange')
#plt.plot(temp['timestamp'], temp['pressure'], label='Pressure')
plt.plot(bmp['timestamp'], bmp['altitude'], label='z(meter)')
plt.xlabel('Time (s)')
plt.ylabel('z (meter)')
plt.grid(True)
plt.tight_layout()

# === Plot 8: Temperature ===
plt.subplot(4,2,8)
plt.gca().set_title('Temperature')
plt.plot(temp['timestamp'], temp['temp'], label='Temperature (C)', color='orange')
plt.xlabel('Time (s)')
plt.ylabel('Temperature (C)')
plt.grid(True)
plt.tight_layout()
plt.savefig(f'{file_start}_plot1')
plt.show()

# eah comparsion
# === Plot 1: Accelerometer ===
plt.figure(figsize=(24,12))
plt.subplot(3,3,1)
plt.gca().set_title('Accelerometer ax')
plt.plot(accel['timestamp'], accel['ax'], label='ax')
plt.plot(out_accel2['timestamp'], out_accel2['ax'], label='ax2')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (m/s^2)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,2)
plt.gca().set_title('Accelerometer ay')
plt.plot(accel['timestamp'], accel['ay'], label='ay')
plt.plot(out_accel2['timestamp'], out_accel2['ay'], label='ay2')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (m/s^2)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,3)
plt.gca().set_title('Accelerometer az')
plt.plot(accel['timestamp'], accel['az'], label='az')
plt.plot(out_accel2['timestamp'], out_accel2['az'], label='az2')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (m/s^2)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,4)
plt.gca().set_title('Gyro gx')
plt.plot(gyro['timestamp'], gyro['gx'], label='gx')
plt.plot(out_gyro2['timestamp'], out_gyro2['gx'], label='gx2')
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,5)
plt.gca().set_title('Gyro gy')
plt.plot(gyro['timestamp'], gyro['gy'], label='gy')
plt.plot(out_gyro2['timestamp'], out_gyro2['gy'], label='gy2')
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,6)
plt.gca().set_title('Gyro gz')
plt.plot(gyro['timestamp'], gyro['gz'], label='gz')
plt.plot(out_gyro2['timestamp'], out_gyro2['gz'], label='gz2')
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,7)
plt.gca().set_title('Magnetometer mx')
plt.plot(mag['timestamp'], mag['mx'], label='mx')
plt.plot(out_mag2['timestamp'], out_mag2['mx'], label='mx2')
plt.xlabel('Time (s)')
plt.ylabel('Magnetic Field (uT)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,8)
plt.gca().set_title('Magnetometer my')
plt.plot(mag['timestamp'], mag['my'], label='my')
plt.plot(out_mag2['timestamp'], out_mag2['my'], label='my2')
plt.xlabel('Time (s)')
plt.ylabel('Magnetic Field (uT)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,9)
plt.gca().set_title('Magnetometer mz')
plt.plot(mag['timestamp'], mag['mz'], label='mz')
plt.plot(out_mag2['timestamp'], out_mag2['mz'], label='mz2')
plt.xlabel('Time (s)')
plt.ylabel('Magnetic Field (uT)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f'{file_start}_plot5')
plt.show()
