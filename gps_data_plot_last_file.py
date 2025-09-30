import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pandas as pd
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import csv
import os
import glob

# === Find the latest log file ===
pattern = "*_accel_log.csv"
files = glob.glob(pattern)

if not files:
    raise FileNotFoundError("No log files found in the current directory!")

# 依照修改時間排序，取最新的一個
latest_file = max(files, key=os.path.getmtime)

# 從完整檔名中抽出時間戳 (去掉 "_accel_log.csv")
file_start = latest_file.replace("_accel_log.csv", "")
print(f"Using latest dataset: {file_start}")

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
plt.plot(accel2['timestamp'], accel2['ax2'], label='ax2')
plt.plot(accel2['timestamp'], accel2['ay2'], label='ay2')
plt.plot(accel2['timestamp'], accel2['az2'], label='az2')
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
plt.plot(gyro2['timestamp'], gyro2['gx2'], label='gx2')
plt.plot(gyro2['timestamp'], gyro2['gy2'], label='gy2')
plt.plot(gyro2['timestamp'], gyro2['gz2'], label='gz2')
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
plt.plot(mag2['timestamp'], mag2['mx2'], label='mx2')
plt.plot(mag2['timestamp'], mag2['my2'], label='my2')
plt.plot(mag2['timestamp'], mag2['mz2'], label='mz2')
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

# === Plot 9: GPS XY Plot ===
plt.figure()
plt.title('GPS XY Trajectory')
plt.plot(gps['x'], gps['y'], marker='o', linestyle='-')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.axis('equal')
plt.xlim([gps['x'].min()-100, gps['x'].max()+100])
plt.ylim([gps['y'].min()-100, gps['y'].max()+100])
#plt.xticks([-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8])
#plt.yticks([-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8])
plt.grid(True)
plt.tight_layout()
plt.savefig(f'{file_start}_plot2')
plt.show()

# === Plot 10: GPS Animation ===
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Set limits manually or based on data range
ax.set_xlim(gps['x'].min()-100, gps['x'].max()+100)
ax.set_ylim(gps['y'].min()-100, gps['y'].max()+100)
ax.set_zlim(bmp['altitude'].min() - 10, bmp['altitude'].max() + 10)

ax.set_title('3D GPS Animation')
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')
ax.set_zlabel('Z (meters)')

trail, = ax.plot([], [], [], lw=1, color='blue', label='Trail')
point, = ax.plot([], [], [], 'ro', label='Current Position')

def init():
    trail.set_data_3d([], [], [])
    point.set_data_3d([], [], [])
    return trail, point

def update(frame):
    if frame >= len(gps):
        frame = len(gps) - 1
    trail.set_data_3d(gps['x'][:frame], gps['y'][:frame], bmp['z'][:frame])
    point.set_data_3d([gps['x'].iloc[frame]], [gps['y'].iloc[frame]], [bmp['altitude'].iloc[frame]])
    return trail, point

ani = animation.FuncAnimation(
    fig, update, frames=len(gps), init_func=init, blit=True, interval=1e-6, repeat=False
)

plt.legend()
plt.show()


# === Print Out Data ===
# Print out Noise
print(accel.std())
print(accel2.std())
print(gyro.std())
print(gyro2.std())
print(mag.std())
print(mag2.std())
print(temp.std())
print(bmp.std())

summary_file = open(f"{file_start}_summary.csv", "w", newline='')
summary_writer = csv.writer(summary_file)
summary_writer.writerow(accel.columns)
summary_writer.writerow(accel.std())
summary_writer.writerow(accel2.columns)
summary_writer.writerow(accel2.std())
summary_writer.writerow(gyro.columns)
summary_writer.writerow(gyro.std())
summary_writer.writerow(gyro2.columns)
summary_writer.writerow(gyro2.std())
summary_writer.writerow(mag.columns)
summary_writer.writerow(mag.std())
summary_writer.writerow(mag2.columns)
summary_writer.writerow(mag2.std())
summary_writer.writerow(temp.columns)
summary_writer.writerow(temp.std())
summary_writer.writerow(gps.columns)
summary_writer.writerow(gps.std())
summary_writer.writerow(bmp.columns)
summary_writer.writerow(bmp.std())
summary_file.close()


# plot the dt
plt.figure(figsize=(12,8))
plt.plot(accel['timestamp'],accel['timestamp'].diff(),label='accel',marker='o')
plt.plot(accel2['timestamp'],accel2['timestamp'].diff(),label='accel2',marker='o')
plt.plot(bmp['timestamp'],bmp['timestamp'].diff(),label='bmp',marker='o')
plt.plot(gps['timestamp'],gps['timestamp'].diff(),label='gps',marker='o')
plt.plot(gyro['timestamp'],gyro['timestamp'].diff(),label='gyro',marker='o')
plt.plot(gyro2['timestamp'],gyro2['timestamp'].diff(),label='gyro2',marker='o')
plt.plot(mag['timestamp'],mag['timestamp'].diff(),label='mag',marker='o')
plt.plot(mag2['timestamp'],mag2['timestamp'].diff(),label='mag2',marker='o')
plt.plot(temp['timestamp'],temp['timestamp'].diff(),label='temp',marker='o')
plt.xlabel('timestamp')
plt.ylabel('dt')
plt.ylim([0,0.15])
plt.yticks([0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12])
plt.grid()
plt.legend()
plt.tight_layout()
plt.savefig(f'{file_start}_plot3')
plt.show()

# plot the dt
plt.figure(figsize=(12,16))
plt.subplot(9,1,1)
plt.hist(accel['timestamp'].diff())
plt.gca().set_title('accel')
plt.xlabel('dt')
plt.ylabel('counts')
plt.subplot(9,1,2)
plt.hist(accel2['timestamp'].diff())
plt.gca().set_title('accel2')
plt.xlabel('dt')
plt.ylabel('counts')
plt.subplot(9,1,3)
plt.hist(bmp['timestamp'].diff())
plt.gca().set_title('bmp')
plt.xlabel('dt')
plt.ylabel('counts')
plt.subplot(9,1,4)
plt.hist(gps['timestamp'].diff())
plt.gca().set_title('gps')
plt.xlabel('dt')
plt.ylabel('counts')
plt.subplot(9,1,5)
plt.hist(mag['timestamp'].diff())
plt.gca().set_title('mag')
plt.xlabel('dt')
plt.ylabel('counts')
plt.subplot(9,1,6)
plt.hist(mag2['timestamp'].diff())
plt.gca().set_title('mag2')
plt.xlabel('dt')
plt.ylabel('counts')
plt.subplot(9,1,7)
plt.hist(gyro['timestamp'].diff())
plt.gca().set_title('gyro')
plt.xlabel('dt')
plt.ylabel('counts')
plt.subplot(9,1,8)
plt.hist(gyro2['timestamp'].diff())
plt.gca().set_title('gyro2')
plt.xlabel('dt')
plt.ylabel('counts')
plt.subplot(9,1,9)
plt.hist(temp['timestamp'].diff())
plt.gca().set_title('temp')
plt.xlabel('dt')
plt.ylabel('counts')
plt.tight_layout()
plt.savefig(f'{file_start}_plot4')
plt.show()



# eah comparsion
# === Plot 1: Accelerometer ===
plt.figure(figsize=(24,12))
plt.subplot(3,3,1)
plt.gca().set_title('Accelerometer ax')
plt.plot(accel['timestamp'], accel['ax'], label='ax')
plt.plot(accel2['timestamp'], accel2['ax2'], label='ax2')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (m/s^2)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,2)
plt.gca().set_title('Accelerometer ay')
plt.plot(accel['timestamp'], accel['ay'], label='ay')
plt.plot(accel2['timestamp'], accel2['ay2'], label='ay2')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (m/s^2)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,3)
plt.gca().set_title('Accelerometer az')
plt.plot(accel['timestamp'], accel['az'], label='az')
plt.plot(accel2['timestamp'], accel2['az2'], label='az2')
plt.xlabel('Time (s)')
plt.ylabel('Acceleration (m/s^2)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,4)
plt.gca().set_title('Gyro gx')
plt.plot(gyro['timestamp'], gyro['gx'], label='gx')
plt.plot(gyro2['timestamp'], gyro2['gx2'], label='gx2')
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,5)
plt.gca().set_title('Gyro gy')
plt.plot(gyro['timestamp'], gyro['gy'], label='gy')
plt.plot(gyro2['timestamp'], gyro2['gy2'], label='gy2')
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,6)
plt.gca().set_title('Gyro gz')
plt.plot(gyro['timestamp'], gyro['gz'], label='gz')
plt.plot(gyro2['timestamp'], gyro2['gz2'], label='gz2')
plt.xlabel('Time (s)')
plt.ylabel('Angular Velocity (rad/s)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,7)
plt.gca().set_title('Magnetometer mx')
plt.plot(mag['timestamp'], mag['mx'], label='mx')
plt.plot(mag2['timestamp'], mag2['mx2'], label='mx2')
plt.xlabel('Time (s)')
plt.ylabel('Magnetic Field (uT)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,8)
plt.gca().set_title('Magnetometer my')
plt.plot(mag['timestamp'], mag['my'], label='my')
plt.plot(mag2['timestamp'], mag2['my2'], label='my2')
plt.xlabel('Time (s)')
plt.ylabel('Magnetic Field (uT)')
plt.legend()
plt.grid(True)

plt.subplot(3,3,9)
plt.gca().set_title('Magnetometer mz')
plt.plot(mag['timestamp'], mag['mz'], label='mz')
plt.plot(mag2['timestamp'], mag2['mz2'], label='mz2')
plt.xlabel('Time (s)')
plt.ylabel('Magnetic Field (uT)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f'{file_start}_plot5')
plt.show()
