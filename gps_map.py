import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pandas as pd
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import csv
import folium

# === File naming ===
file_start = '2025-09-30_14-01-19'
file_middle = ['_accel', '_accel2', '_gyro','_gyro2', '_mag','_mag2','_temp', '_gps','_bmp']
file_end = '_log.csv'

# === Load CSVs ===
# Load the GPS data file
gps = pd.read_csv(file_start + file_middle[7] + file_end)

# Extract latitude and longitude from the loaded DataFrame
latitude_list = gps['lat'].values
longitude_list = gps['lon'].values

# Combine latitude and longitude data into a list of (latitude, longitude) coordinates
# folium's PolyLine requires this format
points = list(zip(latitude_list, longitude_list))

# --- Core Steps ---

# 1. Initialize the map
# Set the center point to the average of your data points
center_lat = sum(latitude_list) / len(latitude_list)
center_lon = sum(longitude_list) / len(longitude_list)

# Create the map object
# tiles='OpenStreetMap' is the default, no API key is required
m = folium.Map(
    location=[center_lat, center_lon], 
    zoom_start=13,
    tiles='OpenStreetMap' 
)

# 2. Draw the GPS track (PolyLine)
# This connects all points in sequence
folium.PolyLine(
    points, 
    color="red", 
    weight=5, 
    opacity=0.8
).add_to(m)

# 3. Draw start and end markers (Optional)
# Mark the start point
folium.Marker(
    location=points[0],
    popup='<b>Start Point</b>',
    icon=folium.Icon(color='green', icon='play')
).add_to(m)

# Mark the end point
folium.Marker(
    location=points[-1],
    popup='<b>End Point</b>',
    icon=folium.Icon(color='red', icon='stop')
).add_to(m)

# 4. Save as an HTML file
m.save("my_gps_track_folium.html")

print("Map generated to file: my_gps_track_folium.html (using folium, no API key required)")