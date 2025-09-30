import pandas as pd
import os
import matplotlib.pyplot as plt

file_path = r"H:\Python\Sensor Fusion Data 20250930"  # 用 raw string 避免反斜線轉義
data_dir = os.path.join(file_path, "data")

file_list = os.listdir(data_dir)
print(file_list)

window_size = 100
alpha = 0.2   # smoothing factor (smaller = more smoothing)

for file in file_list:
    file_path_in = os.path.join(data_dir, file)          # 原始檔案路徑
    file_path_out = os.path.join(file_path, file)        # 輸出到上層資料夾

    data = pd.read_csv(file_path_in)
    data['z'] = data['altitude'] - data['altitude'].iloc[0]
    #data['vz'] = data['z'].diff()/data['timestamp'].diff()
    #data['vz'][0] = 0
    #data['filtered_z'] = data['z'].rolling(window=window_size).mean()
    #data['filtered_vz'] = data['filtered_z'].diff()/data['timestamp'].diff()
    
    
    #data["lpf_z"] = data['z'].ewm(alpha=alpha, adjust=False).mean()
    #data['lpf_vz'] = data['lpf_z'].diff()/data['timestamp'].diff()

    data.to_csv(file_path_out, index=False)

    plt.figure(figsize=(12,4))
    plt.plot(data['timestamp'],data['z'])
    plt.xlabel('timestampe')
    plt.ylabel('z (meter)')
    plt.show()