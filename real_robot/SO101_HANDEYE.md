# SO-101 follower + RealSense D435 手眼校正

D435 固定在桌邊或上方，ChArUco 板剛性固定在 SO-101 的夾爪座上，隨手臂一起移動。輸出 `T_base_camera` 可把 D435 彩色光學座標中的公尺座標轉到 SO-101 的 `base_link`。原生深度點則使用 `T_base_depth`。式子中的 `T_a_b` 將 b 座標轉到 a。

## 準備

1. 在同一個 Python 環境安裝 [LeRobot SO-101 文件](https://huggingface.co/docs/lerobot/en/so101) 所用的 LeRobot 與 Feetech 支援，以及 `pyrealsense2`、NumPy 和含 ArUco 的 OpenCV。可執行 `python -c 'import cv2, pyrealsense2; print(cv2.aruco)'` 檢查影像相關套件。
2. 從 [TheRobotStudio 官方 SO-101 模型](https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.urdf) 下載 `so101_new_calib.urdf` 到執行目錄。FK 只讀取關節鏈，因此可只下載 URDF。先用 LeRobot 做伺服器零位與範圍校正，下列埠名和 ID 請改成實機值。採樣使用相同的 ID。`use_degrees=True` 讀取角度，再按 URDF 的各關節軸轉成弧度計算 FK。正式採樣前，比對幾個實際姿態與 URDF 模型，確認零位和轉動方向一致。
3. 在 `real_robot` 目錄產生標定板。範例為 5×5 個方格，每格 20 mm，marker 為 14 mm，使用 `DICT_5X5_250`。按程式顯示的寬度印出，量測實際的方格與 marker 邊長，再把公尺值帶入採樣指令。板面應平整。

```bash
lerobot-find-port
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=calib_arm
python so101_handeye.py board charuco.png --columns 5 --rows 5 --square 0.020 --marker 0.014
```

## 採樣與求解

採樣程式讀取關節位置，請先讓手臂處於可手動定位的狀態並支撐手臂重量。關閉任何占用同一序列埠的遙操作或控制程式。每次改變位置與朝向，待手臂和標定板靜止後按 Enter。建議採集 15–25 組，涵蓋工作範圍，並繞至少兩個不同的軸改變姿態。程式至少需要 10 組。輸入 `q` 結束。每組資料含偵測疊圖、角點、FK、原生深度與取樣資訊。可用 `--serial` 指定 D435 序號。

```bash
python so101_handeye.py capture calibration_run \
  --port /dev/ttyACM0 --id calib_arm --urdf so101_new_calib.urdf \
  --target-id wrist_board --columns 5 --rows 5 --square 0.020 --marker 0.014
python so101_handeye.py solve calibration_run
```

`calibration_run/result.json` 內含轉換矩陣和訓練樣本閉合誤差。校正使用 RGB 角點和對應彩色串流的內參做 PnP。需要時依 SDK 的畸變模型校正 RGB，並記錄 PnP 實際使用的內參。原生深度反投影後可直接套用 `T_base_depth = T_base_camera @ T_color_depth`。反投影時使用深度串流內參，並以 `depth_scale_m` 乘上 Z16 原始值取得公尺深度。[RealSense SDK 投影與串流外參](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)

## 驗證

保持底座、D435 與板架固定，使用相同採樣參數改存為 `validation_run`，採集 5–10 組未參與求解的姿態。比較平移與旋轉誤差的 RMS 和最大值。若外參將用於深度定位，再用基座中已量測的實體點確認整條深度轉換的誤差是否符合用途。

```bash
python so101_handeye.py validate validation_run --result calibration_run/result.json
```
