# U-Arm → UR5e 實機校正移動

不需要 Isaac。參考 `NN92002/ur5e_camera_ws` commit
`1516262cdb3547dc6171cf1b48f21fe6de2141db` 的
`isaac_sim/ur5e_camera_scene_recording.py::receive_uarm_udp()`。
來源：https://github.com/NN92002/ur5e_camera_ws/blob/1516262cdb3547dc6171cf1b48f21fe6de2141db/isaac_sim/ur5e_camera_scene_recording.py

## 架構

```text
U-Arm Feetech sender（外部專案）
  → localhost:5005 UDP JSON {"delta_deg": [d1,d2,d3,d4,d5,d6]}
  → uarm_control.py：實機/U-Arm 雙方當前姿態作零點，ID1–5 反向、ID6 同向
  → 按 Enter 送一筆 FollowJointTrajectory
  → UR ROS 2 driver 的 scaled_joint_trajectory_controller
  → 實體 UR5e

D435 RGB + CameraInfo + UR driver 的影像時間 TF
  → capture.py → core.py → T_base_camera
```

原版接收器的輸出是 Isaac articulation，不能直接連實機；本入口改接 ROS action。
這是校正用的分步控制，並非連續遙操作。不執行 Home，不移動夾爪。
啟動時只有預覽，`--execute` 才發送實機動作。
不沿用來源的固定起始角度、模擬軸向修正或碰撞處理。

## 執行

先安裝 ROS 2 Humble、UR ROS 2 driver，使用該台機器校正參數啟動 driver，
並在示教器執行 External Control。確認正確控制器已啟用：

```bash
source /opt/ros/humble/setup.bash
# source /你的UR_driver_workspace/install/setup.bash
ros2 control list_controllers
ros2 action list -t
ros2 topic echo /joint_states --once
cd /home/n/eye-to-hand
/usr/bin/python3 real_robot/uarm_control.py
```

本機 ROS Python 必須透過 source 載入。若 joint 名稱有前綴，使用 `--prefix`；
也可覆寫 `--joint-states`、`--action`、`--port`。

U-Arm sender 不包含在這兩個 repository。來源 README 指向外部
`LeRobot-Anything-U-Arm/src/uarm/scripts/Uarm_teleop/Feetech_servo/feetech_udp_sender.py`。
在實際安裝位置完成 U-Arm 校正後啟動 sender，目的地設為同機 `127.0.0.1:5005`，
先查該版本 `--help`；本入口接受來源的 `delta_deg` 封包，不依賴 Isaac。
不可同時啟動另一個佔用 UDP 5005 的接收器。

1. 固定相機、夾持校正方塊。保持 U-Arm 和 UR5e 靜止。
2. 輸入 `z` 再 Enter，將目前實機關節姿態與目前 U-Arm 增量配成起點。
3. 少量移動 U-Arm，按 Enter 預覽目標弧度；確認方向。
4. 結束預覽後，以以下命令重新啟動、重新按 `z`：

```bash
/usr/bin/python3 real_robot/uarm_control.py --execute --duration 4
```

5. 每次 Enter 只送一筆動作，等 Move complete 且手臂停穩，再於另一終端的
   `capture.py` 按 c 採樣。控制入口不會自動擷取。
6. `q` 退出並要求取消進行中的動作；示教器仍是現場停止與狀態確認介面。

超過 ±30° 的 sender 增量、非有限角度會拒絕並清除零點；不採用 unbounded 設定。
任一軸目標距離實機當前位置超過 10° 會拒絕，動作時間至少四秒。
按鍵時資料超過 0.5 秒未更新會拒絕並要求重新設零。
這些檢查不包含碰撞、奇異點、工作空間或機台專屬關節限制規劃；實機路徑需現場確認。
UDP 格式沒有 session/sequence，無法可靠辨識 sender 重啟；每次重啟 sender 必須重新按 z。
已送出的有限時長動作不會因 sender 斷線而自動取消。

## 棋盤格與驗證範圍

`capture.py` 現階段仍只支援既有單面 ChArUco；四面方塊的面別識別、
各面到共同方塊座標的轉換尚未實作，不能直接混合不同面的樣本。
校正使用 UR driver 回報的實際 TF，不使用 U-Arm 目標角度代替。

```bash
/usr/bin/python3 -m unittest discover -s real_robot -p 'test_uarm_control.py' -v
```

已用離線測試確認封包驗證、方向映射、角度單位與設零不跳動。
未連線機器人，尚未驗證實機控制器、軌跡執行及停止行為。
