# 紙張角落滑動夾取（模擬原型）

啟動：

```bash
cd /home/n/eye-to-hand
./run_isaac.sh paper
```

沿用原 UR5e、Robotiq 2F-140、D435、桌面及已儲存 OpenCV／LRBO 校正選擇介面。先按 Home 將手臂移離相機視線，按 OPEN，再按 DETECT ONCE。確認四角與路徑後按 EXECUTE PATH；STOP 保持目前關節。

每次啟動隨機生成 A5 大小（210 × 148 × 0.5 mm）的綠色紙張替身，位置與平面旋轉隨機。RGB HSV 分割與四邊形輪廓找出四角，選最長邊的第一個角落。青線是從該角外側 40 mm、垂直所選邊移到角落的接觸路徑；橘線是 TCP 路徑；藍線是閉合時的 TCP 補償。姿態固定為工具軸對桌面 45°，水平投影指向紙內。接近階段從桌面上方下降，之後貼桌滑動與閉合，完成保持原位。

控制流程參考 https://github.com/thomasweng15/cloth-segmentation 中 `clothgrasp/scripts/grasp_actionserver.py` 的 approach → slide → close；本版本以 Isaac ArticulationController／Lula 取代 Sawyer／ROS MoveIt，沒有使用原專案的神經網路權重，也沒有複製其固定機器人座標。

相機定位使用已選擇的手眼外參、相機內參，以及已知桌面高度上的 ray/plane intersection。此版本沒有用深度估計桌面，也沒有用隨機紙張的生成座標決定角落。紙張 USD 姿態僅用於拒絕過期路徑。若相機／底座與校正時不同，拒絕執行。

以原 URDF collision geometry 找出最低的單側指墊支撐點。閉合時對 0～0.7 rad 每一步重算同一指墊的支撐點，以 `TCP = 接觸位置 − R × 支撐點` 補償。執行前檢查所有 IK、關節跳變／限位與插值幾何是否穿桌；僅選定指墊允許 0.5 mm 數值容差。以 quintic 插值限制關節速度、加速度與 TCP 速度；執行時檢查追蹤與接觸高度，超出容差停止。

## 目前限制

這是視覺與運動學原型：紙張是固定的視覺薄片，關閉其碰撞，沒有柔性紙張、摩擦、力控制或夾持成功判定。因此「閉合完成」只表示模擬控制序列完成，不表示抓起真實紙張。接觸使用幾何高度補償，未實作接觸力閉迴路。既有 GUI 仍有 Cube／edge 舊名稱。本機目前無 DISPLAY，NVIDIA 驅動也無法使用，尚未完成 Isaac 動態驗證；可用圖形與 GPU 環境後須檢查實際接觸與 IK 可達性。

離線驗證：

```bash
/usr/bin/python3 -m unittest discover -s isaac_sim/lrbo_eye_to_hand -p test_paper_slide.py -v
```
