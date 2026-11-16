# 實機綠色沿邊任務

使用這次 25 筆校正的候選 `T_base_camera`，不使用 Isaac 執行環境。
物體可為平面綠色方格或有可見綠色上表面的方塊；目前只選一條可見輪廓邊，
不將陰影或任意內部線條當成實體稜邊。第一版只懸空，不接觸／施力。

## 使用前

- 移除棋盤格方塊，夾爪空夾並閉合，不能另外夾筆或探針。
- 工具碰撞模型沿用模擬的 Robotiq 2F-140 閉合幾何；TCP 由參考設定 250 mm 減少 20 mm，tool0 → tip 為局部 `[0,0,0.230]` 公尺。此值尚未實測確認。
  此位移由原 URDF 計算，未把模擬世界原點／手臂基座修正套到實機。
- 相機和手臂基座須維持校正時的固定安裝。
- 這次候選外參的同批內部一致性為 10.85 mm／1.87°，未經獨立精度驗證，
  所以預設尖端高於邊緣 50 mm、最低可設定 10 mm。這不是接觸邊緣的精度保證。
- 清空手臂運動區，先檢查預覽，不使用先前有異音的設定來驅動沿邊。

## GUI 操作

重新開啟最新版 GUI：

```bash
cd /home/n/eye-to-hand
./real_robot/start_gui.sh
```

1. 「設備與控制」→「啟動連線與相機」。示教器按 Play 執行 External Control，再啟用 UR 軌跡控制器。
   沿邊任務不需要啟動 U-Arm 跟隨。
2. 放置一個綠色目標，讓其中一個上表面邊緣與附近桌面在影像中清楚可見。
3. 切到「綠色沿邊」，外參預填這次 session 的 `inspection/capture_audit.json`。
   若另外求解成正式結果，也可指定含 frame 定義的 `result.json`；它仍不代表已完成獨立精度驗證。
4. 按「啟動綠色預覽」。GUI 會先結束本視窗管理的 U-Arm 控制與棋盤採樣，
   再啟動 RGB-D 任務和只做規劃的 MoveIt，保持 driver／相機。
   外部終端的跟隨程序需自行退出；不能兩個來源同時控制。
5. 邊緣編號預設 -1，自動選畫面中點最高的外輪廓邊緣。按「偵測 / 凍結邊緣與 3D 路徑」。仍需通過深度頂面檢查；0–7 可手動選取。
   預設 0 是最長可見輪廓邊；修改編號後再偵測，可選其他邊。
6. 核對紅線（物體邊）、青線（夾爪尖端路徑）、橘線（tool0 路徑），以及左側 Base 座標。
   若選到垂直側面、深度不足或超出初始工作區，程式拒絕產生動作。
7. 按「完整路徑規劃（不移動）」。只有全路徑成功才開放執行。
8. 實際確認夾爪閉合、無夾持物、預覽與現場空間相符，勾選工具／路徑確認。
   按「執行低速沿邊路徑」才送出實機軌跡。
9. 路徑為：OMPL 搜尋無碰撞路線到懸空起點 → 固定姿態直線沿邊 → OMPL 搜尋路線到高處離場點。
   進場與離場允許繞行及改變工具姿態，不再強制從目前姿態垂直上抬。
   此版不做模擬末段的貼邊原地旋轉，也不自動夾爪動作。
10. 「停止沿邊動作」要求取消正在執行的軌跡；緊急情況仍使用示教器／硬體急停。

Enter 在沿邊模式只會重新偵測／預覽，永遠不會開始執行。
更改 Hue、懸空高度、工具傾角或外參需先關閉任務再重啟；邊緣編號可在非動作中修改。
目標移動、深度變化或遮擋後必須重新偵測與規劃。

## 路徑參數與限制

- 沿邊尖端名義速度 5 mm/s、關節名義速度 0.08 rad/s、關節加速度設定 0.15 rad/s²，
  並用連續速度的分段三次 Hermite 曲線重定時，在任務階段邊界停穩。
- 與 `--follow-speed 1000` 完全獨立；不使用主從遙操作參數執行視覺路徑。
- 懸空 10–200 mm，工具傾角預設 45°，沿用模擬的局部工具軸與 roll 軸。
- 深度不是取輪廓外側的背景值，而是內側表面 RANSAC 3D 平面與原始邊緣像素射線交點。
  使用實際 K/D 去畸變；至少 75% 近邊深度在平面 3 mm 內且兩端有支持才通過。
- 綠色物體邊長目前接受 20–300 mm；兩端各內縮 5 mm 避免角落噪聲。
- 只接受近水平上表面；法向與 Base Z 相差超過 25° 的側面不執行。
- 初始工作區：tip XY 半徑 <=0.95 m、Z 0.02–1.1 m，tool0 Z 0.02–1.3 m。
  能通過此範圍不代表必然可達，仍必須通過全路徑 IK 和碰撞檢查。

## 規劃與控制

`start_edge_moveit.py` 讀取當前 UR driver 的 `/robot_description`，保留該機台的校正運動鏈，
另加入原模擬 URDF 在閉合狀態的夾爪碰撞幾何；先確認模型 FK 與實機 TF 在 2 mm／0.5° 內。
不直接使用模擬 UR5e 的名義運動學取代實機校正。

MoveIt 僅規劃，停用 MoveAction／ExecuteTrajectory 能力；實機動作只有在 GUI 明確按執行後，
由任務節點向既有 `scaled_joint_trajectory_controller/follow_joint_trajectory` 送一次完整軌跡。
使用 MoveIt 的 [碰撞感知 IK 介面](https://github.com/moveit/moveit_msgs/blob/ros2/msg/PositionIKRequest.msg)
和狀態有效性檢查，沿邊段逐 2 mm／0.5° 求解；每段再檢查關節插值中的額外位置。
進場與離場使用 `/plan_kinematic_path` 的 OMPL RRTConnect 位姿目標規劃，
每段允許 8 秒、3 次規劃嘗試；目標位置球半徑 1 mm、姿態各軸容差 0.005 rad。
回傳路徑保留原關節角繞行方向，細分至最大單軸間距 1°，再檢查每段額外插值位置的碰撞。
整體仍受 90 秒期限限制，檢查採離散採樣，不是連續碰撞保證。
目前狀態、路徑或終點不合法即拒絕，不使用無碰撞限制的診斷 IK 解來執行。
沿邊失敗仍停止，本版尚未自動回溯嘗試其他進場終點分支。
解算失敗、分支跳變 >8°、限位超出、沿邊模型尖端偏差 >3 mm 就拒絕動作。
3 mm 是運動學模型內路徑檢查，**不是實機絕對精度**。

碰撞場景包含量測的近水平桌面與綠色物體保守盒、手臂和閉合夾爪。
這不是完整環境建圖，遮住或未入鏡的障礙物不會自動建模，需現場清空空間。
桌面估計目前假設 Base 原點附近的近水平安裝面；若桌面高度或安裝方式不同會拒絕，需調整模型。

執行前要求目標未移動、深度未改變、計畫未超過 60 秒、手臂仍在規劃起始姿態、
U-Arm 控制程序已退出，以及 External Control／速度縮放訊息有效。
執行中目標被遮擋／移動、深度改變、回報失效或程式退出，會要求取消軌跡。
不保證軟體取消等同硬體立即停止，請保留示教器停止介面。

## 資料保存

每次建立 `real_robot/edge_tasks/edge_時間戳/`：

- `calibration_source.json`：外參來源、frame、同批一致性指標，明確保留未獨立驗證標記。
- `preview_001/color.png`、`preview.png`、`green_mask.png`：原始影像與預覽。
- `depth_camera.npz`：對齊深度、K/D、T_base_camera。
- `path.json`：影像邊緣、相機／Base 邊緣、tip/tool0 路徑與工具定義。
- `preflight.json`：完整規劃點數、預估時間及低速設定，另存 `detours`、
  `joint_positions_rad`（順序為控制器六軸 JOINTS）、`tip_path_base_m`，含完整進出場路徑。
  影像上的青線仍是沿邊作業段，不是進出場繞行預覽。

任務輸出已排除於 Git 之外。

## 本機 MoveIt 關閉相容性

本機安裝的 MoveIt 在正常卸載外掛時會出現第三方退出崩潰。
只做規劃的 C++ worker 因此放在獨立程序群組；關閉它時直接結束並回收該 worker，
避開有問題的外掛析構路徑。它沒有機器人執行能力，實機取消由任務程序處理。
GUI 關閉時仍先等待沿邊／跟隨控制程序退出，再停止規劃器和 driver。
這是本機退出相容性處理，並非修復上游 MoveIt 外掛本身。

## 驗證範圍

綠色分割、邊緣背景深度拒絕、已知 3D 方格、模擬 tip offset、閉合工具碰撞模型、
重定時速度／加速度邊界與 GUI 控制互斥測試通過。
隔離 ROS 的合成 RGB-D 預覽／路徑匯出、MoveIt 全路徑預檢與假 action server 串接已測試。
**尚未執行實機沿邊動作；第一次只做懸空、低速、現場監看驗證。**

空場試跑：先保留方塊完成偵測與完整規劃，核對青色尖端路徑與方向；再移開方塊，勾選「空場試跑」及工具確認，按執行。此模式只取消目標變動停止條件，保留凍結碰撞場景、相機新鮮度、硬體狀態與低速限制。相機和桌子必須保持原位；預先規劃超過 60 秒需重新規劃。

## 無碰撞繞路版本驗證

離線測試使用真實 ROS 訊息與假規劃／IK／碰撞服務，涵蓋進場、沿邊、離場串接，
規劃失敗、碰撞拒絕後舊軌跡撤銷、路徑細分與關節順序，以及低速重定時。
這不等於實際 OMPL 服務或實機驗證；本次沒有移動手臂。

```bash
source /opt/ros/humble/setup.bash
cd real_robot
/usr/bin/python3 -m unittest test_edge_motion_timing test_edge_routing -v
```

啟動綠色預覽會自動啟動 RealSense RGB、對齊深度；已有本 GUI 相機時沿用，偵測到外部相機啟動程序時不重複啟動。GUI 開啟時外參預設為最新 session 的 result.json；無正式結果時才回退到 capture_audit.json。

忽略碰撞診斷：先偵測凍結邊緣，再按「忽略碰撞診斷（只預覽，不可執行）」。紫色線為不做碰撞過濾的 IK 取樣尖端位置，包含直線接近與沿邊段；不是 OMPL 繞行，也不是可執行軌跡。若中途 IK 無解，僅顯示已求出的部分並註明失敗。診斷會清除既有執行軌跡，結果不會解鎖執行；需另外通過完整碰撞規劃。輸出 diagnostic_preview.json 與 diagnostic_overlay.png。

TCP 由 green_edge.py 的 TCP_OFFSET_TOOL0_M 統一供路徑、IK、尖端檢查使用；變更後須重啟 GUI 並重新偵測／規劃。舊影像、校正結果、路徑檔保留原值，不回寫；本設定不修改示教器 TCP 或夾爪碰撞幾何。

## UR5e 路徑求解方法（2026-11-05）

只變更綠色邊緣任務；U-Arm 的角度差跟隨、回位與啟動流程保持原樣。

參考 SO101_based_UR5e_tp 的 warm-start、阻尼最小平方與多初始解策略，由 damped_ik.py 對本機校正 URDF 求解。以完整旋轉向量誤差計算方向，成功門檻為位置 1 mm、旋轉 0.5°，並檢查實際 URDF 關節範圍。沒有沿用參考程式可接受數公分近似位置的判定。

接近／退離先取得通過 MoveIt 碰撞狀態檢查的 IK 關節解，再用該關節目標呼叫 OMPL RRTConnect，避免由 OMPL 重複抽樣笛卡兒目標姿態；工作段用上一點為初始解逐點求阻尼 IK，保留 8° 關節跳變、中間碰撞、FK 與沿邊偏差檢查。完整成功才建立可執行軌跡。

忽略碰撞診斷也改用阻尼 IK，但仍只是不可執行的影像預覽。換方法不保證不可達中間姿態有解；實機執行前仍需新的完整規劃。

求解器在固定阻尼迭代停滯時，會使用有關節上下限的 trust-region least-squares 備援並增加不同分支的初始解；成功仍須滿足 1 mm / 0.5° 及碰撞檢查。退離尖端高度設為工作路徑最高點上方 80 mm，不再複製遠處起始姿態的高度。診斷預覽採關節插值接近及笛卡兒沿邊，不會產生可執行軌跡。規劃失敗時會保存 latest_planning_failure.json，包含當時關節角度與目標，供精確重現。

## 傾斜方向與速度

GUI 新增「反向傾斜」，預設勾選，以修正先前 45° 朝錯側；取消則恢復原側。保持邊緣尖端路徑不變，重算 tool0 位置與姿態，必須重新通過完整碰撞規劃。

「沿邊速度」及「接近／退離速度」分別設定尖端名義速度預算，0–1000 mm/s，預設皆 5（0 會禁止完整規劃與執行；不是即時暫停按鈕）；「路徑關節速度上限」1–15°/s，預設 4.6。不同段落使用對應速度，仍受加速度、關節上限及示教器速度縮放限制，因此不是恆定的實際 TCP 速度。沿邊速度與 U-Arm follow-speed 無關。

需先結束沿邊任務再修改參數，重啟預覽並重新偵測、完整規劃；執行中的軌跡不會即時變速。命令列選項為 --reverse-tilt、--edge-speed（mm/s）、--travel-speed（mm/s）、--joint-speed（deg/s），設定會寫入 path.json 的 motion_limits 與規劃報告。

深度平面改用頂面方向引導 RANSAC：從相機到 Base 的轉換取得水平頂面法向，排除明顯側面候選。允許頂面內點比例至少 60%（原 75%），點距平面仍限制 3 mm；要求至少 60 點、足夠平面寬度、兩端深度支撐及擬合 RMS 不超過 3 mm。未提供完全跳過深度有效性的實機執行選項。

## 連續通過路徑點（2026-11-06）

完整規劃不再要求每個密集取樣點都停下。中間點使用保形共享速度，起點、沿邊起點、沿邊終點及最後退離點速度為零；軌跡提供位置及速度，讓控制器使用對應三次 Hermite 插值，不提供加速度欄位。

時間安排以每段三次多項式的速度極值與加速度端點極值驗證關節上限和 0.15 rad/s² 加速度上限。必須重新檢查實際曲線的碰撞、關節範圍、尖端工作空間、沿邊偏差及方向；檢查採每段至少四分點、最大單關節參數行程 0.25° 的細分。尖端速度以細分檢查估計並留 10% 裕量做時間縮放，並非連續碰撞或全環境安全證明。若曲線檢查失敗，拒絕執行，不能沿用原折線的通過結果。

規劃報告記錄 timing、previous_stop_go_duration_sec、continuous_curve_checked_samples。需重啟 GUI、重新偵測和完整規劃才會使用新時間安排；不修改既有執行中的軌跡。

## 手動誤差補償

在 GUI 設定 Base X/Y/Z（mm，±100）及 Base Rx/Ry/Rz（度，±30），正值依 UR Base 軸與右手規則；Z 正值向上。所有預設為 0。旋轉使用固定 Base 軸，先 Rx 再 Ry 再 Rz，即 Rz @ Ry @ Rx；繞未補償尖端路徑的中點旋轉整條工作路徑與工具方向，再施加 Base 平移。tool0 位置依補償後的尖端和 230 mm TCP 重新計算。

按「套用補償並重新偵測（不移動）」後重新產生預覽；需重新完整規劃、核對並勾選確認才能執行。動作中不能調整。修改欄位會取消執行確認，若預覽中的補償與介面不一致則拒絕執行。歸零按鈕只清空欄位，仍需再套用。

補償只作用於本次工作路徑，不修改手眼校正矩陣、UR 安裝校正、示教器 TCP 或實際障礙物位置。原始邊緣與 nominal_tip_base_m 保留；compensation 記錄參數、座標系、旋轉中心。套用值保存於這次 path.json，GUI 關閉後不自動回載。碰撞、工作空間、沿邊幾何與 IK 檢查均在補償後重做。

GUI default extrinsics: `/home/n/eye-to-hand/real_robot/data/11062/result.json`. The interface, tooltips and GUI-generated log messages are now in English. Restart the GUI to apply these changes; active processes keep their existing arguments.

## Live camera during execution

The camera stays active throughout the edge task. The preview now renders fresh RGB frames instead of replaying the frozen detection overlay. Detection/path geometry stays frozen until an explicit re-detection; live video does not re-target the robot.

Cyan shows the work-tip path, blue the complete collision-checked plan, orange the tool0 path, and green the TF-projected TCP marker and recent trail. Magenta denotes diagnostic-only paths. Use “Show path and TF TCP on live camera” to hide or show overlays without changing robot commands.

The measured marker uses base→tool0 TF at the displayed image's exact timestamp plus the configured TCP offset. The display selects a recent synchronized RGB-D frame with matching TF, otherwise it continues live video and marks TF unavailable. This is a calibration-based projection, not an independent camera measurement of the physical fingertip. Camera freshness and execution interlocks remain active.

2026-11-06: TCP shortened from 250 mm to 230 mm at user request. Planning, pose checks and live TF projection share TCP_OFFSET_TOOL0_M. Restart the GUI and rebuild plans; old session outputs keep their original TCP. Pendant TCP and collision geometry are unchanged.

## Current GUI / CLI defaults (2026-11-06, latest tested settings)

Source: calibration_gui_20261106_123041_283178.log / 12:31:15 startup and preview_004/path.json in edge_20261106_123116_432104.

- Extrinsics: /home/n/eye-to-hand/real_robot/data/11062/result.json
- Clearance: 20 mm; tilt: 45 degrees; reverse tilt enabled.
- Nominal edge / travel speed: 1000 / 1000 mm/s; joint limit: 15 deg/s.
- Compensation XYZ / RxRyRz: all zero; TCP remains local +Z 230 mm.
- Automatic top edge (-1); green hue 40–85.

These are the last tested settings, not a claim of a valid collision-free route at every target. Execution confirmation and empty-space trial are never auto-enabled. CLI accepts --no-reverse-tilt to explicitly disable the default reverse tilt.

Collision proxy padding (2026-11-06): table top +5 mm (previously +15 mm), object XY +10 mm per side (previously +25 mm), object Z +5 mm (previously +15 mm). Table footprint padding remains +20 mm. Measured geometry, self-collision and table collision checks remain enabled. Replaying the last failed scene still rejects the approach; reducing padding alone did not make that pose valid.

Current additional padding: object XY +5 mm per side, object Z +3 mm, table top +3 mm (reduced from 10/5/5 mm at user request). Table footprint expansion remains +20 mm. Measured object extents, robot meshes, self-collision and table checks remain unchanged. This does not enable intentional tool/table contact; rebuild the full plan after restarting the edge task.

Latest successful defaults (2026-11-06): source session edge_20261106_124806_561027/preview_002, GUI log 12:49:47 “Completed; lifted away from edge”. Clearance 30 mm, tilt 45 degrees with reverse tilt, nominal edge/travel 1000/1000 mm/s, joint limit 15 deg/s, zero compensation, TCP 230 mm, hue 40–85 and automatic top edge. Extrinsics remain data/11062/result.json. The successful run used explicit empty-space trial confirmation; this checkbox and execution confirmation remain off at startup.
