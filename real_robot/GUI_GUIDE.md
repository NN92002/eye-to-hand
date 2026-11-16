# UR5e 手眼校正 GUI

新增「綠色沿邊」分頁，操作與驗證範圍見 [實機綠色沿邊任務](GREEN_EDGE_TASK.md)。
切換到此任務會結束 U-Arm 跟隨，再預覽、完整規劃，最後由獨立按鈕執行。

## 啟動

先退出舊的 `uarm_control.py`（q + Enter），再停止舊 sender／相機／採樣視窗。
這個 GUI 不會強制結束其他終端的程序；偵測到相同程序時會避免重複啟動。
若要整套由 GUI 管理，請先在示教器停止 External Control，再 Ctrl+C 結束舊 driver。

```bash
cd /home/n/eye-to-hand
./real_robot/start_gui.sh
```

啟動腳本會自行 source 本機 ROS 環境，使用 `/usr/bin/python3` 和 PyQt5。
開啟視窗本身不會啟動設備，也不會發送動作。

## 連線到跟隨

左側「設備與控制」預填現場設定：

- UR5e IP：192.168.1.30。
- 電腦 / External Control Host IP：192.168.1.100。
- U-Arm 原本的 USB by-id 路徑，可依實際裝置修改。
- 使用者目前設定：follow-speed 1000、follow-horizon 0.05、線性跟隨。
  這是名義參數，不是量測速度；先前異音仍需現場確認，參數上限不代表硬體可達速度。
- 回位為獨立操作：先按「① 回到儲存起點（會移動）」，到達 start_pose.json 的實測姿態且程序成功結束後，才解鎖「② 啟動 U-Arm 控制」。起點並非六軸歸零；開啟 GUI 本身不會移動。

回起點名義速度可在 GUI 設定 1–15°/s，預設 6°/s；與 U-Arm follow-speed 分開，仍受示教器速度縮放影響。修改只影響下一次回位，執行中鎖定此欄位。命令列使用 `--home-speed`，未指定則沿用 3°/s。

操作次序：

1. 按「啟動連線與相機（不跟隨）」。GUI 啟動 UR driver、U-Arm 只讀 sender、RealSense、採樣後端。
2. 示教器確認 External Control Host IP 為 192.168.1.100、port 50002，完成上電／解除煞車，手動按 Play。
3. 按「啟用 UR 軌跡控制器」。上方確認實機資料已連線、External Control 執行中、控制器 active。
4. 按「① 回到儲存起點（會移動）」，等待「回位完成」。此步不啟動 U-Arm 控制，也不需要 U-Arm sender。
5. 按「② 啟動 U-Arm 控制」。此步需要 sender 已啟動，不會再次回位。
6. 保持 U-Arm 靜止，按「設零並開始 / 恢復跟隨」。這一步才開始連續跟隨。

回位失敗、停止所有程序、連線失效、修改起點或啟動沿邊任務會清除回位許可；每次重新啟動 U-Arm 控制前需重新回位。回位途中停止／關閉視窗會要求取消回位動作。

正在控制時速度、horizon、插值及回起點設定會鎖定，避免畫面顯示的設定與已啟動程序不同。
若要更改，停止程序後再設定、重新啟動。
GUI 不會代替示教器解除錯誤或修改硬體速度百分比。

## 相機、棋盤格和拍攝

右側直接顯示影像、角點與座標軸；上方另顯示：

- 是否偵測到有效 ChArUco 角點。
- 角點數、重投影 RMS。
- 是否 READY（影像新鮮、影像時間 TF 已配對、抽樣姿態停穩、GUI 控制程序已初始化且不在回起點／停止中）。
- 已保存組數、保存結果與 session 資料夾。

移動到採樣姿態後，保持 U-Arm 不動，按 Enter 或「拍攝並記錄」：

1. 跟隨維持原狀，不送出 p、q 或 z，不會停止跟隨。
2. 採樣後端仍要求角點／影像／時間 TF 與之前 0.5 秒抽樣姿態穩定。
3. READY 時只送一次保存要求。若尚未停穩會等待，12 秒後逾時並明確顯示未保存原因。
4. 成功後顯示 Saved sample、資料夾與遞增組數；可直接移到下一姿態，不用重新設零。

Enter 在視窗前景、游標沒有編輯文字／數值欄位時觸發拍攝；長按不重複拍。
即使鍵盤焦點在機器人按鈕，Enter 也只會要求拍攝，不會誤觸啟動或設零。
編輯 IP、尺寸等欄位時 Enter 只處理輸入，不拍攝。

不停止跟隨不代表支援移動中標定；主手臂仍需保持不動約 0.5 秒。
採樣後端檢查 GUI 許可是否新鮮，不只依賴按鈕狀態；回起點、停止中、GUI 卡住時拒絕保存。
若偵測到外部 uarm_control.py，需先退出並改由 GUI 管理，以便記錄控制狀態。

左側「棋盤與採樣」預設：每面 5×5 格、方格 17 mm、編碼 12 mm、字典 auto、固定面 face_A。
「起始 Marker ID」預設 auto，首次完整展示該面時推定連續 ID 起點並固定；
本次實體板已確認為相容 DICT_4X4_1000、ID 2–13，也可手動填字典及起始 ID 2。
17 mm 只適用於五格棋盤本體共 85 mm、不含外圍白邊的情況。規格修改後須停止即時偵測再建立新 session。
目前仍固定使用同一實體面，未實作四面共同座標。

## 資料與求解

保存格式沿用 [即時採樣說明](LIVE_CALIBRATION.md)：
`real_robot/data/live_時間戳/sample_001/` 內有原始 RGB、角點疊圖、影像時間 TF、
CameraInfo、角點對應、有效時的對齊 depth 和診斷用 JointState。
另記錄 GUI 啟動的控制參數及拍攝時的跟隨／暫停狀態，不將它當作量測的實機速度。

至少 10 組後，「計算手眼外參」按鈕可用。建議 20–30 組不同位置和多軸旋轉，另留姿態獨立驗證。
「開啟本次資料夾」可查看影像與記錄，既有 session 不會被新 session 覆寫。

## 停止與重新啟動

- 「暫停跟隨」：送保持位置要求、撤除零點，恢復需重新設零。
- 「停止本視窗啟動的所有程序」：先停止跟隨程序，等它退出，再停止採樣、sender、相機及 driver。
- 關閉視窗同樣執行上述清理，等待 owned process group 結束。
- 程序啟動器先給正常退出／SIGINT 時間，再按需要對自己建立的 process group 發 SIGTERM／SIGKILL。
- 已在別的終端執行的程序不屬於本 GUI，不會被此按鈕停止。
- 軟體停止不等同硬體急停，異常或不受控動作仍使用現場示教器／急停。

若只需要使用已存在的 ROS driver／相機，GUI 會避免重開相同 launcher，並訂閱既有 topics；
這些外部程序仍需操作者從原終端管理。底部紀錄會顯示被略過的啟動、程序錯誤與拍攝拒絕原因。

## 驗證

```bash
QT_QPA_PLATFORM=offscreen /usr/bin/python3 -m unittest discover \
  -s real_robot -p 'test_calibration_gui.py' -v
/usr/bin/python3 -m unittest discover -s real_robot -p 'test_board_capture.py' -v
```

GUI 離線測試涵蓋啟動不移動、不停止跟隨拍攝、Enter 不觸發機器人按鈕、獨立回位解鎖控制、單次請求不重複、過期狀態拒絕、
外部控制拒絕、停止順序、參數隔離與 process group 清理。
隔離 ROS_DOMAIN_ID=177 的合成影像／TF 串接測試也通過，包含 GUI IPC 預覽、暫停許可與完整樣本保存。
本次未啟動實機 driver、U-Arm 或實體相機；仍需現場驗證硬體連線、GUI 操作與運動停止行為。

GUI 底部執行紀錄同步保存於 `logs/calibration_gui_日期時間_PID.log`，可追查拍攝請求、拒絕與成功路徑。只有按鍵不代表已保存，請以 Saved sample 和實際 sample_XXX 資料夾為準。
