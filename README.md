# UR5e Isaac 校正與邊緣路徑

獨立備份 repository，來源 `/home/n/ur5e_camera_ws`；原專案未修改。包含 OpenCV eye-to-hand、LRBO eye-to-hand、校正後 cube edge 路徑執行。

新增 [UR5e + D435 實機校正入口](real_robot/README.md)：ROS 2 手動採樣、ChArUco 求解、LRBO 深度擷取與既有 PREDATOR worker 離線求解。實機連線與精度尚待現場驗證。

| 用途 | 入口 |
|---|---|
| 布料辨識、路徑預覽與模擬抓取 | `./run_isaac.sh fabric` |
| 紙張滑動抓取 | `./run_isaac.sh paper` |
| OpenCV 校正 | `isaac_sim/ur5e_camera_scene_charuco_calibration.py` |
| LRBO 校正 | `isaac_sim/lrbo_eye_to_hand/run_lrbo_isaac.py` |
| 邊緣偵測與路徑執行 | `isaac_sim/lrbo_eye_to_hand/run_lrbo_cube_edge.py` |

## 布料辨識與繞線旋轉

```bash
./run_isaac.sh fabric
```

介面提供資料夾／模型選擇、啟用影像辨識、生成路徑及動作執行。預設使用 Isaac 相機與手臂的實際座標，不需舊手眼校正檔。白色布料替身為 50 × 25 cm，模型輸出還原為線段與角點；生成後先顯示路徑，按執行才移動。

目前動作為短邊法線方向的 45° 貼桌接近、閉合，再沿圓弧移動至末端 +Z 指向向內 3 cm 的參考線，接著位置與姿態一起繞線旋轉，在碰桌前停止（規劃保留 3 mm 間距）。布料仍是固定薄片替身，這是運動驗證。詳細設定與驗證見 [FABRIC_SLIDE.md](isaac_sim/lrbo_eye_to_hand/FABRIC_SLIDE.md)；紙張模式見 [PAPER_SLIDE.md](isaac_sim/lrbo_eye_to_hand/PAPER_SLIDE.md)。

辨識依賴外部 `/home/n/fabric_perception` 的 RGB-D 訓練程式、Python 環境與權重，未複製到此 repository。預設模型為 `custom_rgbd_eight_finetune_20261110` 的 `checkpoint_final.pth`；可在介面選擇相容的四通道模型。模型／Python 路徑設定見布料說明。

## 啟動指令

以下校正與邊緣入口已在目前環境測試正常。先進入專案，每次只啟動一個：

```bash
cd /home/n/eye-to-hand
```

OpenCV eye-to-hand 校正：

```bash
./run_isaac.sh opencv
```

LRBO eye-to-hand 校正：

```bash
./run_isaac.sh lrbo
```

邊緣偵測與路徑執行（可選已儲存的 OpenCV／LRBO 校正參數）：

```bash
./run_isaac.sh edge
```

Launcher 先切換至 Isaac 安裝目錄，清除外部 Python/native 路徑，並跳過未使用的 ROS 初始化。完整啟動紀錄保存在 `logs/`，不加入 Git。預設 Isaac 位於 `/home/neaf6000pro/isaacsim`，其他安裝位置可用 `ISAAC_PATH` 指定。

共用場景使用本 repository 的模型、校正資料與輸出資料夾，不再從原工作區載入。校正檔案內記錄的歷史路徑與證據維持原樣。

操作詳見 [cube edge 說明](isaac_sim/lrbo_eye_to_hand/CUBE_EDGE.md) 與 [LRBO 說明](isaac_sim/lrbo_eye_to_hand/README.md)。`src/` 保留共用 UR／Robotiq 模型與其授權，沒有複製巢狀 Git metadata。

既有 `calibration/`、LRBO `captures/`／`results/`、比較報告與執行診斷快照保留；新自動產生的 capture／路徑／執行記錄留在本機並排除 Git。generated USD、resolved URDF、Python cache、渲染快取與錄影也不加入 Git。

Isaac Sim 安裝、`/home/n/LRBO` 的客製內容與 PREDATOR 權重、Conda 環境屬外部依賴，尚未包含在此 repo；清單見 `backup/external_dependencies.txt` 與 `backup/lrbo_python_packages.json`。原始檔案校驗清單見 `backup/source_copy_manifest.json`。

## Git 備份

遠端 repository：<https://github.com/NN92002/eye-to-hand>，分支為 `main`。

```bash
git push origin main
```
