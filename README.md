# Audio8Voice

Windows 本機的繁體中文仿聲（零樣本聲音克隆）桌面工具。給一段參考音，就用 [Audio8 TTS Preview 0.6B](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.6b) 以那個聲音朗讀文字。附系統匣選單與本機 HTTP API，可以當其他程式的配音後端。

> **非官方專案**：本專案不是 Edge0 的官方專案，與 Edge0 沒有關係，也未經其認可。名稱中的「Audio8」只用來說明本工具使用的模型。

## 功能

- 匯入參考音（音檔或影片）或直接錄音，由 Whisper large-v3 自動轉錄，逐字稿可以修改
- 合成後直接試聽，或另存 WAV（44.1 kHz 單聲道）
- 語速 0.5～2.0 倍（ffmpeg atempo，音高不變）
- 角色預設（聲音加語速，最多 30 個），Ctrl+1～9 切換前 9 個
- 指定資料夾，掃描裡面的 .wav 當聲音庫
- 系統匣選單切換聲音與角色
- 本機 API，只聽 127.0.0.1:18301

## 和原版 Audio8 TTS 的差異

只共用模型權重，程式碼是另外寫的：

- 解碼：自寫的 CUDA graph 解碼迴圈（`decoder.py`），取樣順序與模型的 `modeling_arktts.py` 相同（top-k 50、top-p 0.95、溫度 0.8、RAS）
- 精度 fp16；長文自動切成 80 字以內的片段，片段之間留 0.2 秒
- 文字先用 OpenCC 轉成簡體再送進模型
- 參考音在 Whisper 斷句處截到 12 秒以內，編碼結果存成快取

## 需求

- Windows 11（只在 Windows 11 測試過）
- NVIDIA 顯示卡與 CUDA。程式固定用 GPU，沒有 CPU 模式
- Python 3.12（安裝時勾選 py launcher）
- ffmpeg，要能從 PATH 執行（變速與匯入音檔用）

在 RTX 4050 Laptop 6 GB 實測：模型載入後整張卡顯存 3224 MiB，合成時峰值 5620 MiB；3 個聲音各 3 句的 RTF 是 0.60～1.02。

## 安裝

套件要裝進 Python 3.12 本身（啟動器直接用它，不用虛擬環境）：

```powershell
py -3.12 -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
```

```powershell
py -3.12 -m pip install -r requirements.txt
```

下載模型（約 2.4 GB，放到 `model\`）：

```powershell
py -3.12 download_model.py
```

第一次轉錄參考音時，faster-whisper 會自動從 Hugging Face 下載 Whisper large-v3（約 3 GB）。

## 使用

- 執行 `start.bat`：開主視窗與系統匣圖示。第一次執行會先用 `relink_launcher.bat` 建立啟動器 `pythonw_audio8voice.exe`
- 執行 `stop.bat`：結束程式
- 沒選參考音時，用模型預設聲音
- 設定、匯入的錄音、參考音快取與 `app.log` 都存在程式旁的 `data\`

Python 升級或搬移後，重新執行 `relink_launcher.bat`。找不到 Python 3.12 時，先設定環境變數 `PYHOME` 為它的安裝資料夾。

## 本機 API

| 路徑 | 用途 |
|---|---|
| `GET /health` | 模型是否就緒、目前聲音 |
| `GET /voices` | 全部聲音（代號、名稱、分組、參考音是否已準備） |
| `POST /prepare` `{voice}` | 先轉錄與編碼某個聲音的參考音，之後第一句不用等 |
| `POST /import` `{path, name, replace?}` | 從本機音檔或影片新增聲音 |
| `POST /synthesize` `{text, voice?, speed?}` | 合成 WAV；沒給 voice 用目前聲音，speed 0.5～2.0 |
| `GET /presets` | 角色預設 |
| `POST /select` `{voice}` 或 `{preset}` | 切換視窗目前的聲音或角色 |

PowerShell 範例（文字用 UTF-8 送出）：

```powershell
$body = [Text.Encoding]::UTF8.GetBytes('{"text": "你好，這是測試。"}')
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:18301/synthesize -ContentType 'application/json' -Body $body -OutFile out.wav
```

## 負責任使用

- 只克隆你自己的聲音，或已經取得本人同意的聲音
- 公開合成的語音時，標示是 AI 合成
- 不要用來冒充他人、詐騙或製作誤導他人的內容
- 本專案不附任何聲音檔，參考音請自備有權使用的錄音

## 已知限制

- 只支援 NVIDIA CUDA；同時執行其他 GPU 程式（例如影像生成）時可能顯存不足而合成失敗
- 第一次使用某個聲音要先轉錄與編碼，實測約 27 秒，顯示卡忙時更久；可以先在視窗點一次該聲音，或呼叫 `/prepare`
- 參考音逐字稿由 Whisper 自動轉錄，沒有人工校對；有錯字時仿聲品質可能變差，可以在視窗修改後儲存
- 數字、英文、破音字沒有系統性測試，可能念錯
- 驗收只用 Whisper 反向轉錄檢查發音（字元錯誤率 0～3.1%），音色像不像沒有客觀量測
- 掃描資料夾只讀第一層的 .wav，不含子資料夾
- 視窗的語速只套用在視窗內的合成與另存 WAV；API 只在請求帶 `speed` 時才變速
- 自動測試不含 GUI 操作（視窗按鈕、對話框、快捷鍵、系統匣畫面）

## 測試

需要 ffmpeg，不需要 GPU 或模型：

```powershell
py -3.12 -m pip install pytest
```

```powershell
py -3.12 -m pytest tests
```

## 授權

- 本專案程式碼：Apache License 2.0（見 `LICENSE`）
- Audio8 TTS Preview 0.6B：Edge0 以 Apache License 2.0 釋出，不包含在本專案，由 `download_model.py` 下載
- Whisper large-v3（faster-whisper 版）：MIT
- 相依套件透過 pip 安裝，不包含在本專案；其中 pystray 是 LGPLv3，其餘是 BSD、MIT 或 Apache 授權
- 第三方聲明見 `NOTICE`
