# TesseraMap 🛰️ — «Космический детектив»

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

Интерактивная геоинформационная веб-система для семантической сегментации спутниковых снимков сверхвысокого разрешения на базе ансамбля нейросетей **YOLO26x** и **SegFormer-B5**.
<img width="1920" height="940" alt="{02876A56-8142-4C40-BF49-CCA28660AE5C}" src="https://github.com/user-attachments/assets/628e046f-658d-4873-9937-5d2a690aa0bb" />
<img width="1920" height="946" alt="{AFA01F55-8A69-4607-B257-107414313C6E}" src="https://github.com/user-attachments/assets/4b65da97-0503-480b-bae1-f9af27aceff9" />
<img width="1920" height="942" alt="test533" src="https://github.com/user-attachments/assets/f67479e2-4360-4f39-8cc9-468858cc554c" />

> 📌 **О проекте:**  
> Проект вдохновлён задачей **«Космический детектив» — учим компьютер находить объекты на спутниковых снимках** с образовательной платформы [Сириус.Лето](https://leto.sirius.online).  
> **Цель:** исследовать возможности современных архитектур компьютерного зрения (свёрточных сетей и визуальных трансформеров) в задаче распознавания ключевых классов земной поверхности (здания, дороги, водоёмы, растительность, поля) на реальных спутниковых снимках и предоставить удобный интерактивный веб-инструмент для анализа карты в реальном времени.

---

## 🔬 Исследование и выбор моделей

Подробный отчёт о процессе обучения, тестирования и подбора оптимального баланса моделей находится в файле:  
👉 **[Investigation.docx](Investigation.docx)**

### Основные выводы исследования:
- **YOLO26x-seg (mIoU ~55.9%)**: быстрый инференс, чёткие границы геометрических объектов (здания, прямые участки дорог), но слабая связность протяжённых природных зон.
- **SegFormer-B5 (mIoU ~61.4%)**: глубокий контекст благодаря механизму внимания (Self-Attention), уверенно выделяет лесные массивы, водоёмы и сложный рельеф, однако даёт слегка сглаженные контуры углов зданий.
- **Ансамбль (Weighted Logits Ensemble, 60% SegFormer + 40% YOLO)**: сочетает сильные стороны обеих архитектур, формируя наиболее точную и визуально чистую сегментационную карту местности.

---

## 🏗 Архитектура системы

Проект поддерживает два режима работы: **автономный** (веб-сервер + нейросети в одном процессе) и **распределённый** (лёгкий веб-шлюз + удалённый GPU-воркер через WebSocket-туннель):

```
  [ Пользователь в браузере / на смартфоне ]
                    │
                    ▼  HTTPS / HTTP
       ┌─────────────────────────┐
       │    Веб-шлюз (Gateway)   │
       │    gateway_server.py    │ ──> Проксирование тайлов карты
       │  Caddy / Reverse Proxy  │
       └────────────┬────────────┘
                    ▲
                    │ Исходящий WebSocket-туннель (/ws/worker)
                    │ (работает через любой NAT / серый IP)
                    ▼
       ┌─────────────────────────┐
       │   Вычислительный узел   │
       │        worker.py        │
       │    CUDA GPU + PyTorch   │
       │   YOLO26x + SegFormer   │
       └─────────────────────────┘
```

1. **Веб-клиент (SPA, Leaflet, HTML5/CSS3)**:
   - Интерфейс с поддержкой тёмной и светлой тем.
   - Динамическое разбиение карты на тайлы с мягким перекрытием (feathering blending) для устранения стыков.
   - Живая телеметрия (нагрузка GPU, VRAM, пинг, трафик, количество активных пользователей).
   - Адаптация под мобильные экраны (iOS / Android).

2. **Веб-шлюз (`gateway_server.py`)**:
   - Не требует GPU и PyTorch; работает на любом минимальном сервере (1 vCPU, 512 MB RAM).
   - Проксирует спутниковые тайлы через сервер.
   - Принимает запросы на сегментацию и пересылает их подключённому GPU-воркеру через обратный WebSocket-туннель.

3. **ML-воркер (`worker.py`)**:
   - Запускается на любой машине с видеокартой (CUDA) или CPU.
   - Не требует публичного IP или проброса портов (NAT Traversal).
   - Мониторит состояние GPU через NVML.

---

## 🚀 Инструкция по запуску

### Вариант 1. Автономный запуск (`server.py`)
Подходит для запуска веб-интерфейса и нейросетей на одной машине:

1. **Клонируйте репозиторий:**
   ```bash
   git clone https://github.com/itsKerchick/TesseraMap.git
   cd TesseraMap
   ```

2. **Установите зависимости:**
   ```bash
   python -m venv .venv
   # Windows:
   .\.venv\Scripts\activate
   # Linux:
   source .venv/bin/activate

   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Запустите сервер:**
   ```bash
   python server.py
   # или двойным кликом в Windows: run.bat
   ```
   При первом запуске недостающие веса моделей скачаются автоматически. После старта откройте браузер по адресу: `http://127.0.0.1:7861`.

---

### Вариант 2. Распределённый запуск (`gateway_server.py` + `worker.py`)

#### А. На веб-сервере (шлюз):
Подробная инструкция по установке на Linux-сервер с настройкой systemd и Caddy (авто-SSL) описана в **[DEPLOY.md](DEPLOY.md)**.
```bash
pip install -r requirements-gateway.txt
python gateway_server.py
```

#### Б. На вычислительной машине с GPU:
1. Установите зависимости из `requirements.txt` (`pip install -r requirements.txt`).
2. Запустите воркер, указав адрес шлюза и общий секретный токен:
   ```bash
   python worker.py --gateway wss://your-domain.com/ws/worker --token your_secret_token
   ```
   Либо настройте параметры в [run_worker.bat](run_worker.bat) и запустите его на Windows.  
   После сообщения `=== Успешно подключено к шлюзу TesseraMap ===` воркер готов обрабатывать запросы пользователей.

---

## 📦 Веса моделей (Weights)

Используемые модели сегментации:
- **YOLO26x**: `weights/yolo/best.pt` (~77 МБ)
- **SegFormer-B5**: `weights/segformer/model.safetensors` (~323 МБ) и `config.json`

При запуске `python server.py` или `python worker.py` веса проверяются и скачиваются **автоматически**.  
Также их можно загрузить заранее вручную одной командой:
```bash
python download_weights.py
```
Архив `Models_tessera.zip` скачивается напрямую из [облачного хранилища (Dropbox)](https://www.dropbox.com/scl/fo/tlmopc7m8ztcufy1cb7of/ALnVYS1YMse7pVmTnhtjYcA?rlkey=carjt86vleudkh35sf0vdf648&st=havn7ppz&dl=1) и распаковывается в `weights/yolo/` и `weights/segformer/`.

---

## 📄 Лицензия и материалы

- Лицензия: **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)**
- Исследование моделей: [Investigation.docx](Investigation.docx)
- Инструкция по развёртыванию на сервере: [DEPLOY.md](DEPLOY.md)
