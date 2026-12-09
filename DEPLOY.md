# Развёртывание TesseraMap: Веб-шлюз + Удалённый GPU-воркер

Данная архитектура разделяет веб-часть и тяжёлые вычисления на два узла:
1. **Веб-интерфейс и карта доступны 24/7**, даже когда вычислительный узел выключен. Пользователи всегда могут открыть сайт, подключить свой MapTiler API ключ и просматривать спутниковую карту.
2. **Вычислительный узел не требует белого IP или проброса портов (NAT/CGNAT traversal)**: ML-воркер (`worker.py`) сам открывает исходящее WebSocket-соединение (`/ws/worker`) к веб-шлюзу (`gateway_server.py`). Через этот туннель шлюз передаёт задачи на сегментацию и получает телеметрию GPU.

---

## Схема взаимодействия

```
  [ Пользователь в браузере ]
              │  HTTPS GET /
              ▼
    ┌──────────────────────────────────────────────┐
    │         Веб-сервер / Шлюз (Белый IP)         │
    │  Reverse Proxy: Caddy (авто-SSL)             │
    │  Шлюз: /opt/tesseramap/gateway_server.py     │
    │  • Раздача index.html, guide, favicon        │
    │  • Проксирование тайлов и проверка ключей    │
    │  • WebSocket Gateway: /ws/worker             │
    └──────────────────────┬───────────────────────┘
                           ▲
                           │ Исходящий WebSocket-туннель
                           │ (работает через NAT / серый IP)
                           │ wss://your-domain.com/ws/worker
                           ▼
    ┌──────────────────────────────────────────────┐
    │       Вычислительный узел (CUDA GPU)         │
    │  Файл: worker.py                             │
    │  • PyTorch: YOLO26x + SegFormer-B5           │
    │  • Мониторинг NVML (нагрузка GPU, VRAM)      │
    │  • Автоматический реконнект при обрывах      │
    └──────────────────────────────────────────────┘
```

---

## 1. Подготовка файлов на сервере

На сервере шлюза **не** нужны видеокарта, CUDA и PyTorch. Достаточно минимального сервера (1 vCPU, 512 MB – 1 GB RAM).

Разместите следующие файлы в рабочем каталоге на сервере (например, `/opt/tesseramap`):
- `gateway_server.py` — веб-сервер и WebSocket-шлюз
- `requirements-gateway.txt` — лёгкие зависимости шлюза
- `index.html` — главное SPA-приложение карты
- `guide.html` — веб-инструкция по получению ключа
- `guide_assets/` — изображения для веб-инструкции
- `favicon.ico`, `favicon.png`, `favicon.svg` — иконки сайта

Пример копирования через `scp`:
```bash
scp -r gateway_server.py requirements-gateway.txt index.html guide.html guide_assets favicon.* USER@YOUR_SERVER_IP:/opt/tesseramap/
```

---

## 2. Установка окружения на сервере (Debian / Ubuntu)

```bash
mkdir -p /opt/tesseramap
cd /opt/tesseramap

# Установка Python и venv
apt update && apt install -y python3 python3-venv python3-pip

# Создание виртуального окружения и установка зависимостей
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements-gateway.txt
```

---

## 3. Настройка системного сервиса Systemd

Создайте файл службы `/etc/systemd/system/tesseramap.service` (обязательно замените `change-me-secret` на ваш сложный секретный токен):

```bash
cat << 'EOF' > /etc/systemd/system/tesseramap.service
[Unit]
Description=TesseraMap Web Server & ML Gateway
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/tesseramap
Environment=PORT=7861
Environment=HOST=127.0.0.1
Environment=WORKER_SECRET=change-me-secret
ExecStart=/opt/tesseramap/.venv/bin/python gateway_server.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable tesseramap
```

---

## 4. Настройка Caddy (Reverse Proxy + Авто-SSL)

В **Caddy** поддержка WebSocket встроена по умолчанию в директиву `reverse_proxy`, а SSL-сертификаты Let's Encrypt / ZeroSSL выпускаются автоматически.

Откройте `/etc/caddy/Caddyfile`:
```bash
nano /etc/caddy/Caddyfile
```

Добавьте блок для вашего домена `your-domain.com`:

```caddyfile
your-domain.com {
    reverse_proxy 127.0.0.1:7861
}
```

Примените изменения в Caddy:
```bash
systemctl reload caddy
# или: caddy reload --config /etc/caddy/Caddyfile
```

---

## 5. Команды управления `tessera start` / `tessera stop`

Для удобного управления сервисом создайте скрипт `/usr/local/bin/tessera`:

```bash
cat << 'EOF' > /usr/local/bin/tessera
#!/usr/bin/env bash

case "$1" in
  start)
    echo "Запуск TesseraMap..."
    systemctl start tesseramap
    systemctl is-active --quiet tesseramap && echo "✓ TesseraMap успешно запущен!" || echo "✗ Ошибка запуска"
    ;;
  stop)
    echo "Остановка TesseraMap..."
    systemctl stop tesseramap
    echo "✓ TesseraMap остановлен."
    ;;
  restart)
    echo "Перезапуск TesseraMap..."
    systemctl restart tesseramap
    systemctl is-active --quiet tesseramap && echo "✓ TesseraMap перезапущен!" || echo "✗ Ошибка"
    ;;
  status)
    systemctl status tesseramap --no-pager
    ;;
  logs)
    journalctl -u tesseramap -f -n 50
    ;;
  *)
    echo "Использование: tessera {start|stop|restart|status|logs}"
    exit 1
    ;;
esac
EOF

chmod +x /usr/local/bin/tessera
```

### Доступные команды:
- `tessera start` — запустить сервер
- `tessera stop` — остановить сервер
- `tessera restart` — перезапустить
- `tessera status` — проверить статус и время работы
- `tessera logs` — смотреть живой поток логов в реальном времени

---

## 6. Запуск удалённого GPU ML-воркера

На машине с видеокартой установите зависимости из `requirements.txt` (`pip install -r requirements.txt`).

1. Укажите адрес вашего шлюза и тот же `WORKER_SECRET`, что задан в `tesseramap.service`:
   ```bash
   python worker.py --gateway wss://your-domain.com/ws/worker --token change-me-secret
   ```
   Либо отредактируйте `GATEWAY_URL` и `WORKER_SECRET` в `run_worker.bat` и запустите его на Windows.

2. При первом запуске веса моделей скачаются автоматически. После вывода в консоль:
   ```text
   === Успешно подключено к шлюзу TesseraMap ===
   ML-воркер готов принимать задачи на сегментацию.
   ```
   воркер готов принимать запросы на сегментацию от пользователей.

---

## 7. Полная деинсталляция (Удаление с сервера)

```bash
# 1. Остановить сервис и отключить его автозапуск
tessera stop
systemctl disable tesseramap

# 2. Удалить файл системной службы systemd
rm -f /etc/systemd/system/tesseramap.service
systemctl daemon-reload

# 3. Удалить исполняемую команду tessera
rm -f /usr/local/bin/tessera

# 4. Удалить блок your-domain.com из /etc/caddy/Caddyfile и перезагрузить Caddy
systemctl reload caddy

# 5. Удалить каталог проекта и виртуальное окружение
rm -rf /opt/tesseramap
```
