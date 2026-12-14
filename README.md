# Лабораторна робота № 6. Демо YOLOX-Nano

Скрипт відтворює [офіційне демо YOLOX](https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee/demo/ONNXRuntime) з англомовної статті [YOLOX: Exceeding YOLO Series in 2021](https://arxiv.org/abs/2107.08430v2). Під час першого запуску він завантажує зафіксований коміт авторів і ваги YOLOX-Nano з релізу `0.1.1rc0`, перевіряє SHA-256 ваг і запускає оригінальний `onnx_inference.py` з тестовим фото `assets/dog.jpg`. Код YOLOX розповсюджується за [ліцензією Apache 2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/LICENSE).

## Запуск у Windows

Потрібні Git, Python 3.11 і доступ до мережі для встановлення пакетів та першого запуску. Інференс виконується на CPU. Torch і TorchVision потрібні для імпортів у пакеті YOLOX.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_demo.py --score 0.30 --output demo_output_030
.\.venv\Scripts\python.exe run_demo.py --score 0.80 --output demo_output_080
```

У кожній папці результату зберігаються `dog.jpg` з рамками та `detections.json` з класами, оцінками і координатами. За порога 0,30 демо показало `dog` (85,5 %), `bicycle` (80,3 %) і `car` (79,8 %). За порога 0,80 залишилися `dog` і `bicycle`.
