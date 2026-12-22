# Back to Basics #3: Numerical Math Under the Hood of AI (4 PyTorch Production Failures)

Воспроизводимый бенчмарк к статье для конкурса Хабра × Yandex SourceCraft **«Сезон Back to Basics»**.

Скрипт `bench.py` без GPU за ~3,5 секунды воспроизводит 4 тихих сбоя инференса и обучения в PyTorch:

1. **Переполнение `float16` и поглощение мантиссы `bfloat16`:** `dot(1024 × 8.5^2) = 73 984 -> inf -> NaN`; сумма `100 000 × 0,01` в `bf16` встаёт на шаге 351 на значении `4,0` (ошибка `99,6%`) против `1000,98` (`0,10%`) у FP32 master-аккумулятора.
2. **Наивный `softmax` и кросс-энтропия:** `exp(12)` ломает `fp16`, `exp(90)` ломает `fp32` в `NaN`; `-log(stable_softmax([0, 110])[0])` даёт `inf` против точных `110,0` у `F.log_softmax`.
3. **Взрыв памяти `KV-cache`:** полная таблица для MHA (32 головы) vs GQA-4× (8 голов) vs MQA (1 голова) + реальные аллокации PyTorch `bfloat16` до 2048 МиБ с замером `VmRSS` в Linux.
4. **Масштабирование внимания `1/sqrt(d_k)`:** без делителя при `d_k = 1024` энтропия падает с `6,0` до `0,128` бит, `56,2%` строк `softmax` теряют градиент, а медианная норма `||∂L/∂S||` падает в `54,2×`.

## Запуск в одну команду

Требуется Python 3.11+ и `torch` (CPU-версии достаточно):

```bash
python3 bench.py
```

## Клонирование и воспроизведение / Clone & reproduce

```bash
git clone https://github.com/Quixyl-eng/ai-math-prod-failures.git
cd ai-math-prod-failures
pip install torch --index-url https://download.pytorch.org/whl/cpu   # если torch ещё не установлен
python3 bench.py
```

- Нужны Python 3.11+ и PyTorch (CPU-версии достаточно, GPU не требуется). Замер `VmRSS` читается из `/proc/self/status` (Linux).
- Скрипт перезаписывает `results.json` свежими результатами; графики статьи лежат в `charts/`.
- Численные результаты (пороги, шаги остановки, ошибки в %) детерминированы; время прогона зависит от машины.

---

*English:* clone the repo, install CPU PyTorch if needed, and run `python3 bench.py`. Results go to `results.json`; article charts are in `charts/`.
