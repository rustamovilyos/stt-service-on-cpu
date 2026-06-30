# STT Microservice — faster-whisper + FastAPI

Data annotation tool uchun CPU STT backend.
Tillar: **RU · EN · UZ** (va boshqa 90+ til avtomatik)

> v3: 20+ annotator concurrent ishlatishi uchun **model pool** qo'shildi —
> bir nechta `WhisperModel` instance parallel ishlaydi, navbat orqali
> boshqariladi. 5-10 parallel so'rovda ham <3s javob.

## Arxitektura

```
Annotator 1 ─┐
Annotator 2 ─┤                    ┌─ Model instance 1 (4 threads)
Annotator 3 ─┼─► Semaphore(8) ──► ├─ Model instance 2 (4 threads)
   ...       │   (queue if >8)    ├─ Model instance 3 (4 threads)
Annotator 10─┘                    └─ Model instance 4 (4 threads)
```

- **POOL_SIZE=4** — 4 ta mustaqil model instance, har biri 4 thread (16 core to'liq band)
- **MAX_CONCURRENT=8** — bir vaqtda 8 tagacha request qabul qilinadi, qolgani navbatda kutadi (503 emas)
- **`small` model** — annotatsiya uchun "birinchi qoralama" yetarli, `medium`dan ~2x tez. Annotatorlar baribir qo'lda to'g'irlaydi.

## Tezkor ishga tushirish

```bash
docker compose up --build -d

docker logs -f stt-service
# -> "Loading 4 x faster-whisper model instances: small ..."
# -> "  instance 1/4 loaded"
# -> "  instance 4/4 loaded"
# -> "All 4 instances loaded in 8.1s"

curl http://localhost:8010/health
```

## API

### POST /transcribe
```bash
curl -X POST http://localhost:8010/transcribe \
  -F "file=@audio.mp3" \
  -F "language=ru"          # ru | en | uz | auto
```

**Response:**
```json
{
  "text": "Transkript matni bu yerda",
  "language": "ru",
  "language_probability": 0.987,
  "duration_sec": 1.2,
  "inference_ms": 950,
  "queue_wait_ms": 250
}
```

`queue_wait_ms` — request necha ms navbatda kutgani (model bo'shashini
kutib). Bu metrika orqali real ishlash sharoitida bottleneck bormi-yo'qmi
kuzatish mumkin (frontend buni ko'rsatmasa ham, loglarda chiqadi).

### GET /health
```bash
curl http://localhost:8010/health
```
```json
{
  "status": "ok",
  "model": "small",
  "pool_size": 4,
  "available_instances": 3,
  "max_concurrent": 8,
  "compute_type": "int8",
  "cpu_threads_per_instance": 4
}
```
`available_instances` — hozir bo'sh turgan model soni. Doim 0 ga yaqin
bo'lsa — pool kichik, `POOL_SIZE`ni oshiring.

## Environment variables

| Var            | Default | Tavsif                                          |
|----------------|---------|--------------------------------------------------|
| DEFAULT_MODEL  | small   | HF model nomi yoki `MODELS_DIR` ichidagi local papka |
| MODEL_PATH     | --      | Local fine-tuned model papkasi (ustunlik beradi) |
| DEVICE         | cpu     | `cpu` yoki `cuda`                                 |
| COMPUTE_TYPE   | int8    | CPU uchun eng tez                                 |
| CPU_THREADS    | 4       | Har bir model instance uchun thread soni          |
| POOL_SIZE      | 4       | Nechta parallel model instance (RAM va core sonini hisobga oling) |
| MAX_CONCURRENT | 8       | Bir vaqtda qabul qilinadigan max request soni     |
| MODELS_DIR     | /app/models | Local model va HF cache papkasi               |

**MUHIM:** Dockerfile da `uvicorn --workers 1` qoldiring. Agar workers > 1
qilsangiz, har bir worker process o'zining alohida model pool ini yuklaydi
(masalan workers=2 + POOL_SIZE=4 = 8 model instance = ikki barobar RAM).
Concurrency workers orqali emas, ichki semaphore + pool orqali boshqariladi.

## Sizning serveringiz uchun sozlash (16 core, 5-10 parallel annotator)

Joriy default qiymatlar aynan shu profil uchun moslangan:
```yaml
POOL_SIZE: "4"        # 4 instance x 4 threads = 16 core to'liq
MAX_CONCURRENT: "8"   # peak load (5-10) ni qamrab oladi, biroz bufer bilan
COMPUTE_TYPE: int8
DEFAULT_MODEL: small
```

Agar real loadda `queue_wait_ms` doimiy yuqori chiqsa (masalan >1000ms):
- `POOL_SIZE`ni oshiring (lekin `CPU_THREADS`ni kamaytiring — jami core sonidan oshmasin)
- yoki `DEFAULT_MODEL: tiny` ga tushiring (sifat pasayadi, lekin tezlik oshadi)

## Modellar

| Model       | Hajm   | RAM (int8, 1 instance) | Sifat  | Tezlik (CPU) |
|-------------|--------|------------|--------|--------------|
| tiny        | 75 MB  | ~300MB     | past   | juda tez     |
| base        | 142 MB | ~500MB     | o'rta  | tez          |
| small       | 466 MB | ~1 GB      | yaxshi | tez (annotatsiya uchun tavsiya) |
| medium      | 1.5 GB | ~2.5GB     | juda yaxshi | o'rta |
| large-v3    | 3 GB   | ~4.5GB     | eng yaxshi | sekin |

**Eslatma:** `POOL_SIZE=4` bilan `small` model umumiy ~4GB RAM oladi.
`medium`ga o'tsangiz ~10GB kerak bo'ladi — `POOL_SIZE`ni 2 ga tushirish
kerak bo'lishi mumkin (concurrency pasayadi).

## Sizning fine-tuned modelni ulash

```yaml
environment:
  MODEL_PATH: "rubaistt-md-13-04-2026"
  DEFAULT_MODEL: "rubaistt-md-13-04-2026"
```

`transformers` formatidan CTranslate2 ga konvert:
```bash
ct2-transformers-converter \
  --model /path/to/your/whisper-model \
  --output_dir ./models/rubaistt-md-13-04-2026 \
  --quantization int8
```

## Annotation tool integratsiyasi uchun maslahatlar

- **Faqat RU/EN uchun ishlatiladi** dedingiz — frontend da til tanlovini
  aniq `ru`/`en` qiling, `auto` emas. Bu til aniqlash bosqichini o'tkazib
  yuboradi va tezroq javob beradi.
- **Timeout** frontend da kamida 5-6s qo'ying — `queue_wait_ms` peak paytda
  bir necha soniya bo'lishi mumkin.
- **Retry logikasi** kerak emas odatda — agar `MAX_CONCURRENT` to'lib
  ketsa, request kutadi (xato qaytarmaydi), shunchaki sekinroq javob beradi.
