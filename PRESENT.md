# راهنمای جامع ارائه و مطالعه‌ی پروژه‌ی **SQL-Sniffer**

> **راهنما برای هوش مصنوعی (AI Context):**
> این فایل خلاصه‌ی دقیق، فنی و به‌روز از کدهای فعلی پروژه‌ی **SQL-Sniffer** است.
> از این سند به‌عنوان منبع اصلی (Single Source of Truth) استفاده کن و به دانشجو کمک کن:
> 1. مفاهیم **یادگیری ماشین (ML)**، **امنیت وب (SQL Injection)** و **معماری نرم‌افزار** استفاده‌شده در پروژه را عمیق و ساده یاد بگیرد.
> 2. پایپ‌لاین واقعی آموزش مدل، استنتاج (Inference)، بک‌اند پایتون و فرانت‌اند React/Vite را قدم‌به‌قدم توضیح دهی.
> 3. برای ارائه‌ی کلاسی/دفاع و پاسخ به سوالات چالشی استاد آماده شود.
>
> **قید مهم:** در وضعیت فعلی پروژه، قابلیت‌های **ارسال ایمیل (SMTP)**، **ردیابی آی‌پی (IP Tracking)** و **مکان‌یابی جغرافیایی (GeoIP)** به‌طور کامل حذف شده‌اند. هنگام توضیح یا مثال زدن، هیچ اشاره‌ای به وجود آن‌ها به‌عنوان قابلیت فعال پروژه نکن.

---

## ۱. معرفی کلی پروژه

- **نام پروژه:** SQL-Sniffer (نسخه‌ی `1.0.0`)
- **مسئله (Problem):** حملات **SQL Injection (SQLi)** یکی از رایج‌ترین آسیب‌پذیری‌های وب هستند که در آن مهاجم ورودی‌های مخرب (مثل `' OR '1'='1` یا `UNION SELECT ...`) را داخل کوئری‌های SQL تزریق می‌کند.
- **راه‌حل:** یک سامانه‌ی تشخیص نفوذ (IDS) مبتنی بر یادگیری ماشین که کوئری‌های ورودی را به‌صورت بلادرنگ به دو کلاس **Suspicious (مشکوک / حمله = `1`)** و **Normal (عادی = `0`)** طبقه‌بندی می‌کند، رویدادها را در **SQLite** ذخیره می‌کند و آمار را در یک داشبورد وب نمایش می‌دهد.
- **محدودیت و اخلاق (Scope & Ethics):** این پروژه فقط رشته‌های مشکوک را **تشخیص** می‌دهد و هیچ کوئری مخربی را روی دیتابیس اجرا نمی‌کند.
- **رویکرد حریم خصوصی:** در این نسخه عمداً هیچ ایمیل هشداری ارسال نمی‌شود، IP کلاینت ثبت نمی‌شود (در لاگ دسترسی به شکل `- - -` نوشته می‌شود) و هیچ سرویس GeoIP وجود ندارد.

---

## ۲. ساختار فعلی فایل‌های پروژه

```text
SQL-Sniffer/
├── config.py                    # تنظیمات مرکزی (مسیرها، HOST، PORT، VERSION)
├── .env.example                 # قالب متغیرهای محیطی (فقط HOST و PORT)
├── setup.sh / run.sh            # اسکریپت‌های راه‌اندازی و اجرا در macOS/Linux
├── backend/
│   ├── requirements.txt         # وابستگی‌های پایتون (با پین scikit-learn==1.8.0)
│   ├── app.py                   # وب‌سرور Flask (REST API + سرو کردن frontend/dist)
│   ├── detection.py             # لود مدل + تابع detect(query) + برچسب‌گذاری نوع حمله
│   ├── database.py              # لایه‌ی SQLite (جدول events، ایندکس‌ها و آمار)
│   ├── accesslog.py             # ثبت و پارس لاگ Apache-style (بدون IP)
│   ├── monitor.py               # مانیتور مستقل لاگ‌ها (tail -f + fallback پایتونی)
│   └── simulate_traffic.py      # تولیدکننده‌ی ترافیک تستی عادی/مخرب
├── ml/
│   ├── preprocess.py            # لود دیتاست + ساخت Pipeline استخراج ویژگی
│   ├── train_model.py           # آموزش، ارزیابی (Exp 1 & Exp 2) و ذخیره‌ی آرتیفکت‌ها
│   └── artifacts/
│       ├── ML_model.pkl         # مدل آموزش‌دیده‌ی LogisticRegression
│       ├── vectorizer.joblib    # پایپ‌لاین آموزش‌دیده‌ی FeatureUnion + VarianceThreshold
│       └── metrics.json         # متریک‌های رسمی و اطلاعات مدل برای داشبورد
├── data/
│   └── Modified_SQL_Dataset.csv # دیتاست آموزش فعلی (30,918 ردیف)
├── frontend/
│   ├── package.json             # وابستگی‌های React 19 + Vite 6 + TypeScript + Recharts
│   ├── vite.config.ts           # تنظیمات Vite + پراکسی /api/* به 127.0.0.1:5000
│   └── src/
│       ├── App.tsx              # کامپوننت اصلی و مدیریت Polling دوره‌ای
│       ├── types.ts             # تایپ‌های TypeScript مشترک با پاسخ‌های API
│       ├── lib/
│       │   ├── api.ts           # توابع fetch برای ارتباط با REST API
│       │   ├── format.ts        # قالب‌بندی اعداد/زمان
│       │   └── usePolling.ts    # هوک اختصاصی برای Polling با AbortController
│       └── components/
│           ├── Navbar.tsx       # هدر + منوی کناری + وضعیت اتصال + دکمه‌ی Reset
│           ├── Scanner.tsx      # اسکنر تعاملی کوئری با دکمه‌های نمونه
│           ├── KpiCards.tsx     # کارت‌های شاخص کلیدی (درخواست‌ها، حملات، نرخ، دقت)
│           ├── ThreatTimeline.tsx # نمودار ۲۴ ساعته حملات در برابر ترافیک عادی
│           ├── AttackTypes.tsx  # نمودار توزیع انواع حملات تشخیص‌داده‌شده
│           ├── LiveFeed.tsx     # جدول زنده‌ی رویدادهای اخیر با فیلتر
│           ├── ModelPerformance.tsx # نمایش متریک‌ها و Confusion Matrix (Exp 1 & Exp 2)
│           ├── Footer.tsx       # پاورقی با نسخه‌ی سرور و مدل
│           └── ui.tsx           # کامپوننت‌های پایه‌ی UI و ConfirmModal
└── tests/
    └── smoke_test.py            # تست دود (تشخیص، دیتابیس و در صورت روشن بودن، API زنده)
```

> **نکته درباره‌ی `package.json` ریشه:** یک فایل حداقلی در ریشه قرار دارد که صرفاً اسکریپت‌های `dev`/`build`/`preview`/`lint` را به پوشه‌ی `frontend/` هدایت می‌کند؛ بک‌اند پروژه کاملاً **پایتون** است.

---

## ۳. پایپ‌لاین یادگیری ماشین (ML Pipeline)

### الف) نمودار کلی جریان داده

```text
[1. آموزش - Offline]
Modified_SQL_Dataset.csv (30,918 rows)
   └─> load_dataset()             (پاک‌سازی encoding، حذف خالی‌ها، تبدیل Label به int)
       └─> build_vectorizer()
           ├─> Word CountVectorizer   (1-2 gram, SQL_TOKEN_PATTERN, min_df=2, max=50k)
           ├─> Char CountVectorizer   (char_wb 3-5 gram, min_df=3, max=60k)
           ├─> FeatureUnion           (ادغام ماتریس‌های sparse)
           └─> VarianceThreshold(0.0) (حذف ستون‌های ثابت -> 80,650 ویژگی نهایی)
               ├─> Exp 1: train_test_split (80/20, stratify, random_state=42)
               │          └─> LogisticRegression -> ارزیابی روی 6,184 نمونه
               └─> Final Model: آموزش روی 100% داده آموزش
                          ├─> ذخیره در ML_model.pkl و vectorizer.joblib
                          └─> Exp 2: ارزیابی روی clean_sql_dataset.csv (148,324 نمونه)
                                     ├─> Full (کل دیتاست)
                                     └─> Unseen-only (117,346 نمونه‌ی کاملاً جدید)
                                         └─> ذخیره متریک‌ها در metrics.json

[2. استنتاج - Real-time / Inference]
Query string (از POST /api/scan یا tail -f لاگ)
   └─> vectorizer.transform([query])     (همان پایپ‌لاین ذخیره‌شده، بدون fit مجدد!)
       └─> model.predict_proba(X)[0][1]  (احتمال مخرب بودن در بازه‌ی 0 تا 1)
           └─> Threshold = 0.5
               ├─> اگر < 0.5  -> verdict: "Normal", attack_type: null
               └─> اگر >= 0.5 -> verdict: "Suspicious"
                                 └─> classify_attack_type(query) با Regex
                                     (فقط برای نمایش دسته‌ی خوانا، نه تصمیم‌گیری!)
```

### ب) دیتاست‌ها
1. **`data/Modified_SQL_Dataset.csv`** (موجود در مخزن): **30,918** ردیف، استفاده‌شده برای آموزش و آزمایش ۱ (تقسیم 80/20: `24,734` آموزش / `6,184` تست).
2. **`clean_sql_dataset.csv`** (مرجع آزمایش ۲ در `ml/train_model.py`؛ فایل CSV آن در این مخزن قرار ندارد ولی خروجی ارزیابی آن در `ml/artifacts/metrics.json` ثبت شده است): **148,324** ردیف. چون تقریباً تمام دیتاست آموزش داخل این دیتاست هم وجود دارد، علاوه بر حالت `full`، حالت **`unseen-only`** (`117,346` ردیف جدید که در مجموعه‌ی آموزش نبوده‌اند) هم گزارش شده تا تعمیم‌پذیری واقعی سنجیده شود.

### پ) پاک‌سازی داده (`ml/preprocess.py` -> `load_dataset`)
- خواندن CSV با `encoding="utf-8", encoding_errors="replace"` (برای جلوگیری از خطای `UnicodeDecodeError` روی بایت‌های غیر UTF-8).
- یکسان‌سازی نام ستون‌ها به `Query` و `Label`.
- تبدیل `Query` به رشته، حذف ردیف‌های `NaN` یا خالی، و تبدیل امن `Label` به `int` با `pd.to_numeric(..., errors="coerce")`.

### ت) مهندسی ویژگی (Feature Engineering)
در `build_vectorizer()` دو استخراج‌گر به‌صورت موازی با **`FeatureUnion`** ترکیب می‌شوند:

1. **ویژگی‌های کلمه‌ای (Word n-grams):**
   - `CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 2), min_df=2, max_features=50_000)`
   - **نکته‌ی کلیدی برای ارائه:** توکنایزر پیش‌فرض scikit-learn علائم نگارشی را حذف می‌کند! اما در SQL Injection علائمی مثل `'`, `"`, `--`, `=`, `;`, `(`, `)` اصلی‌ترین نشانه‌های حمله هستند. به همین دلیل الگوی regex اختصاصی `SQL_TOKEN_PATTERN` تعریف شده تا هر علامت غیر-کلمه و غیر-فاصله به‌عنوان یک توکن مستقل حفظ شود.
   - `ngram_range=(1, 2)` باعث می‌شود هم تک‌کلمات (مثل `union`) و هم جفت‌های پی‌درپی (مثل `union select` یا `' or`) شناسایی شوند.
2. **ویژگی‌های کاراکتری (Character n-grams):**
   - `CountVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60_000)`
   - الگوهای زیررشته‌ای ۳ تا ۵ حرفی (داخل مرز کلمات) را استخراج می‌کند. مزیت بزرگ آن **تعمیم‌پذیری بهتر** در برابر حملات جدید یا مبهم‌سازی‌شده (Obfuscated) است.
3. **انتخاب ویژگی (Feature Selection):**
   - `VarianceThreshold(threshold=0.0)` روی خروجی `FeatureUnion`.
   - **نکته‌ی فنی جذاب:** در طراحی اولیه مقدار `0.0001 * (1 - 0.0001)` تست شده بود، اما چون `min_df` از قبل توکن‌های خیلی نادر را حذف می‌کند، آن آستانه باعث حذف بایگرم‌های بسیار مهم اما کم‌تکرار (مثل بعضی حالات `union select`) می‌شد و `Recall` را کم می‌کرد. با `threshold=0.0` فقط ستون‌های کاملاً ثابت حذف می‌شوند.
   - تعداد نهایی ویژگی‌ها پس از ادغام و فیلتر: **`80,650`** ویژگی (به‌صورت Sparse Matrix برای سرعت و مصرف کم حافظه).

### ث) مدل طبقه‌بندی (Classifier)
```python
LogisticRegression(
    C=4.0,
    solver="liblinear",
    max_iter=1000,
    class_weight="balanced"
)
```
- **چرا `LogisticRegression`؟** برای متن‌های پر‌بُعد و Sparse (مثل ۸۰ هزار ویژگی n-gram)، مدل‌های خطی بسیار سریع، کم‌حجم، تفسیرپذیر، مقاوم در برابر Overfitting و دارای خروجی احتمالی واقعی (`predict_proba`) هستند.
- **`C=4.0`:** عکس قدرت Regularization (L2). مقدار بزرگ‌تر یعنی آزادی بیشتر مدل برای تطبیق با ویژگی‌های مهم SQLi.
- **`solver="liblinear"`:** مناسب و سریع برای طبقه‌بندی دودویی و ماتریس‌های Sparse.
- **`class_weight="balanced"`:** وزن کلاس‌ها را به‌صورت معکوس با فراوانی‌شان تنظیم می‌کند تا کلاس اقلیت (حملات) نادیده گرفته نشود.
- **`max_iter=1000`:** تضمین همگرایی الگوریتم بهینه‌سازی.
- **آستانه‌ی تصمیم (`THRESHOLD`):** در `backend/detection.py` مقدار **`0.5`** است (`proba >= 0.5`).

### ج) نتایج دقیق ارزیابی (`ml/artifacts/metrics.json`)

| آزمایش | تعداد نمونه | Accuracy | Precision | Recall | F1-score | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exp 1 (80/20 split)** | 6,184 (تست) | **99.71%** | **99.96%** | **99.25%** | **99.60%** | 2,259 | 3,907 | 1 | 17 |
| **Exp 2 (Full clean dataset)** | 148,324 | **92.36%** | **98.74%** | 86.52% | **92.23%** | 67,269 | 69,716 | 859 | 10,480 |
| **Exp 2 (Unseen-only)** | 117,346 | **90.35%** | **98.49%** | 84.23% | **90.80%** | 55,888 | 50,138 | 859 | 10,461 |

- **تفسیر کلیدی اعداد:**
  - روی داده‌ی مشابه (Exp 1) مدل فوق‌العاده دقیق است (فقط **1 False Positive** و **17 False Negative**).
  - روی داده‌ی کاملاً دیده‌نشده (Exp 2 Unseen-only)، **Precision هنوز بسیار بالاست (`98.49%`)** (هشدار کاذب کم)، اما **Recall به `84.23%` کاهش پیدا می‌کند** (`10,461` حمله‌ی جدید از دست رفته‌اند). این تفاوت یک نقطه‌ی قوت برای تحلیل علمی در ارائه است، نه چیزِ پنهان‌کردنی!

### چ) ذخیره‌ی آرتیفکت‌ها و نسخه
- **`ML_model.pkl` و `vectorizer.joblib`** جدا از هم ذخیره می‌شوند (مطابق معماری استقرار مدل) و در `backend/detection.py` با **`@lru_cache(maxsize=1)`** فقط یک‌بار در حافظه بارگذاری می‌شوند.
- **`scikit-learn==1.8.0`** در `backend/requirements.txt` دقیقاً پین شده تا هنگام بارگذاری فایل‌های pickle/joblib ناسازگاری نسخه یا تغییر ساختار داخلی رخ ندهد.

### ح) تفاوت حکم مدل (ML) و دسته‌بندی نوع حمله (Regex)
در `backend/detection.py`:
- **حکم نهایی (`Suspicious` / `Normal` و `confidence`)** همیشه و منحصراً از مدل ML می‌آید.
- فقط وقتی `prediction == 1` باشد، تابع **`classify_attack_type(query)`** با ۹ الگوی Regex یک برچسب قابل‌فهم برای انسان تولید می‌کند:
  1. `Tautology / Auth Bypass` (مثلاً `' OR 1=1`)
  2. `Union-based` (مثلاً `UNION SELECT`)
  3. `Stacked Queries` (مثلاً `; DROP TABLE`)
  4. `Time-based Blind` (مثلاً `SLEEP`, `pg_sleep`, `WAITFOR DELAY`)
  5. `Error-based` (مثلاً `extractvalue`, `updatexml`, `convert(`)
  6. `Command Execution` (مثلاً `xp_cmdshell`, `exec(`)
  7. `Comment Injection` (مثلاً `--`, `#`, `/*`)
  8. `Schema Enumeration` (مثلاً `information_schema`, `sys.`)
  9. پیش‌فرض: `Generic / Obfuscated` (اگر مدل حمله تشخیص دهد ولی هیچ الگوی Regex مچ نشود — این نشانه‌ی خوبی است که مدل می‌تواند حملات مبهم را بدون Regex بگیرد!).

---

## ۴. معماری بک‌اند پایتون (Backend & Persistence)

### الف) مسیرهای ورودی داده (Two Ingestion Paths)
1. **مسیر آنلاین (REST API — `backend/app.py`):**
   - `GET /api/health` → وضعیت سرویس، نسخه و `model_loaded`
   - `GET /api/model` → محتوای `ml/artifacts/metrics.json`
   - `POST /api/scan` → دریافت `{query, source?, method?, path?, user_agent?}`، اجرای `detection.detect(query)`، نوشتن یک خط در `logs/access.log` (بدون IP)، ذخیره در SQLite و بازگشت JSON رویداد
   - `POST /api/reset` → پاک کردن تمام رکوردهای جدول `events` و ریست شمارنده `sqlite_sequence`
   - `GET /api/events?limit=50&verdict=` → دریافت آخرین رویدادها (حداکثر ۵۰۰ تا، قابل فیلتر با `Suspicious` یا `Normal`)
   - `GET /api/stats` → آمار تجمیعی (`totals`, `last_24h`, `timeseries` ۲۴ ساعته، `by_type`, و `model` از `headline`)
   - `GET /` و `GET /<path>` → سرو کردن بیلد استاتیک داشبورد از `frontend/dist` (الگوی SPA Fallback)
2. **مسیر مستقل مانیتور لاگ (`backend/monitor.py` + `backend/accesslog.py`):**
   - فایل لاگ وب‌سرور (Apache/Nginx) را به‌صورت زنده با `tail -f -n 0` دنبال می‌کند (اگر دستور `tail` نباشد مثل ویندوز، به‌صورت خودکار به `_follow_pure_python` برمی‌گردد).
   - با `extract_query()` مقدار پارامتر اول query string را جدا و URL-decode می‌کند (`unquote` و تبدیل `+` به فاصله).
   - با `detection.detect()` بررسی می‌کند و **فقط در صورت مخرب بودن** (`prediction == 1`) رویداد را با `source="monitor"` در همان دیتابیس SQLite ذخیره می‌کند.

### ب) لایه‌ی دیتابیس (`backend/database.py`)
- **فایل دیتابیس:** `runtime/sql-sniffer.db` (تعریف‌شده در `config.py`).
- **جدول `events`:** ستون‌های `id`, `ts`, `query`, `prediction`, `confidence`, `verdict`, `attack_type`, `method`, `path`, `user_agent`, `source`.
- **ایندکس‌ها:** `idx_events_ts` (برای سرعت کوئری بازه‌ی ۲۴ ساعته) و `idx_events_pred` (برای سرعت فیلتر حملات).
- **Thread-safety:** چون Flask با `threaded=True` اجرا می‌شود، از **`threading.local()`** استفاده شده تا هر ترد اتصال SQLite اختصاصی خودش را داشته باشد.
- **امنیت خود سامانه در برابر SQLi:** تمام درج‌ها و فیلترها با **Parameterized Queries (`?`)** انجام می‌شوند (هرگز با f-string مقدار کاربر داخل SQL نمی‌نشیند!).

### پ) اسکریپت‌های کمکی و تست
- **`backend/simulate_traffic.py`:** ارسال ترافیک ترکیبی عادی و مخرب به `POST http://127.0.0.1:5000/api/scan` (تکی یا حالت پیوسته‌ی `loop`).
- **`tests/smoke_test.py`:** بدون نیاز به اجرای سرور، بارگذاری مدل، تشخیص ۸ حمله‌ی معروف و ۶ کوئری عادی، و عملیات درج/خواندن/آمار SQLite را تست می‌کند؛ و اگر سرور روی پورت `5000` روشن باشد، API زنده را هم چک می‌کند.

---

## ۵. معماری فرانت‌اند (React + Vite + TypeScript)

- **استک:** `React 19`, `Vite 6`, `TypeScript 5.7`, `Tailwind CSS 3.4`, `Recharts 2.15`, `lucide-react`.
- **نحوه‌ی به‌روزرسانی زنده (`usePolling.ts` در `App.tsx`):**
  - `/api/health` هر **۱۰ ثانیه**
  - `/api/stats` هر **۴ ثانیه**
  - `/api/events?limit=50` هر **۴ ثانیه**
  - `/api/model` هر **۳۰ ثانیه**
  - پس از هر اسکن دستی یا Reset، `stats.refresh()` و `events.refresh()` بلافاصله صدا زده می‌شوند.
  - از **`AbortController`** در هوک `usePolling` برای لغو درخواست‌های معلق هنگام unmount استفاده شده است.
- **اجزای رابط کاربری:** `Navbar` (به‌همراه `ConfirmModal` امن به‌جای `window.confirm`)، `Scanner`، `KpiCards`، `ThreatTimeline`، `AttackTypes`، `LiveFeed`، `ModelPerformance` و `Footer`.
- **ارتباط Dev Server با بک‌اند (`frontend/vite.config.ts`):** پلاگین سفارشی `pythonApiProxy()` درخواست‌های `/api/*` را به `http://127.0.0.1:5000` فوروارد می‌کند. وقتی بک‌اند پایتون در محیط پیش‌نمایش خاموش باشد، به‌جای اسپم خطای `ECONNREFUSED` وضعیت واقعی `status: "offline"` و متریک‌های واقعی `metrics.json` را برمی‌گرداند و برای `POST /api/scan` کد `503` برمی‌گرداند.

---

## ۶. فهرست مفاهیمی که باید قبل از ارائه یاد بگیرم

اگر به هوش مصنوعی این فایل را دادی، از او بخواه این مفاهیم را با مثال‌های ساده روی همین پروژه توضیح دهد:

1. **مفاهیم ML و NLP:**
   - Bag of Words و `CountVectorizer`
   - Word n-grams در برابر Character n-grams (`char_wb`)
   - Sparse Matrix (ماتریس تُنُک) و چرا برای متن لازم است
   - `FeatureUnion` و `Pipeline` در scikit-learn
   - `VarianceThreshold` (انتخاب ویژگی مبتنی بر واریانس)
   - `LogisticRegression`، تابع Sigmoid، خروجی احتمال (`predict_proba`) و آستانه‌ی تصمیم (`THRESHOLD = 0.5`)
   - Regularization و پارامتر `C` و `class_weight="balanced"`
   - Stratified Train/Test Split (`stratify=y_all`)
   - Confusion Matrix (TP, TN, FP, FN)، تفاوت Precision، Recall و F1-score در مسائل امنیتی (هزینه‌ی FP در برابر FN!)
   - Generalization و Data Leakage (تفاوت Exp 1 با Exp 2 Unseen-only)
   - Serialization مدل (`joblib` / `pickle`) و اهمیت Pin کردن نسخه‌ی `scikit-learn`

2. **مفاهیم مهندسی نرم‌افزار و امنیت:**
   - SQL Injection (Tautology, Union-based, Stacked, Time-based Blind, Error-based, Schema Enumeration)
   - تفاوت تشخیص آماری (ML) با قوانین ثابت (Regex / Signature-based WAF)
   - Parameterized Queries در SQLite برای جلوگیری از SQLi
   - معماری REST API در Flask و مفهوم SPA Fallback
   - `threading.local()` و Thread-safety در SQLite
   - `@lru_cache` (Memoization) برای لود یک‌باره مدل در حافظه
   - Polling در برابر WebSocket در فرانت‌اند و کاربرد `AbortController`
   - پراکسی توسعه در Vite و جداسازی Frontend/Backend

---

## ۷. سناریوی پیشنهادی ارائه به استاد (۵ تا ۷ دقیقه)

1. **دقیقه‌ی ۱ — مسئله و هدف:** چرا SQLi هنوز خطرناک است و چرا روش‌های صرفاً مبتنی بر Regex در برابر تغییر شکل حمله آسیب‌پذیرند.
2. **دقیقه‌ی ۲ — پایپ‌لاین ML:** توضیح `FeatureUnion` (چرا علائم نگارشی در `SQL_TOKEN_PATTERN` حفظ شدند + چرا `char_wb` اضافه شد) و دلیل انتخاب `LogisticRegression`.
3. **دقیقه‌ی ۳ — ارزیابی صادقانه:** نمایش اعداد **Exp 1** (`99.71%` Accuracy) و مقایسه‌ی آن با **Exp 2 Unseen-only** (`90.35%` Accuracy, `98.49%` Precision, `84.23%` Recall). توضیح اینکه چرا گزارش نمونه‌های کاملاً دیده‌نشده ارزش علمی بیشتری دارد.
4. **دقیقه‌ی ۴ — معماری نرم‌افزار:** معرفی دو مسیر ورود (REST API + مانیتور لاگ `tail -f`)، ذخیره‌سازی SQLite، و جدایی تصمیم ML از برچسب‌گذاری Regex.
5. **دقیقه‌ی ۵ — دموی زنده (Live Demo):**
   - ترمینال ۱ (بک‌اند):
     ```bash
     python3 -m venv .venv && source .venv/bin/activate
     pip install -r backend/requirements.txt
     python backend/app.py
     ```
   - ترمینال ۲ (ترافیک نمونه + تست):
     ```bash
     source .venv/bin/activate
     python tests/smoke_test.py
     python backend/simulate_traffic.py 40 0.35
     ```
   - (اختیاری برای حالت dev فرانت‌اند) ترمینال ۳:
     ```bash
     cd frontend && npm install && npm run dev
     ```
   - در داشبورد: یک کوئری عادی (مثل `select a good book`) و یک حمله‌ی کلاسیک (مثل `admin' OR '1'='1' --`) و یک حمله‌ی جدید/مبهم را اسکن کن و تغییر نمودارها و جدول زنده را نشان بده.
6. **دقیقه‌ی ۶ — محدودیت‌ها و کارهای آینده:** (مهم‌ترین بخش برای گرفتن نمره‌ی کامل از استاد!).

---

## ۸. سوالات احتمالی استاد و نکات کلیدی پاسخ

1. **«چرا از Deep Learning (مثل LSTM یا BERT) استفاده نکردی؟»**
   - روی داده‌های متنی کوتاهِ SQL، ترکیب `Word + Char n-grams` با `LogisticRegression` هم دقت بسیار بالایی (`99.71%` در Exp 1) می‌دهد، هم سرعت استنتاج میلی‌ثانیه‌ای دارد، هم روی CPU ساده اجرا می‌شود و هم قابل تفسیرتر است.
2. **«چرا در Experiment 2 روی داده‌ی دیده‌نشده Recall از 99.25% به 84.23% افت کرد؟»**
   - چون توزیع و سبک نوشتاری حملات در دیتاست دوم متفاوت است و بعضی الگوهای جدید در `Modified_SQL_Dataset.csv` وجود نداشته‌اند. با وجود این، `Precision` روی `98.49%` مانده (هشدار کاذب کم). راه‌های بهبود: آموزش روی ترکیب هر دو دیتاست، تنظیم آستانه‌ی `THRESHOLD` پایین‌تر از `0.5` برای افزایش Recall، یا افزودن TF-IDF / مدل‌های غیرخطی.
3. **«آیا در Experiment 1 نشت داده (Data Leakage) وجود دارد؟»**
   - **پاسخ صادقانه و خیلی حرفه‌ای (نشان‌دهنده‌ی تسلط کامل روی کد!):** در خط 83 فایل `ml/train_model.py`، وکتورایزر (`fit_transform`) روی کل `train_df` قبل از `train_test_split` fit شده است. اگرچه این یک نشت جزئی در سطح vocabulary/min_df است و مدل اصلیِ دیپلوی‌شده روی 100% داده آموزش می‌بیند، برای ارزیابی کاملاً سخت‌گیرانه بهتر است `vectorizer.fit` فقط روی `X_tr` انجام شود (و همین موضوع را می‌توان در کارهای آینده اصلاح کرد).
4. **«پس اگر Regex داری، چرا اصلا ML استفاده کردی؟»**
   - تصمیم مخرب/سالم **۱۰۰٪ با مدل ML** است. Regex در `classify_attack_type` فقط **بعد از** حکم مثبت مدل اجرا می‌شود تا نوع حمله برای انسان روی داشبورد خوانا باشد. اگر حمله‌ای هیچ Regexی را فعال نکند، همچنان توسط ML گرفته می‌شود و با برچسب `Generic / Obfuscated` ثبت می‌شود.
5. **«اگر کسی داخل خود اسکنر یا داشبورد SQL Injection بزند چه می‌شود؟»**
   - خود پروژه هیچ کوئری‌ای که کاربر می‌فرستد را اجرا نمی‌کند؛ آن را صرفاً مثل یک رشته (String) پردازش و با **Parameterized Query (`?`)** در SQLite ذخیره می‌کند.
6. **«چرا در آزمایش ۲ گفته شده `train` داخل `eval` هم هست؟»**
   - برای همین معیار **`experiment_2_unseen`** تعریف شده که با `unseen_mask` تمام کوئری‌های تکراری بین آموزش و ارزیابی را حذف می‌کند (`117,346` نمونه‌ی کاملاً جدید) تا ارزیابی عادلانه باشد.
7. **«چرا نسخه‌ی `scikit-learn==1.8.0` پین شده؟»**
   - چون فایل‌های `ML_model.pkl` و `vectorizer.joblib` به‌صورت باینری با ساختار داخلی همان نسخه سریال‌سازی شده‌اند و بارگذاری با نسخه‌ی متفاوت می‌تواند خطا یا هشدار بدهد.

---

## ۹. پرامپت‌های آماده برای پرسیدن از هوش مصنوعی

بعد از اینکه این فایل (`PRESENT.md`) را به یک هوش مصنوعی دادی، یکی از این پرامپت‌ها را کپی کن:

- **یادگیری از صفر:**
  > «بر اساس فایل `PRESENT.md`، مفاهیم ML و پایپ‌لاین پروژه‌ی `SQL-Sniffer` را طوری برای من توضیح بده که یک دانشجوی کارشناسی کاملاً مسلط شود. با مثال یک کوئری واقعی (`admin' OR '1'='1'--`) تمام مراحل را از لحظه‌ی دریافت تا ذخیره و نمایش در داشبورد قدم‌به‌قدم دنبال کن.»
- **شبیه‌سازی دفاع (Mock Defense):**
  > «بر اساس `PRESENT.md` نقش یک استاد سخت‌گیر دانشگاه را بازی کن. هر بار یک سوال فنی (در مورد ML، امنیت، کد یا محدودیت‌ها) بپرس، منتظر جواب من بمان، سپس جوابم را نقد کن و جواب ایده‌آل را بگو.»
- **ساخت اسلایدهای ارائه:**
  > «بر اساس `PRESENT.md` ساختار یک ارائه‌ی ۸ تا ۱۰ اسلایدی حرفه‌ای بساز. برای هر اسلاید عنوان، نکات کلیدی کوتاه، پیشنهاد نمودار/تصویر و متن گفتاری (Speaker Notes) بنویس.»
- **درک دقیق کد:**
  > «با توجه به `PRESENT.md`، تصمیمات طراحی کلیدی پروژه (مثل `SQL_TOKEN_PATTERN`، `VarianceThreshold(0.0)`، `class_weight="balanced"`، جدایی ML از Regex و `threading.local()` در SQLite) را با مقایسه با روش ساده/پیش‌فرض توضیح بده تا بتوانم در ارائه از آن‌ها دفاع کنم.»
