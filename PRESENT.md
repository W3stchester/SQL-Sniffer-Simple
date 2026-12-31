# سناریوی توضیح کد پروژه SQL-Sniffer

قاعده ضبط: در هر لحظه فقط همان چیزی توضیح داده می‌شود که روی صفحه دیده می‌شود. هر عدد و هر نسخه‌ای وقتی گفته می‌شود که فایلش باز است و همان خط روی صفحه است.

---

## شروع ویدیو و ساختار پروژه

### ۱. ساختار کلی پروژه
**فایل و بخش روی صفحه:** درخت پوشه‌های ریشه پروژه (هیچ فایلی باز نیست).

```text
sql-sniffer/
├── ml/         # پیش‌پردازش، آموزش، ارزیابی، ابزار quick_test و آرتیفکت‌ها
├── backend/    # سرویس API، تشخیص، دیتابیس، مانیتور لاگ و شبیه‌ساز ترافیک
├── frontend/   # داشبورد React + Vite + TypeScript
├── data/       # دیتاست آموزش
├── docs/       # مستندات پروژه
├── tests/      # تست‌ها
└── config.py   # تنظیمات مرکزی
```

**توضیح:**
سلام، وقتتون بخیر. این پروژه SQL Injection Detection من هست که توی این ویدیو می‌خوام توضیح بدم و کدهاش رو نشون بدم. همون‌طور که توی ساختار پروژه می‌بینید، کدها به سه بخش اصلی تقسیم می‌شن: پوشه `ml` برای ماشین‌لرنینگ، پوشه `backend` برای بک‌اند و پوشه `frontend` برای فرانت‌اند، کنار فایل تنظیمات مرکزی `config.py`. توضیح رو از وابستگی‌ها و بخش ماشین‌لرنینگ شروع می‌کنم و بعد به ترتیب سراغ بک‌اند، فرانت‌اند و تنظیمات مرکزی می‌رم.

---

### ۲. وابستگی‌های فرانت‌اند
**فایل و بخش روی صفحه:** `frontend/package.json` (خطوط ۱۱ تا ۲۷)

```json
  "dependencies": {
    "lucide-react": "^0.475.0",
    "react": "^19.0.0",
    "react-dom": "^19.0.0",
    "recharts": "^2.15.1"
  },
  "devDependencies": {
    "@types/node": "^26.6.12",
    "@types/react": "^19.0.10",
    "@types/react-dom": "^19.0.4",
    "@vitejs/plugin-react": "^4.3.4",
    "autoprefixer": "^10.4.20",
    "postcss": "^8.5.3",
    "tailwindcss": "^3.4.17",
    "typescript": "^5.7.3",
    "vite": "^6.1.1"
  }
```

**توضیح:**
قبل از ورود به کدها، وابستگی‌های هر بخش رو از روی فایل خودش می‌خونم. توی فایل `package.json` فرانت‌اند می‌بینید که رابط کاربری با React نسخه ۱۹ نوشته شده، نمودارها با Recharts رسم می‌شن و آیکون‌ها از Lucide React میان. پایین‌تر هم ابزار بیلد و سرور توسعه Vite نسخه ۶ هست، استایل‌دهی با Tailwind CSS نسخه ۳ انجام شده و زبان پروژه TypeScript هست.

---

### ۳. وابستگی‌های بک‌اند و ماشین‌لرنینگ
**فایل و بخش روی صفحه:** `backend/requirements.txt` (خطوط ۱ تا ۱۰)

```text
scikit-learn==1.8.0
numpy>=2.0,<3
scipy>=1.13
joblib>=1.3
pandas>=2.0

# Web backend
Flask>=3.0,<4
requests>=2.30
python-dotenv>=1.0
```

**توضیح:**
وابستگی‌های پایتون هم توی همین فایل مشخص شده. برای ماشین‌لرنینگ از `scikit-learn` و `pandas` استفاده شده، ذخیره و بارگذاری مدل و وکتورایزر با `joblib` انجام می‌شه و فریم‌ورک وب بک‌اند هم `Flask` نسخه ۳ هست. نسخه `scikit-learn` هم اینجا روی `1.8.0` قفل شده.

---

## بخش ماشین‌لرنینگ

### ۴. الگوی توکن‌سازی و تنظیمات پیش‌فرض
**فایل و بخش روی صفحه:** `ml/preprocess.py` (خطوط ۱۲ تا ۴۳)

```python
SQL_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"

DEFAULT_WORD_CONFIG: dict[str, Any] = {
    "enabled": True,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 1.0,
    "max_features": 50_000,
    "binary": False,
    "sublinear_tf": False,
}

DEFAULT_CHAR_CONFIG: dict[str, Any] = {
    "enabled": True,
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "min_df": 3,
    "max_df": 1.0,
    "max_features": 60_000,
    "binary": False,
}

DEFAULT_COMBINATION_CONFIG: dict[str, Any] = {
    "word_weight": 1.0,
    "char_weight": 1.0,
}

DEFAULT_FEATURE_SELECTION_CONFIG: dict[str, Any] = {
    "enabled": True,
    "method": "variance_threshold",
    "threshold": 0.0,
}
```

**توضیح:**
بخش ماشین‌لرنینگ از فایل `preprocess.py` شروع می‌شه. این فایل دو کار انجام می‌ده: خواندن و پاک‌سازی دیتاست و ساخت خط لوله استخراج ویژگی. توی `SQL_TOKEN_PATTERN` دو نوع توکن تولید می‌شه: کلمه‌ها و شناسه‌ها، و هر علامت تکی مثل کوتیشن، مساوی، سمی‌کالن و خط‌تیره. دلیلش اینه که توی حمله‌های تزریق SQL بخش مهمی از سیگنال دقیقاً توی همین علامت‌هاست و توکن‌ساز پیش‌فرض اون‌ها رو حذف می‌کنه. پایین‌تر هم تنظیمات پیش‌فرض شاخه کلمه‌ای، شاخه کاراکتری، وزن ترکیب و انتخاب ویژگی قرار دارن.

---

### ۵. خواندن و پاک‌سازی دیتاست
**فایل و بخش روی صفحه:** `ml/preprocess.py` (تابع `load_dataset`، خطوط ۵۳ تا ۶۷)

```python
def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a {Query,Label} CSV robustly (datasets contain non-UTF-8 bytes)."""
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    # Normalise column names (datasets use 'Query','Label').
    cols = {c.lower().strip(): c for c in df.columns}
    qcol = cols.get("query", df.columns[0])
    lcol = cols.get("label", df.columns[-1])
    df = df[[qcol, lcol]].rename(columns={qcol: "Query", lcol: "Label"})
    df["Query"] = df["Query"].astype(str)
    df = df.dropna(subset=["Query", "Label"])
    df = df[df["Query"].str.strip() != ""]
    df["Label"] = pd.to_numeric(df["Label"], errors="coerce")
    df = df.dropna(subset=["Label"])
    df["Label"] = df["Label"].astype(int)
    return df.reset_index(drop=True)
```

**توضیح:**
تابع `load_dataset` مسیر فایل CSV رو می‌گیره و دیتافریم تمیز تحویل می‌ده. ستون‌های کوئری و برچسب رو پیدا می‌کنه، ردیف‌های خالی و ناقص رو حذف می‌کنه و برچسب‌ها رو به عدد صحیح تبدیل می‌کنه. خطاهای انکودینگ هم با جایگزینی کاراکتر مدیریت می‌شن تا خوندن دیتاست متوقف نشه.

---

### ۶. ساخت خط لوله استخراج ویژگی
**فایل و بخش روی صفحه:** `ml/preprocess.py` (تابع `build_vectorizer`، خطوط ۱۱۰ تا ۱۴۸)

```python
def build_vectorizer(
    word_config: dict[str, Any] | None = None,
    char_config: dict[str, Any] | None = None,
    combination_config: dict[str, Any] | None = None,
    feature_selection_config: dict[str, Any] | None = None,
) -> Pipeline:
    """Construct the (unfitted) feature pipeline.

    With no arguments, produces the exact default SQL-Sniffer pipeline:
    FeatureUnion(word 1-2 gram + char_wb 3-5 gram) -> VarianceThreshold(0.0).
    """
    word_cfg = {**DEFAULT_WORD_CONFIG, **(word_config or {})}
    char_cfg = {**DEFAULT_CHAR_CONFIG, **(char_config or {})}
    combo_cfg = {**DEFAULT_COMBINATION_CONFIG, **(combination_config or {})}
    fs_cfg = {**DEFAULT_FEATURE_SELECTION_CONFIG, **(feature_selection_config or {})}

    transformers: list[tuple[str, Any]] = []
    weights: dict[str, float] = {}

    if word_cfg.get("enabled", True):
        transformers.append(("word", _build_word_vectorizer(word_cfg)))
        weights["word"] = float(combo_cfg.get("word_weight", 1.0))
    if char_cfg.get("enabled", True):
        transformers.append(("char", _build_char_vectorizer(char_cfg)))
        weights["char"] = float(combo_cfg.get("char_weight", 1.0))

    if not transformers:
        raise ValueError(
            "At least one of features.word.enabled or features.char.enabled must be True."
        )

    transformer_weights = weights if len(transformers) > 1 else None
    features = FeatureUnion(transformers, transformer_weights=transformer_weights)
    steps: list[tuple[str, Any]] = [("features", features)]

    if fs_cfg.get("enabled", True):
        steps.append(("variance", _build_feature_selector(fs_cfg)))

    return Pipeline(steps)
```

**توضیح:**
تابع `build_vectorizer` خط لوله استخراج ویژگی رو می‌سازه. حالت پیش‌فرض دو شاخه داره: شاخه کلمه‌ای که با الگوی توکن SQL یونی‌گرام و بای‌گرام کلمه‌ای می‌سازه، و شاخه کاراکتری با `char_wb` که ان‌گرام‌های سه تا پنج کاراکتری داخل مرز کلمه‌ها می‌سازه و در برابر تغییر شکل حمله مقاوم‌تره. خروجی این دو شاخه با `FeatureUnion` ترکیب می‌شه و در آخر `VarianceThreshold` با آستانه صفر فقط ویژگی‌های ثابت و بدون واریانس رو حذف می‌کنه تا ترکیب‌های کم‌تکرار ولی مهم باقی بمونن.

---

### ۷. پارامترهای مدل و جلوگیری از نشت داده
**فایل و بخش روی صفحه:** `ml/train_model.py` (خطوط ۴۱ تا ۵۴ و خطوط ۱۲۰ تا ۱۳۵)

```python
RANDOM_STATE = 42
CLASSIFIER_PARAMS: dict[str, Any] = dict(C=4.0, solver="liblinear", max_iter=1000, class_weight="balanced")
```

```python
_OP_SPACING_RE = r"\s*(--|/\*|\*/|!=|<>|<=|>=|[=<>(),;+\-*/])\s*"


def query_groups(queries):
    return (
        queries.str.lower()
        .str.strip()
        .str.replace(_OP_SPACING_RE, r" \1 ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
```

```python
def evaluate_holdout(train_df, *, word_config=None, char_config=None, combination_config=None,
                     feature_selection_config=None, classifier_params=None, split_config=None, threshold=0.5):
    queries, labels = train_df["Query"], train_df["Label"]
    sp = split_config or {}
    fold = 0 if sp.get("fold", 0) == "all" else sp.get("fold", 0)
    tr, te = _split_grouped_fold(
        queries, labels, sp.get("n_splits", 5), fold, sp.get("shuffle", True), sp.get("random_state", RANDOM_STATE)
    )
    vec = build_vectorizer(word_config=word_config, char_config=char_config,
                           combination_config=combination_config, feature_selection_config=feature_selection_config)
    X_tr, X_te = vec.fit_transform(queries.iloc[tr]), vec.transform(queries.iloc[te])
    clf = LogisticRegression(**(classifier_params or CLASSIFIER_PARAMS)).fit(X_tr, labels.iloc[tr])
    preds, _ = _predict_with_threshold(clf, X_te, threshold)
    res = _scores(labels.iloc[te], preds)
    res.update(train_size=int(len(tr)), test_size=int(len(te)))
    return res
```

**توضیح:**
فایل `train_model.py` آموزش و ارزیابی مدل رو انجام می‌ده. طبقه‌بند پروژه رگرسیون لجستیک هست با ضریب منظم‌سازی `4.0`، حل‌کننده `liblinear`، حداکثر هزار تکرار و وزن‌دهی متوازن کلاس‌ها. تابع `query_groups` کوئری‌ها رو با کوچک کردن حروف، یکدست کردن فاصله‌ها و نرمال‌سازی فاصله دور اپراتورهای SQL (مثل `1=1` و `1 = 1`) نرمال می‌کنه تا توی `evaluate_holdout` وقتی داده با `StratifiedGroupKFold` به پنج بخش تقسیم می‌شه، کوئری‌های تکراری و هم‌قالب هم‌زمان توی آموزش و آزمون نیفتن و نشت داده اتفاق نیفته. وکتورایزر و مدل هم فقط روی بخش آموزش فیت می‌شن.

---

### ۸. جریان آموزش و ذخیره خروجی‌ها
**فایل و بخش روی صفحه:** `ml/train_model.py` (تابع `run_training`، خطوط ۱۷۷ تا ۲۲۳)

```python
    t0 = time.time()
    train_df = load_dataset(train_path)
    print(f"train (exp1): {len(train_df):,} rows  {train_df['Label'].value_counts().to_dict()}")
    exp1 = evaluate_holdout(train_df, word_config=word_cfg, char_config=char_cfg, combination_config=combo_cfg,
                            feature_selection_config=fs_cfg, classifier_params=clf_params, split_config=split_cfg, threshold=threshold)
    _print_block("Experiment 1: within-distribution (grouped holdout)", exp1)

    eval_df = load_dataset(eval_path)
    print(f"eval  (exp2): {len(eval_df):,} rows  {eval_df['Label'].value_counts().to_dict()}")

    vectorizer = build_vectorizer(word_config=word_cfg, char_config=char_cfg,
                                  combination_config=combo_cfg, feature_selection_config=fs_cfg)
    X_all, y_all = vectorizer.fit_transform(train_df["Query"]), train_df["Label"].to_numpy()
    model = LogisticRegression(**clf_params).fit(X_all, y_all)

    Xe, ye = vectorizer.transform(eval_df["Query"]), eval_df["Label"].to_numpy()
    pred_full, _ = _predict_with_threshold(model, Xe, threshold)
    exp2_full = _scores(ye, pred_full)
    _print_block(f"Experiment 2: full {eval_path.name}", exp2_full)

    exp2_unseen, overlap_note = _compute_unseen_scores(eval_df, ye, pred_full, train_path)
    _print_block("Experiment 2: UNSEEN-only (honest generalisation)", exp2_unseen)

    out_dir = (RESULTS_DIR / f"train{_timestamp_tag()}") if custom_train else MODEL_PATH.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out, vec_out, metrics_out = out_dir / MODEL_PATH.name, out_dir / VECTORIZER_PATH.name, out_dir / METRICS_PATH.name
    joblib.dump(model, model_out)
    joblib.dump(vectorizer, vec_out)
```

```python
    print(f"\nSaved outputs to {out_dir} ({time.time() - t0:.1f}s):")
    print(f"  model      -> {model_out}")
    print(f"  vectorizer -> {vec_out}")
    print(f"  metrics    -> {metrics_out}")
```

**توضیح:**
توی `run_training` اول دیتاست آموزش خونده می‌شه و آزمایش اول اجرا می‌شه. بعد دیتاست ارزیابی مستقل خونده می‌شه، وکتورایزر و مدل نهایی روی صددرصد داده آموزش فیت می‌شن و آزمایش دوم در دو حالت حساب می‌شه: یک بار روی کل دیتاست ارزیابی و یک بار با `_compute_unseen_scores` فقط روی کوئری‌هایی که توی داده آموزش نبودن. اگر از حالت پیش‌فرض استفاده کنیم خروجی‌ها توی `ml/artifacts` ذخیره می‌شن و اگر `--train-dataset` بدیم توی یک پوشه زمان‌دار زیر `ml/results` نوشته می‌شن تا مدل اصلی بازنویسی نشه. در آخر هم مسیر دقیق همه خروجی‌ها توی ترمینال چاپ می‌شه.

---

### ۹. حالت ارزیابی بدون آموزش مجدد
**فایل و بخش روی صفحه:** `ml/train_model.py` (تابع `run_evaluate_only`، خطوط ۲۳۵ تا ۲۷۱)

```python
def run_evaluate_only(eval_path: Path) -> None:
    for p, label in ((MODEL_PATH, "model"), (VECTORIZER_PATH, "vectorizer"), (eval_path, "evaluation CSV")):
        if not p.is_file():
            raise FileNotFoundError(f"Saved {label} not found: {p}")

    t0 = time.time()
    model, vectorizer = joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)
    base_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.is_file() else None

    eval_df = load_dataset(eval_path)
    Xe, ye = vectorizer.transform(eval_df["Query"]), eval_df["Label"].to_numpy()
    pred_full = model.predict(Xe)
    exp2_full = _scores(ye, pred_full)
    _print_block(f"Evaluate-only: full {eval_path.name}", exp2_full)

    exp2_unseen, overlap_note = _compute_unseen_scores(eval_df, ye, pred_full, _locate_reference_train(base_metrics))
    _print_block("Evaluate-only: UNSEEN-only", exp2_unseen)
```

**توضیح:**
حالت `--evaluate-only` فقط مدل و وکتورایزر ذخیره‌شده رو بارگذاری می‌کنه و هیچ `fit` یا آموزش مجددی انجام نمی‌ده؛ فقط `transform` و پیش‌بینی اجرا می‌شه. نتیجه رو هم توی یک پوشه زمان‌دار `test...` زیر `ml/results` می‌نویسه و مسیرش رو چاپ می‌کنه. اگر دیتاست آموزش مرجع برای حذف تکراری‌ها پیدا نشه، به‌جای ساختن عدد جعلی وضعیت بخش `unseen-only` رو `unavailable` ثبت می‌کنه.

---

### ۱۰. نتایج واقعی ذخیره‌شده در `metrics.json`
**فایل و بخش روی صفحه:** `ml/artifacts/metrics.json` (خطوط ۱ تا ۷۳)

```json
{
  "generated_at": "2026-12-30T20:17:53Z",
  "sklearn_version": "1.2.1",
  "model": "LogisticRegression",
  "model_params": {
    "C": 4.0,
    "solver": "liblinear",
    "max_iter": 1000,
    "class_weight": "balanced"
  },
  "features": {
    "n_features": 80650,
    "vectorizer": "FeatureUnion(word 1-2 gram + char_wb 3-5 gram) -> VarianceThreshold"
  },
  "datasets": {
    "train": {
      "file": "Modified_SQL_Dataset.csv",
      "rows": 30918
    },
    "eval": {
      "file": "clean_sql_dataset.csv",
      "rows": 148324
    },
    "overlap_note": "unseen-only excludes queries that match training after lowercasing and normalizing whitespace"
  },
  "experiment_1": {
    "accuracy": 99.63,
    "precision": 99.69,
    "recall": 99.3,
    "f1": 99.5,
    "confusion_matrix": { "tn": 3892, "fp": 7, "fn": 16, "tp": 2266 },
    "samples": 6181,
    "train_size": 24737,
    "test_size": 6181
  },
  "experiment_2_full": {
    "accuracy": 92.36,
    "precision": 98.74,
    "recall": 86.53,
    "f1": 92.23,
    "confusion_matrix": { "tn": 69715, "fp": 860, "fn": 10471, "tp": 67278 },
    "samples": 148324
  },
  "experiment_2_unseen": {
    "accuracy": 89.39,
    "precision": 98.14,
    "recall": 81.21,
    "f1": 88.87,
    "confusion_matrix": { "tn": 50133, "fp": 857, "fn": 10450, "tp": 45161 },
    "samples": 106601
  },
  "headline": {
    "accuracy": 89.39,
    "precision": 98.14,
    "recall": 81.21,
    "f1": 88.87
  }
}
```

**توضیح:**
این فایل خروجی آموزش هست که داشبورد هم همه‌ی اعداد و مشخصات مدلش رو مستقیم از همین‌جا می‌خونه. می‌بینید که مدل ذخیره‌شده `80,650` ویژگی داره و با `scikit-learn` نسخه `1.2.1` ذخیره شده. دیتاست آموزش `30,918` ردیف و دیتاست ارزیابی مستقل `148,324` ردیف داره. روی آزمایش اول با `6,181` نمونه، دقت `99.63` درصد و F1 برابر `99.5` درصد به دست اومده. روی آزمایش دوم در حالت سخت‌گیرانه‌تر یعنی فقط نمونه‌های دیده‌نشده با `106,601` نمونه، دقت `89.39`، دقت مثبت `98.14`، بازیابی `81.21` و F1 برابر `88.87` درصد هست و `10,450` حمله هم از دست رفته. همین عددهای `headline` توی داشبورد نمایش داده می‌شن.

---

### ۱۱. ابزار مستقل توسعه (`quick_test.py`)
**فایل و بخش روی صفحه:** `ml/results/config.json.example` (خطوط ۱ تا ۱۵ و ۴۹ تا ۵۴) و ترمینال

```json
  "split": {
    "n_splits": 5,
    "fold": 0,
    "shuffle": true,
    "random_state": 42
  },
  "classifier": {
    "algorithm": "logistic_regression",
    "params": {
      "C": [0.5, 1.0, 4.0],
      "solver": ["liblinear", "lbfgs"],
      "max_iter": [1000],
      "class_weight": ["balanced", null]
    }
  },
```

```json
  "evaluation": {
    "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"],
    "primary_metric": "f1",
    "threshold": [0.35, 0.5]
  }
```

```bash
python ml/quick_test.py --config ml/results/config.json.example
```

**توضیح:**
برای مرحله توسعه و مقایسه ترکیب‌های مختلف پارامتر، یه اسکریپت جدا به اسم `ml/quick_test.py` ساختم تا `train_model.py` سبک و تمیز بمونه و بعداً هم راحت قابل حذف باشه. توی فایل کانفیگ JSON می‌تونید چند مقدار برای پارامترهای مدل، ویژگی‌ها و حتی آستانه تصمیم مثل `0.35` و `0.5` بذارید. اگر `fold` عدد باشه روی یک fold سریع تست می‌کنه و اگر `"all"` باشه روی کل پنج fold میانگین و انحراف معیار می‌گیره، بدون اینکه مدل‌های آزمایشی رو ذخیره کنه یا به `ml/artifacts` دست بزنه. خروجی‌هاش یعنی `config.json`، `results.csv` و `metrics.json` داخل پوشه زمان‌دار `qt...` زیر `ml/results` نوشته می‌شن.

---

## بخش بک‌اند

### ۱۲. راه‌اندازی Flask و کش شدن `metrics.json`
**فایل و بخش روی صفحه:** `backend/app.py` (خطوط ۳۴ تا ۶۵)

```python
app = Flask(__name__, static_folder=None)
database.init_db()

DEFAULT_UA = "SQL-Sniffer-Client"


def _load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_metrics_cache: dict | None = _load_metrics()


@app.get("/api/health")
def health():
    return jsonify(
        status="ok",
        version=VERSION,
        model_loaded=detection.model_loaded(),
    )


@app.get("/api/model")
def model_info():
    if _metrics_cache is not None:
        return jsonify(_metrics_cache)
    return jsonify(error="metrics not found; run ml/train_model.py"), 404
```

**توضیح:**
بخش بک‌اند از فایل `app.py` شروع می‌شه. موقع بالا اومدن سرور، دیتابیس مقداردهی اولیه می‌شه و فایل `metrics.json` فقط یک بار از دیسک خونده و توی `_metrics_cache` نگه داشته می‌شه تا توی هر درخواست دوباره از دیسک خونده نشه. اندپوینت `/api/health` وضعیت سرویس، نسخه و بارگذاری مدل رو برمی‌گردونه و `/api/model` هم مستقیم همون کش متریک‌ها رو تحویل می‌ده.

---

### ۱۳. اندپوینت اسکن و اعتبارسنجی ورودی
**فایل و بخش روی صفحه:** `backend/app.py` (تابع `scan`، خطوط ۶۸ تا ۱۰۳)

```python
@app.post("/api/scan")
def scan():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}

    raw_query = data.get("query")
    if not isinstance(raw_query, str) or not raw_query.strip():
        return jsonify(error="missing or invalid 'query' (must be a non-empty string)"), 400
    query = raw_query.strip()

    source = data.get("source") if isinstance(data.get("source"), str) and data.get("source") else "scanner"
    raw_method = data.get("method")
    method = raw_method.upper() if isinstance(raw_method, str) and raw_method else "GET"
    raw_ua = data.get("user_agent")
    user_agent = raw_ua if isinstance(raw_ua, str) and raw_ua else request.headers.get("User-Agent", DEFAULT_UA)
    raw_path = data.get("path")
    path = raw_path if isinstance(raw_path, str) and raw_path else "/search"

    result = detection.detect(query)
    log_line = accesslog.write_access_log(
        method, f"{path}?q={quote(query)}", user_agent=user_agent
    )

    event = {
        **result,
        "method": method,
        "path": path,
        "user_agent": user_agent,
        "source": source,
        "log_line": log_line.strip(),
    }

    event_id = database.insert_event(event)
    event["id"] = event_id
    return jsonify(event)
```

**توضیح:**
اندپوینت `/api/scan` ورودی JSON می‌گیره و قبل از هر کاری چک می‌کنه که `query` حتماً یک رشته غیرخالی باشه؛ اگر عدد یا مقدار نامعتبر فرستاده بشه به‌جای خطای ۵۰۰، پاسخ `400` برمی‌گردونه. فیلدهای اختیاری مثل متد، مسیر، منبع و یوزرایجنت هم اگه رشته نباشن روی مقدار پیش‌فرض می‌رن. بعد کوئری به سرویس تشخیص داده می‌شه، یک خط لاگ به سبک آپاچی نوشته می‌شه، رویداد توی دیتابیس ذخیره می‌شه و نتیجه کامل برگردونده می‌شه.

---

### ۱۴. اندپوینت‌های ریست، رویدادها و آمار
**فایل و بخش روی صفحه:** `backend/app.py` (خطوط ۱۰۶ تا ۱۳۳)

```python
@app.post("/api/reset")
def reset():
    global _metrics_cache
    cleared = database.clear_events()
    _metrics_cache = _load_metrics()
    return jsonify(status="ok", cleared=cleared)


@app.get("/api/events")
def events():
    raw_limit = request.args.get("limit", "50")
    try:
        limit = int(raw_limit)
    except (TypeError, ValueError):
        return jsonify(error="invalid 'limit' (must be an integer)"), 400
    if limit < 1:
        return jsonify(error="invalid 'limit' (must be >= 1)"), 400
    limit = min(limit, 500)
    verdict = request.args.get("verdict")
    return jsonify(events=database.recent_events(limit=limit, verdict=verdict))


@app.get("/api/stats")
def stats():
    data = database.get_stats()
    if _metrics_cache is not None:
        data["model"] = _metrics_cache.get("headline", {})
    return jsonify(data)
```

**توضیح:**
اندپوینت `reset` همه رویدادها رو پاک می‌کنه و همون‌جا کش `metrics.json` رو هم از دیسک تازه می‌کنه. توی `events` مقدار `limit` داخل `try/except` تبدیل به عدد می‌شه؛ اگه نامعتبر یا کمتر از یک باشه خطای `400` می‌ده و روی حداکثر `500` محدود می‌شه. اندپوینت `stats` هم آمار تجمیعی رو از دیتابیس می‌گیره و بخش `headline` رو از کش متریک‌ها بهش اضافه می‌کنه.

---

### ۱۵. سرویس تشخیص (`detection.py`)
**فایل و بخش روی صفحه:** `backend/detection.py` (خطوط ۱۳ تا ۴۰ و خطوط ۵۷ تا ۷۷)

```python
THRESHOLD = 0.5
```

```python
@lru_cache(maxsize=1)
def _load():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"Model artifacts not found. Run `python ml/train_model.py` first.\n"
            f"  expected: {MODEL_PATH}\n            {VECTORIZER_PATH}"
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer
```

```python
def _attack_scores(queries: list[str]):
    model, vectorizer = _load()
    positive_column = list(model.classes_).index(1)
    return model.predict_proba(vectorizer.transform(queries))[:, positive_column]


def detect(query: str) -> dict:
    """Classify a single query/payload.

    Returns: {query, prediction(0|1), confidence(float), verdict, attack_type}
    """
    query = "" if query is None else str(query)
    proba = float(_attack_scores([query])[0])
    prediction = int(proba >= THRESHOLD)
    return {
        "query": query,
        "prediction": prediction,
        "confidence": round(proba, 4),
        "verdict": "Suspicious" if prediction == 1 else "Normal",
        "attack_type": classify_attack_type(query) if prediction == 1 else None,
    }
```

**توضیح:**
فایل `detection.py` سرویس تشخیص پروژه هست. مدل و وکتورایزر با `lru_cache` فقط یک بار بارگذاری و در حافظه کش می‌شن تا در هر درخواست از دیسک خونده نشن. تابع `detect` احتمال کلاس حمله رو از مدل می‌گیره و با آستانه `0.5` مقایسه می‌کنه. حکم نهایی همیشه از مدل ماشین‌لرنینگ میاد و الگوهای رجکس داخل این فایل فقط بعد از مشکوک تشخیص داده شدن، برای برچسب خوانای نوع حمله استفاده می‌شن.

---

### ۱۶. دیتابیس SQLite
**فایل و بخش روی صفحه:** `backend/database.py` (خطوط ۱۴ تا ۳۰ و خطوط ۴۹ تا ۶۲)

```python
_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT    NOT NULL,
    query       TEXT    NOT NULL,
    prediction  INTEGER NOT NULL,
    confidence  REAL    NOT NULL,
    verdict     TEXT    NOT NULL,
    attack_type TEXT,
    method      TEXT,
    path        TEXT,
    user_agent  TEXT,
    source      TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_pred ON events(prediction);
"""
```

```python
def insert_event(event: dict) -> int:
    fields = [
        "ts", "query", "prediction", "confidence", "verdict", "attack_type",
        "method", "path", "user_agent", "source",
    ]
    event.setdefault("ts", _now())
    values = [event.get(f) for f in fields]
    cur = _conn().execute(
        f"INSERT INTO events ({','.join(fields)}) VALUES ({','.join(['?'] * len(fields))})",
        values,
    )
    _conn().commit()
    return int(cur.lastrowid)
```

**توضیح:**
فایل `database.py` لایه ذخیره‌سازی پروژه روی SQLite هست. یک جدول `events` داره و روی زمان و پیش‌بینی هم ایندکس ساخته شده تا آمار داشبورد سریع خونده بشه. نشانی IP و موقعیت جغرافیایی توی این جدول ذخیره نمی‌شه. مهم‌ترین نکته توی `insert_event` استفاده از کوئری پارامتری هست؛ یعنی متن کوئری مشکوک کاربر هیچ‌وقت به‌عنوان دستور SQL اجرا نمی‌شه و فقط به‌صورت داده ذخیره می‌شه.

---

### ۱۷. مانیتور لاگ و پارس کردن لاگ دسترسی
**فایل و بخش روی صفحه:** `backend/monitor.py` (خطوط ۲۳ تا ۴۱) و `backend/accesslog.py` (خطوط ۱۵ تا ۴۰)

```python
def predict_log_entry(log_line: str) -> str:
    request = accesslog.extract_request(log_line)
    if request is None or not request[2]:
        return "Uninspected"
    method, path, values = request
    result = max(
        (detection.detect(value) for value in values),
        key=lambda event: (event["prediction"], event["confidence"]),
    )

    event = {
        **result,
        "method": method,
        "path": path,
        "user_agent": accesslog.extract_user_agent(log_line),
        "source": "monitor",
    }
    database.insert_event(event)
    return result["verdict"]
```

```python
def write_access_log(method: str, path: str, status: int = 200,
                     size: int = 512, user_agent: str = "-", referer: str = "-") -> str:
    ts = datetime.now(timezone.utc).strftime("%d/%b/%Y:%H:%M:%S +0000")
    line = f'- - - [{ts}] "{method} {path} HTTP/1.1" {status} {size} "{referer}" "{user_agent}"\n'
```

```python
def extract_request(log_line: str) -> tuple[str, str, list[str]] | None:
    """Extract the method, path and non-empty URL parameter values."""
    match = _REQ_RE.search(log_line)
    if not match:
        return None
    method, target = match.groups()
    path, _, query = target.partition("?")
    values = [
        unquote_plus(field.split("=", 1)[-1])
        for field in query.split("&")
    ]
    return method, path, [value for value in values if value.strip()]
```

**توضیح:**
فایل `monitor.py` مسیر دوم تشخیص هست و مستقل از API اجرا می‌شه. خط‌های جدید فایل لاگ وب‌سرور رو دنبال می‌کنه، از هر خط مقدار پارامترهای URL رو با `accesslog.extract_request` درمیاره و دیکد می‌کنه تا مدل متن واقعی payload رو ببینه. اگر چند پارامتر باشه همه جدا اسکن می‌شن و مشکوک‌ترین نتیجه برای کل درخواست ثبت می‌شه. توی `write_access_log` هم به‌جای IP خط‌تیره ثبت می‌شه تا ردیابی کاربر انجام نشه.

---

### ۱۸. شبیه‌ساز ترافیک نمایشی
**فایل و بخش روی صفحه:** `backend/simulate_traffic.py` (خطوط ۵۳ تا ۷۷)

```python
def one_round(p_malicious: float) -> None:
    if random.random() < p_malicious:
        send(random.choice(MALICIOUS))
    else:
        send(random.choice(BENIGN))


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "loop":
        print("Streaming demo traffic (Ctrl+C to stop)...")
        try:
            while True:
                one_round(0.3)
                time.sleep(random.uniform(0.4, 1.6))
        except KeyboardInterrupt:
            print("\nStopped.")
        return
    n = int(args[0]) if args else 40
    p = float(args[1]) if len(args) > 1 else 0.3
    print(f"Sending {n} requests (~{p:.0%} malicious) to {API} ...")
    for _ in range(n):
        one_round(p)
        time.sleep(0.05)
    print("Done.")
```

**توضیح:**
فایل `simulate_traffic.py` برای تولید ترافیک آزمایشی داشبورد هست. دو لیست نمونه عادی و مخرب داره و با احتمال مشخصی اون‌ها رو به اندپوینت `/api/scan` می‌فرسته. اجرای پیش‌فرض چهل درخواست با سهم سی درصد مخرب می‌فرسته و حالت `loop` هم جریان پیوسته می‌سازه تا نمودارها و فید زنده در لحظه پر بشن.

---

## بخش فرانت‌اند

### ۱۹. کامپوننت‌ها و زمان‌بندی درخواست‌ها در `App.tsx`
**فایل و بخش روی صفحه:** `frontend/src/App.tsx` (خطوط ۱۳ تا ۴۲)

```tsx
export default function App() {
  // Live polling: stats + events every 4s, health every 10s. Model loads once + on reset.
  const health = usePolling(getHealth, 10000)
  const stats = usePolling(getStats, 4000)
  const events = usePolling(
    useCallback((signal: AbortSignal) => getEvents(50, undefined, signal), []),
    4000,
  )
  const model = usePolling(getModel, 0)
  const { activeId, setActiveId, menuOpen, setMenuOpen } = useNavState('app-scroll')

  const [resetCount, setResetCount] = useState(0)

  // Force-refresh stats + events immediately after a manual scan.
  const handleScanned = useCallback(() => {
    stats.refresh()
    events.refresh()
  }, [stats, events])

  // Clear all recorded detections, then reset UI state and data like a page reload.
  const handleReset = useCallback(async () => {
    await postReset()
    setResetCount((c) => c + 1)
    setActiveId('scanner')
    document.getElementById('app-scroll')?.scrollTo({ top: 0 })
    health.refresh()
    stats.refresh()
    events.refresh()
    model.refresh()
  }, [health, stats, events, model, setActiveId])
```

**توضیح:**
توی فرانت‌اند، فایل `App.tsx` همه کامپوننت‌های داشبورد یعنی اسکنر، کارت‌های KPI، نمودار زمانی، تفکیک نوع حمله، فید زنده و عملکرد مدل رو کنار هم می‌چینه. آمار و رویدادها هر چهار ثانیه و وضعیت سلامت سرور هر ده ثانیه تازه می‌شن. اما اطلاعات مدل از `/api/model` فقط یک بار موقع باز شدن صفحه و یک بار هم موقع کلیک روی `Reset` خونده می‌شه، چون وسط اجرای داشبورد مدل جدیدی آموزش داده نمی‌شه. با کلیک روی `Reset` هم وضعیت اسکنر و فید ریست می‌شه و صفحه برمی‌گرده به بالا.

---

### ۲۰. خواندن داده‌های دقیق مدل از `metrics.json`
**فایل و بخش روی صفحه:** `frontend/src/components/Scanner.tsx` (خطوط ۴۷ تا ۵۵ و ۷۹ تا ۸۴) و `frontend/src/components/ModelPerformance.tsx` (خطوط ۱۷ تا ۲۹ و ۹۰ تا ۹۹)

```tsx
  const trainRows = model?.datasets?.train?.rows
  const evalRows = model?.datasets?.eval?.rows
  const sampleNote =
    trainRows && evalRows
      ? `trained on ${thousands(trainRows)} samples and evaluated on ${thousands(evalRows)} samples`
      : trainRows
        ? `trained on ${thousands(trainRows)} samples`
        : 'trained on labeled SQL queries'
```

```tsx
        <p className="mt-1 max-w-2xl text-[13.5px] leading-[1.5] text-[#8b95a7]">
          Inspect queries in real time with{' '}
          {model?.model ? `a ${model.model} classifier` : 'a trained classifier'}{' '}
          {sampleNote} to flag tautologies, UNION attacks, time-based blind
          probes, and more.
        </p>
```

```tsx
          subtitle={
            model
              ? `${model.model} - ${thousands(
                  model.features.n_features,
                )} features`
              : 'Evaluation metrics'
          }
          right={
            <span className="inline-flex items-center gap-1.5 text-[12px] font-medium text-[#93c5fd]">
              <BrainCircuit className="h-4 w-4 text-[#3b82f6]" />
              {model?.model ?? '—'}
            </span>
          }
```

```tsx
                <span className="font-mono text-[#647084]">
                  Exp 2 (unseen) - {thousands(model.experiment_2_unseen.samples)} test
                </span>
```

**توضیح:**
هیچ عدد یا نام مدل ثابتی توی رابط کاربری هاردکد نشده. هم توی متن زیرعنوان صفحه اسکنر و هم توی بخش عملکرد مدل، نام مدل، تعداد ویژگی‌ها، تعداد نمونه‌های آموزش و ارزیابی و خانه‌های ماتریس درهم‌ریختگی همه مستقیم از `metrics.json` خونده می‌شن و با تابع `thousands` به‌صورت دقیق و بدون گرد شدن نمایش داده می‌شن.

---

### ۲۱. پروکسی توسعه و حالت آفلاین
**فایل و بخش روی صفحه:** `frontend/vite.config.ts` (خطوط ۴۸ تا ۶۵ و ۱۰۱ تا ۱۳۲)

```ts
function handleBackendOffline(
  method: string,
  pathname: string,
  res: http.ServerResponse,
) {
  if (method === 'GET' && pathname === '/api/health') {
    return sendJson(res, 200, {
      status: 'offline',
      model_loaded: false,
    })
  }
  if (method === 'GET' && pathname === '/api/model') {
    const metrics = readMetrics()
    if (metrics) return sendJson(res, 200, metrics)
    return sendJson(res, 404, { error: 'metrics not found' })
  }
```

```ts
        proxyReq.on('error', () => {
          handleBackendOffline(method, pathname, res)
        })
```

**توضیح:**
توی `vite.config.ts` یک پلاگین پروکسی تعریف شده که درخواست‌های `/api/` رو به بک‌اند روی پورت پنج هزار می‌فرسته. اگه بک‌اند خاموش باشه، به‌جای خطاهای اتصال پیاپی، وضعیت `offline` برمی‌گردونه و متریک‌های مدل رو هم مستقیم از `ml/artifacts/metrics.json` می‌خونه تا داشبورد همچنان تمیز باز بشه.

---

## فایل تنظیمات مرکزی و جمع‌بندی

### ۲۲. تنظیمات مرکزی پروژه (`config.py`)
**فایل و بخش روی صفحه:** `config.py` (خطوط ۱۷ تا ۴۸)

```python
# ---- Paths ----
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ML_DIR = BASE_DIR / "ml"
ARTIFACTS_DIR = ML_DIR / "artifacts"
RESULTS_DIR = ML_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"
RUNTIME_DIR = BASE_DIR / "runtime"

for _d in (LOGS_DIR, RUNTIME_DIR, ARTIFACTS_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- ML artifacts ----
MODEL_PATH = ARTIFACTS_DIR / "ML_model.pkl"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# ---- Datasets (Modified = experiment 1 / train ; clean = experiment 2 / eval) ----
TRAIN_DATASET = DATA_DIR / "Modified_SQL_Dataset.csv"
EVAL_DATASET = DATA_DIR / "clean_sql_dataset.csv"

# ---- Database & logs ----
DB_PATH = RUNTIME_DIR / "sql-sniffer.db"
ACCESS_LOG_PATH = Path(os.getenv("ACCESS_LOG_PATH", str(LOGS_DIR / "access.log")))
if not ACCESS_LOG_PATH.is_absolute():
    ACCESS_LOG_PATH = BASE_DIR / ACCESS_LOG_PATH

# ---- Web server ----
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "5000"))

VERSION = "1.0.0"
```

**توضیح:**
در انتها فایل `config.py` تنظیمات مرکزی پروژه هست و همه بخش‌ها مسیرها و تنظیمات رو از همین‌جا می‌خونن. پوشه‌های لاگ، زمان اجرا، آرتیفکت‌ها و نتایج موقع بارگذاری ساخته می‌شن تا مسیرها همیشه آماده باشن. میزبان و پورت هم از فایل `.env` خونده می‌شن و پیش‌فرضشون آدرس محلی و پورت پنج هزار هست.

توضیح کدهای پروژه همین‌جا کامل می‌شه: از پیش‌پردازش، آموزش و فایل متریک‌ها شروع کردیم، بعد ابزار `quick_test`، سرویس API و تشخیص، دیتابیس و مانیتور لاگ رو دیدیم، و در آخر داشبورد و تنظیمات مرکزی رو بررسی کردیم. ممنون از توجهتون.
