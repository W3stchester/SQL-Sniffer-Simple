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
**فایل و بخش روی صفحه:** `ml/preprocess.py` (خطوط ۱۴ تا ۵۸)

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
    "sublinear_tf": False,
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

DEFAULT_PREPROCESSING_CONFIG: dict[str, Any] = {
    "normalize_sql": False,
}

DEFAULT_INFERENCE_CONFIG: dict[str, Any] = {
    "sliding_window": {
        "enabled": False,
        "window_size": 200,
        "stride": 100,
    },
}
```

**توضیح:**
بخش ماشین‌لرنینگ از فایل `preprocess.py` شروع می‌شه. توی `SQL_TOKEN_PATTERN` دو نوع توکن تولید می‌شه: کلمه‌ها و شناسه‌ها، و هر علامت تکی مثل کوتیشن، مساوی، سمی‌کالن و خط‌تیره، چون توی حمله‌های تزریق SQL بخش مهمی از سیگنال دقیقاً توی همین علامت‌هاست. پایین‌تر تنظیمات پیش‌فرض شاخه کلمه‌ای و کاراکتری (هر دو با گزینه `sublinear_tf` برای تبدیل هم‌مقیاس به TF-IDF)، وزن ترکیب، انتخاب ویژگی و دو بخش جدید دفاعی یعنی `normalize_sql` و `sliding_window` قرار دارن که برای سازگاری با کانفیگ‌های قدیمی به‌صورت پیش‌فرض خاموش هستن.

---

### ۵. نرمال‌سازی آگاه از SQL و پنجره لغزان
**فایل و بخش روی صفحه:** `ml/preprocess.py` (توابع `normalize_sql_query` و `generate_sliding_windows`، خطوط ۸۸ تا ۱۵۳)

```python
def normalize_sql_query(text: str) -> str:
    raw = "" if text is None else str(text)
    if not raw:
        return ""

    decoded = unquote(raw) if "%" in raw else raw

    def _replace_comment(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            left_slice = decoded[max(0, match.start() - 20) : match.start()]
            right_slice = decoded[match.end() : match.end() + 20]
            lm = _LEFT_ALPHA_RE.search(left_slice)
            rm = _RIGHT_ALPHA_RE.match(right_slice)
            if lm and rm and (lm.group(1) + rm.group(1)).lower() in _SQL_KEYWORDS:
                return ""
            return " "
        if match.group(2) is not None:
            return "--"
        if match.group(3) is not None:
            return "#"
        return "/*"

    cleaned = _COMMENT_LEXER_RE.sub(_replace_comment, decoded)
    cleaned = _CTRL_WS_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned and raw.strip():
        return "/* */"
    return cleaned
```

```python
def generate_sliding_windows(
    text: str, window_size: int = 200, stride: int = 100
) -> list[str]:
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size!r}.")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride!r}.")
    s = "" if text is None else str(text)
    if len(s) <= window_size:
        return [s]

    windows: list[str] = []
    max_start = len(s) - window_size
    pos = 0
    while pos < max_start:
        windows.append(s[pos : pos + window_size])
        pos += stride
    windows.append(s[max_start:])
    return windows
```

**توضیح:**
این دو تابع برای مقابله با پنهان‌سازی (obfuscation) و پر کردن کوئری با متن عادی (good-word padding) اضافه شدن. نکته مهم معماری اینه که هیچ تابع سفارشی به وکتورایزر `scikit-learn` وصل نمی‌شه تا فایل `vectorizer.joblib` صددرصد از اشیاء استاندارد باقی بمونه. `normalize_sql_query` قبل از بردارسازی، یک دور درصد-دیکدینگ URL انجام می‌ده (بدون دست زدن به `+`)، کامنت‌های بسته‌ای که وسط کلیدواژه‌های SQL اومدن (مثل `UnI/*Fk**/ON`) رو به هم می‌چسبونه و بقیه کامنت‌های بسته رو به فاصله تبدیل می‌کنه، نشانه کامنت‌های خطی و هشت رو نگه می‌داره و دنباله‌شون رو پاک می‌کنه و در نهایت فاصله‌های کنترلی رو یکدست می‌کنه. تابع `generate_sliding_windows` هم کوئری‌های طولانی‌تر از `window_size` رو به پنجره‌های هم‌پوشان همراه با پنجره دقیق انتهایی تقسیم می‌کنه تا حمله مخفی‌شده در انتهای کوئری از دست نره.

---

### ۶. خواندن دیتاست و ساخت خط لوله استخراج ویژگی
**فایل و بخش روی صفحه:** `ml/preprocess.py` (توابع `load_dataset` خطوط ۱۵۶ تا ۱۷۰، `_build_word_vectorizer` / `_build_char_vectorizer` خطوط ۱۷۳ تا ۲۰۴ و `build_vectorizer` خطوط ۲۱۸ تا ۲۵۶)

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

```python
def build_vectorizer(
    word_config: dict[str, Any] | None = None,
    char_config: dict[str, Any] | None = None,
    combination_config: dict[str, Any] | None = None,
    feature_selection_config: dict[str, Any] | None = None,
) -> Pipeline:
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
تابع `load_dataset` فایل CSV رو می‌خونه، ردیف‌های خالی و ناقص رو حذف می‌کنه و برچسب‌ها رو به عدد صحیح تبدیل می‌کنه. تابع `build_vectorizer` هم خط لوله دو‌شاخه‌ای `FeatureUnion` و سپس `VarianceThreshold` رو می‌سازه؛ وقتی `sublinear_tf=True` باشه هم شاخه کلمه‌ای و هم شاخه کاراکتری هر دو به `TfidfVectorizer` سوئیچ می‌کنن تا مقیاس هر دو شاخه هم‌تراز باشه، و در حالت پیش‌فرض `CountVectorizer` باقی می‌مونه.

---

### ۷. پارامترهای مدل، جلوگیری از نشت داده و امتیازدهی پنجره‌ای
**فایل و بخش روی صفحه:** `ml/train_model.py` (خطوط ۴۹ تا ۵۰، ۶۱ تا ۷۱، ۱۱۶ تا ۱۵۵ و ۲۱۴ تا ۲۳۸)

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
                     feature_selection_config=None, classifier_params=None, split_config=None,
                     threshold=0.5, preprocessing_config=None, inference_config=None):
    queries, labels = train_df["Query"], train_df["Label"]
    sp = split_config or {}
    fold = 0 if sp.get("fold", 0) == "all" else sp.get("fold", 0)
    tr, te = _split_grouped_fold(
        queries, labels, sp.get("n_splits", 5), fold, sp.get("shuffle", True), sp.get("random_state", RANDOM_STATE)
    )
    prep_cfg = _normalize_preprocessing_config(preprocessing_config)
    inf_cfg = _normalize_inference_config(inference_config)
    vec = build_vectorizer(word_config=word_config, char_config=char_config,
                           combination_config=combination_config, feature_selection_config=feature_selection_config)
    tr_queries = normalize_queries(queries.iloc[tr]) if prep_cfg["normalize_sql"] else queries.iloc[tr]
    X_tr = vec.fit_transform(tr_queries)
    clf = LogisticRegression(**(classifier_params or CLASSIFIER_PARAMS)).fit(X_tr, labels.iloc[tr])
    y_score, fallback, _ = score_queries(
        clf, vec, queries.iloc[te],
        normalize_sql=prep_cfg["normalize_sql"],
        sliding_window=inf_cfg["sliding_window"],
    )
    preds = fallback if y_score is None else [1 if float(s) >= threshold else 0 for s in y_score]
    res = _scores(labels.iloc[te], preds)
    res.update(train_size=int(len(tr)), test_size=int(len(te)))
    return res
```

**توضیح:**
فایل `train_model.py` آموزش و ارزیابی مدل رو انجام می‌ده. تابع `query_groups` بدون تغییر مونده تا حذف تکراری‌های `unseen-only` بین همه آزمایش‌ها کاملاً قابل مقایسه باشه؛ این تابع کوئری‌ها رو با کوچک کردن حروف، یکدست کردن فاصله‌ها و نرمال‌سازی فاصله دور اپراتورهای SQL (مثل `1=1` و `1 = 1`) گروه‌بندی می‌کنه تا موقع تقسیم `StratifiedGroupKFold` نشت داده رخ نده. در `evaluate_holdout` هم وقتی `normalize_sql` فعاله کوئری‌های آموزش قبل از `fit_transform` نرمال می‌شن و بخش آزمون با تابع مشترک `score_queries` (با پشتیبانی از `sliding_window` و دسته‌بندی `window_batch_size=10_000`) امتیازدهی می‌شه.

---

### ۸. جریان آموزش و ذخیره خروجی‌ها
**فایل و بخش روی صفحه:** `ml/train_model.py` (تابع `run_training`، خطوط ۲۸۴ تا ۳۴۷)

```python
    t0 = time.time()
    train_df = load_dataset(train_path)
    print(f"train (exp1): {len(train_df):,} rows  {train_df['Label'].value_counts().to_dict()}")
    exp1 = evaluate_holdout(
        train_df, word_config=word_cfg, char_config=char_cfg, combination_config=combo_cfg,
        feature_selection_config=fs_cfg, classifier_params=clf_params, split_config=split_cfg,
        threshold=threshold, preprocessing_config=prep_cfg, inference_config=inf_cfg,
    )
    _print_block("Experiment 1: within-distribution (grouped holdout)", exp1)

    eval_df = load_dataset(eval_path)
    print(f"eval  (exp2): {len(eval_df):,} rows  {eval_df['Label'].value_counts().to_dict()}")

    vectorizer = build_vectorizer(word_config=word_cfg, char_config=char_cfg,
                                  combination_config=combo_cfg, feature_selection_config=fs_cfg)
    fit_queries = normalize_queries(train_df["Query"]) if prep_cfg["normalize_sql"] else train_df["Query"]
    X_all, y_all = vectorizer.fit_transform(fit_queries), train_df["Label"].to_numpy()
    model = LogisticRegression(**clf_params).fit(X_all, y_all)

    ye = eval_df["Label"].to_numpy()
    y_score, fallback, _ = score_queries(
        model, vectorizer, eval_df["Query"],
        normalize_sql=prep_cfg["normalize_sql"],
        sliding_window=inf_cfg["sliding_window"],
    )
    pred_full = fallback if y_score is None else [1 if float(s) >= threshold else 0 for s in y_score]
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
    metrics = {
        "generated_at": _utc_now_iso(), "sklearn_version": sklearn.__version__,
        "model": "LogisticRegression", "model_params": clf_params, "threshold": threshold,
        "preprocessing": prep_cfg,
        "inference": inf_cfg,
        "features": {
            "n_features": int(X_all.shape[1]),
            "vectorizer": describe_vectorizer(
                word_config=word_cfg, char_config=char_cfg,
                feature_selection_config=fs_cfg, preprocessing_config=prep_cfg,
            ),
        },
        "datasets": {"train": train_meta, "eval": eval_meta, "overlap_note": overlap_note},
        "experiment_1": exp1, "experiment_2_full": exp2_full, "experiment_2_unseen": exp2_unseen,
        "headline": _headline_from_scores(exp2_unseen, exp2_full),
    }
```

**توضیح:**
توی `run_training` بعد از اجرای آزمایش اول، مدل نهایی روی کل دیتاست آموزش (در صورت فعال بودن نرمال‌سازی، روی کوئری‌های نرمال‌شده) آموزش داده می‌شه و آزمایش دوم در دو حالت کامل و `unseen-only` با `score_queries` و آستانه `threshold` محاسبه می‌شه. در آخر علاوه‌بر مدل و وکتورایزر استاندارد، مقادیر `threshold`، `preprocessing` و `inference` هم توی `metrics.json` ذخیره می‌شن تا بک‌اند و حالت `--evaluate-only` دقیقاً از همون تنظیمات استفاده کنن.

---

### ۹. حالت ارزیابی بدون آموزش مجدد
**فایل و بخش روی صفحه:** `ml/train_model.py` (تابع `run_evaluate_only`، خطوط ۳۶۹ تا ۳۹۳)

```python
def run_evaluate_only(eval_path: Path) -> None:
    for p, label in ((MODEL_PATH, "model"), (VECTORIZER_PATH, "vectorizer"), (eval_path, "evaluation CSV")):
        if not p.is_file():
            raise FileNotFoundError(f"Saved {label} not found: {p}")

    t0 = time.time()
    model, vectorizer = joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)
    base_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.is_file() else None
    threshold = _read_threshold(base_metrics)
    prep_cfg = _read_preprocessing_config(base_metrics)
    inf_cfg = _read_inference_config(base_metrics)

    eval_df = load_dataset(eval_path)
    ye = eval_df["Label"].to_numpy()
    y_score, fallback, Xe = score_queries(
        model, vectorizer, eval_df["Query"],
        normalize_sql=prep_cfg["normalize_sql"],
        sliding_window=inf_cfg["sliding_window"],
    )
    pred_full = fallback if y_score is None else [1 if float(s) >= threshold else 0 for s in y_score]
    exp2_full = _scores(ye, pred_full)
    _print_block(f"Evaluate-only: full {eval_path.name} (threshold={threshold})", exp2_full)

    exp2_unseen, overlap_note = _compute_unseen_scores(eval_df, ye, pred_full, _locate_reference_train(base_metrics))
    _print_block(f"Evaluate-only: UNSEEN-only (threshold={threshold})", exp2_unseen)
```

**توضیح:**
حالت `--evaluate-only` هیچ `fit` یا آموزش مجددی انجام نمی‌ده و به آرتیفکت‌های اصلی دست نمی‌زنه. علاوه بر بارگذاری مدل و وکتورایزر، حالا `threshold`، `preprocessing` و `inference` رو هم از `metrics.json` می‌خونه (با مقدار پیش‌فرض `0.5` و خاموش بودن دفاع‌ها اگر موجود نباشن) و با همون `score_queries` ارزیابی می‌کنه تا نتیجه کاملاً با بک‌اند و زمان آموزش هم‌خوان باشه.

---

### ۱۰. نتایج واقعی ذخیره‌شده در `metrics.json`
**فایل و بخش روی صفحه:** `ml/artifacts/metrics.json` (خطوط ۱ تا ۹۰)

```json
{
  "generated_at": "2027-01-01T00:27:16Z",
  "sklearn_version": "1.8.0",
  "model": "LogisticRegression",
  "model_params": {
    "C": 1.0,
    "solver": "liblinear",
    "max_iter": 1000,
    "class_weight": "balanced",
    "penalty": "l2",
    "l1_ratio": null,
    "tol": 0.0001,
    "fit_intercept": true,
    "dual": false,
    "random_state": 42
  },
  "threshold": 0.35,
  "preprocessing": {
    "normalize_sql": true
  },
  "inference": {
    "sliding_window": {
      "enabled": true,
      "window_size": 200,
      "stride": 100
    }
  },
  "features": {
    "n_features": 108568,
    "vectorizer": "sql_norm -> FeatureUnion(word-tfidf 1-2 gram + char_wb-tfidf 2-5 gram) -> VarianceThreshold"
  },
  "datasets": {
    "train": {
      "file": "train.csv",
      "rows": 30918
    },
    "eval": {
      "file": "eval-test.csv",
      "rows": 148324
    },
    "overlap_note": "unseen-only excludes queries matching training after lowercasing, whitespace, and operator-spacing normalization"
  },
  "experiment_1": {
    "accuracy": 99.6,
    "precision": 99.52,
    "recall": 99.38,
    "f1": 99.45,
    "confusion_matrix": { "tn": 3897, "fp": 11, "fn": 14, "tp": 2262 },
    "samples": 6184,
    "train_size": 24734,
    "test_size": 6184
  },
  "experiment_2_full": {
    "accuracy": 95.92,
    "precision": 99.87,
    "recall": 92.33,
    "f1": 95.95,
    "confusion_matrix": { "tn": 70482, "fp": 93, "fn": 5960, "tp": 71789 },
    "samples": 148324
  },
  "experiment_2_unseen": {
    "accuracy": 94.39,
    "precision": 99.85,
    "recall": 89.39,
    "f1": 94.33,
    "confusion_matrix": { "tn": 50914, "fp": 76, "fn": 5903, "tp": 49708 },
    "samples": 106601
  },
  "headline": {
    "accuracy": 94.39,
    "precision": 99.85,
    "recall": 89.39,
    "f1": 94.33
  }
}
```

**توضیح:**
این خروجی آخرین مدل آموزش‌دیده با `ml/config_final_v2_robust.json` و `scikit-learn` نسخه `1.8.0` هست. مدل رگرسیون لجستیک با `C=1.0`، جریمه `l2`، حل‌کننده `liblinear` و `class_weight="balanced"` روی `108,568` ویژگی از ترکیب TF-IDF کلمه‌ای (`1-2` گرام) و کاراکتری (`2-5` گرام) آموزش دیده و هر دو دفاع یعنی `normalize_sql` و `sliding_window` (پنجره `200` با گام `100`) همراه آستانه `0.35` فعالن. روی آزمایش اول (`6,184` نمونه)، دقت `99.6`، دقت مثبت `99.52`، بازیابی `99.38` و F1 برابر `99.45` درصده. روی آزمایش دوم کامل (`148,324` نمونه)، F1 برابر `95.95` درصد و روی حالت سخت‌گیرانه `unseen-only` (`106,601` نمونه)، دقت `94.39`، دقت مثبت `99.85`، بازیابی `89.39` و F1 برابر `94.33` درصده؛ خطای مثبت کاذب فقط `76` مورد و حمله‌های از دست رفته `5,903` مورد هست. همین بخش `headline` توی داشبورد نمایش داده می‌شه.

---

### ۱۱. ابزار مستقل توسعه (`quick_test.py`) و کانفیگ نهایی
**فایل و بخش روی صفحه:** `ml/config.json.example` (خطوط ۳۶ تا ۶۷)، `ml/config_final_v2_robust.json` و ترمینال

```json
    "char": {
      "enabled": [true], // true | false
      "analyzer": ["char_wb"], // "char" | "char_wb"
      "ngram_range": [[3, 5]], // [min_n, max_n] positive ints (e.g. [2, 4], [3, 5], [3, 6])
      "min_df": [3], // int >= 1 or float in (0, 1] (e.g. 2, 3, 5, 0.001)
      "max_df": [1.0], // int >= 1 or float in (0, 1] (e.g. 0.85, 0.95, 1.0)
      "max_features": [60000], // int >= 1 | null (e.g. 30000, 60000, null)
      "binary": [false], // false | true
      "sublinear_tf": [false] // false | true (true switches char branch to TfidfVectorizer)
    },
```

```json
  "evaluation": {
    "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"], // any non-empty subset of these 6
    "primary_metric": "f1", // any metric included in evaluation.metrics
    "threshold": [0.35, 0.5] // float or list strictly in (0, 1) (e.g. 0.3, 0.35, 0.4, 0.5, 0.6)
  },
  "validation": {
    "enabled": false, // false | true
    "path": "data/val_sql_dataset.csv", // CSV path string (required when enabled=true) | null
    "unseen_only": true, // true | false
    "primary_metric": "f1", // any metric in evaluation.metrics | null (defaults to evaluation.primary_metric)
    "threshold": [0.3, 0.35, 0.4, 0.5] // float or list strictly in (0, 1) | null (defaults to evaluation.threshold)
  }
```

```bash
python ml/quick_test.py --config ml/config.json.example
python ml/train_model.py --config ml/config_final_v2_robust.json
```

**توضیح:**
اسکریپت `ml/quick_test.py` برای مقایسه سریع ترکیب‌های مختلف مدل، ویژگی‌ها، `preprocessing`، `inference` و آستانه‌ها طراحی شده، بدون اینکه به `ml/artifacts` دست بزنه. نسخه جدیدش نوار پیشرفت زنده داخل ترمینال داره، کامنت‌های `//` رو توی JSON پشتیبانی می‌کنه، برای کاهش مصرف رم فقط یک وکتورایزر فعال در حافظه نگه می‌داره، امتیازهای مدل رو برای مقایسه چند آستانه کش می‌کنه و از دیتاست `validation` مستقل با فیلتر `unseen_only` هم پشتیبانی می‌کنه. خروجی مدل فعلی پروژه هم از کانفیگ تک‌مقداره `ml/config_final_v2_robust.json` ساخته شده.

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
**فایل و بخش روی صفحه:** `backend/app.py` (خطوط ۱۰۶ تا ۱۳۴)

```python
@app.post("/api/reset")
def reset():
    global _metrics_cache
    cleared = database.clear_events()
    _metrics_cache = _load_metrics()
    detection.reload_threshold()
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
اندپوینت `reset` همه رویدادها رو پاک می‌کنه، کش `metrics.json` رو از دیسک تازه می‌کنه و با `detection.reload_threshold()` تنظیمات آستانه، نرمال‌سازی و پنجره لغزان رو هم دوباره می‌خونه. توی `events` مقدار `limit` داخل `try/except` تبدیل به عدد می‌شه؛ اگه نامعتبر یا کمتر از یک باشه خطای `400` می‌ده و روی حداکثر `500` محدود می‌شه. اندپوینت `stats` هم آمار تجمیعی رو از دیتابیس می‌گیره و بخش `headline` رو از کش متریک‌ها بهش اضافه می‌کنه.

---

### ۱۵. سرویس تشخیص (`detection.py`)
**فایل و بخش روی صفحه:** `backend/detection.py` (خطوط ۲۱، ۳۶ تا ۹۹ و ۱۱۰ تا ۱۶۶)

```python
DEFAULT_THRESHOLD = 0.5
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
@lru_cache(maxsize=1)
def _load_inference_settings() -> dict:
    default_sw = DEFAULT_INFERENCE_CONFIG["sliding_window"]
    settings: dict = {
        "threshold": DEFAULT_THRESHOLD,
        "normalize_sql": bool(DEFAULT_PREPROCESSING_CONFIG["normalize_sql"]),
        "sliding_window": dict(default_sw),
    }
    if not METRICS_PATH.exists():
        return settings
    ...
```

```python
def classify_attack_type(query: str) -> str:
    raw = "" if query is None else str(query)
    normalized = normalize_sql_query(raw)
    for label, pattern in _ATTACK_PATTERNS:
        if pattern.search(normalized):
            return label
    if normalized != raw:
        for label, pattern in _ATTACK_PATTERNS:
            if pattern.search(raw):
                return label
    return "Generic / Obfuscated"


def _attack_scores(queries: list[str]) -> list[float]:
    settings = _load_inference_settings()
    model, vectorizer = _load()
    positive_column = list(model.classes_).index(1)
    proc = [normalize_sql_query(q) for q in queries] if settings["normalize_sql"] else list(queries)
    scores = [
        float(s)
        for s in model.predict_proba(vectorizer.transform(proc))[:, positive_column]
    ]
    sw = settings["sliding_window"]
    if sw["enabled"]:
        ws = int(sw["window_size"])
        st = int(sw["stride"])
        win_pairs: list[tuple[int, str]] = []
        for idx, text in enumerate(proc):
            if len(text) > ws:
                for win in generate_sliding_windows(text, window_size=ws, stride=st):
                    win_pairs.append((idx, win))
        if win_pairs:
            win_scores = model.predict_proba(
                vectorizer.transform([w for _, w in win_pairs])
            )[:, positive_column]
            for (parent_idx, _), ws_score in zip(win_pairs, win_scores):
                val = float(ws_score)
                if val > scores[parent_idx]:
                    scores[parent_idx] = val
    return scores


def detect(query: str) -> dict:
    """Classify a single query/payload.

    Returns: {query, prediction(0|1), confidence(float), verdict, attack_type}
    """
    query = "" if query is None else str(query)
    proba = float(_attack_scores([query])[0])
    prediction = int(proba >= get_threshold())
    return {
        "query": query,
        "prediction": prediction,
        "confidence": round(proba, 4),
        "verdict": "Suspicious" if prediction == 1 else "Normal",
        "attack_type": classify_attack_type(query) if prediction == 1 else None,
    }
```

**توضیح:**
فایل `detection.py` سرویس تشخیص پروژه هست. مدل و وکتورایزر با `lru_cache` یک بار بارگذاری می‌شن و `_load_inference_settings` هم `threshold`، `normalize_sql` و `sliding_window` رو مستقیم از `metrics.json` می‌خونه و کش می‌کنه (با آستانه پیش‌فرض `0.5` در نبود فایل). توی `_attack_scores` اگر نرمال‌سازی فعال باشه کوئری قبل از بردارسازی پاک‌سازی می‌شه و اگر پنجره لغزان فعال باشه برای کوئری‌های طولانی‌تر از `window_size` همه پنجره‌ها یکجا امتیازدهی و بیشینه احتمال انتخاب می‌شه. تابع `classify_attack_type` هم اول متن نرمال‌شده رو با الگوهای رجکس چک می‌کنه تا حمله‌هایی که با کامنت تیکه‌تیکه شدن مثل `UnI/*Fk**/ON sElECT` درست با برچسب `Union-based` دسته‌بندی بشن.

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
TRAIN_DATASET = DATA_DIR / "train.csv"
EVAL_DATASET = DATA_DIR / "eval-test.csv"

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

توضیح کدهای پروژه همین‌جا کامل می‌شه: از پیش‌پردازش، نرمال‌سازی SQL، پنجره لغزان، آموزش و فایل متریک‌ها شروع کردیم، بعد ابزار `quick_test` و کانفیگ `config_final_v2_robust.json`، سرویس API و تشخیص هوشمند، دیتابیس و مانیتور لاگ رو دیدیم، و در آخر داشبورد و تنظیمات مرکزی رو بررسی کردیم. ممنون از توجهتون.


