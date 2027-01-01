# مرحلهٔ اول پژوهش: مقایسهٔ Count و TF-IDF

این صفحه خلاصهٔ پژوهش پیش از ممیزی است. [سند اصلی مرحلهٔ اول](../check_point_1.md) و [خروجی چهار جست‌وجو](../../ml/results/) برای پایان‌نامه از کامیت `6b7eb4d` بازگردانده شدند. اعداد آن مرحله را باید با قیدهای زیر خواند.

در مرحلهٔ اول، تنظیمات رگرسیون لجستیک با ویژگی‌های n-gram کلمه و کاراکتر برای دو خانوادهٔ Count و TF-IDF مقایسه شدند. از فولدهای گروهی برای مقایسهٔ داخلی استفاده شد. بهترین تنظیم Count در گزارش تاریخی روی آزمون با فیلتر train-only به Recall برابر ۷۰٫۵۱٪ رسید. این فیلتر، هم‌پوشانی با validation یا یکسانی متن بعد از پیش‌پردازش واقعی مدل را به‌طور کامل کنترل نکرده بود. [مرحلهٔ دوم](checkpoint-2.fa.md) روش جدید و جدول مقایسه را دارد.

## فهرست منابع ذکرشده در گزارش اولیه

| ورودی نام‌برده‌شده | منشأ گزارش‌شده |
| --- | --- |
| `Modified_SQL_Dataset.csv` | مجموعهٔ اولیهٔ آموزش |
| `external_webinject2026_sqli.csv` | WebInject2026 و PayloadsAllTheThings |
| `http_params_dataset_dedup.csv` | `Morzeux/HttpParamsDataset` |
| `web_attacks_csic_sqli_dedup.csv` | `shengqin/web-attacks`، شامل CSIC 2010 |
| `sqliv5_adversarial_dedup.csv` | `nidnogg/sqliv5-dataset` |
| `sqlmap_and_waf_bypasses_dedup.csv` | sqlmap، libinjection-bypasses و fuzzdb |
| `owasp_burp_sqli_dedup.csv` | `mahabharat/OWASP` |

این فهرست نقل تاریخچهٔ پروژه است؛ نگاشت هر ردیف به منبع، نسخهٔ دقیق منابع و مجوز بازنشر از مخزن قابل تأیید نیستند. [شناسنامهٔ داده‌ها](../../data/PROVENANCE.md) اثرانگشت فایل‌های موجود و فرمان بازتولید تفکیک داده را ثبت می‌کند. کد و دادهٔ لازم برای بازتولید کامل تحلیل آماری و ablation مرحلهٔ اول موجود نیست.
