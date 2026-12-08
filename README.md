# Madinah Crowd Forecasting

Filling missing per-minute people counts from CCTV cameras in Madinah.
Our team's work for the **Madinah Ethical AI Competition** by **KAUST Academy** on Kaggle (November 2026).

[العربية](#بالعربية) · [English](#english)

---

## English

### The task
Each camera reports how many people pass per minute. The test days (one Friday and one Saturday, 11:00 to 21:14, 13 cameras)
contain four kinds of holes to fill:

| Hole type | What is missing | Rule |
|---|---|---|
| **forecast** | the next 1 to 15 minutes after a moment "now", for a visible camera | no count after "now" may be used |
| **hidden** | a camera hidden for the whole day | the whole published table may be used |
| **hidden-future** | the hidden camera inside the forecast windows | no count after "now" may be used |
| **missing** | short gaps (mostly 5 to 12 minutes) of a visible camera | the whole published table may be used |

**Score** = the mean, over the four types, of (our MAE ÷ the MAE of a reference method). Lower is better; 1.0 equals the
reference. The references are: last value (forecast), best visible camera × factor (hidden, hidden-future), and a
straight line across the gap (missing).

![Map of the test holes](images/test-holes-map.png)

### What the data showed
Crowds come in waves tied to the five daily prayers, with an exit peak about 30 to 40 minutes after each adhan and a large
spike after the Friday (jumuah) prayer. Camera scales differ by up to about 30×.

![Crowd waves after each prayer](images/crowd-waves-after-prayers.png)

### Approach
- **Time and prayer features:** minute of day, minutes since and until each adhan and iqamah, minutes since jumuah, and
  per-camera peak times after each prayer. Prayer times come from the public Umm al-Qura calendar.
- **"Usual curve" features:** for each camera and minute, the median count on the *other* recorded days (same weekday,
  lined up on the adhan), plus the usual change from "now" to "now + H".
- **Reference features:** the straight line across a gap, estimates from the closest correlated camera, and weighted
  multi-camera estimates.
- **Model:** one `HistGradientBoostingRegressor` per hole type (absolute-error loss), each with its own feature set.
- **After the model:** for missing gaps, 60% model + 40% straight line; for hidden, 90% model + 10% reference;
  for hidden-future, a 0.95 scale.
- **Local validation that mimics the scoring:** a backtest that rebuilds the exact test hole layout on two training days
  (Friday and Saturday) with known truth, and computes the competition score per type.
- **Error analysis:** finding where the error comes from (for example, the worst 10% of forecast holes held about half of
  the forecast error, all at prayer turning points) and testing one idea at a time, keeping only the ideas that helped.

![Backtest: truth vs predictions](images/backtest-truth-vs-predictions.png)
*Backtest on a training Friday: the real camera counts (black) vs our predictions (colored) and the reference (grey).*

### Results
| Type | Backtest score (ours ÷ reference) |
|---|---|
| forecast | 0.61 to 0.63 |
| hidden | 0.74 to 0.76 |
| hidden-future | 0.60 to 0.64 |
| missing | 0.82 to 0.85 |
| **Overall** | **about 0.70 to 0.72** |

These are local backtest scores from two runs (runs differ by up to about 0.03, so smaller differences are noise).
On the public leaderboard, an earlier version of our pipeline scored **0.878**, against **1.012** for the starter notebook.

### Repository contents
- `notebooks/madinah_final_pipeline.ipynb`: the final pipeline (features, models, backtest, submission).
- `src/our_ideas_code.py`: a readable copy of the feature code our team added.
- `images/`: figures from our analysis.

The competition data is not included. To run the notebook, open it on Kaggle with the competition dataset attached.

### Tools
Python, pandas, NumPy, scikit-learn, matplotlib, Kaggle Notebooks.

### Team
Built by a small team of friends.

---

## بالعربية

### المهمة
تسجّل كل كاميرا عدد الأشخاص المارّين في كل دقيقة. في أيام الاختبار (يوم جمعة ويوم سبت، من الساعة 11:00 حتى 21:14، وعددها 13 كاميرا)
أربعة أنواع من الفجوات يجب ملؤها:

| النوع | ما الناقص | القاعدة |
|---|---|---|
| **forecast** | الدقائق من 1 إلى 15 بعد لحظة "الآن" لكاميرا ظاهرة | لا يُستعمل أي عدد بعد "الآن" |
| **hidden** | كاميرا مخفية طوال اليوم | يُستعمل الجدول المنشور كله |
| **hidden-future** | الكاميرا المخفية داخل نوافذ التوقع | لا يُستعمل أي عدد بعد "الآن" |
| **missing** | انقطاعات قصيرة لكاميرا ظاهرة | يُستعمل الجدول المنشور كله |

**الدرجة** هي متوسط نسبة خطئنا (MAE) إلى خطأ طريقة مرجعية، لكل نوع من الأنواع الأربعة. الأقل أفضل، والواحد يساوي المرجع.

### ما وجدناه في البيانات
الزحام يأتي في موجات مرتبطة بالصلوات الخمس، وتبلغ ذروة الخروج بعد الأذان بنحو نصف ساعة، مع ذروة كبيرة بعد صلاة الجمعة.

### طريقة الحل
- **خصائص الوقت والصلاة:** الدقيقة من اليوم، والوقت منذ كل أذان وإقامة وحتى الأذان التالي، والوقت منذ صلاة الجمعة. أوقات الصلاة من تقويم أم القرى العام.
- **"المنحنى المعتاد":** العدد المعتاد لكل كاميرا في كل دقيقة من الأيام المسجلة الأخرى، مع محاذاتها على وقت الأذان.
- **خصائص مرجعية:** الخط المستقيم عبر الفجوة، وتقديرات من الكاميرا الأقرب شبهًا.
- **النموذج:** نموذج `HistGradientBoostingRegressor` مستقل لكل نوع، ولكل نوع مجموعة خصائصه.
- **تحقق محلي يحاكي التقييم:** اختبار رجعي يعيد بناء شكل فجوات الاختبار نفسه على يومين من بيانات التدريب، ويحسب الدرجة لكل نوع.
- **تحليل الأخطاء:** تحديد مواضع الخطأ الكبيرة، ثم تجربة فكرة واحدة في كل مرة، والإبقاء على ما يحسّن فقط.

### النتائج
الدرجة الإجمالية في الاختبار الرجعي المحلي نحو 0.70 إلى 0.72 (الجدول في القسم الإنجليزي).
وفي لوحة النتائج العامة حققت نسخة سابقة من الحل 0.878، مقابل 1.012 للحل المبدئي.

### الأدوات
Python و pandas و NumPy و scikit-learn و matplotlib و Kaggle Notebooks.

### الفريق
عمل جماعي لفريق صغير من الأصدقاء. بيانات المسابقة غير مرفقة في هذا المستودع.
