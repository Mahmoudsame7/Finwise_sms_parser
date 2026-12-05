import re
import json
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
)

from datetime import date, timedelta

transaction_model = joblib.load("./bank_sms_dataset/transaction_model.joblib")
type_model = joblib.load("./bank_sms_dataset/type_model.joblib")

_DIGIT_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_for_extraction(text):
    text = str(text).translate(_DIGIT_MAP)
    text = text.replace("٫", ".").replace("٬", ",")  # Arabic decimal / thousands
    return re.sub(r"\s+", " ", text).strip()


def normalize_text(text):
    text = str(text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    # Normalize EGP variations
    text = re.sub(r"(?i)egp", " EGP ", text)

    # Normalize punctuation spacing
    text = re.sub(r"\s+", " ", text)

    return text.strip()



# ============================================================
# 9. Amount extraction
# ============================================================

_LATIN_CUR = r"(?<![A-Za-z])(?:EGP|L\.?E\.?)(?![A-Za-z])"
_ARABIC_CUR = r"(?<![\u0600-\u06FF])(?:جنيه(?:\s*مصري)?|ج\.?\s?م\.?)(?![\u0600-\u06FF])"
CUR = "(?:" + _LATIN_CUR + "|" + _ARABIC_CUR + ")"

# 1,234.50 | 1234.5 | 50   (no whitespace allowed inside a number)
NUM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"

AMOUNT_RE = re.compile(
    r"(?:" + CUR + r"\s*(?P<a1>" + NUM + r")"
                                         r"|(?<![A-Za-z\d,.])(?P<a2>" + NUM + r")\s*" + CUR + r")",
    re.IGNORECASE,
)

# Words that, just before a number, say what the number is.
POSITIVE = (
    "خصم", "سحب", "شراء", "تحويل", "ايداع", "إيداع", "مبلغ", "استلام",
    "debit", "credit", "purchase", "withdraw", "transfer", "paid", "received",
)
NEGATIVE = (
    "رصيد", "المتاح", "الحد", "balance", "avail", "limit",
)

CONTEXT_CHARS = 40


def find_amounts(text):
    """Return every currency amount in the text with a context score.

    Higher score = more likely to be the transaction amount.
    Useful to show in a review UI when the top two scores are close.
    """
    text = normalize_for_extraction(text)
    results = []
    prev_end = 0

    for m in AMOUNT_RE.finditer(text):
        raw = m.group("a1") or m.group("a2")
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue

        left = text[max(prev_end, m.start() - CONTEXT_CHARS):m.start()].lower()
        score = sum(w in left for w in POSITIVE) - 3 * sum(w in left for w in NEGATIVE)

        results.append({"value": value, "span": m.span(), "score": score})
        prev_end = m.end()

    return results


def extract_amount(text):
    candidates = find_amounts(text)
    if not candidates:
        return None
    # max() keeps the first candidate on ties
    return max(candidates, key=lambda c: c["score"])["value"]


# ============================================================
# 10. Date extraction
# ============================================================

MONTHS = {
    # English full + abbreviations
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
    # Arabic (Gregorian, as used by Egyptian banks)
    "يناير": 1, "فبراير": 2, "مارس": 3, "أبريل": 4, "ابريل": 4, "مايو": 5,
    "يونيو": 6, "يوليو": 7, "أغسطس": 8, "اغسطس": 8, "سبتمبر": 9,
    "أكتوبر": 10, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
}

TIME_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)")

ISO_RE = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")

NAMED_RE = re.compile(
    r"(?<!\d)(\d{1,2})[\s/\-.]*([A-Za-z\u0600-\u06FF]{3,9})[\s/\-.,]*(\d{4}|\d{2})?(?!\d)"
)

# Same separator must be used twice; "." only accepted when a year is present
NUMERIC_RE = re.compile(r"(?<!\d)(\d{1,2})([/\-.])(\d{1,2})(?:\2(\d{4}|\d{2}))?(?!\d)")


def _build(day, month, year, recv):
    """Validate and build a date. Infers the year from the received date."""
    inferred = year is None

    if inferred:
        if recv is None:
            return None
        year = recv.year
    else:
        if year < 100:
            year += 2000
        if not 2000 <= year <= 2100:
            return None

    try:
        result = date(year, month, day)
    except ValueError:
        return None

    # "30/12" received on Jan 2 means last year, not the future
    if inferred and recv and result > recv + timedelta(days=2):
        try:
            result = date(year - 1, month, day)
        except ValueError:
            return None

    return result


def extract_date(text, received_at=None):
    """Return (iso_date or None, source) where source is 'text',
    'received_at' (fallback), or None."""
    recv = pd.to_datetime(received_at).date() if received_at else None

    text = normalize_for_extraction(text)

    # Blank out amounts and times (same length, so nothing shifts) so that
    # "5.12 EGP" or "11:47" can never be mistaken for a date.
    text = AMOUNT_RE.sub(lambda m: " " * len(m.group()), text)
    text = TIME_RE.sub(lambda m: " " * len(m.group()), text)

    # 1) ISO: 2026-09-20
    for m in ISO_RE.finditer(text):
        d = _build(int(m.group(3)), int(m.group(2)), int(m.group(1)), recv)
        if d:
            return d.isoformat(), "text"

    # 2) Named month: 02-SEP-2026, 20 سبتمبر 2026
    for m in NAMED_RE.finditer(text):
        month = MONTHS.get(m.group(2).lower())
        if not month:
            continue
        year = int(m.group(3)) if m.group(3) else None
        d = _build(int(m.group(1)), month, year, recv)
        if d:
            return d.isoformat(), "text"

    # 3) Numeric: 20/09/2026, 20-09-26, 07/09 (day-first by default, as in Egypt,
    #    but some banks send month-first, e.g. "05-20" = May 20)
    for m in NUMERIC_RE.finditer(text):
        sep, year = m.group(2), m.group(4)
        if sep == "." and year is None:
            continue

        a, b = int(m.group(1)), int(m.group(3))
        year = int(year) if year else None

        day_first = _build(a, b, year, recv)
        month_first = _build(b, a, year, recv)
        options = [d for d in (day_first, month_first) if d]

        if not options:
            continue

        d = options[0]  # day-first wins unless it was invalid
        if len(options) == 2 and options[0] != options[1] and recv:
            # Ambiguous (e.g. 05-10): pick the reading closest to the arrival date
            d = min(options, key=lambda x: abs((x - recv).days))

        return d.isoformat(), "text"

    # 4) Nothing in the text ("تم الآن خصم ..."): the SMS arrival date is the best guess
    if recv:
        return recv.isoformat(), "received_at"

    return None, None


# ============================================================
# 11. Complete parser
# ============================================================

def parse_sms(text, received_at=None):

    text_clean = normalize_text(text)

    # First decide whether this is a transaction
    is_transaction = transaction_model.predict(
        [text_clean]
    )[0]

    if not is_transaction:

        return {
            "isTransaction": False,
            "amount": None,
            "date": None,
            "type": None,
        }

    # Extract amount
    amount = extract_amount(text_clean)

    # Extract date
    transaction_date = extract_date(
        text_clean,
        received_at,
    )

    # Predict transaction type
    transaction_type = type_model.predict(
        [text_clean]
    )[0]

    return {
        "isTransaction": True,
        "amount": amount,
        "date": transaction_date,
        "type": transaction_type,
    }





examples = [
    {
        "text":
        "شكرًا لاستخدامك بطاقة بنك مصر ***6189، تم الآن خصم 6243.56 EGPعند BEAT ELKABAB يوم 24/09/2026",
        "received_at":
        "2026-09-23T11:47:08+03:00",
    },

    {
        "text":
        "تم خصم 142.86EGP    من حساب xxx9806       لاتمام عملية الشراء بتاريخ 20-SEP-2026  عن طريق شبكة التحويل اللحظي",
        "received_at":
        "2026-09-23T11:47:08+03:00",
    },

    {
        "text":"Dear Valued Customer, you have received an IPN Transfer of EGP 40000.00 from محمود سامح محمد سليمان with transaction no. FT2622115RF8 on 2026-08-09. ",
        "received_at":
            "2026-09-23T11:47:08+03:00",
    },
    {
        "text":"تم تنفيذ تحويل لحظي من بطاقتكم مسبقة الدفع بمبلغ 28000.00 جم إلى Mahmoud S** M*** S*** رقم مرجعي 652787106835 يوم 05-20 الساعة 19:59 للمزيد اتصل بـ 19623",
        "received_at":
            "2026-09-23T11:47:08+03:00",
    },
    {
        "text":"تم خصم 250000.00 EGP من حسابك 200000356421 فى 07/09/2026 12:29:03 PM علما بأن رصيدكم الحالي 52780.29 برجاء الدخول على الرابط التالى لتقييم مدى رضاك عن مستوى الخدمه https://bit.ly/2OHrV93",
        "received_at":
            "2026-09-23T11:47:08+03:00",
    },
    {
        "text":"عميلنا العزيز, نوجه عناية سيادتكم أنه تم إضافة 4000.00 EGP الى حسابك رقم 100001037114 فى 02/09/2026 11:43:27 AM علما بأن رصيدكم الحالى 5550.00 شكرا لاختيارك ADIB",
        "received_at":
            "2026-09-23T11:47:08+03:00",
    },



]


print("\n================ EXAMPLES ================")

for example in examples:

    result = parse_sms(
        example["text"],
        example["received_at"],
    )

    print("\nSMS:")
    print(example["text"])

    print("Prediction:")
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )

