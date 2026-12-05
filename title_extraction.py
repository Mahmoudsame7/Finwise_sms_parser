"""Merchant / counterparty extraction and transaction title building.

Kept free of model loading and training so the API can import it directly.

    extract_merchant(text)                 -> "CARREFOUR MAADI" | None
    extract_counterparty(text)             -> {"name", "kind", "direction"} | None
    build_title(text, tx_type)             -> {"title", "merchant", "counterparty"}
"""

import re

_DIGIT_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# A placeholder that marks "something was here" (amount, date, time) so a
# merchant capture always stops at it. Chosen so no SMS can contain it.
GAP = "‖"

_AR_LETTER = "ء-ي"

# ---------------------------------------------------------------------------
# Blanking: amounts, dates and times are replaced by GAP
# ---------------------------------------------------------------------------

_CUR = (
    r"(?:(?<![A-Za-z])(?:EGP|L\.?E\.?)(?![A-Za-z])"
    r"|(?<![" + _AR_LETTER + r"])(?:جنيه(?:ا|اً)?(?:\s*مصري)?|ج\.?\s?م\.?)(?![" + _AR_LETTER + r"]))"
)
_NUM = r"(?:\d{1,3}(?:[ ,]\d{3})+(?:\.\d+)?|\d[\d,]*(?:\.\d+)?)"  # 1,500 | 1 500.00 | 50
_AMOUNT_RE = re.compile(
    r"(?:" + _CUR + r"\s*" + _NUM + r"|" + _NUM + r"\s*" + _CUR + r")",
    re.IGNORECASE,
)

_MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
    r"|يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر)"
)
_DATE_RE = re.compile(
    r"(?<!\d)(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"                         # 2026-09-20
    r"|\d{1,2}[\s/\-.]*" + _MONTHS + r"(?:[\s/\-.,]*\d{2,4})?"  # 02-SEP-2026, 20 سبتمبر
    r"|\d{1,2}[/\-.]\d{1,2}(?:[/\-.]\d{2,4})?"                 # 20/09/2026, 07/09
    r")(?!\d)",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?(?!\d)")


def _prepare(text):
    text = str(text).translate(_DIGIT_MAP)
    text = text.replace("٫", ".").replace("٬", ",")
    text = re.sub(r"\s+", " ", text).strip()
    text = _AMOUNT_RE.sub(f" {GAP} ", text)
    text = _TIME_RE.sub(f" {GAP} ", text)
    text = _DATE_RE.sub(f" {GAP} ", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Merchant extraction
# ---------------------------------------------------------------------------

# Where a merchant name ends.
_STOP = (
    r"(?=\s*(?:"
    + GAP
    + r"|[,;:!؟?|()]|\.(?:\s*$|\s+(?![A-Z]))|\s-\s|$"
    r"|\s(?:on|via|using|with|ref|card|credited|debited|if|avail|balance|bal|thank|thanks|call|for inquiries)\b"
    r"|\s(?:يوم|في|فى|بتاريخ|ب?بطاق|الرصيد|رصيد|المتاح|عبر|بواسطة|الى بطاقتك|إلى بطاقتك|لبطاقتك|برقم|رقم مرجعي"
    r"|شكرا|شكراً|للاستفسار|لمزيد|اذا|إذا)"
    r"))"
)
_NAME = r"(?P<m>[^\s" + GAP + r"][^" + GAP + r"]*?)"

# Each pattern captures the merchant in group "m". Order matters: the most
# specific anchors come first.
_MERCHANT_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    # "NETFLIX - purchase amount 120 EGP"
    r"^" + _NAME + r"\s+-\s+(?:purchase|payment)\b",
    # "charged at X", "spent at X", "POS transaction ... at X", "purchase at X"
    r"\b(?:charged|spent|paid|purchase|transaction|used|payment)\b[^" + GAP + r"]*?" + GAP + r"?\s*\bat\s+" + _NAME + _STOP,
    r"(?:^|\s)at\s+" + _NAME + _STOP,
    # "Online payment 50 EGP to X", "Payment to X"
    r"\bpayment\b[^.]*?\bto\s+" + _NAME + _STOP,
    # "Refund of 45 EGP from SPOTIFY credited ..."
    r"\b(?:refund|reversal|cashback)\b[^.]*?\bfrom\s+" + _NAME + _STOP,
    # "Card 1234 purchase 50 EGP X"
    r"\bpurchase\s*" + GAP + r"\s*(?P<m2>[A-Za-z؀-ۿ][^" + GAP + r"]*?)" + _STOP,
    # Arabic: "عند X", "لدى X"
    r"(?:^|\s)(?:عند|لدى|لدي)\s+" + _NAME + _STOP,
    # Arabic purchase / refund: "شراء ... من X", "استرداد ... من X"
    r"(?:شراء|استرداد|استرجاع|مرتجع)[^" + GAP + r"]*?" + GAP + r"?\s*من\s+(?!حساب|ماكين|بطاقت|ATM)" + _NAME + _STOP,
    # Arabic bill payment: "سداد مبلغ ... الى X"
    r"(?:سداد|دفع)[^" + GAP + r"]*?" + GAP + r"?\s*(?:الى|إلى|لصالح|ل)\s+(?!حساب)" + _NAME + _STOP,
    # Arabic card debit: "خصم 50 EGP بطاقة 1234 X", "تم الخصم ... الة رقم BOAW746 X"
    r"(?:خصم|شراء)[^.]*?(?:بطاقة|الة رقم|آلة رقم|ماكينة رقم)\s*(?:رقم\s*)?[*xX]*[A-Za-z]{0,6}\d{3,}\s+" + _NAME + _STOP,
)]

# Things that look like a captured name but are not merchants.
_NOT_MERCHANT = re.compile(
    r"^(?:your|the|a|an|account|card|atm|cash|حساب|حسابك|بطاقتك|ماكينة|الصراف|ATM\s*\w*|xx+\d*|\*+\d*|\d+)$",
    re.IGNORECASE,
)

_BANK_PREFIX = re.compile(
    r"^(?:الاهلي|الأهلي|بنك مصر|CIB|QNB|NBE|Banque Misr|HSBC|ADCB|AAIB|بنك القاهرة)\s*:\s*",
    re.IGNORECASE,
)


def _clean_name(name):
    if not name:
        return None
    name = name.strip(" .-:،,*")
    name = re.sub(r"\s+", " ", name)
    if len(name) < 2 or len(name) > 60 or _NOT_MERCHANT.match(name):
        return None
    if not re.search(r"[A-Za-z؀-ۿ]", name):
        return None
    return name


def extract_merchant(text):
    """Return the merchant name mentioned in a card/purchase/refund SMS, or None."""
    prepared = _BANK_PREFIX.sub("", _prepare(text))
    for pattern in _MERCHANT_PATTERNS:
        m = pattern.search(prepared)
        if m:
            name = _clean_name(m.groupdict().get("m") or m.groupdict().get("m2"))
            if name:
                return name
    return None


# ---------------------------------------------------------------------------
# Transfer counterparty extraction
# ---------------------------------------------------------------------------

_IPA = r"(?P<ipa>[\w.\-]+@[\w.\-]+)"                       # ahmed.m@instapay
_PHONE = r"(?P<phone>(?:\+?2)?01[0125]\d{8}|01[0125][\d*xX]{6,8})"
_MASKED = r"(?P<acct>(?:[xX*]+|\.{2,})\s?\d{3,4})(?!\d)"
_PERSON = r"(?P<name>[A-Za-z؀-ۿ][A-Za-z؀-ۿ.'\s]*?)"

_ACCOUNT_WORDS = r"(?:account|acc|acct|a/c|wallet|mobile|number|card|حساب|محفظة|محفظه|رقم|موبايل|بطاقة)"

_OUT_HINT = re.compile(
    r"(?i)\b(?:sent|transfer(?:red)? to|outgoing|to\b)|تم (?:إرسال|ارسال|تحويل)|إلى|الى|لصالح|حوالة صادرة"
)
_IN_HINT = re.compile(
    r"(?i)\b(?:received|incoming|credited|from)\b|استلام|وارد|إيداع|ايداع|إضافة|اضافة|من\s+(?!حساب|رقم)"
)


def _counterparty_patterns(direction):
    if direction == "out":
        lead = r"(?:\bto\b|\bfor\b|إلى|الى|لصالح|ل\s)"
    else:
        lead = r"(?:\bfrom\b|\bby\b|من|بواسطة)"
    return [re.compile(p, re.IGNORECASE) for p in (
        lead + r"\s*(?:IPA\s*:?\s*)?" + _IPA,
        lead + r"\s*(?:" + _ACCOUNT_WORDS + r"\s*)*(?:\s*:)?\s*" + _PHONE,
        lead + r"\s*(?:" + _ACCOUNT_WORDS + r"\s*)*(?:\s*:)?\s*" + _MASKED,
        lead + r"\s+(?!(?:" + _ACCOUNT_WORDS + r"|your|you|حسابك|another)\b)" + _PERSON + _STOP,
    )]


# Captured "names" that are really generic words
_NOT_PERSON = re.compile(
    r"^(?:your account|another account|account|instapay|انستاباي|حساب آخر|حساب اخر|حسابك"
    r"|التحويل.*|transfer|bank|the bank|ATM.*|you|me)$",
    re.IGNORECASE,
)


def _direction(prepared):
    out_pos = _OUT_HINT.search(prepared)
    in_pos = _IN_HINT.search(prepared)
    if out_pos and (not in_pos or out_pos.start() <= in_pos.start()):
        return "out"
    if in_pos:
        return "in"
    return None


def extract_counterparty(text, direction=None):
    """Find who money was sent to / received from in a transfer SMS.

    Returns {"name": str, "kind": "person"|"ipa"|"phone"|"account", "direction": "in"|"out"}
    or None.
    """
    prepared = _BANK_PREFIX.sub("", _prepare(text))
    direction = direction or _direction(prepared) or "out"

    for pattern in _counterparty_patterns(direction):
        m = pattern.search(prepared)
        if not m:
            continue
        groups = {k: v for k, v in m.groupdict().items() if v}
        if "ipa" in groups:
            return {"name": groups["ipa"], "kind": "ipa", "direction": direction}
        if "phone" in groups:
            return {"name": groups["phone"], "kind": "phone", "direction": direction}
        if "acct" in groups:
            digits = re.sub(r"\D", "", groups["acct"])
            return {"name": f"••{digits}", "kind": "account", "direction": direction}
        name = _clean_name(groups.get("name"))
        if name and not _NOT_PERSON.match(name):
            return {"name": name, "kind": "person", "direction": direction}
    return None


# ---------------------------------------------------------------------------
# Title building
# ---------------------------------------------------------------------------

_SALARY = re.compile(r"(?i)\bsalary\b|\bpayroll\b|راتب|مرتب")
_INSTAPAY = re.compile(r"(?i)insta\s?pay|انستا\s?باي|إنستاباي|IPA\b")
_WALLET = re.compile(r"(?i)\bwallet\b|محفظ|vodafone cash|فودافون كاش")
_REFUND = re.compile(r"(?i)\brefund|\breversal|cashback|استرداد|استرجاع|مرتجع")
_TRANSFER_WORDS = re.compile(r"(?i)transfer|تحويل|حوالة|instapay|انستا")
_RECEIVED = re.compile(
    r"(?i)\b(?:received|incoming|credited)\b|استلام|وارد|إلى حسابك|الى حسابك|لحسابك"
)
_BILL = re.compile(r"(?i)\bbill\b|سداد|فاتورة|fawry|فوري")


def _transfer_label(text):
    if _INSTAPAY.search(text):
        return "InstaPay transfer"
    if _WALLET.search(text):
        return "Wallet transfer"
    return "Transfer"


def build_title(text, tx_type):
    """Return {"title", "merchant", "counterparty"} for a transaction SMS.

    tx_type is the type model's prediction: expense | income | transfer | withdrawal.
    """
    tx_type = (tx_type or "").lower()
    merchant = None
    counterparty = None

    if tx_type == "withdrawal":
        return {"title": "ATM withdrawal", "merchant": None, "counterparty": None}

    if tx_type == "transfer" or (tx_type == "income" and _TRANSFER_WORDS.search(text)):
        # The type model labels incoming money as "income", so a "transfer" is
        # outgoing unless the text clearly says it was received. In outgoing
        # SMS, "from account xxx1234" is the user's own account, not a counterparty.
        if tx_type == "income" or _RECEIVED.search(text):
            direction = "in"
        else:
            direction = "out"
        counterparty = extract_counterparty(text, direction)
        label = _transfer_label(text)
        if counterparty:
            prep = "to" if counterparty["direction"] == "out" else "from"
            if counterparty["kind"] == "account":
                title = f"{label} {prep} account {counterparty['name']}"
            else:
                title = f"{label} {prep} {counterparty['name']}"
        elif tx_type == "income":
            title = "Incoming transfer" if label == "Transfer" else f"Incoming {label}"
        else:
            title = label if label != "Transfer" else "Outgoing transfer"
        return {"title": title, "merchant": None, "counterparty": counterparty}

    merchant = extract_merchant(text)

    if tx_type == "income":
        if merchant and _REFUND.search(text):
            title = f"Refund from {merchant}"
        elif merchant:
            title = merchant
        elif _SALARY.search(text):
            title = "Salary"
        elif _REFUND.search(text):
            title = "Refund"
        else:
            title = "Deposit"
        return {"title": title, "merchant": merchant, "counterparty": None}

    # expense (or anything unknown)
    if merchant:
        title = merchant
    elif _BILL.search(text):
        title = "Bill payment"
    else:
        title = "Card purchase" if re.search(r"(?i)card|بطاق|POS|شراء", text) else "Payment"
    return {"title": title, "merchant": merchant, "counterparty": None}
