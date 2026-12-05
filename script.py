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


DATA_DIR = "./bank_sms_dataset"


# ============================================================
# 1. Load data
# ============================================================

list_of_files = ['train','train2']
train_df = []


for i in range(len(list_of_files)):
    temp_df = pd.read_csv(f"{DATA_DIR}/" + list_of_files[i] +".csv")
    train_df.append(temp_df)

train_df = pd.concat(train_df, ignore_index=True)
val_df = pd.read_csv(f"{DATA_DIR}/validation.csv")
test_df = pd.read_csv(f"{DATA_DIR}/test.csv")

print("Dataset:")
print(f"Train:      {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test:       {len(test_df)}")


# ============================================================
# 2. Text normalization
# ============================================================

from sms_extraction import (  # shared with the API
    normalize_text,
    normalize_for_extraction,
    find_amounts,
    extract_amount,
    extract_date,
)


train_df["text_clean"] = train_df["text"].apply(normalize_text)
val_df["text_clean"] = val_df["text"].apply(normalize_text)
test_df["text_clean"] = test_df["text"].apply(normalize_text)


# ============================================================
# 3. Transaction / non-transaction classifier
# ============================================================

X_train = train_df["text_clean"]
y_train = train_df["is_transaction"].astype(int)

X_val = val_df["text_clean"]
y_val = val_df["is_transaction"].astype(int)

X_test = test_df["text_clean"]
y_test = test_df["is_transaction"].astype(int)


transaction_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            max_features=100000,
            sublinear_tf=True,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
    ),
])


print("\nTraining transaction classifier...")

transaction_model.fit(X_train, y_train)


# ============================================================
# 4. Validation
# ============================================================

val_pred = transaction_model.predict(X_val)

print("\n================ VALIDATION ================")

print(
    classification_report(
        y_val,
        val_pred,
        target_names=[
            "non_transaction",
            "transaction",
        ],
    )
)

print("Accuracy:", accuracy_score(y_val, val_pred))

print("\nConfusion matrix:")
print(confusion_matrix(y_val, val_pred))


# ============================================================
# 5. Test
# ============================================================

test_pred = transaction_model.predict(X_test)

print("\n================ TEST ================")

print(
    classification_report(
        y_test,
        test_pred,
        target_names=[
            "non_transaction",
            "transaction",
        ],
    )
)

print("Accuracy:", accuracy_score(y_test, test_pred))

print("\nConfusion matrix:")
print(confusion_matrix(y_test, test_pred))


# ============================================================
# 6. Transaction type classifier
# ============================================================

transaction_train = train_df[
    train_df["is_transaction"] == True
]

transaction_val = val_df[
    val_df["is_transaction"] == True
]

transaction_test = test_df[
    test_df["is_transaction"] == True
]


type_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            max_features=100000,
            sublinear_tf=True,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
    ),
])


print("\nTraining transaction type classifier...")


type_model.fit(
    transaction_train["text_clean"],
    transaction_train["type"],
)


# ============================================================
# 7. Type validation
# ============================================================

type_val_pred = type_model.predict(
    transaction_val["text_clean"]
)

print("\n================ TYPE VALIDATION ================")

print(
    classification_report(
        transaction_val["type"],
        type_val_pred,
    )
)

print(
    "Accuracy:",
    accuracy_score(
        transaction_val["type"],
        type_val_pred,
    ),
)


# ============================================================
# 8. Type test
# ============================================================

type_test_pred = type_model.predict(
    transaction_test["text_clean"]
)

print("\n================ TYPE TEST ================")

print(
    classification_report(
        transaction_test["type"],
        type_test_pred,
    )
)

print(
    "Accuracy:",
    accuracy_score(
        transaction_test["type"],
        type_test_pred,
    ),
)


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
        "date": transaction_date[0],
        "type": transaction_type,
    }


# ============================================================
# 12. Try examples
# ============================================================

examples = [
    {
        "text":
        "تم الآن خصم 756.00 EGP عند CHILL OUT ALTAQA يوم 20/09/2026",
        "received_at":
        "2026-09-23T11:47:08+03:00",
    },

    {
        "text":
        "تم الخصم مبلغEGP 500.00 الة رقم BOAW746 ALXB يوم 07/09",
        "received_at":
        "2026-09-23T11:47:08+03:00",
    },

    {
        "text":
        "تم تحويل مبلغ 50EGP من حساب رقم xxx9806 فى 02-SEP-2026 عن طريق التحويل اللحظي",
        "received_at":
        "2026-09-23T11:47:08+03:00",
    },

    {
        "text":
        "رمز التحقق الخاص بك هو 482913. لا تشارك الرمز مع أي شخص.",
        "received_at":
        "2026-09-23T11:47:08+03:00",
    },

    {
        "text":
        "رصيد حسابك الحالي هو 5,000 EGP.",
        "received_at":
        "2026-09-23T11:47:08+03:00",
    },
]


# ============================================================
# 13. Save the trained models (loaded by sms_parser_api.py)
# ============================================================

joblib.dump(transaction_model, f"{DATA_DIR}/transaction_model.joblib")
joblib.dump(type_model, f"{DATA_DIR}/type_model.joblib")
print(f"\nSaved models to {DATA_DIR}/")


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



