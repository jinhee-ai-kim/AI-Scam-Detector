import io
import os
import urllib.request
import zipfile

import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
SMS_CACHE = os.path.join(CACHE_DIR, "sms_spam_cache.csv")
EMAIL_CACHE = os.path.join(CACHE_DIR, "phishing_email_cache.csv")

_UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def load_sms_spam() -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(SMS_CACHE):
        print("  [SMS Spam] Loading from cache...")
        return pd.read_csv(SMS_CACHE)[["text", "label"]]

    print("  [SMS Spam] Downloading from UCI ML Repository...")
    try:
        with urllib.request.urlopen(_UCI_URL, timeout=30) as resp:
            zip_bytes = resp.read()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
            # the file inside is called SMSSpamCollection (no extension)
            data_name = next(n for n in z.namelist() if "SMSSpamCollection" in n)
            with z.open(data_name) as f:
                df = pd.read_csv(
                    f, sep="\t", header=None,
                    names=["label_str", "text"], encoding="latin-1"
                )
    except Exception as e:
        raise RuntimeError(
            f"Failed to download SMS Spam Collection from UCI: {e}\n"
            "Check your internet connection or download manually from:\n"
            "https://archive.ics.uci.edu/dataset/228/sms+spam+collection"
        )

    df["label"] = (df["label_str"] == "spam").astype(int)
    df = df[["text", "label"]]
    df.to_csv(SMS_CACHE, index=False)
    print(f"  [SMS Spam] {len(df)} samples cached.")
    return df


def load_phishing_email() -> pd.DataFrame:
    os.makedirs(CACHE_DIR, exist_ok=True)

    if os.path.exists(EMAIL_CACHE):
        print("  [Phishing Email] Loading from cache...")
        return pd.read_csv(EMAIL_CACHE)[["text", "label"]]

    print("  [Phishing Email] Trying HuggingFace datasets...")
    try:
        from datasets import load_dataset

        # try a few known namespaced dataset IDs
        candidates = [
            ("zefang-liu/phishing-email-dataset", "train"),
            ("ealvaradob/phishing-dataset", "train"),
        ]
        df = None
        for ds_id, split in candidates:
            try:
                dataset = load_dataset(ds_id, split=split)
                df = dataset.to_pandas()
                print(f"  [Phishing Email] Loaded '{ds_id}' — {len(df)} samples.")
                break
            except Exception:
                continue

        if df is None:
            raise RuntimeError("No phishing email dataset found on HuggingFace.")

        # normalize column names — use substring matching so "Email Text", "Email Type" etc. work
        print(f"  [Phishing Email] Columns: {list(df.columns)}")
        text_col = next(
            (c for c in df.columns if any(k in c.lower() for k in ("text", "body", "message", "content"))),
            None,
        )
        label_col = next(
            (c for c in df.columns if any(k in c.lower() for k in ("label", "type", "class", "phish", "spam", "category"))),
            None,
        )
        # fallback: first col = text, last col = label
        if text_col is None:
            text_col = df.columns[0]
        if label_col is None:
            label_col = df.columns[-1]
        # avoid both pointing to same column
        if text_col == label_col:
            text_col = df.columns[0]
            label_col = df.columns[-1]
        print(f"  [Phishing Email] Using text='{text_col}', label='{label_col}'")
        print(f"  [Phishing Email] Label values: {df[label_col].value_counts().to_dict()}")
        df = df.rename(columns={text_col: "text", label_col: "label"})

        if df["label"].dtype == object:
            mapping = {}
            for v in df["label"].unique():
                lower = str(v).lower()
                mapping[v] = 1 if any(k in lower for k in ("spam", "phish", "scam", "malicious")) else 0
            df["label"] = df["label"].map(mapping)
        else:
            df["label"] = (df["label"].astype(int) > 0).astype(int)

        df = df[["text", "label"]].dropna()
        df.to_csv(EMAIL_CACHE, index=False)
        return df

    except Exception as e:
        print(f"  [Phishing Email] Skipped: {e}")
        return pd.DataFrame(columns=["text", "label"])


def load_all() -> pd.DataFrame:
    sms = load_sms_spam()
    email = load_phishing_email()
    combined = pd.concat([sms, email], ignore_index=True)
    combined = combined.dropna(subset=["text"])
    combined["text"] = combined["text"].astype(str)
    combined["label"] = combined["label"].astype(int)
    return combined.reset_index(drop=True)


if __name__ == "__main__":
    df = load_all()
    total = len(df)
    spam = df["label"].sum()
    print(f"\nTotal samples : {total}")
    print(f"Spam          : {spam} ({spam/total*100:.1f}%)")
    print(f"Ham           : {total - spam}")
    print(df.head())
