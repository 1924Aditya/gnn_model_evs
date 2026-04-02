import pandas as pd
import os
from datetime import datetime

LOG_FILE = "data/logs/fraud_log.csv"


def log_transaction(txn, score, decision, reason):
    """
    Save transaction result to CSV
    """

    log_data = {
        "transaction_id": txn["transaction_id"],
        "user_id": txn["user_id"],
        "merchant_id": txn["merchant_id"],
        "amount": txn["amount"],
        "risk_score": score,
        "decision": decision,
        "reason": reason,
        "timestamp": datetime.now()
    }

    df = pd.DataFrame([log_data])

    # Ensure directory exists
    os.makedirs("data/logs", exist_ok=True)

    # Append or create file
    if os.path.exists(LOG_FILE):
        df.to_csv(LOG_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(LOG_FILE, index=False)

    print("📁 Transaction logged successfully")