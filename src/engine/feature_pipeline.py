import torch

# SAME FEATURES USED IN TRAINING
FEATURE_COLUMNS = [
    "amount",
    "session_duration",
    "authentication_attempts",
    "transaction_velocity",
    "failed_transaction_count",
    "otp_request_frequency",
    "unusual_device_flag",
    "unusual_ip_flag",
    "unusual_location_flag",
    "unusual_transaction_amount_flag"
]


def extract_features(txn: dict):
    """
    Extract required features from transaction dictionary
    """

    features = []

    for col in FEATURE_COLUMNS:
        if col not in txn:
            raise Exception(f"❌ Missing feature: {col}")

        features.append(txn[col])

    return features


def normalize(features, mean, std):
    """
    Normalize using training mean and std
    """

    x = torch.tensor(features, dtype=torch.float)

    x = (x - mean) / (std + 1e-6)

    return x