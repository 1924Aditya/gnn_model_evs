import pandas as pd

def build_id_maps():
    df = pd.read_csv("data/raw/fraud_dataset.csv")

    user_map = {}
    merchant_map = {}
    device_map = {}

    for idx, row in df.iterrows():

        # USER MAP
        user = row["user_id"]
        user_map.setdefault(user, []).append(idx)

        # MERCHANT MAP
        merchant = row["merchant_id"]
        merchant_map.setdefault(merchant, []).append(idx)

        # DEVICE MAP
        device = row["device_id"]
        device_map.setdefault(device, []).append(idx)

    print("✅ ID maps created")

    return user_map, merchant_map, device_map