def generate_explanation(txn, score, user_map, merchant_map, device_map):
    reasons = []

    # Rule 1: Graph-based risk
    if txn["user_id"] in user_map and len(user_map[txn["user_id"]]) > 5:
        reasons.append("User linked to multiple past transactions")

    if txn["merchant_id"] in merchant_map and len(merchant_map[txn["merchant_id"]]) > 5:
        reasons.append("Merchant associated with many transactions")

    if txn["device_id"] in device_map and len(device_map[txn["device_id"]]) > 5:
        reasons.append("Device reused across transactions")

    # Rule 2: Behavioral flags
    if txn["unusual_device_flag"] == 1:
        reasons.append("Unusual device detected")

    if txn["unusual_ip_flag"] == 1:
        reasons.append("Unusual IP detected")

    if txn["unusual_location_flag"] == 1:
        reasons.append("Unusual location detected")

    if txn["unusual_transaction_amount_flag"] == 1:
        reasons.append("Unusual transaction amount")

    # Rule 3: Velocity / fraud patterns
    if txn["transaction_velocity"] > 3:
        reasons.append("High transaction velocity")

    if txn["failed_transaction_count"] > 0:
        reasons.append("Previous failed transactions")

    if txn["otp_request_frequency"] > 1:
        reasons.append("Multiple OTP requests")

    # Fallback
    if not reasons:
        reasons.append("No strong anomaly detected")

    return reasons