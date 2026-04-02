from engine.load_model import load_system
from engine.feature_pipeline import extract_features, normalize
from engine.graph_inference import run_inference
from engine.decision import make_decision
from logger_module.logger import log_transaction
from engine.id_index_map import build_id_maps
from engine.explain import generate_explanation


if __name__ == "__main__":

    model, x, edge_index, mean, std = load_system()

    # Build maps
    user_map, merchant_map, device_map = build_id_maps()

    txn = {
        "transaction_id": "TXN_TEST_2",
        "user_id": "michelle89",
        "merchant_id": "8bdff36c-efba-4260-a801-8bd36f0f2eb0",
        "device_id": "0c51ef4f-41a8-41da-b721-b74a8055dc4c",

        "amount": 5000,
        "session_duration": 120,
        "authentication_attempts": 1,
        "transaction_velocity": 5,
        "failed_transaction_count": 1,
        "otp_request_frequency": 2,
        "unusual_device_flag": 1,
        "unusual_ip_flag": 1,
        "unusual_location_flag": 1,
        "unusual_transaction_amount_flag": 1
    }

    print("\n🔄 Processing transaction with graph connections...")

    # Step 1: Feature extraction
    features = extract_features(txn)

    # Step 2: Normalize
    features = normalize(features, mean, std)

    # Step 3: Inference
    score = run_inference(
        model, x, edge_index, features,
        txn["user_id"], txn["merchant_id"], txn["device_id"],
        user_map, merchant_map, device_map
    )

    # Step 4: Decision
    decision, _ = make_decision(score)

    # Step 5: Explainability
    reasons = generate_explanation(
        txn, score, user_map, merchant_map, device_map
    )

    # Convert reasons list → string for logging
    reason_text = ", ".join(reasons)

    # Step 6: Logging
    log_transaction(txn, score, decision, reason_text)

    # Step 7: Output
    print("\n===== FINAL RESULT =====")
    print("Fraud Score:", score)
    print("Decision:", decision)

    print("Reasons:")
    for r in reasons:
        print("-", r)