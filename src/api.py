from fastapi import FastAPI

from src.engine.load_model import load_system
from src.engine.feature_pipeline import extract_features, normalize
from src.engine.graph_inference import run_inference
from src.engine.decision import make_decision
from src.engine.explain import generate_explanation
from src.engine.id_index_map import build_id_maps
from src.logger_module.logger import log_transaction


app = FastAPI()

# Load once (VERY IMPORTANT)
model, x, edge_index, mean, std = load_system()
user_map, merchant_map, device_map = build_id_maps()


@app.get("/")
def home():
    return {"message": "Fraud Detection API Running"}


@app.post("/transaction")
def process_transaction(txn: dict):

    features = extract_features(txn)
    features = normalize(features, mean, std)

    score = run_inference(
        model, x, edge_index, features,
        txn["user_id"], txn["merchant_id"], txn["device_id"],
        user_map, merchant_map, device_map
    )

    decision, _ = make_decision(score)

    reasons = generate_explanation(
        txn, score, user_map, merchant_map, device_map
    )

    log_transaction(txn, score, decision, ", ".join(reasons))

    return {
        "fraud_score": score,
        "decision": decision,
        "reasons": reasons
    }