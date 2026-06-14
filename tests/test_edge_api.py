from sq_drl.deployment.api import create_app
from sq_drl.deployment.onnx_inference import ConstantPolicy
from sq_drl.utils.config import load_config


def test_edge_api_returns_safe_action_not_raw_action():
    config = load_config()
    app = create_app(config=config, policy=ConstantPolicy(0))
    client = app.test_client()
    response = client.post("/predict", json={"observation": [0.0, 0.0, 0.94, 0.5]})
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["raw_action"] == 0
    assert payload["safe_action"] == 2
    assert payload["shield_fired"] is True
    assert 0.05 <= payload["projected_soc"] <= 0.95

