from src.models.models_torch import SimpleMLP, SimpleCNN
from src.models.models_tf import SimpleMLP as TFMLP
from src.models.models_tf import SimpleCNN as TFCNN

MODEL_REGISTRY = {
    "SimpleMLP": SimpleMLP,
    "SimpleCNN": SimpleCNN,
    "TFMLP": TFMLP,
    "TFCNN": TFCNN,
}