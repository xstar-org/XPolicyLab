"""History settings for the RoboDojo Memory experiment checkpoints."""

from contextlib import contextmanager
from pathlib import Path

_HISTORY_SPANS = {"B_dense": 175, "C_long": 375}
_CLIP_FRAMES = 17


def history_profile(name):
    """Return the rollout's fixed clip shape and trained action-step offsets."""
    try:
        span = _HISTORY_SPANS[name]
    except KeyError as error:
        raise ValueError(f"Unknown OpenWAM history profile {name!r}.") from error
    intervals = _CLIP_FRAMES - 2
    offsets = [(i * span + intervals // 2) // intervals for i in range(intervals, -1, -1)]
    return {"clip_frames": _CLIP_FRAMES, "offsets": offsets}


def configure_experiment_backend():
    """Set the shape expected by the external fixed-history experiment runtime."""
    try:
        from openwam import fixed_history
    except ImportError as error:
        raise ValueError("History profiles require the fixed-history experiment OpenWAM source.") from error
    if not hasattr(fixed_history, "HISTORY_VAE_BATCH_SIZE"):
        raise ValueError("The OpenWAM source must support configurable fixed-history VAE batch size.")
    fixed_history.HISTORY_CLIP_FRAMES = _CLIP_FRAMES
    fixed_history.HISTORY_LATENT_FRAMES = (_CLIP_FRAMES - 1) // 4 + 1
    fixed_history.HISTORY_VAE_BATCH_SIZE = 2


@contextmanager
def load_experiment_checkpoint(foundation_path):
    """Fill the experiment's omitted VAE and text weights during strict loading."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    from openwam.model.architectures.base import BaseWAMArchitecture

    foundation = Path(foundation_path).expanduser().resolve(strict=True)
    original_load = BaseWAMArchitecture.load_checkpoint
    frozen_prefixes = ("video_backbone.vae.", "video_backbone.text_encoder.")

    def load_checkpoint(architecture, path, strict=True):
        state = load_file(str(path), device="cpu")
        expected = architecture.state_dict()
        frozen = {key for key in expected if key.startswith(frozen_prefixes)}
        if not strict or expected.keys() - state.keys() != frozen or state.keys() - expected.keys():
            raise ValueError("The experiment checkpoint must omit exactly the frozen encoder tensors.")
        with safe_open(str(foundation), framework="pt", device="cpu") as base:
            if {key for key in base.keys() if key.startswith(frozen_prefixes)} != frozen:
                raise ValueError("The Foundation checkpoint has a different frozen encoder layout.")
            state.update({key: base.get_tensor(key) for key in sorted(frozen)})
        if any(state[key].shape != tensor.shape for key, tensor in expected.items()):
            raise ValueError("A checkpoint tensor does not match the architecture shape.")
        assign = any(parameter.is_meta for parameter in architecture.parameters())
        architecture.load_state_dict(state, strict=True, assign=assign)

    BaseWAMArchitecture.load_checkpoint = load_checkpoint
    try:
        yield
    finally:
        BaseWAMArchitecture.load_checkpoint = original_load
