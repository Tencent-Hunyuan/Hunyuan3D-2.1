import torch

from hy3dshape.models.conditioner import DinoImageEncoder

TINY = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
            image_size=28, patch_size=14)

OLD_NAMES = (
    ("attention.q_proj.", "attention.attention.query."),
    ("attention.k_proj.", "attention.attention.key."),
    ("attention.v_proj.", "attention.attention.value."),
    ("attention.o_proj.", "attention.output.dense."),
)


def as_released(state_dict):
    """The encoder's weights under the names the released checkpoints use (transformers 4.x)."""
    out = {}
    for key, value in state_dict.items():
        for new, old in OLD_NAMES:
            key = key.replace(new, old)
        out[key] = value
    return out


def test_released_checkpoint_names_load():
    src = DinoImageEncoder(config=TINY, image_size=28)
    dst = DinoImageEncoder(config=TINY, image_size=28)
    dst.load_state_dict(as_released(src.state_dict()))
    for (name, a), b in zip(src.state_dict().items(), dst.state_dict().values()):
        assert torch.equal(a, b), name
