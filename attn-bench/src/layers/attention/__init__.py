from torch import nn

from .default import MultiHeadSelfAttention


def attention_class(name: str) -> type[nn.Module]:
    """
    Attention implementation by name
    :param name: default or morpho
    :return: attention module class
    """
    match name:
        case "default":
            return MultiHeadSelfAttention
        case "morpho":
            from .morpho_attention import MultiHeadSelfAttention as MorphoSelfAttention

            return MorphoSelfAttention
        case _:
            raise ValueError(f"unknown attention {name!r}, expected default or morpho")


__all__ = ["MultiHeadSelfAttention", "attention_class"]
