
"""Validation for the Muse Glimmer DFlash-2 assistant GGUF.

The target model remains a Muse Glimmer GGUF. Its DFlash assistant is a separate
GGUF with architecture dflash and is embedded unchanged in the Basalt pack.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from gguf_reader import GGUFFile
from model_sections import ConvertError, _dims


_TARGET_ARCH = "museglimmer"
_DFLASH_ARCH = "dflash"
_TARGET_WIDTH = 6656
_TARGET_LAYERS = 52
_DRAFT_LAYERS = 5
_DRAFT_BLOCK = 16


def _integer(metadata: dict[str, Any], key: str, *, minimum: int = 1) -> int:
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConvertError(f"DFlash GGUF: {key} must be an integer >= {minimum}, got {value!r}")
    return value


def _shape(tensors: dict[str, Any], name: str, expected: tuple[int, ...]):
    tensor = tensors.get(name)
    if tensor is None:
        raise ConvertError(f"DFlash GGUF: required tensor {name} is missing")
    actual = tuple(_dims(tensor))   # the GGUF pads every shape to four dims (trailing 1s)
    if actual != expected:
        raise ConvertError(f"DFlash GGUF: {name} has shape {actual}, expected {expected}")
    return tensor


def validate_dflash_metadata(
    metadata: dict[str, Any],
    tensor_list: list[Any],
    target_metadata: dict[str, Any],
    source_name: str = "DFlash GGUF",
) -> dict[str, Any]:
    """Validate a Muse Glimmer assistant against the target GGUF metadata."""
    if metadata.get("general.architecture") != _DFLASH_ARCH:
        raise ConvertError(
            f"{source_name}: general.architecture must be 'dflash', "
            f"got {metadata.get('general.architecture')!r}"
        )
    if target_metadata.get("general.architecture") != _TARGET_ARCH:
        raise ConvertError(f"{source_name}: target architecture must be {_TARGET_ARCH}")

    prefix = "dflash."
    width = _integer(metadata, prefix + "embedding_length")
    layer_count = _integer(metadata, prefix + "block_count")
    block_size = _integer(metadata, prefix + "block_size")
    conv_kernel = _integer(metadata, prefix + "conv_kernel_size")
    conv_group = _integer(metadata, prefix + "conv_group_size")
    selector_rank = _integer(metadata, prefix + "selector_rank")
    selector_top_k = _integer(metadata, prefix + "selector_top_k")
    head_count = _integer(metadata, prefix + "attention.head_count")
    kv_head_count = _integer(metadata, prefix + "attention.head_count_kv")
    head_dim = _integer(metadata, prefix + "attention.key_length")
    ff_width = _integer(metadata, prefix + "feed_forward_length")

    target_width = int(target_metadata.get("museglimmer.embedding_length", 0) or 0)
    target_layers = int(target_metadata.get("museglimmer.block_count", 0) or 0)
    if width != _TARGET_WIDTH or target_width != _TARGET_WIDTH:
        raise ConvertError(
            f"{source_name}: assistant width {width}, target width {target_width}; Muse Glimmer requires {_TARGET_WIDTH}"
        )
    if target_layers != _TARGET_LAYERS:
        raise ConvertError(f"{source_name}: target has {target_layers} layers, expected {_TARGET_LAYERS}")
    if layer_count != _DRAFT_LAYERS:
        raise ConvertError(f"{source_name}: DFlash has {layer_count} layers, expected {_DRAFT_LAYERS}")
    if block_size != _DRAFT_BLOCK:
        raise ConvertError(f"{source_name}: DFlash block size is {block_size}, expected {_DRAFT_BLOCK}")
    if width % conv_group:
        raise ConvertError(f"{source_name}: hidden size {width} is not divisible by conv_group_size {conv_group}")
    if kv_head_count > head_count or head_count % kv_head_count:
        raise ConvertError(
            f"{source_name}: invalid attention geometry ({head_count} Q heads, {kv_head_count} KV heads)"
        )

    target_ids = metadata.get(prefix + "target_layers")
    if not isinstance(target_ids, list) or len(target_ids) != _DRAFT_LAYERS:
        raise ConvertError(
            f"{source_name}: {prefix}target_layers must contain {_DRAFT_LAYERS} target layer inputs"
        )
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 1 or i > target_layers for i in target_ids):
        raise ConvertError(f"{source_name}: target_layers must be 1-based layer inputs in [1, {target_layers}]")
    if target_ids != sorted(set(target_ids)):
        raise ConvertError(f"{source_name}: target_layers must be strictly increasing")

    target_tokens = target_metadata.get("tokenizer.ggml.tokens")
    assistant_tokens = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(target_tokens, list) or not isinstance(assistant_tokens, list) or assistant_tokens != target_tokens:
        raise ConvertError(f"{source_name}: assistant vocabulary differs from the target Muse Glimmer vocabulary")
    vocab_size = len(target_tokens)
    mask_id = metadata.get("tokenizer.ggml.mask_token_id")
    if isinstance(mask_id, bool) or not isinstance(mask_id, int) or not 0 <= mask_id < vocab_size:
        raise ConvertError(f"{source_name}: tokenizer.ggml.mask_token_id is missing or outside the target vocabulary")

    tensors = {tensor.name: tensor for tensor in tensor_list}
    if len(tensors) != len(tensor_list):
        raise ConvertError(f"{source_name}: duplicate tensor names")
    if "markov_w1.weight" in tensors or "markov_w2.weight" in tensors:
        raise ConvertError(f"{source_name}: DSpark/Markov tensors are not part of the Muse Glimmer DFlash-2 assistant")

    # The assistant borrows the target's embedding table and output projection when those tensors are absent.
    groups = width // conv_group
    projected = 2 * conv_kernel * groups
    q_width = head_count * head_dim
    kv_width = kv_head_count * head_dim
    for name, shape in (
        ("fc.weight", (width * len(target_ids), width)),
        ("enc.output_norm.weight", (width,)),
        ("output_norm.weight", (width,)),
        ("selector_predecessor.weight", (selector_rank, vocab_size)),
        ("selector_successor.weight", (selector_rank, vocab_size)),
        ("selector_hidden.weight", (width, selector_rank)),
    ):
        _shape(tensors, name, shape)

    for name in ("selector_predecessor.weight", "selector_successor.weight", "selector_hidden.weight"):
        if tensors[name].type_name != "BF16":
            raise ConvertError(f"{source_name}: {name} is {tensors[name].type_name}, expected BF16")

    for layer in range(layer_count):
        base = f"blk.{layer}."
        for name in ("attn_norm.weight", "ffn_norm.weight"):
            _shape(tensors, base + name, (width,))
        _shape(tensors, base + "attn_q.weight", (width, q_width))
        for name in ("attn_k.weight", "attn_v.weight"):
            _shape(tensors, base + name, (width, kv_width))
        _shape(tensors, base + "attn_output.weight", (q_width, width))
        _shape(tensors, base + "ffn_gate.weight", (width, ff_width))
        _shape(tensors, base + "ffn_up.weight", (width, ff_width))
        _shape(tensors, base + "ffn_down.weight", (ff_width, width))
        for name in ("attn_conv_base", "ffn_conv_base"):
            _shape(tensors, base + name, (width, conv_kernel, 2))
        for name in ("attn_conv_proj.weight", "ffn_conv_proj.weight"):
            tensor = _shape(tensors, base + name, (width, projected))
            if tensor.type_name != "BF16":
                raise ConvertError(f"{source_name}: {base + name} is {tensor.type_name}, expected BF16")

    return {
        "section": "dflash/gguf",
        "architecture": _DFLASH_ARCH,
        "format": "gguf",
        "layers": layer_count,
        "hidden_size": width,
        "feed_forward_size": ff_width,
        "block_size": block_size,
        "target_layers": target_ids,
        "mask_token_id": mask_id,
        "head_count": head_count,
        "kv_head_count": kv_head_count,
        "head_dim": head_dim,
        "conv_kernel_size": conv_kernel,
        "conv_group_size": conv_group,
        "selector_rank": selector_rank,
        "selector_top_k": selector_top_k,
        "vocab_size": vocab_size,
        "tensor_count": len(tensors),
    }


def inspect_dflash(path: Path, target_metadata: dict[str, Any]) -> dict[str, Any]:
    """Read and validate a single-file DFlash-2 GGUF for a Muse Glimmer target."""
    path = Path(path)
    try:
        gguf = GGUFFile(path)
    except Exception as error:
        raise ConvertError(f"{path}: cannot read DFlash GGUF: {error}") from error

    info = validate_dflash_metadata(gguf.metadata, gguf.tensors, target_metadata, str(path))
    file_size = path.stat().st_size
    for tensor in gguf.tensors:
        tensor_bytes = tensor.expected_bytes()
        if tensor_bytes is None:
            raise ConvertError(f"{path}: unsupported GGUF type or block shape for tensor {tensor.name}")
        end = gguf.data_start + tensor.offset + tensor_bytes
        if tensor.offset < 0 or end > file_size:
            raise ConvertError(f"{path}: tensor {tensor.name} extends past EOF")
    info["bytes"] = file_size
    return info
