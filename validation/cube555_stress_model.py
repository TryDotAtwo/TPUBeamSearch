"""Synthetic ResMLPQ parameters for the four-v5e exact-score stress case."""
import numpy as np


POSITIONS = (0, 127, 128, 149)


def source_parameters():
    state = {'embedding.weight': (np.arange(150, dtype=np.float32) % 2)[:, None],
             'input_stack.0.weight': np.zeros((8, 150), np.float32),
             'input_stack.0.bias': np.zeros(8, np.float32),
             'input_stack.1.weight': np.ones(8, np.float32),
             'input_stack.1.bias': np.zeros(8, np.float32)}
    for index, position in enumerate(POSITIONS):
        state['input_stack.0.weight'][2*index, position] = 1
        state['input_stack.0.weight'][2*index+1, position] = -1
        state['input_stack.0.bias'][2*index:2*index+2] = [-.5, .5]
    for layer in (1, 2):
        state[f'res_blocks.0.lin{layer}.weight'] = np.zeros((8, 8), np.float32)
        state[f'res_blocks.0.lin{layer}.bias'] = np.zeros(8, np.float32)
        state[f'res_blocks.0.ln{layer}.weight'] = np.ones(8, np.float32)
        state[f'res_blocks.0.ln{layer}.bias'] = np.zeros(8, np.float32)
    state['q_head.weight'] = np.tile((2.0 ** np.arange(8) / 1024).astype(np.float32), (30, 1))
    state['q_head.bias'] = 1 + np.arange(30, dtype=np.float32) / 1024
    return state


def transformer_source_parameters():
    """Exercise a two-head Transformer whose Q head has an exact FP32 oracle.

    Runtime weights are inputs, so the body remains part of the compiled model.
    Its zero attention/FFN outputs leave alternating +/-1 CLS features after
    BF16 LayerNorm. The readout is (854 + move)/1024 for each parent.
    """
    state = {'cls_token': np.tile(np.array([1, -1], np.float32), 4).reshape(1, 1, 8),
        'sticker_embedding.weight': np.zeros((150, 8), np.float32),
        'piece_position_embedding.weight': np.zeros((98, 8), np.float32),
        'piece_type_embedding.weight': np.zeros((1, 8), np.float32),
        'input_norm.weight': np.ones(8, np.float32), 'input_norm.bias': np.zeros(8, np.float32),
        'output_norm.weight': np.ones(8, np.float32), 'output_norm.bias': np.zeros(8, np.float32),
        'blocks.0.attn.in_proj_weight': np.zeros((24, 8), np.float32),
        'blocks.0.attn.in_proj_bias': np.zeros(24, np.float32),
        'blocks.0.attn.out_proj.weight': np.zeros((8, 8), np.float32),
        'blocks.0.attn.out_proj.bias': np.zeros(8, np.float32),
        'blocks.0.ff.0.weight': np.zeros((16, 8), np.float32),
        'blocks.0.ff.0.bias': np.zeros(16, np.float32),
        'blocks.0.ff.2.weight': np.zeros((8, 16), np.float32),
        'blocks.0.ff.2.bias': np.zeros(8, np.float32),
        'q_head.weight': np.tile((2.0 ** np.arange(8) / 512).astype(np.float32), (30, 1)),
        'q_head.bias': 1 + np.arange(30, dtype=np.float32) / 1024}
    for norm in ('norm1', 'norm2'):
        state[f'blocks.0.{norm}.weight'] = np.ones(8, np.float32)
        state[f'blocks.0.{norm}.bias'] = np.zeros(8, np.float32)
    return state
