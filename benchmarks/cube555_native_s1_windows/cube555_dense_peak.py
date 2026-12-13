"""Nominal dense Tensor Core rates for the boards used by Cube555 probes."""

import re


_BOARD_PEAKS = (
    (r'(?:NVIDIA )?A100(?:[ -].+)?', [8, 0], 108, {'fp16': 312, 'bf16': 312},
     'https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf'),
    (r'(?:NVIDIA |Tesla )?T4', [7, 5], 40, {'fp16': 65},
     'https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf'),
)


def visible_board_peaks(devices, dtype, ranks):
    if (len(devices) != ranks or [device['ordinal'] for device in devices] != list(range(ranks))
            or any(not device.get('uuid') for device in devices)
            or len({device['uuid'] for device in devices}) != ranks):
        raise ValueError(f'expected {ranks} distinct visible CUDA boards in ordinal order')

    normalized = []
    for device in devices:
        for pattern, capability, full_sms, peaks, source in _BOARD_PEAKS:
            if (re.fullmatch(pattern, device['name']) and 'MIG' not in device['name']
                    and device['compute_capability'] == capability and device['sm_count'] == full_sms
                    and dtype in peaks):
                normalized.append(dict(device, dense_peak_tflops=peaks[dtype], dense_peak_source=source))
                break
        else:
            raise ValueError(f'no verified full-board dense {dtype} peak for {device}')
    return normalized
