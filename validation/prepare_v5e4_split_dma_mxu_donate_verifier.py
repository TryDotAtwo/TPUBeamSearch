"""Generate a verifier for the source-isolated donated-input probe."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
base = root / 'validation/verify_v5e4_split_dma_mxu.py'
target = root / 'validation/verify_v5e4_split_dma_mxu_donate.py'
if target.exists():
    raise FileExistsError(target)
text = (base.read_text(encoding='utf-8')
        .replace('split-dma-mxu', 'split-dma-mxu-donate')
        .replace('split_dma_mxu', 'split_dma_mxu_donate'))
needle = "    assert run['wire_matches_numpy'] and run['matrix_matches_numpy']"
assert text.count(needle) == 1
text = text.replace(needle, needle + "\n    assert run['compiler_memory_analysis']['alias_size_in_bytes'] == 4194304")
needle = "        assert len(copies) >= 6"
replacement = """        assert len(copies) >= 6
        # Include the explicit HBM layout copy which donation turns into a
        # copy-start/copy-done pair; it is not eliminated by input aliasing.
        payload_copy_starts = [e for e in ops if e.get('name', '').startswith('copy-start')
                               and 'u32[1,8,131072]' in e.get('args', {}).get('long_name', '')]
        payload_copy_dones = [e for e in ops if e.get('name', '').startswith('copy-done')
                              and 'u32[1,8,131072]' in e.get('args', {}).get('long_name', '')]
        assert len(payload_copy_starts) == len(payload_copy_dones) == 3"""
assert text.count(needle) == 1
text = text.replace(needle, replacement)
needle = "'full_payload_formatting_copies': len(copies)}"
assert text.count(needle) == 1
text = text.replace(needle, "'full_payload_formatting_copies': len(copies),\n                       'full_payload_copy_start_done_pairs': len(payload_copy_starts)}")
target.write_text(text, encoding='utf-8', newline='\n')
print(target)
