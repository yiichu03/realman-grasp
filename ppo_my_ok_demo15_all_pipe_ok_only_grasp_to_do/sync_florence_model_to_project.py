#!/usr/bin/env python3
"""Copy a cached Florence-2 snapshot into the project checkpoints directory."""

from __future__ import annotations

from pathlib import Path
import os
import shutil


THIS_FILE = Path(__file__).resolve()
SCRIPT_DIR = THIS_FILE.parent
PROJECT_ROOT = SCRIPT_DIR.parent
TARGET_DIR = PROJECT_ROOT / "checkpoints" / "florence-2-large"

SNAPSHOT_ROOT_CANDIDATES = [
    PROJECT_ROOT / "checkpoints" / "huggingface-cache" / "models--microsoft--Florence-2-large" / "snapshots",
    PROJECT_ROOT / "checkpoints" / "huggingface-cache" / "hub" / "models--microsoft--Florence-2-large" / "snapshots",
    PROJECT_ROOT.parent / "checkpoints" / "huggingface-cache" / "models--microsoft--Florence-2-large" / "snapshots",
    PROJECT_ROOT.parent / "checkpoints" / "huggingface-cache" / "hub" / "models--microsoft--Florence-2-large" / "snapshots",
    Path.home() / ".cache" / "huggingface" / "hub" / "models--microsoft--Florence-2-large" / "snapshots",
]


def latest_snapshot_dir(root: Path) -> Path | None:
    if not root.exists():
        return None
    snapshots = [p for p in root.iterdir() if p.is_dir()]
    if not snapshots:
        return None
    return max(snapshots, key=lambda p: p.stat().st_mtime)


def copy_tree_deref_symlinks(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        src_path = item.resolve()
        dst_path = dst / item.name
        if src_path.is_dir():
            copy_tree_deref_symlinks(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)


def patch_modeling_file_if_needed(modeling_file: Path) -> None:
    if not modeling_file.exists():
        return

    content = modeling_file.read_text(encoding="utf-8")
    old_block = """class Florence2PreTrainedModel(PreTrainedModel):
    config_class = Florence2Config
    base_model_prefix = \"model\"
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = \"past_key_values\"

    @property
    def _supports_flash_attn_2(self):
        \"\"\"
        Retrieve language_model's attribute to check whether the model supports
        Flash Attention 2 or not.
        \"\"\"
        return self.language_model._supports_flash_attn_2

    @property
    def _supports_sdpa(self):
        \"\"\"
        Retrieve language_model's attribute to check whether the model supports
        SDPA or not.
        \"\"\"
        return self.language_model._supports_sdpa
"""
    new_block = """class Florence2PreTrainedModel(PreTrainedModel):
    config_class = Florence2Config
    base_model_prefix = \"model\"
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = \"past_key_values\"
    # Compatibility for newer `transformers` releases that expect these to be
    # class attributes instead of instance properties during model setup.
    _supports_flash_attn_2 = True
    _supports_sdpa = True
"""

    if old_block in content:
        modeling_file.write_text(content.replace(old_block, new_block), encoding="utf-8")
        print(f"已修补 Florence 兼容性文件: {modeling_file}")


def main() -> int:
    source_dir = None
    for candidate_root in SNAPSHOT_ROOT_CANDIDATES:
        source_dir = latest_snapshot_dir(candidate_root)
        if source_dir is not None:
            break

    if source_dir is None:
        print("未找到 Florence-2 缓存快照。请先至少成功加载一次 Florence-2。")
        return 1

    print(f"使用缓存快照: {source_dir}")
    print(f"同步到项目目录: {TARGET_DIR}")
    copy_tree_deref_symlinks(source_dir, TARGET_DIR)
    patch_modeling_file_if_needed(TARGET_DIR / "modeling_florence2.py")
    print("同步完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
