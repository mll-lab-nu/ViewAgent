"""Nothing in this project may upload to the Hugging Face Hub (organization policy).

These checks pin every upload path we know of to "refuse": our hf_upload helper, the graphrl RL
trainer's hf_upload_* switches and its launcher, and VAGEN's periodic Hub upload (hf_save_freq) in the
VGD RL launcher. Downloads are not affected.
"""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[5]


def test_hf_upload_helper_refuses_writes(tmp_path):
    hf_upload = pytest.importorskip("view_agent.train.graphrl.rl.hf_upload")
    with pytest.raises(hf_upload.HubUploadDisabled):
        hf_upload.upload_dir(str(tmp_path), "anything", repo="owner/repo")
    with pytest.raises(hf_upload.HubUploadDisabled):
        hf_upload.rename_folder(None, "owner/repo", "a", "b")
    src = Path(hf_upload.__file__).read_text()
    for call in ("upload_folder", "create_repo", "create_commit", "upload_file", "upload_large_folder"):
        assert call not in src, f"hf_upload.py calls {call}"


def test_vgd_rl_launcher_pins_vagen_hub_upload_off():
    lines = [ln.strip() for ln in (REPO / "view_agent/train/graphrl/vgd/launch/rl.sh").read_text().splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    # the override comes after "$@", so a caller's huggingface_hub.hf_save_freq=<n> cannot win
    assert lines[-2] == '"$@" \\'
    assert lines[-1].split("#")[0].strip() == "huggingface_hub.hf_save_freq=null"


def test_graphrl_trainer_refuses_hf_upload_switches():
    src = (REPO / "view_agent/train/graphrl/rl/trainer.py").read_text()
    assert "raise HubUploadDisabled" in src
    assert "upload_dir" not in src
    run_rl = (REPO / "view_agent/train/graphrl/rl/run_rl.sh").read_text()
    assert "HF_UPLOAD_FINAL=False; HF_UPLOAD_BEST=False" in run_rl
    assert "${HF_UPLOAD_FINAL:-" not in run_rl and "${HF_UPLOAD_BEST:-" not in run_rl
