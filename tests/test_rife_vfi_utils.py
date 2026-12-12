import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import mock_open, patch

import torch


ROOT = Path(__file__).resolve().parents[1]


def load_vfi_utils():
    yaml = types.ModuleType("yaml")
    yaml.FullLoader = object()
    yaml.load = lambda *_args, **_kwargs: {"ckpts_path": "."}

    einops = types.ModuleType("einops")
    torchvision = types.ModuleType("torchvision")
    transforms = types.ModuleType("torchvision.transforms")
    functional = types.ModuleType("torchvision.transforms.functional")
    torchvision.transforms = transforms
    transforms.functional = functional

    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    model_management = types.ModuleType("comfy.model_management")
    model_management.soft_empty_cache = lambda: None
    model_management.get_torch_device = lambda: torch.device("cpu")
    comfy.model_management = model_management

    path = ROOT / "vfi_utils.py"
    spec = importlib.util.spec_from_file_location("rife_vfi_utils_test", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        "yaml": yaml,
        "einops": einops,
        "torchvision": torchvision,
        "torchvision.transforms": transforms,
        "torchvision.transforms.functional": functional,
        "comfy": comfy,
        "comfy.model_management": model_management,
    }):
        with patch("os.path.exists", return_value=True):
            with patch("builtins.open", mock_open()):
                spec.loader.exec_module(module)
    return module


class GenericFrameLoopTests(unittest.TestCase):
    def test_trailing_skipped_pair_preserves_last_source_frame(self):
        module = load_vfi_utils()
        module.assert_batch_size = lambda *_args, **_kwargs: None

        def interpolate_pair(frames, *_args, **_kwargs):
            midpoint = (frames[0:1] + frames[1:2]) / 2
            return torch.cat((frames[0:1], midpoint, frames[1:2]))

        module._generic_frame_loop = interpolate_pair
        frames = torch.tensor([0.0, 1.0, 2.0]).view(3, 1, 1, 1)

        output = module.generic_frame_loop(
            "RIFE VFI", frames, 1, [2, 0], lambda: None
        )

        self.assertTrue(torch.equal(output[:, 0, 0, 0], torch.tensor([0.0, 0.5, 2.0])))


if __name__ == "__main__":
    unittest.main()
