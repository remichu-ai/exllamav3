import subprocess
import sys
import textwrap

import numpy as np
import torch

from exllamav3.loader.safetensors import convert_dtype


def test_safetensors_u8_dtype_mapping():
    assert convert_dtype("U8") == (torch.uint8, np.uint8, 1)


def test_formatron_unexpected_import_error_stays_optional():
    script = textwrap.dedent(
        """
        import builtins

        real_import = builtins.__import__

        def fail_formatron_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 0 and (name == "formatron" or name.startswith("formatron.")):
                raise RuntimeError("simulated incompatible formatron")
            return real_import(name, globals, locals, fromlist, level)

        builtins.__import__ = fail_formatron_import

        from exllamav3.generator.filter import formatron

        assert not formatron.formatron_available
        assert formatron.FormatterBuilder is None
        assert formatron.EngineGenerationConfig is None
        """
    )

    subprocess.run([sys.executable, "-c", script], check=True)
