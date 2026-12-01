"""Parity & packaging tests verifying PyTorch and MLX backends share unified configs and lazy imports."""
from __future__ import annotations

import ast
import dataclasses
import pathlib
import subprocess
import sys
import unittest

from grail_sampler import GrailConfig, GrailSCConfig, __version__
from grail_sampler.common import (
    DISCOURSE_CLICHE_STARTERS,
    FUNC_WORDS,
    LATINATE_NOM_RE,
    RLHF_BLOAT_WORDS,
)

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
PKG_DIR = ROOT_DIR / "grail_sampler"


class TestBackendParity(unittest.TestCase):
    def test_version_matches_pyproject(self) -> None:
        pyproject = (ROOT_DIR / "pyproject.toml").read_text()
        self.assertIn(f'version = "{__version__}"', pyproject)

    def test_zero_framework_top_level_import(self) -> None:
        """Importing `grail_sampler` must work on Torch-only, MLX-only, or zero-framework hosts."""
        code = (
            "import sys; sys.modules['torch'] = None; sys.modules['mlx'] = None; "
            f"sys.path.insert(0, {str(PKG_DIR.parent)!r}); "
            "import grail_sampler; "
            "cfg = grail_sampler.GrailConfig.goldilocks(); "
            "sc = grail_sampler.GrailSCConfig.stock_technical(); "
            "assert cfg.flat_temp_boost == 0.20 and sc.anti_nominalization == 0.50; "
            "assert 'torch' not in sys.modules or sys.modules['torch'] is None"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"Top-level import failed without torch/mlx: {res.stderr}")

    def test_backends_share_unified_configs_from_common(self) -> None:
        for fname, symbol in (
            ("torch_processor.py", "GrailConfig"),
            ("torch_processor.py", "GrailSCConfig"),
            ("mlx_grail.py", "GrailConfig"),
            ("mlx_grail_sc.py", "GrailSCConfig"),
        ):
            tree = ast.parse((PKG_DIR / fname).read_text())
            # Must NOT redefine a duplicate local dataclass
            local_classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
            self.assertNotIn(symbol, local_classes, f"{fname} should import {symbol} from .common")
            # Must import from .common
            imported = False
            for n in tree.body:
                if isinstance(n, ast.ImportFrom) and n.module == "common" and n.level == 1:
                    if any(a.name == symbol for a in n.names):
                        imported = True
            self.assertTrue(imported, f"{fname} must import {symbol} from .common")

    def test_grail_config_fields_and_presets(self) -> None:
        fields = {f.name: f.default for f in dataclasses.fields(GrailConfig)}
        for required in (
            "kl_budget",
            "use_subword_split",
            "use_stem_anti_echo",
            "protect_prompt_stems",
            "clause_phase_split",
            "semantic_velocity",
            "hypotactic_cadence",
            "flat_temp_boost",
            "hot_temp_cool",
            "anti_nominalization",
            "anti_antithesis",
            "anti_syntax_echo",
            "surprisal_wave",
            "bimodal_spine_cool",
            "tail_floor_nats",
            "colon_semi_cooldown_steps",
            "use_cliff_flip",
            "use_phave_xtc",
            "use_cliff_xtc",
            "adaptive_cliff_xtc",
            "use_emdash_cooldown",
            "use_basin_fork",
            "max_fork_surp",
            "min_para_words",
            "min_tokens_before_eos",
            "anti_byline_opener",
            "allow_poetry",
        ):
            self.assertIn(required, fields)

        # Negative finding from Step 88: bursty_cadence must NOT leak into publishable package
        self.assertNotIn("bursty_cadence", fields)

        # Sync between use_cliff_xtc and use_cliff_flip/use_phave_xtc
        c_off = GrailConfig(use_cliff_xtc=False)
        self.assertFalse(c_off.use_cliff_flip)
        self.assertFalse(c_off.use_phave_xtc)
        c_min = GrailConfig.minimal_goldilocks()
        self.assertFalse(c_min.use_cliff_xtc)
        self.assertFalse(c_min.use_cliff_flip)
        self.assertFalse(c_min.use_phave_xtc)
        c_bim = GrailConfig.bimodal()
        self.assertEqual(c_bim.bimodal_spine_cool, 1.0)
        self.assertFalse(c_bim.use_cliff_xtc)
        sc_bim = GrailSCConfig.bimodal()
        self.assertEqual(sc_bim.bimodal_spine_cool, 1.0)
        self.assertAlmostEqual(sc_bim.alpha, 0.55)

    def test_grail_sc_config_fields_and_presets(self) -> None:
        fields = {f.name: f.default for f in dataclasses.fields(GrailSCConfig)}
        for required in (
            "alpha",
            "jsd_tau",
            "delta_clip",
            "kl_budget",
            "use_nullspace_repel",
            "protect_prompt_stems",
            "clause_phase_split",
            "semantic_velocity",
            "hypotactic_cadence",
            "flat_temp_boost",
            "hot_temp_cool",
            "anti_nominalization",
            "anti_antithesis",
            "anti_syntax_echo",
            "surprisal_wave",
            "bimodal_spine_cool",
            "tail_floor_nats",
            "probe_temp",
            "neg_refresh_window",
            "colon_semi_cooldown_steps",
            "boost_min_p",
            "min_para_words",
            "min_tokens_before_eos",
            "anti_byline_opener",
            "ns_fast_lam",
            "ns_slow_lam",
            "local_freq_lam",
            "stale_echo_lam",
            "use_cliff_flip",
            "use_llr_fork",
            "max_fork_surp",
            "allow_poetry",
        ):
            self.assertIn(required, fields)

    def test_lexicon_constants_present_across_modules(self) -> None:
        self.assertGreater(len(FUNC_WORDS), 80)
        self.assertGreater(len(DISCOURSE_CLICHE_STARTERS), 20)
        self.assertGreater(len(RLHF_BLOAT_WORDS), 40)
        self.assertIsNotNone(LATINATE_NOM_RE.match("manifestation"))
        self.assertIsNone(LATINATE_NOM_RE.match("tion"))
        for fname in ("mlx_grail.py", "mlx_grail_sc.py"):
            src = (PKG_DIR / fname).read_text()
            self.assertIn("RLHF_BLOAT_WORDS", src)
            self.assertIn("LATINATE_NOM_RE", src)


if __name__ == "__main__":
    unittest.main()
