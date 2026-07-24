"""Thin wrapper around haql-rs binary for history matching."""
import subprocess
import os
import re
from pathlib import Path
from typing import Optional

HAQL_BIN = os.environ.get("HAQL_BIN", str(Path.home() / "Desktop" / "haql" / "build" / "src" / "haql-rs"))
_ANSI_RE = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub('', text)


class HaqlEngine:
    def __init__(self, bin_path: str = HAQL_BIN):
        self.bin = Path(bin_path)
        if not self.bin.exists():
            raise FileNotFoundError(f"haql-rs not found at {self.bin}")

    def run(self,
            epochs: int = 50,
            interior: int = 200,
            boundary: int = 100,
            initial: int = 50,
            lr: float = 0.001,
            t_max: float = 150.0,
            eval_time: float = 100.0,
            porosity: Optional[float] = None,
            permeability: Optional[float] = None,
            p_init: Optional[float] = None,
            injector_rate: Optional[float] = None,
            producer_rate: Optional[float] = None,
            target_inj_psi: Optional[float] = None,
            target_prod_psi: Optional[float] = None,
            target_sg: Optional[float] = None,
            quiet: bool = True,
            timeout_s: int = 300) -> dict:
        cmd = [
            str(self.bin), "run",
            "--epochs", str(epochs),
            "--interior", str(interior),
            "--boundary", str(boundary),
            "--initial", str(initial),
            "--lr", str(lr),
            "--t-max", str(t_max),
            "--eval-time", str(eval_time),
        ]
        if quiet:
            cmd.append("--quiet")
        if porosity is not None:
            cmd.extend(["--porosity", str(porosity)])
        if permeability is not None:
            cmd.extend(["--permeability", str(permeability)])
        if p_init is not None:
            cmd.extend(["--p-init", str(p_init)])
        if injector_rate is not None:
            cmd.extend(["--injector-rate", str(injector_rate)])
        if producer_rate is not None:
            cmd.extend(["--producer-rate", str(producer_rate)])
        if target_inj_psi is not None:
            cmd.extend(["--target-inj", str(target_inj_psi)])
        if target_prod_psi is not None:
            cmd.extend(["--target-prod", str(target_prod_psi)])
        if target_sg is not None:
            cmd.extend(["--target-sg", str(target_sg)])

        result = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=timeout_s)
        if result.returncode != 0:
            raise RuntimeError(f"haql-rs failed:\n{result.stderr}")

        return self._parse_output(result.stdout)

    @staticmethod
    def _parse_output(text: str) -> dict:
        data = {}
        clean = strip_ansi(text)
        sep = r'[│|]'

        patterns = [
            ("p_inj_psi", r"Injector\s+pressure\s*" + sep + r"\s*(-?\d+)"),
            ("p_prod_psi", r"Producer\s+pressure\s*" + sep + r"\s*(-?\d+)"),
            ("sg_prod", r"Producer\s+Sg\s*" + sep + r"\s*(-?[\d.]+)%"),
        ]
        for key, pat in patterns:
            m = re.search(pat, clean)
            if m:
                data[key] = float(m.group(1))

        if "p_inj_psi" not in data:
            m = re.search(rf"Injector\s*{sep}\s*(-?\d+)\s*{sep}\s*(-?[\d.]+)%", clean)
            if m:
                data["p_inj_psi"] = float(m.group(1))

        if "p_prod_psi" not in data:
            m = re.search(rf"Producer\s*{sep}\s*(-?\d+)\s*{sep}\s*(-?[\d.]+)%", clean)
            if m:
                data["p_prod_psi"] = float(m.group(1))
                if "sg_prod" not in data:
                    data["sg_prod"] = float(m.group(2))

        m = re.search(r"Total\s+([\d.eE+-]+)", clean)
        if m:
            data["total_loss"] = float(m.group(1))

        return data