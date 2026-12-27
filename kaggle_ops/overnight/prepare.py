"""Place source copies in empty, private run directories. No solver imports."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs"

GUARDED = (
    "wave55_rtx", "wave55_rtx_delete", "wave55_rtx_joint",
    "wave55_rtx_triple", "wave55_rtx_direction", "wave61_pressure",
)
SHARED = {
    "supervise.py": GUARDED,
    "device.py": tuple(k for k in GUARDED if k != "wave55_rtx_delete"),
    "proof.py": ("wave55_rtx_joint", "wave55_rtx_triple"),
    "index.py": ("wave55_rtx_direction", "wave61_pressure"),
    "inputs.py": ("wave59_0051_schedule", "wave60_0051_boundaries"),
}


def prepare():
    waves = sorted(p for p in HERE.glob("wave*") if p.is_dir())
    for wave in waves:
        if (RUNS / wave.name).exists():
            raise FileExistsError(RUNS / wave.name)
    for wave in waves:
        dest = RUNS / wave.name
        dest.mkdir(parents=True)
        local = [p for p in wave.iterdir() if p.suffix in {".py", ".cpp", ".hpp", ".cu", ".ptx"}]
        common = [HERE / "common" / k for k, users in SHARED.items() if wave.name in users]
        for source in local + common:
            with (dest / source.name).open("xb") as out:
                out.write(source.read_bytes())


if __name__ == "__main__":
    prepare()
