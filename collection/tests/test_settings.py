import re
from pathlib import Path

from pamm.settings import SETTINGS

ROOT = Path(__file__).resolve().parents[1]
READ = re.compile(r"""environ(?:\.get|\.setdefault|\.pop)?\s*[\(\[]\s*['"](PAMM_[A-Z0-9_]+)['"]""")
KEYWORD = re.compile(r"""\b(PAMM_[A-Z0-9_]+)\s*=\s*['"]""")


def test_environment_variable_registry():
    used = set()
    for path in [*ROOT.joinpath('pamm').rglob('*.py'), *ROOT.joinpath('scripts').glob('*.py'),
                 *ROOT.joinpath('tests').glob('test_*.py')]:
        text = path.read_text(errors='replace')
        for name in READ.findall(text) + KEYWORD.findall(text):
            used.add(name)
    assert used == set(SETTINGS)
