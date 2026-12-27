"""Total number of calls to each function in a callgrind output file.

    python callgrind_calls.py <callgrind.out> [N points] [regex]

Sums the `calls=` records of every call arc.  With N, also prints calls per
evaluated point (the harness evaluates each point twice: warm-up + 1 rep).
"""

import re
import sys
from collections import Counter

path = sys.argv[1]
points = float(sys.argv[2]) if len(sys.argv) > 2 else None
pattern = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
names: dict[str, str] = {}
calls: Counter[str] = Counter()
current_cfn = None


def resolve(spec: str) -> str:
    # "(id) name" defines id; "(id)" refers to it
    m = re.match(r"\((\d+)\)(?: (.*))?", spec)
    if not m:
        return spec
    if m.group(2):
        names[m.group(1)] = m.group(2)
    return names.get(m.group(1), spec)


with open(path) as f:
    for line in f:
        if line.startswith("fn="):
            resolve(line[3:].strip())
        elif line.startswith("cfn="):
            current_cfn = resolve(line[4:].strip())
        elif line.startswith("calls=") and current_cfn is not None:
            calls[current_cfn] += int(line.split()[0][6:])
            current_cfn = None

for name, n in calls.most_common(40):
    if pattern and not pattern.search(name):
        continue
    short = re.sub(r"boost::math::policies::policy<.*?> >", "policy", name)[:110]
    per = f"{n / (2 * points):9.3f}/pt" if points else ""
    print(f"{n:12d} {per}  {short}")
