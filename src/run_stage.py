"""Run chosen cells of a stage script from inside another Colab notebook.

One runtime then needs only one Google Drive approval for several stages.
Example: run_stage.run('06_hand_test_set', [1, 2, 3])
"""
import os
import re

SRC_DIR = os.path.dirname(os.path.abspath(__file__))


def split_cells(source):
    """Code of every '# %%' cell, without the title line and '!' shell commands."""
    cells = re.split(r'^# %% .*\n', source, flags=re.M)[1:]
    return ['\n'.join(x for x in c.split('\n') if not x.startswith('!')) for c in cells]


def run(name, cells):
    with open(os.path.join(SRC_DIR, f'{name}.py')) as f:
        code = split_cells(f.read())
    scope = {'__name__': name}
    for i in cells:
        print(f'--- {name}, cell {i}', flush=True)
        exec(compile(code[i - 1], f'{name} cell {i}', 'exec'), scope)
    return scope
