"""Launch the shared DFM evaluation package from discrimination's environment."""
import os
from pathlib import Path
import runpy
import sys


def main():
    project = Path(__file__).resolve().parents[1]
    shared = Path(os.environ.get('DFM_EVALUATION_ROOT', project.parent / 'DFM'))
    script = shared / 'scripts' / 'benchmark_discrimination.py'
    if not script.is_file():
        raise SystemExit('Set DFM_EVALUATION_ROOT to the DFM checkout containing scripts/benchmark_discrimination.py')
    if '--project-root' not in sys.argv:
        sys.argv.extend(['--project-root', str(project)])
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
