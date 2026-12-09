"""Run local inference and score one task; see --help."""
from run_evaluation import main

if __name__ == '__main__':
    raise SystemExit(main(backend='local'))
