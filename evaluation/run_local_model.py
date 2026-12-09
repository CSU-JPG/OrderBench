"""Run a local model using the bundled Qwen loader or --local-adapter FILE.

Run from the repository root: python evaluation/run_local_model.py --help
For a custom text model, FILE exports create_backend(args), returning an object
whose generate(messages, item_id) method returns the model's raw response text.
"""
import sys

from orderbench.__main__ import main as evaluate


def main(argv=None):
    arguments=list(sys.argv[1:] if argv is None else argv)
    # Keep the original local-model prompt profile and shared evaluation runner.
    return evaluate(['run','--profile','local']+arguments+['--backend','qwen'])


if __name__=='__main__':
    sys.exit(main())
