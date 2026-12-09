"""Evaluate a user-provided OpenAI-compatible model endpoint.

Run from the repository root: python evaluation/run_api.py --help
Credentials: OPENAI_API_KEY; endpoint: --base-url or OPENAI_BASE_URL.
All data/model/output paths are supplied by the caller.
"""
import sys

from orderbench.__main__ import main as evaluate


def main(argv=None):
    arguments=list(sys.argv[1:] if argv is None else argv)
    # The original API prompt is the default; --profile can select another source profile.
    return evaluate(['run','--profile','api']+arguments+['--backend','openai'])


if __name__=='__main__':
    sys.exit(main())
