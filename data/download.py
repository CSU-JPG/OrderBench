"""Download OrderBench data from a user-specified Hugging Face dataset repository."""
import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-id', '--repo-url', default=os.environ.get('ORDERBENCH_DATASET_REPO'),
                        help='Hugging Face dataset page URL or ID (organization/dataset), or set ORDERBENCH_DATASET_REPO')
    parser.add_argument('--revision',default='main',help='Use a dataset commit hash for reproducibility')
    parser.add_argument('--local-dir',default=str(Path(__file__).resolve().parent),
                        help='Dataset directory for daily/ and robot/ (default: this data directory)')
    parser.add_argument('--include',nargs='+',default=['daily/**','robot/**'],
                        help='HF allow_patterns (default: daily/** robot/**)')
    args=parser.parse_args(argv)
    if not args.repo_id or not args.repo_id.strip():
        parser.error('Provide --repo-url, --repo-id, or set ORDERBENCH_DATASET_REPO; no download was attempted.')
    repo_id = args.repo_id.strip()
    if '://' in repo_id:
        url = urlsplit(repo_id)
        parts = url.path.strip('/').split('/')
        if url.scheme != 'https' or url.netloc != 'huggingface.co' or len(parts) != 3 or parts[0] != 'datasets' or not all(parts[1:]):
            parser.error('Use the dataset page URL: https://huggingface.co/datasets/OWNER/REPOSITORY')
        repo_id = '/'.join(parts[1:])
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id,repo_type='dataset',revision=args.revision,
                      local_dir=Path(args.local_dir),allow_patterns=args.include,token=os.environ.get('HF_TOKEN'))
    print('Downloaded to '+str(Path(args.local_dir).resolve()))


if __name__=='__main__': main()
