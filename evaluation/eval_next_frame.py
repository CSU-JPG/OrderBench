"""Score generated fifth-frame images with CLIP, LPIPS and SSIM."""
import sys

from orderbench.__main__ import main as evaluate


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    return evaluate(['score-images'] + arguments)


if __name__ == "__main__":
    sys.exit(main())
