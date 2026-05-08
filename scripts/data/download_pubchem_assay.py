"""Download the PubChem BioAssay AID 588834 data table."""

from argparse import ArgumentParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AID = 588834
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "pubchem_assay_aid_588834.csv"
PUBCHEM_ASSAY_CSV_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/{aid}/CSV"


def download_file(url, output_path, force=False):
    """Download a URL to disk, skipping existing files unless force is set."""
    output_path = Path(output_path)
    if output_path.exists() and not force:
        print(f"File already exists: {output_path}")
        print("Use --force to download it again.")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "qsar-imbalance-regression/0.1"})

    try:
        with urlopen(request, timeout=120) as response:
            output_path.write_bytes(response.read())
    except HTTPError as exc:
        raise SystemExit(f"PubChem download failed with HTTP {exc.code}: {url}") from exc
    except URLError as exc:
        raise SystemExit(f"PubChem download failed: {exc.reason}") from exc

    print(f"Downloaded {url}")
    print(f"Saved to {output_path}")
    return output_path


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--aid", type=int, default=DEFAULT_AID)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_file(
        PUBCHEM_ASSAY_CSV_URL.format(aid=args.aid),
        args.output,
        force=args.force,
    )
