"""Download the model bundle used by this self-contained adapter."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-id', default='DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo')
    parser.add_argument('--revision', default=None)
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).parent / 'checkpoints' / 'PhysBrain-1.5-VLA-3B-RoboDojo')
    args = parser.parse_args()
    path = snapshot_download(
        repo_id=args.repo_id, revision=args.revision, local_dir=args.output_dir,
        allow_patterns=['model.pt', 'model_config.json', 'normalization.json',
                        'inference_contract.json', 'processor/*'],
    )
    print(f'Model bundle: {Path(path).resolve()}')


if __name__ == '__main__':
    main()
