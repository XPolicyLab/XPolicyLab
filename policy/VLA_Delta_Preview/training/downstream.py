"""Action-only samples from converted trajectories."""
from bisect import bisect_right
from pathlib import Path


def episode_paths(root):
    paths = sorted((root / "data").glob("chunk-*/episode_*.json"))
    if not paths:
        raise ValueError(f"No trajectories found in {root / 'data'}")
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError(f"Duplicate episode IDs in {root / 'data'}")
    resolved = [str(p.resolve()) for p in paths]
    if len(set(resolved)) != len(paths):
        raise ValueError(f"Duplicate trajectory paths in {root / 'data'}")
    return resolved


class Frames:
    """Map global frame indices to episodes without materializing every row."""
    def __init__(self, paths, read):
        self.paths = paths
        self.ends = [0]
        for path in paths:
            length = int(read(path)["num_frames"])
            if length <= 0:
                raise ValueError(f"Empty trajectory at {path}")
            self.ends.append(self.ends[-1] + length)

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index) - 1
        return dict(file=self.paths[episode], frame_index=index - self.ends[episode])


def load_downstream(spec, root, batch_size):
    from mibot.data.datasets.json_dataset import JsonDataset

    root = root.resolve()

    class Demonstrations(JsonDataset):
        def _thumbs_path(self, json_path):
            # Mirror the converter even when the dataset root itself contains "data".
            rel = Path(json_path).relative_to(root / "data")
            return str(root / "thumbs" / rel.with_suffix(
                f".ego{self.history_res}s{self.thumbs_stride}.npy"))

        def _samples(self):
            return Frames(self.files, self._read_json)

    params = dict(thumbs_stride=5, history_detach=1)
    params.update(spec["normalization_and_history"])
    params.update(paths=episode_paths(root), batch_size=batch_size)
    return Demonstrations({"train_datasets": params})
