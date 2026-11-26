import os
import csv
import random

try:
    from ..csv_prompt.debug_log import rf_log, rf_exc
except ImportError:  # module loaded outside package context (e.g. smoke test)
    import importlib.util as _iul

    _dbg_spec = _iul.spec_from_file_location(
        "rf_csv_debug_log",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "csv_prompt", "debug_log.py"),
    )
    _dbg_mod = _iul.module_from_spec(_dbg_spec)
    _dbg_spec.loader.exec_module(_dbg_mod)
    rf_log, rf_exc = _dbg_mod.rf_log, _dbg_mod.rf_exc


class RandomWeightedArtists:
    """Pick N random artists from the first column of a CSV, weight each,
    and output both a weighted string and a full-list string.

    Insights applied from the CSVPromptBuilder investigation:

    * csv_file is FREE TEXT, not a combo: a bare filename is looked up in
      artist_sets/, anything else is a relative/absolute path. A new CSV
      works with no restart and no stale object_info dropdown.
    * VALIDATE_INPUTS checks the file at queue time, so a typo shows as a
      red node error instead of an execute-time crash.
    * IS_CHANGED = (csv_file, mtime): editing the CSV on disk re-runs the node.
    * NO dynamic widgets and NO JS extension: nothing about this node's UI
      depends on the CSV's columns (only its values), so there is nothing
      for the browser to mutate - no ContainsAnyDict, no addCustomWidget,
      no routes. (If the widget set ever starts depending on column
      headers, that's the point at which the csv_prompt stack is needed.)
    * Rows have no header (original convention): every non-empty first
      cell is an artist. First-occurrence order is preserved, unlike the
      original set(), so results are deterministic for a given seed.
    """

    _csv_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artist_sets")
    _cache = {}  # file_path -> [artists]

    @classmethod
    def _resolve(cls, csv_file):
        """Bare filename -> artist_sets/, otherwise a path (absolute or
        CWD-relative, ~ expanded)."""
        raw = str(csv_file or "").strip()
        candidate = os.path.abspath(os.path.expanduser(raw))
        if raw and os.path.isfile(candidate):
            return candidate
        return os.path.join(cls._csv_dir, os.path.basename(raw))

    @classmethod
    def _artists(cls, file_path):
        if file_path in cls._cache:
            return cls._cache[file_path]

        if not os.path.isfile(file_path):
            raise FileNotFoundError(
                f"File '{file_path}' cannot be found. Check the csv_file input: "
                f"a bare filename is looked up in {cls._csv_dir}, or enter a path."
            )

        artists = []
        seen = set()
        with open(file_path, "r", newline="") as file:
            reader = csv.reader(file)
            for row in reader:
                if row and row[0].strip():
                    # first value before any comma, first occurrence wins
                    artist = row[0].split(",", 1)[0].strip()
                    if artist and artist not in seen:
                        seen.add(artist)
                        artists.append(artist)

        cls._cache[file_path] = artists
        rf_log("py", f"RandomWeightedArtists loaded csv {os.path.basename(file_path)}: {len(artists)} artists")
        return artists

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "csv_file": ("STRING", {"default": "sample.csv", "multiline": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
                "min_artists": ("INT", {"default": 3, "min": 1, "max": 20}),
                "max_artists": ("INT", {"default": 10, "min": 1, "max": 50}),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, csv_file, **kwargs):
        if str(csv_file or "").strip() and os.path.isfile(cls._resolve(csv_file)):
            return True
        return (
            f"CSV file not found: {csv_file!r}. Enter a bare filename in "
            f"{cls._csv_dir} or a relative/absolute path."
        )

    @classmethod
    def IS_CHANGED(cls, csv_file):
        # re-run when the referenced file, or its contents on disk, change
        try:
            return (csv_file, os.path.getmtime(cls._resolve(csv_file)))
        except OSError:
            return (csv_file, 0)

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("weighted_artists", "all_artists")
    FUNCTION = "generate_weighted_artists"
    CATEGORY = "Prompt Nodes/CSV"

    def generate_weighted_artists(self, csv_file, seed, min_artists, max_artists):
        rf_log("py", f"RandomWeightedArtists: csv={str(csv_file)[:60]!r} seed={seed} "
                     f"min={min_artists} max={max_artists}")
        try:
            artists = self._artists(self._resolve(csv_file))
            if not artists:
                raise ValueError(
                    "No artists found in the first column of the CSV file "
                    f"({self._resolve(csv_file)})."
                )

            random.seed(seed)
            num_artists = random.randint(
                min(min_artists, len(artists)),
                min(max_artists, len(artists)),
            )
            selected_artists = random.sample(artists, num_artists)

            weighted_artists = [
                f"({artist}:{round(random.uniform(0.35, 1.2), 2):.2f})"
                for artist in selected_artists
            ]
            weighted_result = ",".join(weighted_artists)

            filename_without_ext = os.path.splitext(os.path.basename(csv_file))[0]
            all_artists_result = f"all artists for {filename_without_ext}: {','.join(artists)}"

            rf_log("py", f"RandomWeightedArtists done: {num_artists} selected")
            return (weighted_result, all_artists_result)
        except Exception as e:
            rf_exc("py", e, context=f"RandomWeightedArtists csv={csv_file!r}")
            raise
