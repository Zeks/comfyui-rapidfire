import os
import csv
import random
from collections import defaultdict

try:
    from .debug_log import rf_log, rf_exc, get_log_lines
except ImportError:  # module loaded outside package context (e.g. by path)
    import importlib.util as _iul

    _dbg_spec = _iul.spec_from_file_location(
        "rf_csv_debug_log", os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug_log.py")
    )
    _dbg_mod = _iul.module_from_spec(_dbg_spec)
    _dbg_spec.loader.exec_module(_dbg_mod)
    rf_log, rf_exc, get_log_lines = _dbg_mod.rf_log, _dbg_mod.rf_exc, _dbg_mod.get_log_lines


class ContainsAnyDict(dict):
    """Optional-inputs dict that accepts any key.

    The frontend extension (web/rapidfire_csv_dynamic.js) creates one widget
    per CSV column (<col>_mode / _val / _weight / separators). They can't be
    declared in INPUT_TYPES until the csv is chosen, so they arrive here in
    **kwargs. Documented pattern: docs.comfy.org/custom-nodes/backend/more_on_inputs
    (dynamically created inputs, the rgthree trick).

    Both dunder overrides are REQUIRED - both code paths exist in core:
      * `input_name in valid_inputs["optional"]`  -> __contains__ (validate path)
      * `valid_inputs["optional"][input_name]`    -> __missing__  (get_input_data
        path, graph.py get_input_info: membership passes, then direct index)
    A missing key answers as type "*" (any), so the value passes through
    untouched - exactly what dynamic widget values need.
    """

    def __contains__(self, key):
        return True

    def __missing__(self, key):
        # direct indexing of an unseen key: answer "accepts any type"
        self[key] = (["*"], {})
        return self[key]


class CSVPromptBuilder:
    """Single node that behaves like N per-CSV nodes.

    Static inputs: csv_file (free text - a bare filename is looked up in
    prompt_sets/, otherwise treated as a relative/absolute path) + seed.
    The per-column widgets are created in the browser by the JS extension
    and land in **kwargs.

    cycle_indices are keyed by node unique_id so multiple instances on canvas
    don't share cycle positions (the old class-level defaultdict did).
    """

    _csv_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt_sets")
    _cache = {}  # file_path -> (categories, headers)
    _cycle_indices = defaultdict(lambda: defaultdict(int))

    @classmethod
    def _resolve(cls, csv_file):
        """Free-text csv input: try the value as a path first (absolute or
        CWD-relative), else as a bare filename inside prompt_sets/."""
        raw = str(csv_file or "").strip()
        candidate = os.path.abspath(os.path.expanduser(raw))
        if raw and os.path.isfile(candidate):
            return candidate
        return os.path.join(cls._csv_dir, os.path.basename(raw))

    @classmethod
    def get_categories(cls, file_path):
        if file_path in cls._cache:
            return cls._cache[file_path]

        if not os.path.isfile(file_path):
            raise FileNotFoundError(
                f"File '{file_path}' cannot be found. Check the csv_file input: "
                f"a bare filename is looked up in {cls._csv_dir}, or enter a path."
            )
        if os.path.splitext(file_path)[1].lower() != ".csv":
            raise ValueError("Unsupported file type. Please provide a .csv file.")

        categories = defaultdict(list)
        with open(file_path, "r", newline="") as file:
            reader = csv.reader(file)
            headers = [h.strip() for h in next(reader)]
            for row in reader:
                for i, header in enumerate(headers):
                    if i < len(row):
                        categories[header].append(row[i].strip())

        if not all(categories.values()):
            raise ValueError("One or more categories in the CSV file are empty.")

        cls._cache[file_path] = (categories, headers)
        sizes = {h: len(categories[h]) for h in headers}
        rf_log("py", f"loaded csv {os.path.basename(file_path)}: {sizes}")
        return categories, headers

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "csv_file": ("STRING", {"default": "sample.csv", "multiline": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
            },
            "optional": ContainsAnyDict(),
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def VALIDATE_INPUTS(cls, csv_file, **kwargs):
        # instrumentation: log the EXACT inputs dict ComfyUI validates us with
        # (this runs before execute - a list value means "linked to another
        # node", which is a common source of subtle core errors)
        try:
            desc = ", ".join(
                f"{k}={str(v)[:60]!r}[{type(v).__name__}]" for k, v in sorted(kwargs.items())
            )
            rf_log("py", f"VALIDATE_INPUTS: csv_file={str(csv_file)[:60]!r} | {desc[:700]}")
        except Exception as e:
            rf_exc("py", e, context="VALIDATE_INPUTS instrumentation")
        # checked at queue time, so a typo shows as a node error instead of
        # an execute-time crash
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

    RETURN_TYPES = ("STRING",)
    FUNCTION = "build_prompt"
    CATEGORY = "Prompt Nodes/CSV"

    @classmethod
    def build_prompt(cls, csv_file, seed, unique_id=None, **kwargs):
        desc = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in sorted(kwargs.items()))
        rf_log("py", f"build_prompt start: csv={str(csv_file)[:60]!r} seed={seed} node={unique_id} | {desc[:700]}")
        try:
            return cls._build(csv_file, seed, unique_id, **kwargs)
        except Exception as e:
            rf_exc("py", e, context=f"build_prompt csv={csv_file!r}")
            raise

    @classmethod
    def _build(cls, csv_file, seed, unique_id=None, **kwargs):
        categories, headers = cls.get_categories(cls._resolve(csv_file))
        random.seed(seed)

        cycle_key = unique_id or "default"
        cycle_indices = cls._cycle_indices[cycle_key]

        prompt_parts = []
        current_random = -1
        for i, header in enumerate(headers):
            mode = kwargs.get(f"{header}_mode", "Fixed")
            weight = float(kwargs.get(f"{header}_weight", 1.0) or 1.0)
            rf_log("py", f"  col {i} {header!r}: mode={mode} weight={weight} "
                         f"val_widget={kwargs.get(f'{header}_val', '<unset>')!r}")

            if mode in ("Randomize", "Follow"):
                # one random row for the whole sheet; later columns follow it
                if current_random == -1:
                    current_random = random.randint(0, len(categories[header]) - 1)
                temp = categories[header][current_random]
                parts = [p.strip() for p in temp.split(",", 1)]
                choice = parts[0]
            elif mode == "Cycle":
                if header not in cycle_indices:
                    selected = kwargs.get(f"{header}_val", "None")
                    cycle_indices[header] = (
                        categories[header].index(selected)
                        if selected in categories[header]
                        else 0
                    )
                choice = categories[header][cycle_indices[header]]
                cycle_indices[header] = (cycle_indices[header] + 1) % len(categories[header])
                parts = [p.strip() for p in choice.split(",", 1)]
            else:  # Fixed
                choice = kwargs.get(f"{header}_val", "None")
                if choice == "None":
                    continue
                # bug fix vs. the original: weight formatting now uses the
                # *chosen* value's parts, not the random row's
                parts = [p.strip() for p in choice.split(",", 1)]

            part2 = parts[1] if len(parts) > 1 else None

            if weight == 1.0:
                if len(parts) == 1:
                    prompt_parts.append(choice.replace(",", ""))
                else:
                    prompt_parts.append(choice + "," + part2)
            else:
                if len(parts) == 1:
                    prompt_parts.append(f"({choice}:{weight:.2f})")
                else:
                    prompt_parts.append(f"({choice}:{weight:.2f}), {part2}")

            if i < len(headers) - 1:
                next_header = headers[i + 1]
                prompt_parts.append(kwargs.get(f"{header}_to_{next_header}", ", "))

        prompt_parts = [x for x in prompt_parts if x != ","]
        combined_prompt = "".join(prompt_parts)
        rf_log("py", f"build_prompt done: {combined_prompt!r}")
        return (combined_prompt,)


# ---------------------------------------------------------------------------
# API routes for the frontend extension
# ---------------------------------------------------------------------------
try:
    from server import PromptServer
    from aiohttp import web

    _ps = PromptServer.instance

    # _ps.routes is an aiohttp web.RouteTableDef: iterable of web.RouteDef
    # (method, path, handler, kwargs). NOTE: ComfyUI's custom-node docs show
    # the old FastAPI pattern (JSONResponse, query_params); current master is
    # aiohttp, so handlers must return web.json_response(...).
    _existing_paths = {r.path for r in _ps.routes if isinstance(r, web.RouteDef)}

    if "/api/rapidfire/csv_columns" not in _existing_paths:

        @_ps.routes.get("/api/rapidfire/csv_columns")
        async def _csv_columns_route(request):
            # aiohttp: request.query (the docs' query_params is the old FastAPI style);
            # raw value on purpose - full paths are a valid input
            csv_file = request.query.get("file", "")
            rf_log("py", f"route hit: csv_columns file={csv_file!r}")
            try:
                categories, headers = CSVPromptBuilder.get_categories(
                    CSVPromptBuilder._resolve(csv_file)
                )
            except FileNotFoundError:
                rf_log("py", f"csv_columns 404: file={csv_file!r} missing from {CSVPromptBuilder._csv_dir}")
                return web.json_response({"error": f"csv file '{csv_file}' not found"}, status=404)
            return web.json_response([{"name": h, "values": categories[h]} for h in headers])

    # --- instrumentation: pull the ring buffer / forward browser events ---
    if "/api/rapidfire/csv_log" not in _existing_paths:

        @_ps.routes.get("/api/rapidfire/csv_log")
        async def _csv_log_route(request):
            return web.json_response(get_log_lines())

    if "/api/rapidfire/csv_log_push" not in _existing_paths:

        @_ps.routes.post("/api/rapidfire/csv_log_push")
        async def _csv_log_push_route(request):
            try:
                body = await request.json()
                rf_log("web", str(body.get("msg", ""))[:500])
            except Exception as e:
                rf_log("web", f"log_push bad body: {e}", "ERR")
            return web.json_response({"ok": True})

    rf_log("py", f"all routes registered: {sorted(_existing_paths | {r.path for r in _ps.routes if isinstance(r, web.RouteDef) and r.path.startswith('/api/rapidfire')})}")

except Exception as e:
    rf_exc("py", e, context="route registration")
