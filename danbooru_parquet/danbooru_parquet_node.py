import os
import random
import re

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False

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


class DanbooruParquetRandomPost:
    """
    Loads a Danbooru posts parquet (or a pre-built DuckDB file) and returns
    a random post matching the given filters.
    Supports rating filter, boolean tag expressions, tag replacement and blacklist.
    Artist and Character are returned as separate outputs.

    Insights applied from the CSVPromptBuilder investigation:

    * parquet_file is FREE TEXT (as before) but resolved with abspath + ~
      expansion, so a path relative to ComfyUI's working directory works too.
    * VALIDATE_INPUTS: missing duckdb or a missing parquet now shows as a red
      node error at QUEUE time, not an execute-time crash in the worker thread.
    * IS_CHANGED = (parquet, parquet mtime, duckdb_path, force_rebuild):
        - editing/replacing the parquet on disk re-runs the node
        - toggling force_rebuild actually re-runs it (previously the cache
          swallowed the toggle because it wasn't in the fingerprint)
    * DuckDB auto-rebuilds when it is STALE: db mtime < parquet mtime, so you
      don't have to remember force_rebuild after swapping snapshots.
    * _connections is CLASS-level on purpose: ComfyUI instantiates a fresh
      node object for every run, so an instance-level cache would leak a new
      connection per run. Before rebuilding, the cached read-only connection
      is closed - on Windows you cannot delete a .duckdb file an open
      connection still holds.
    * No JS / no dynamic widgets: the widget set is static, so the
      ContainsAnyDict / addCustomWidget stack is not needed here.
    * replace_character: single input = "with whom". The "who" is always
      the post's own characters, read from the database (tag_string_character)
      - those character_(...) tokens are what the fetch puts into the tags.
      The DB field and tag_string share the exact same token format (both
      lowercased at build), so matching is exact and bracket nesting
      (character_(luffy_(op))) needs no special parsing. If the post has
      characters but none are present in the tag string, the replacement is
      appended. Runs on the raw tag list BEFORE replace/blacklist.
      Empty = feature off.
    * artist_tags output: the processed tags with the artist prepended
      ("artist, tags"), for convenience in downstream prompt building.
    * Everything logs through the shared [rf-csv] console stream.
    """

    # class-level: shared across runs (a new instance is created per run)
    _connections = {}

    # Rating order from least to most explicit
    RATING_ORDER = ["g", "s", "q", "e"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "parquet_file": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Full (or CWD-relative) path to posts-snapshot.parquet"
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xffffffffffffffff
                }),
            },
            "optional": {
                # --- Rating filter ---
                "rating": (["any", "g", "s", "q", "e"], {
                    "default": "any"
                }),
                "rating_mode": (["exact", "and below", "and above"], {
                    "default": "exact"
                }),

                # --- Boolean tag filter ---
                "tag_filter": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": (
                        "Boolean expression, examples:\n"
                        "sex and humiliation\n"
                        "sex or humiliation\n"
                        "(sex or humiliation) and nipples\n"
                        "1girl and long_hair and (blue_eyes or green_eyes)"
                    )
                }),

                # --- Simple required tags (AND) - kept for convenience ---
                "search_tags": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Simple AND list (optional if using tag_filter)"
                }),

                "replace_source": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "tag to replace (exact match)"
                }),
                "replace_target": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "replacement string (empty = delete)"
                }),
                # --- Character replacement: "with whom" only ---
                # The "who" is always the post's OWN characters, read from the
                # database (tag_string_character) - they are what got fetched
                # into the tags. This input is just what they become.
                "replace_character": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": (
                        "what to replace the post's characters with in the "
                        "output tags (empty = keep them as-is). The character "
                        "tags themselves (character_(...)) come from the fetched post"
                    )
                }),
                "blacklist": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "tag1, tag2, tag3\nor one per line"
                }),
                "duckdb_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "placeholder": "Optional: custom path for the .duckdb file"
                }),
                "force_rebuild": ("BOOLEAN", {
                    "default": False,
                    "label": "Force rebuild DuckDB from parquet"
                }),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, parquet_file, **kwargs):
        if not HAS_DUCKDB:
            return "duckdb is required. Install it with: pip install duckdb"
        p = str(parquet_file or "").strip()
        if p and os.path.isfile(cls._resolve(p)):
            return True
        return (
            f"Parquet file not found: {parquet_file!r}. Enter a full path (or a "
            f"path relative to ComfyUI's working directory)."
        )

    @classmethod
    def IS_CHANGED(cls, parquet_file, duckdb_path="", force_rebuild=False):
        p = str(parquet_file or "").strip()
        try:
            pmtime = os.path.getmtime(cls._resolve(p)) if p and os.path.isfile(cls._resolve(p)) else 0
        except OSError:
            pmtime = 0
        return (p, pmtime, str(duckdb_path or "").strip(), bool(force_rebuild))

    @classmethod
    def _resolve(cls, path):
        raw = str(path or "").strip()
        if not raw:
            return ""
        return os.path.abspath(os.path.expanduser(raw))

    RETURN_TYPES = ("STRING", "INT", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("tags", "post_id", "image_url", "artist", "character", "artist_tags")
    FUNCTION = "get_random_post"
    CATEGORY = "rapidfire"
    DESCRIPTION = (
        "Pick a random post from a local Danbooru posts parquet / DuckDB.\n"
        "Supports rating filter (exact / and below / and above),\n"
        "boolean tag expressions, tag replacement and blacklist.\n"
        "replace_character: swaps the post's OWN character tags (read from\n"
        "the database) in the output tags for the given string.\n"
        "Outputs: tags, post_id, image_url, artist, character, artist_tags.\n"
        "artist_tags = the artist prepended to the processed tags."
    )

    def get_random_post(self, parquet_file, seed,
                        rating="any", rating_mode="exact",
                        tag_filter="", search_tags="",
                        replace_source="", replace_target="",
                        replace_character="",
                        blacklist="", duckdb_path="", force_rebuild=False):

        try:
            if not HAS_DUCKDB:
                raise ImportError(
                    "duckdb is required.\n"
                    "Install it with:  pip install duckdb"
                )

            parquet_file = self._resolve(parquet_file)
            if not parquet_file or not os.path.isfile(parquet_file):
                raise FileNotFoundError(f"Parquet file not found: {parquet_file}")

            rf_log("py", f"DanbooruParquet: start parquet={os.path.basename(parquet_file)!r} "
                         f"seed={seed} rating={rating}/{rating_mode} "
                         f"tag_filter={str(tag_filter)[:50]!r} search_tags={str(search_tags)[:50]!r} "
                         f"force_rebuild={force_rebuild}")

            # Decide where the DuckDB file lives
            if duckdb_path.strip():
                db_path = self._resolve(duckdb_path)
            else:
                base = os.path.splitext(parquet_file)[0]
                db_path = base + ".duckdb"

            # ---------- Ensure DuckDB exists / is fresh ----------
            # auto-rebuild when the db is older than the parquet (you swapped
            # the snapshot and forgot force_rebuild)
            parquet_mtime = os.path.getmtime(parquet_file)
            db_mtime = os.path.getmtime(db_path) if os.path.isfile(db_path) else 0
            need_build = force_rebuild or db_mtime < parquet_mtime

            if need_build:
                why = "force_rebuild" if force_rebuild else "duckdb older than parquet"
                rf_log("py", f"DanbooruParquet: building DuckDB ({why}) -> {db_path}")
                # close a cached read-only connection first: on Windows the
                # .duckdb cannot be deleted while a connection holds it
                self._close_connection(db_path)
                self._build_duckdb(parquet_file, db_path)
                rf_log("py", "DanbooruParquet: DuckDB ready")

            # ---------- Open connection (read-only) ----------
            con = self._get_connection(db_path)

            # ---------- Build WHERE clauses ----------
            where_parts = []

            # 1. Rating filter
            rating_clause = self._build_rating_clause(rating, rating_mode)
            if rating_clause:
                where_parts.append(rating_clause)

            # 2. Boolean tag filter (preferred)
            if tag_filter.strip():
                try:
                    tag_sql = self._parse_tag_expression(tag_filter.strip())
                    where_parts.append(f"({tag_sql})")
                except Exception as e:
                    raise ValueError(f"Invalid tag_filter expression: {e}")

            # 3. Simple search_tags (AND) - still supported
            required = self._parse_tag_list(search_tags)
            for tag in required:
                where_parts.append(
                    f"list_contains(string_split(tag_string, ' '), '{tag}')"
                )

            where_sql = " AND ".join(where_parts) if where_parts else "1=1"

            # ---------- Count + pick random ----------
            count = con.execute(
                f"SELECT count(*) FROM posts WHERE {where_sql}"
            ).fetchone()[0]

            if count == 0:
                raise ValueError(
                    f"No posts found matching the current filters.\n"
                    f"WHERE: {where_sql}"
                )

            rf_log("py", f"DanbooruParquet: {count} posts match WHERE {where_sql[:200]}")

            rng = random.Random(seed)
            offset = rng.randrange(count)

            row = con.execute(f"""
                SELECT id, tag_string, file_url, tag_string_artist, tag_string_character
                FROM posts
                WHERE {where_sql}
                LIMIT 1 OFFSET {offset}
            """).fetchone()

            post_id, raw_tags, url, artist, character = row

            # ---------- Process tags ----------
            black = set(self._parse_tag_list(blacklist))
            replace_source = replace_source.strip().lower()
            replace_target = replace_target.strip()
            replace_character = (replace_character or "").strip()

            # The "who" is the post's OWN characters, straight from the
            # database (tag_string_character): they are the character_(...)
            # tokens the fetch put into the tags. replace_character is only
            # the "with whom" - what those tokens become.
            tags_list = (raw_tags or "").split()
            if replace_character:
                tags_list, char_hits = self._replace_post_characters(
                    tags_list, (character or "").split(), replace_character,
                )
                if char_hits:
                    rf_log("py", f"DanbooruParquet: character replacement -> {char_hits}")

            tags = self._process_tags_from_list(
                tags_list, replace_source, replace_target, black,
            )
            artist = (artist or "").strip()
            character = (character or "").strip()

            # combined output: the artist prepended to (processed) tags
            artist_tags = f"{artist}, {tags}" if artist else tags

            rf_log("py", f"DanbooruParquet: done post_id={post_id} "
                         f"tags={len(tags.split(', ')) if tags else 0} "
                         f"artist={artist!r} character={character!r}")

            return (tags, int(post_id), (url or "").strip(), artist, character,
                    artist_tags)
        except Exception as e:
            rf_exc("py", e, context=f"DanbooruParquet parquet={str(parquet_file)[:60]!r}")
            raise

    # ------------------------------------------------------------------
    # Rating helper
    # ------------------------------------------------------------------

    def _build_rating_clause(self, rating: str, mode: str) -> str:
        if rating == "any" or not rating:
            return ""

        rating = rating.lower()
        if rating not in self.RATING_ORDER:
            raise ValueError(f"Unknown rating: {rating}")

        if mode == "exact":
            return f"rating = '{rating}'"

        idx = self.RATING_ORDER.index(rating)

        if mode == "and below":
            allowed = self.RATING_ORDER[:idx + 1]   # g ... rating
        elif mode == "and above":
            allowed = self.RATING_ORDER[idx:]       # rating ... e
        else:
            raise ValueError(f"Unknown rating_mode: {mode}")

        if len(allowed) == 1:
            return f"rating = '{allowed[0]}'"

        vals = ", ".join(f"'{r}'" for r in allowed)
        return f"rating IN ({vals})"

    # ------------------------------------------------------------------
    # Boolean tag expression parser
    # ------------------------------------------------------------------

    def _parse_tag_expression(self, expr: str) -> str:
        """
        Convert a simple boolean expression into DuckDB SQL.
        Supported: and, or, parentheses, tag names (with underscores).
        Example: (sex or humiliation) and nipples

        NOTE (pre-existing semantics, unchanged on purpose): mixing and/or
        without parentheses uses the LAST operator for the whole expression,
        so always parenthesize mixed expressions.
        """
        # Tokenize
        token_pattern = r"""
            \s*(
                \( | \) |
                \band\b | \bor\b |
                [a-z0-9_]+ |
                .
            )
        """
        tokens = re.findall(token_pattern, expr.lower(), re.VERBOSE | re.IGNORECASE)
        tokens = [t for t in tokens if t.strip()]

        def parse_expression(index=0):
            nodes = []
            op = None

            while index < len(tokens):
                token = tokens[index]

                if token == ")":
                    break

                if token == "(":
                    node, index = parse_expression(index + 1)
                    nodes.append(node)
                    if index < len(tokens) and tokens[index] == ")":
                        index += 1
                    continue

                if token in ("and", "or"):
                    op = token
                    index += 1
                    continue

                # treat as tag
                if re.match(r"^[a-z0-9_]+$", token):
                    node = f"list_contains(string_split(tag_string, ' '), '{token}')"
                    nodes.append(node)
                    index += 1
                    continue

                raise ValueError(f"Unexpected token: '{token}'")

            if not nodes:
                raise ValueError("Empty expression")

            if op is None:
                # only one node
                return nodes[0], index

            # combine with the operator
            if op == "and":
                sql = " AND ".join(nodes)
            else:
                sql = " OR ".join(nodes)

            return f"({sql})", index

        sql, _ = parse_expression(0)
        return sql

    # ------------------------------------------------------------------
    # DuckDB helpers
    # ------------------------------------------------------------------

    def _build_duckdb(self, parquet_path: str, db_path: str):
        """Create (or overwrite) the DuckDB file from the parquet.

        Column-tolerant: snapshots vary (some mirrors/exports omit
        tag_string_artist etc.), so any missing column becomes a constant
        instead of failing the whole build with an opaque BinderError.
        """
        if os.path.isfile(db_path):
            os.remove(db_path)

        con = duckdb.connect(db_path)
        quoted = parquet_path.replace("'", "''")
        cols = {row[0] for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{quoted}')").fetchall()}

        def expr(name, lower=False, default=""):
            if name in cols:
                e = f"COALESCE({name}, '')"
                return f"lower({e})" if lower else e
            rf_log("py", f"DanbooruParquet: column '{name}' not in parquet, using constant", "WARN")
            return f"'{default}'"

        con.execute(f"""
            CREATE TABLE posts AS
            SELECT
                id,
                {expr('tag_string', lower=True)} AS tag_string,
                COALESCE({expr('file_url')}, {expr('large_file_url')}, '') AS file_url,
                {expr('tag_string_artist', lower=True)} AS tag_string_artist,
                {expr('tag_string_character', lower=True)} AS tag_string_character,
                {expr('rating', lower=True, default='g')} AS rating
            FROM read_parquet('{quoted}')
        """)

        con.execute("CREATE INDEX idx_id ON posts(id)")
        con.execute("CREATE INDEX idx_rating ON posts(rating)")
        con.close()

    def _get_connection(self, db_path):
        abs_path = os.path.abspath(db_path)
        if abs_path not in self._connections:
            self._connections[abs_path] = duckdb.connect(abs_path, read_only=True)
        return self._connections[abs_path]

    @classmethod
    def _close_connection(cls, db_path):
        abs_path = os.path.abspath(db_path)
        con = cls._connections.pop(abs_path, None)
        if con is not None:
            try:
                con.close()
            except Exception as e:
                rf_log("py", f"DanbooruParquet: close of stale connection failed: {e}", "ERR")

    # ------------------------------------------------------------------
    # Tag helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_tag_list(text: str) -> list[str]:
        if not text:
            return []
        parts = re.split(r"[,\n]+", text)
        return [p.strip().lower() for p in parts if p.strip()]

    def _replace_post_characters(self, tags: list[str], char_tokens: list[str],
                                 target: str):
        """Replace the post's OWN characters (read from the database's
        tag_string_character field) in the output tags with `target`.

        The character tokens in the DB and in tag_string are the same
        character_(...) format (both lowercased at build time), so matching
        is exact - no guessing the user's spelling of "who".

        If the post has characters but none of them appear in the tag
        string (happens on real data), the replacement is appended so the
        character is still represented.

        Returns (new_tags_list, human_readable_hit_report).
        """
        target = (target or "").strip()
        if not target:
            return tags, ""
        # danbooru marks character-less posts with the literal tag 'none'
        post_chars = [t for t in char_tokens if t and t.lower() != "none"]
        if not post_chars:
            return tags, ""

        hits = []
        new_tags = []
        for t in tags:
            if t in post_chars:
                new_tags.append(target)
                hits.append(f"{t} -> {target!r}")
            else:
                new_tags.append(t)

        if not hits:
            new_tags.append(target)
            hits.append(f"{post_chars[0]} (absent from tags, appended {target!r})")

        return new_tags, hits

    @staticmethod
    def _process_tags_from_list(tags: list[str], source: str,
                                target: str, blacklist: set[str]) -> str:
        # 1. replacement (exact, case-sensitive as before)
        if source:
            tags = [target if (t == source and target) else t
                    for t in tags if not (t == source and not target)]

        # 2. blacklist
        if blacklist:
            tags = [t for t in tags if t not in blacklist]

        # deduplicate while preserving order
        seen = set()
        final = []
        for t in tags:
            if t and t not in seen:
                seen.add(t)
                final.append(t)

        return ", ".join(final)

    @staticmethod
    def _process_tags(raw: str, source: str, target: str, blacklist: set[str]) -> str:
        if not raw:
            return ""
        return DanbooruParquetRandomPost._process_tags_from_list(
            raw.split(), source, target, blacklist,
        )
