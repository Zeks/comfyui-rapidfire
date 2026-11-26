import os
import random
import re
import folder_paths

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    HAS_DUCKDB = False

class DanbooruParquetRandomPost:
    """
    Loads a Danbooru posts parquet (or a pre-built DuckDB file) and returns
    a random post matching the given filters.
    Supports rating filter, boolean tag expressions, tag replacement and blacklist.
    Artist and Character are returned as separate outputs.
    """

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
                    "placeholder": "Full path to posts-snapshot.parquet"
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

    RETURN_TYPES = ("STRING", "INT", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("tags", "post_id", "image_url", "artist", "character")
    FUNCTION = "get_random_post"
    CATEGORY = "Danbooru"
    DESCRIPTION = (
        "Pick a random post from a local Danbooru posts parquet / DuckDB.\n"
        "Supports rating filter (exact / and below / and above),\n"
        "boolean tag expressions, tag replacement and blacklist.\n"
        "Artist and Character tags are returned as separate outputs."
    )

    def get_random_post(self, parquet_file, seed,
                        rating="any", rating_mode="exact",
                        tag_filter="", search_tags="",
                        replace_source="", replace_target="",
                        blacklist="", duckdb_path="", force_rebuild=False):

        if not HAS_DUCKDB:
            raise ImportError(
                "duckdb is required.\n"
                "Install it with:  pip install duckdb"
            )

        if not parquet_file or not os.path.isfile(parquet_file):
            raise FileNotFoundError(f"Parquet file not found: {parquet_file}")

        # Decide where the DuckDB file lives
        if duckdb_path.strip():
            db_path = os.path.abspath(duckdb_path.strip())
        else:
            base = os.path.splitext(os.path.abspath(parquet_file))[0]
            db_path = base + ".duckdb"

        # ---------- Ensure DuckDB exists ----------
        need_build = force_rebuild or not os.path.isfile(db_path)

        if need_build:
            print(f"[DanbooruParquet] Building DuckDB database → {db_path}")
            self._build_duckdb(parquet_file, db_path)
            print(f"[DanbooruParquet] DuckDB ready.")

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

        tags = self._process_tags(raw_tags or "", replace_source, replace_target, black)
        artist = (artist or "").strip()
        character = (character or "").strip()

        return (tags, int(post_id), (url or "").strip(), artist, character)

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
        """Create (or overwrite) the DuckDB file from the parquet."""
        if os.path.isfile(db_path):
            os.remove(db_path)

        con = duckdb.connect(db_path)

        con.execute(f"""
            CREATE TABLE posts AS
            SELECT
                id,
                lower(COALESCE(tag_string, '')) AS tag_string,
                COALESCE(file_url, large_file_url, '') AS file_url,
                lower(COALESCE(tag_string_artist, '')) AS tag_string_artist,
                lower(COALESCE(tag_string_character, '')) AS tag_string_character,
                lower(COALESCE(rating, 'g')) AS rating
            FROM read_parquet('{parquet_path.replace("'", "''")}')
        """)

        con.execute("CREATE INDEX idx_id ON posts(id)")
        con.execute("CREATE INDEX idx_rating ON posts(rating)")
        con.close()

    def _get_connection(self, db_path: str):
        abs_path = os.path.abspath(db_path)
        if abs_path not in self._connections:
            self._connections[abs_path] = duckdb.connect(abs_path, read_only=True)
        return self._connections[abs_path]

    # ------------------------------------------------------------------
    # Tag helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_tag_list(text: str) -> list[str]:
        if not text:
            return []
        parts = re.split(r"[,\n]+", text)
        return [p.strip().lower() for p in parts if p.strip()]

    @staticmethod
    def _process_tags(raw: str, source: str, target: str, blacklist: set[str]) -> str:
        if not raw:
            return ""

        tags = raw.split()

        # 1. replacement
        if source:
            new_tags = []
            for t in tags:
                if t == source:
                    if target:
                        new_tags.append(target)
                else:
                    new_tags.append(t)
            tags = new_tags

        # 2. blacklist
        if blacklist:
            tags = [t for t in tags if t not in blacklist]

        # deduplicate while preserving order
        seen = set()
        final = []
        for t in tags:
            if t not in seen:
                seen.add(t)
                final.append(t)

        return ", ".join(final)

# Register
NODE_CLASS_MAPPINGS = {
    "DanbooruParquetRandomPost": DanbooruParquetRandomPost
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DanbooruParquetRandomPost": "Danbooru Parquet → Random Post"
}