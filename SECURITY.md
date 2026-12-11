# Security Policy & Hardening

## Implemented Security Controls

1. **Read-Only SQLite Warehouse (`techniques.py` -> `run_sql_query`)**
   - Opens `data/processed/olist.db` in SQLite **read-only URI mode** (`?mode=ro`) with a 5-second timeout.
   - Enforces single-statement `SELECT` queries only: blocks multi-statement `;` chaining, SQL comments (`--`, `/* */`), and mutating/admin keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `REPLACE`, `ATTACH`, `DETACH`, `PRAGMA`, `VACUUM`, `REINDEX`).

2. **Path-Traversal Prevention (`techniques.py` -> `load_raw_csv`)**
   - Restricts raw CSV loading to an explicit allowlist (`ALLOWED_RAW_FILES`) and rejects directory separators or `..` traversal.

3. **Streamlit Server Hardening (`.streamlit/config.toml`)**
   - Enables XSRF protection (`enableXsrfProtection = true`) and restricts cross-origin requests (`enableCORS = false`).
   - Disables usage telemetry (`gatherUsageStats = false`).

4. **Secret & Binary Hygiene (`.gitignore`)**
   - Excludes `.env`, `.env.*`, virtual environments, and large local data binaries from version control.
   - No API keys, tokens, or credentials are stored in source code.

## Reporting a Vulnerability

If you discover a security issue in this repository, please open a GitHub issue or contact the repository maintainer directly without posting sensitive details publicly.
