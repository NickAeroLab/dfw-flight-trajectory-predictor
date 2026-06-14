from __future__ import annotations

import textwrap


def main() -> None:
    message = """
    OpenSky/traffic upgrade path
    ----------------------------
    The public v1 app ships with a cached DFW arrivals replay dataset generated
    locally, so it works without credentials.

    To replace it with real ADS-B history later:
      1. Create or use an OpenSky account.
      2. Request historical database access if needed.
      3. Install and configure the traffic library.
      4. Query arrivals near DFW/KDFW for a small date window.
      5. Export normalized columns matching data/processed/dfw_arrivals_replay.csv.

    Keeping this as an explicit upgrade script avoids silently pretending that
    synthetic fallback data is real surveillance data.
    """
    print(textwrap.dedent(message).strip())


if __name__ == "__main__":
    main()
