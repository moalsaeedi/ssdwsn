# Typed Track F/I to original SSDWSN adapter (staging)

Adapter mapping the typed Track F (`repairbench`) / Track I (`swarm`) /
fastsim interfaces onto the original SSDWSN classes, in a staging copy.
The original package copy is byte-identical; see `staging/MANIFEST.sha256`.

Layout:

- `staging/ssdwsn/` byte-identical copy of the original `ssdwsn/*.py`
  package (31 files; `util/plot` web assets and `outputs/` excluded),
  plus `MANIFEST.sha256`. Licence and citation are at the repository
  root (`LICENSE`, `CITATION.cff`).
- `adapter/core.py` the adapter. Importing it puts `staging/` first on
  `sys.path` and refuses an `ssdwsn` already imported from elsewhere.
- `tests/test_adapter_equivalence.py` deterministic equivalence tests.
- `INTEGRATION_REPORT.md` mapping table, test results, mismatches M1-M12.

Run tests (stdlib only, no network, fixed seeds):

```sh
cd validation/integration
python3 -m unittest discover -s tests -v
```
