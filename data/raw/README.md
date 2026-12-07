# Raw Datasets (`data/raw/`)

Raw datasets are **not committed to git** (see `.gitignore`), both to avoid storing large binaries and to respect upstream licences where redistribution terms are unspecified.

Run:
```powershell
python -m matriq.data.acquire
```
to download the verified public sources into `data/raw/` and verify checksums against [`MANIFEST.json`](MANIFEST.json).

## Sources
1. **Liu et al. (2020)** — *Acta Materialia* 195, 454–467 (`10.1016/j.actamat.2020.05.001`), authors' repository `wujunming1/mla-shu`.
2. **Taylor & Conduit (2023)** — *Computational Materials Science* 227, 112265 (`10.1016/j.commatsci.2023.112265`, arXiv:2212.06755), Cambridge Apollo handles `1810/344679` (`10.17863/CAM.92063`, CC BY 4.0) and `1810/350299` (CC BY 4.0).
