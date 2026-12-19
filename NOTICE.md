# Data Attribution & Third-Party Notices

The unified dataset in `data/` (`scholars.json` and `mentorship_edges.json`) is made available under **CC0 1.0 Universal** (see `LICENSE-DATA`) with respect to our dataset assembly and cleaning, and incorporates data from the following three upstream sources. Please retain these notices when redistributing the dataset.

---

## 1. Official Nobel Prize API (CC0 1.0 Public Domain)

- **Source**: [Nobel Prize Outreach — Official Nobel Prize API](https://www.nobelprize.org/about/developer-zone-2/) (`api.nobelprize.org`)
- **License**: Creative Commons Zero (CC0 1.0 Universal)
- **Terms & Trademark Notice**:
  - Nobel Prize laureate, prize, and affiliation metadata in `data/scholars.json` is sourced from Nobel Prize Outreach and bundled locally to avoid unnecessary API load.
  - This project is independent and is **not** affiliated with, sponsored by, or endorsed by Nobel Prize Outreach or the Nobel Foundation. *Nobel Prize®* and related marks are registered trademarks of the Nobel Foundation.
  - In accordance with Nobel Prize Outreach's Terms of Use, the factual Nobel Prize records are redistributed without deliberate alteration or censorship.

---

## 2. `rtol/NobelNetwork` — Academic Mentorship Network (MIT License)

- **Source**: [https://github.com/rtol/NobelNetwork](https://github.com/rtol/NobelNetwork)
- **Reference**: Richard S.J. Tol, *"Nobel begets Nobel"* (2022), [arXiv:2207.04441](https://arxiv.org/abs/2207.04441).
- **License**: MIT License

```text
MIT License

Copyright (c) Richard S.J. Tol (rtol/NobelNetwork)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 3. `dspy-kuzu-demo` — Entity Resolution Mappings (MIT License)

- **Source**: `dspy-kuzu-demo` (entity disambiguation between `NobelNetwork` and the Nobel Prize API)
- **License**: MIT License

```text
MIT License

Copyright (c) 2025 Kùzu Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
