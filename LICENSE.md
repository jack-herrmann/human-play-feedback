# Licence and attribution

This file covers three things: the original code in this repository, platform components
that are referenced but not included, and third-party software.

## 1. Original code (MIT License)

Applies to everything in this repository unless section 2 or 3 says otherwise: the
`humanplay` package (`src/`), tests, scripts, configuration under `experiments/`, the
structured figure specifications under `paper/`, the release manifest and the documentation.

Copyright (c) 2026 Jack Herrmann

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

## 2. Platform components (not included, not licensed here)

The archived examples listed in `release/data_release_manifest.yaml` were produced on the
AmogSchool platform. Two platform components are relevant and are attributed here:

| component | language | role | in this repository |
|---|---|---|---|
| platform game engine | TypeScript | played the archived games | not included |
| platform analysis utilities | Python | produced the archived per-game summaries and measurements | not included |

Both remain the property of the platform's owners. This repository contains no source file
from either one, and nothing in section 1 grants any right to them. Records produced by
these components keep `lineage.origin: archived` and their original collection labels when
they are imported.

`src/humanplay/engine.py` is a separate Python engine written for this repository and is
covered by section 1. `src/humanplay/offline/` is likewise original code. Neither is the
platform component of the same purpose, and results from them are not platform results.

## 3. Third-party software and services

Installed from PyPI by `scripts/bootstrap.sh`; not redistributed in this repository. Each
keeps its own licence.

| package | pinned version | licence | used for |
|---|---|---|---|
| pydantic | 2.14.4 | MIT | record schemas and validation |
| pydantic-core | 2.50.5 | MIT | pydantic runtime |
| annotated-types | 0.8.0 | MIT | pydantic dependency |
| typing-inspection | 0.4.5 | MIT | pydantic dependency |
| typing-extensions | 4.16.0 | PSF-2.0 | pydantic dependency |
| PyYAML | 6.0.4 | MIT | configuration files |
| pytest | 9.2.0 | MIT | tests only |
| pluggy | 1.7.0 | MIT | tests only |
| iniconfig | 2.3.1 | MIT | tests only |
| packaging | 26.4 | Apache-2.0 or BSD-2-Clause | tests only |
| Pygments | 2.21.0 | BSD-2-Clause | tests only |

Fresh runs call hosted language models through OpenRouter (https://openrouter.ai) with the
user's own API key. Use of OpenRouter and of each model is subject to their terms; model
outputs written to `data/fresh/` and `traces/fresh/` are produced under the user's account.
