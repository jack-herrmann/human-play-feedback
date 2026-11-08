"""humanplay: experiment and data contract for the human-play-feedback project.

Module boundaries (see docs/ARCHITECTURE.md):

* ``humanplay.schemas``  typed records, the single source of truth for every file format
* ``humanplay.config``   YAML manifests and model configs -> validated objects
* ``humanplay.paths``    repository layout and the fresh / archived storage zones
* ``humanplay.io``       validated JSON / JSONL reading and zone-checked writing
* ``humanplay.engine``, ``humanplay.models``, ``humanplay.experiment``
                         the executable fresh-experiment runner (``humanplay run fresh``)
* ``humanplay.runner``   contract-level interfaces and manifest plan (``HumanSeatAdapter``)
* ``humanplay.offline``  offline modes: analysis, illustrative examples, paper-result-spec validation
* ``humanplay.cli``      the ``humanplay`` command
"""

__version__ = "0.1.0"
