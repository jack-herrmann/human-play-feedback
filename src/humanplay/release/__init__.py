"""Data release: manifest of archived examples, import planning, privacy checks.

Reads the external archive (when mounted) and never writes to it. Makes no model calls.

* ``privacy``   allowlist checker for trace exports and human aggregate releases
* ``importer``  read-only probe of the archive and the import plan
* ``examples``  listing of archived examples, kept apart from H/S/E paper results
"""
