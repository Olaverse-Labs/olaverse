"""
Vendored PurpleMIST inference code.
===================================
``purplemist.py`` is copied verbatim from ``olaverse/PurpleMIST-Mini-2.0``
(revision 56b9ed44eea8, Apache 2.0), the reference implementation that ships
with the model. The 2.0 file also loads the 1.0 checkpoints unchanged: their
``purplemist_config.json`` has no ``vision`` or ``attention`` key, so they
load text-only with causal attention, as 1.0's own code does.

Vendored rather than loaded from the Hub with ``trust_remote_code`` so that
installing olaverse never executes downloaded code, and so a checkpoint and the
code that decodes it are pinned together. Do not edit the file in place; copy a
newer upstream release over it.

Importing it registers the ``purplemist_block`` attention with transformers.
The public wrapper is :class:`olaverse.llm.purplemist.PurpleMIST`.
"""
