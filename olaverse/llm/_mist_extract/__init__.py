"""
Vendored MIST-Extract inference code.
=====================================
``mist_extract.py`` is copied verbatim from ``olaverse/MIST-Extract-1.0``
(revision 51d108f5e7a4, Apache 2.0); MIST-Extract-Flash-1.0 ships the same file.
It builds the prompt, runs greedy generation and turns token probabilities
into a calibrated confidence for every field.

Vendored rather than loaded with ``trust_remote_code`` so installing olaverse
never executes downloaded code. Do not edit it in place; copy a newer upstream
release over it. The public wrapper is :class:`olaverse.llm.extract.MISTExtract`.
"""
