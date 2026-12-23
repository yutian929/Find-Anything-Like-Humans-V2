"""Optional Float64 ray kernel. Source-only installs retain the NumPy implementation."""
from setuptools import Extension, setup

setup(ext_modules=[Extension(
    "falhv2.capabilities.anchor_planning._anchor_rays",
    ["falhv2/capabilities/anchor_planning/_anchor_rays.cpp"],
    language="c++", optional=True,
)])
