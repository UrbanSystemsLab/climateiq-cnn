#!/usr/bin/env python

from setuptools import setup, find_namespace_packages

setup(
    name="usl_lib",
    packages=find_namespace_packages(include=["usl_lib*"]),
    install_requires=[
        "geopandas",
        "google-cloud-firestore",
        "google-cloud-storage",
        "rasterio",
        "shapely",
    ],
    extras_require={
        "dev": [
            "black~=24.0",
            "flake8~=7.0",
            "flake8-docstrings~=1.7",
            "pytest~=8.0",
            "mypy~=1.9",
        ]
    },
)
