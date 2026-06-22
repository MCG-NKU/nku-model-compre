from setuptools import find_packages, setup


setup(
    name="cod-tdq",
    version="0.1.0",
    description="Token-Group Dual-Constraint Activation Quantization for camouflaged object detection.",
    packages=find_packages(include=["model_sources*", "quantization*"]),
    include_package_data=True,
)
