from setuptools import setup, find_packages

setup(
    name="sentient_encoding",
    version="0.1.0",
    packages=find_packages(),
    py_modules=[
        "workstation",
        "models",
        "data_loaders",
        "experiment_runner",
        "utils"
    ],
    install_requires=[
        # A more advanced setup could read from requirements.txt.
    ],
    entry_points={
        'console_scripts': [
            'workstation=workstation:main',
        ],
    },
)
