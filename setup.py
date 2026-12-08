from setuptools import find_packages, setup

# Optional dependency groups. `service` is what a render-service host needs on top of the
# core; `ai2thor` adds the simulator for that corpus's service; `eval` is the standalone
# evaluation harness.
extras = {
    "service": [
        "fastapi",
        "uvicorn<=0.40.0",
        "python-multipart",
        "httpx>=0.27",
        "httpcore",
        "opencv-python-headless>=4.8,<5",  # 5.x needs numpy 2; habitat-sim needs numpy 1
        "tenacity",
    ],
    "ai2thor": ["ai2thor"],
    "eval": [
        "hydra-core>=1.3.2,<1.4",
        "omegaconf>=2.3,<2.4",
        "httpx>=0.27",
        "fastapi",          # view_agent.envs._common.service.balancer (public port -> replicas)
        "uvicorn<=0.40.0",
    ],
    "dev": ["pytest"],
}
extras["all"] = sorted({pkg for group in extras.values() for pkg in group})

setup(
    name="view_agent",
    version="0.2.0",
    description="ViewAgent: view-planning environments (ScanNet, AI2-THOR, Habitat-GS) on top of VAGEN",
    packages=find_packages(include=["view_agent", "view_agent.*"]),
    # 3.9 for the render-service hosts (habitat-sim conda builds are py3.9); the environments
    # themselves use 3.10 syntax and run under the training / evaluation interpreter.
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "scipy",
        "Pillow>=10.0.0",
        "pyyaml",
        "requests",
        "fire",
        "huggingface-hub>=0.34.0,<2",   # requirements/train_stack.lock.txt pins 1.x
    ],
    extras_require=extras,
)
