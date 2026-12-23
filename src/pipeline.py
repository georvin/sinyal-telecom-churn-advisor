"""Entrypoint untuk Windows dan service pipeline."""

import time
from .config import TRACKING, QDRANT


def ready():
    import requests

    for url in ([TRACKING + "/health"] if TRACKING.startswith("http") else []) + (
        [QDRANT + "/readyz"] if QDRANT else []
    ):
        for i in range(90):
            try:
                if requests.get(url, timeout=4).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise RuntimeError("Service tidak siap dalam waktu yang ditentukan")


def run():
    from .train import train
    from .rag import build_index

    ready()
    train()
    build_index()


if __name__ == "__main__":
    run()
