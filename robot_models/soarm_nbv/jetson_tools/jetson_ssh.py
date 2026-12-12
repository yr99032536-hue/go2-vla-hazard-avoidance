"""SSH configuration shared by the Jetson upload scripts."""

import os
from getpass import getpass

import paramiko


def make_client():
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    # Paramiko rejects unknown hosts by default.
    return client


def connect(client):
    host = os.environ.get("JETSON_HOST", "").strip()
    if not host:
        raise ValueError("Set JETSON_HOST to the verified Jetson hostname or IP.")
    # The upload destinations in these scripts are under /home/unitree.
    options = {"username": "unitree", "timeout": 5}
    if os.environ.get("JETSON_ASK_PASSWORD") == "1":
        options["password"] = getpass("Jetson SSH password: ")
    client.connect(host, **options)
