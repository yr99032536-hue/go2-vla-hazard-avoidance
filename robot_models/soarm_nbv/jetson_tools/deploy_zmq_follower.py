from pathlib import Path
import os

if __package__:
    from .jetson_ssh import connect, make_client
else:
    from jetson_ssh import connect, make_client

local_file = str(Path(__file__).resolve().with_name("zmq_arm_follower.py"))
remote_file = "zmq_arm_follower.py"

ssh = make_client()

try:
    connect(ssh)
    sftp = ssh.open_sftp()
    sftp.put(local_file, remote_file)
    sftp.chmod(remote_file, 0o755)
    sftp.close()
    print("Deployed zmq_arm_follower.py successfully")
except Exception as e:
    print(f"Error: {e}")
    raise SystemExit(1)
finally:
    ssh.close()
