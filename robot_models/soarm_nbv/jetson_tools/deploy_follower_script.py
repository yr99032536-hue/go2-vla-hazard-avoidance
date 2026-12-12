from pathlib import Path
import os

if __package__:
    from .jetson_ssh import connect, make_client
else:
    from jetson_ssh import connect, make_client

local_path = str(Path(__file__).resolve().with_name("zmq_arm_follower.py"))
remote_path = "zmq_arm_follower.py"

ssh = make_client()

try:
    print("Connecting to Jetson...")
    connect(ssh)
    
    print("Uploading zmq_arm_follower.py...")
    sftp = ssh.open_sftp()
    sftp.put(local_path, remote_path)
    sftp.close()
    print("Upload completed.")
    
    ssh.exec_command(f"chmod +x {remote_path}")
    print("Marked as executable.")
    
except Exception as e:
    print("Deploy Failed:", str(e))
    raise SystemExit(1)
finally:
    ssh.close()
