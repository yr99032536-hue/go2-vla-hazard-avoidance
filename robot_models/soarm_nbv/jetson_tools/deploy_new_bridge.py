from pathlib import Path
import os

if __package__:
    from .jetson_ssh import connect, make_client
else:
    from jetson_ssh import connect, make_client

local_file = str(Path(__file__).resolve().parents[1] / "follower_teleop_bridge.py")
remote_file = "follower_teleop_bridge.py"

ssh = make_client()

try:
    print("Connecting to Jetson...")
    connect(ssh)
    sftp = ssh.open_sftp()
    
    print(f"Uploading {os.path.basename(local_file)}...")
    sftp.put(local_file, remote_file)
    sftp.chmod(remote_file, 0o755)
    print(f"Successfully uploaded to {remote_file}")
    
    sftp.close()
    
except Exception as e:
    print(f"Error: {e}")
    raise SystemExit(1)
finally:
    ssh.close()
