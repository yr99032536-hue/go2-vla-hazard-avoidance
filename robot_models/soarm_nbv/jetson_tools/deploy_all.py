from pathlib import Path
import os

if __package__:
    from .jetson_ssh import connect, make_client
else:
    from jetson_ssh import connect, make_client

files_to_upload = [
    (str(Path(__file__).resolve().with_name("zmq_arm_follower.py")), "zmq_arm_follower.py"),
    (str(Path(__file__).resolve().with_name("calibrate_follower_v2.py")), "calibrate_follower_v2.py")
]

ssh = make_client()

try:
    print("Connecting to Jetson...")
    connect(ssh)
    sftp = ssh.open_sftp()
    
    for local_path, remote_path in files_to_upload:
        print(f"Uploading {os.path.basename(local_path)}...")
        sftp.put(local_path, remote_path)
        # Make executable
        sftp.chmod(remote_path, 0o755)
        print(f"Successfully uploaded to {remote_path}")
        
    sftp.close()
    
except Exception as e:
    print(f"Error: {e}")
    raise SystemExit(1)
finally:
    ssh.close()
