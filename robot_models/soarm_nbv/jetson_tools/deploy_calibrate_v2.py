from pathlib import Path

if __package__:
    from .jetson_ssh import connect, make_client
else:
    from jetson_ssh import connect, make_client

local_path = str(Path(__file__).resolve().with_name("calibrate_follower_v2.py"))
remote_path = "calibrate_follower_v2.py"

ssh = make_client()

try:
    print("Connecting to Jetson...")
    connect(ssh)
    
    print("Uploading calibrate_follower_v2.py...")
    sftp = ssh.open_sftp()
    sftp.put(local_path, remote_path)
    sftp.close()
    
    ssh.exec_command(f"chmod +x {remote_path}")
    print("Upload and chmod completed.")
    
except Exception as e:
    print("Deploy Failed:", str(e))
    raise SystemExit(1)
finally:
    ssh.close()
