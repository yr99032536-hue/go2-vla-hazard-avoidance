import os

if __package__:
    from .jetson_ssh import connect, make_client
else:
    from jetson_ssh import connect, make_client

if not os.path.isfile(os.environ.get("JETSON_CALIBRATE_FILE", "")):
    raise SystemExit("Set JETSON_CALIBRATE_FILE to an existing local file path.")

local_path = os.environ["JETSON_CALIBRATE_FILE"]
remote_path = "calibrate_follower.py"

ssh = make_client()

try:
    print("Connecting to Jetson...")
    connect(ssh)
    
    print("Uploading calibrate_follower.py...")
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
