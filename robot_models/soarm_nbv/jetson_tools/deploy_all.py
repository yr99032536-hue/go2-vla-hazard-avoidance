import os

if __package__:
    from .jetson_ssh import connect, make_client
else:
    from jetson_ssh import connect, make_client

files_to_upload = [
    ("/home/iy/robot_models/soarm_nbv/jetson_tools/zmq_arm_follower.py", "/home/unitree/zmq_arm_follower.py"),
    ("/home/iy/robot_models/soarm_nbv/jetson_tools/calibrate_follower_v2.py", "/home/unitree/calibrate_follower_v2.py")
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
