if __package__:
    from .jetson_ssh import connect, make_client
else:
    from jetson_ssh import connect, make_client

ssh = make_client()

try:
    print("Connecting to Jetson to install dependencies...")
    connect(ssh)
    
    # 르로봇을 완전히 설치하면 종속성(draccus, einops 등)이 모두 해결됩니다.
    command = "pip3 install draccus"
    print(f"Executing: {command}")
    
    stdin, stdout, stderr = ssh.exec_command(command)
    
    # 실시간 로그 출력
    for line in iter(stdout.readline, ""):
        print(line, end="")
        
    err = stderr.read().decode()
    if err:
        print(f"Errors:\n{err}")
        
except Exception as e:
    print(f"Error: {e}")
    raise SystemExit(1)
finally:
    ssh.close()
