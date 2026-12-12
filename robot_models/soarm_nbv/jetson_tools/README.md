# Jetson 배포 도구

Go2의 Jetson에 파일을 복사하거나 패키지를 설치하는 별도 도구입니다. Isaac Sim에서 시뮬레이션만 진행할 때는 실행할 필요가 없습니다.

## 접속 준비

1. 실행할 Python 환경에 Paramiko를 설치합니다.
2. 대상 장비의 SSH 호스트 키 지문을 신뢰할 수 있는 경로로 확인하고, 실행 계정의 `~/.ssh/known_hosts`에 등록합니다. 등록되지 않았거나 키가 다른 호스트로는 연결하지 않습니다.
3. 현재 셸에서 `export JETSON_HOST='장비의 호스트 이름 또는 IP'`로 대상을 지정합니다. 기본 접속 계정은 `unitree`입니다. 다른 계정은 `export JETSON_USER="계정 이름"`으로 지정합니다. 파일은 해당 계정의 홈 디렉터리를 기준으로 전송합니다.
4. 기본 인증은 SSH 에이전트 또는 로컬 키를 사용합니다. 비밀번호가 필요할 때만 `export JETSON_ASK_PASSWORD=1`을 설정하고 터미널에서 직접 입력하세요.

실행 전에 각 스크립트의 로컬 원본 경로와 대상 경로를 확인하세요. 일부 원본은 별도 작업 환경에 있는 파일입니다. 기존 파일을 덮어쓸 수 있습니다.

## 별도 파일이 필요한 경우

저장소에 포함된 브리지와 v2 보정 스크립트는 도구의 위치를 기준으로 찾습니다. 아래 도구에 필요한 외부 파일은 환경변수에 절대 경로로 지정합니다.

| 도구 | 변수 | 대상 |
|---|---|---|
| `deploy_calibrate.py` | `JETSON_CALIBRATE_FILE` | 이전 버전의 보정 Python 파일 |
| `deploy_lerobot_to_jetson.py` | `LEROBOT_SRC` | LeRobot의 src 폴더 |
| `deploy_scservo_sdk.py` | `SCSERVO_SDK_DIR` | 로컬 scservo_sdk 폴더. 원격 설치 위치는 Python 3.8 기준 |
