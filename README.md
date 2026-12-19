<h1 align="center">Go2가 갈림길을 살피는 방법</h1>
<p align="center"><strong>SmolVLA · SO-Arm 7축 · Isaac Sim 5.1 · ROS 2 Humble</strong></p>

몸체가 코너를 돌기 전에 로봇팔을 뻗어 가려진 골목을 봅니다. 손목 카메라로 빨간 큐브를 발견하면 그쪽을 피하고, 반대쪽을 확인한 뒤 Go2가 이동합니다. 세 번의 갈림길을 통과하는 시뮬레이션 실험입니다.

![왼쪽 골목에서 큐브를 관측한 예시. SmolVLA 출력 중 7개는 팔 자세를 갱신하고 1개는 골목 선택에 쓰입니다.](docs/figures/overview.svg)

[실험 결과](#실험-결과) · [오프라인 테스트](#시뮬레이터-없이-확인하기) · [환경 설정](#내-pc에-맞게-경로-설정하기) · [주요 코드](#주요-코드)

## 팔의 움직임과 주행 판단을 분리한 이유

팔은 카메라가 코너 너머를 볼 때까지 계속 움직여야 합니다. 반면 주행 방향은 관측이 끝난 뒤에 정해야 합니다. 이 두 가지를 한 번의 모델 추론에서 얻기 위해 **7개 관절 목표에 골목 판정값 하나를 더했습니다.**

| 데이터 | 의미 | 사용처 |
|---|---|---|
| 손목·전방 RGB, 관절 상태 7개, 지시문 | 어느 쪽을 어떤 자세에서 보고 있는지 나타냅니다. | [SmolVLA 추론](robot_models/soarm_nbv/smolvla_hazard_policy_runner.py) |
| `action[0:7]` | 팔 관절 7개의 목표 각도(°) | 팔 자세 갱신 |
| `action[7]` | 현재 골목에 대한 연속 판정값 | 방향별 판정 누적 |
| 주행 감독기의 속도 명령 | 선택한 길을 따라 이동할 방향과 속도 | Go2 보행 정책 `12999` |

학습 데이터에는 손목 영상에서 빨간 큐브를 확인한 결과를 라벨로 기록했습니다. VLA 평가에서는 모델이 출력한 값을 다음 규칙으로 해석합니다.

| 판정값 x | 의미 | 주행 감독기에 전달할 신호 |
|---|---|---|
| x ≤ −0.5 | 위험 | −1 |
| −0.5 < x < 0.5 | 확인 중 | 0 |
| x ≥ 0.5 | 안전 | +1 |

[판정 코드](robot_models/soarm_nbv/hazard_vla_runtime.py)는 몸체가 멈추고 손목의 관측 자세가 유효한 상태가 **5프레임 연속** 유지돼야 판정값을 모으기 시작합니다. 위험 또는 안전이 **3회 연속** 일치하면 그 방향의 최종 신호를 한 번 전달합니다. 중간에 몸체가 움직이거나 관측 자세가 풀리면 누적값을 지웁니다.

## 실험 결과

기존 GUI 평가 기록에서 세 회차 모두 목적지에 도달했습니다. 각 갈림길의 좌우를 한 번씩 판정해 회차당 6개, 총 **18개 판정**이 실제 큐브 배치와 일치했습니다.

| 회차 | 큐브 위치 순서 | 방향 판정 일치 | 경로 검사 |
|---|---|---:|---|
| 1 | 오른쪽 → 오른쪽 → 왼쪽 | 6/6 | 통과 |
| 2 | 왼쪽 → 왼쪽 → 왼쪽 | 6/6 | 통과 |
| 3 | 오른쪽 → 왼쪽 → 오른쪽 | 6/6 | 통과 |

세 회차는 동일한 유형의 가상 골목에서 큐브 위치를 바꾼 결과입니다. 다른 장애물이나 실제 로봇에서의 성공률은 이 실험으로 추정할 수 없습니다.

## 시뮬레이터 없이 확인하기

저장소 루트에서 Python 3.10 이상과 NumPy로 액션 형식과 판정 규칙을 테스트할 수 있습니다. 두 번째 명령은 세 갈림길의 큐브 위치를 오른쪽·왼쪽·오른쪽으로 지정해 USD 장면과 JSON 지도를 만듭니다.

```bash
PYTHONPATH=robot_models python3 -m unittest discover -s tests -v
python3 robot_models/src/sim/generate_binary_tree_hazard_map.py --hazard-pattern RLR
```

생성 위치는 `robot_models/assets/usd/binary_tree_hazard/`입니다. 이 검사는 액션 형식과 경로 설정을 확인합니다. 전체 모델 평가는 아래의 시뮬레이터 환경이 필요합니다.

## 주요 코드

- [갈림길 주행 감독기](framework/src/go2_active_slam/go2_active_slam/binary_tree_hazard_supervisor.py)
- [8차원 액션 정의](robot_models/soarm_nbv/hazard_vla_contract.py)와 [런타임 판정 게이트](robot_models/soarm_nbv/hazard_vla_runtime.py)
- [SmolVLA 추론 실행기](robot_models/soarm_nbv/smolvla_hazard_policy_runner.py)
- [Isaac Sim 로봇 실행 코드](robot_models/src/sim/go2_soarm.py)

## 내 PC에 맞게 경로 설정하기

저장소 내부 경로는 실행 스크립트의 위치에서 찾습니다. 다른 폴더에 설치한 경우에만 환경변수를 지정합니다. 경로에 공백이 있으면 `export GO2_DATA_ROOT="$HOME/Go2 실험"`처럼 따옴표로 묶습니다.

| 환경변수 | 기본 위치 |
|---|---|
| `ROBOT_MODELS_ROOT` | 저장소의 `robot_models` |
| `GO2_DATA_ROOT` | 저장소의 `data` |
| `GO2_POLICY_PATH` | `robot_models/checkpoints/go2_flat/exported/policy.pt` |
| `GO2_POLICY_SOURCE_CHECKPOINT` | `robot_models/checkpoints/go2_flat/model_12999.pt` |
| `BINARY_TREE_SMOLVLA_POLICY_PATH` | `robot_models/checkpoints/hazard/pretrained_model` |
| `ISAAC_ENV` | `~/miniconda3/envs/isaacsim-5.1` |
| `LEROBOT_PYTHON` | `$LEROBOT_ENV/bin/python`. VLA 실행기의 기본 환경은 `~/miniconda3/envs/lerobot` |
| `ISAAC_INTERFACE_ROOT` | `framework/install_isaac311/go2_active_slam_interfaces` |
| `ROS_HUMBLE_SETUP` | `/opt/ros/humble/setup.bash` |

저장소 루트에서 다음 명령을 실행하면 ROS, Isaac Sim, 모델을 시작하지 않고 필요한 파일과 디렉터리가 있는지 확인합니다. 누락된 항목이 있으면 경로를 출력하고 종료 코드 2를 반환합니다. 패키지 임포트나 모델 호환성은 실제 실행에서 확인합니다.

```bash
BINARY_TREE_VLA_ARM_POLICY=1 ./framework/scripts/run_binary_tree_vision_demo.sh --check
```

반복해서 쓰는 환경변수는 저장소 루트의 `paths.local.sh`에 필요한 `export` 문만 작성한 후 직접 `source ./paths.local.sh`로 불러옵니다. 이 파일은 Git에서 제외됩니다.

## Isaac Sim에서 VLA 평가하기

원 실험의 환경은 Isaac Sim 5.1, Isaac Lab, ROS 2 Humble, LeRobot입니다. 아래 항목은 별도로 준비해야 합니다.

- 역방향 SO-101을 장착한 Go2의 URDF와 메시. 기본 URDF 경로는 `robot_models/assets/urdf/so101_7motor_reversed/go2_with_so101_7motor_reversed.urdf`입니다.
- Go2 보행 정책의 원본 체크포인트와 여기서 내보낸 TorchScript 모델, 7개 관절 상태와 8개 출력값을 사용하는 SmolVLA 체크포인트
- Isaac Sim의 Python 3.11에서 사용할 수 있게 별도로 빌드한 ROS 인터페이스. 아래의 일반 ROS 워크스페이스 빌드만으로는 이 인터페이스가 준비되지 않습니다.

저장소 루트에서 시작해 `/path/to/` 부분을 실제 경로로 바꿉니다. 외부 로봇 작업 폴더를 쓰는 경우 `ROBOT_MODELS_ROOT`에 `src/sim`, `soarm_nbv`, `assets`를 포함한 경로를 지정합니다.

```bash
source "${ROS_HUMBLE_SETUP:-/opt/ros/humble/setup.bash}"
cd framework
colcon build --packages-select go2_active_slam_interfaces go2_active_slam

export ISAAC_ENV="/path/to/isaacsim-5.1"
export ISAAC_INTERFACE_ROOT="/path/to/install_isaac311/go2_active_slam_interfaces"
export LEROBOT_PYTHON="/path/to/lerobot/bin/python"
export GO2_POLICY_PATH="/path/to/exported/policy.pt"
export GO2_POLICY_SOURCE_CHECKPOINT="/path/to/model_12999.pt"
export BINARY_TREE_SMOLVLA_POLICY_PATH="/path/to/checkpoints/020000/pretrained_model"
export BINARY_TREE_RUN_ROOT="$HOME/go2-runs/$(date +%Y%m%d_%H%M%S)"

BINARY_TREE_VLA_ARM_POLICY=1 BINARY_TREE_MANUAL_ARM_TELEOP=0 \
  ./scripts/run_binary_tree_vision_demo.sh
```

[실행 스크립트](framework/scripts/run_binary_tree_vision_demo.sh)는 모드를 지정하지 않으면 수동 조작으로 시작합니다. VLA 평가에는 위와 같이 모델 사용을 켜고 수동 조작을 끕니다. 시뮬레이션에는 Jetson 배포가 필요하지 않습니다.

## 별도 실험 도구

- 학습과 데이터 변환은 `LEROBOT_ENV` 또는 `LEROBOT_PYTHON`으로 실행 환경을 지정합니다. LeRobot 소스 체크아웃을 쓴다면 `LEROBOT_SRC`에 `src` 폴더를 지정합니다.
- 오프라인 재생 평가는 `eval_hazard_policy_offline.py`에 `--policy-path`와 `--source`를 전달합니다.
- RTAB-Map 및 창고 NBV 실험에는 저장소에 포함되지 않은 `run_warehouse_rtabmap.sh`, `generate_cluttered_warehouse.py` 등의 별도 파일이 필요합니다. 위의 영상 기반 VLA 실행기는 이 파일을 사용하지 않습니다.
- 실제 Jetson에 파일을 전송할 때는 [별도 설정 안내](robot_models/soarm_nbv/jetson_tools/README.md)를 확인합니다.

## 참고 자료

- [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844)
- 이 실험에서는 SmolVLA의 액션 벡터 끝에 골목 판정 신호를 추가했습니다.

## Jetson 팔로워 설정

실물 팔로워 브리지는 `LEADER_IP`와 `FOLLOWER_PORT`를 먼저 설정하세요. LeRobot 브리지는 `--leader-ip`, `--follower-port`로도 지정할 수 있습니다. 리더 진단에는 `LEADER_PORT`를 사용합니다.

- `jetson_tools/zmq_arm_follower.py`를 쓸 때는 해당 팔로워에서 측정한 범위 JSON 경로를 `FOLLOWER_CALIBRATION`에 지정하세요. 각 항목에는 정수 `id`(1~6), `range_min`, `range_max`가 필요합니다. 숫자 키를 ID로 써도 됩니다. 기존 6축 순서와 그리퍼 입력 범위(0~100)를 사용합니다.
- `calibrate_follower_v2.py`는 중립 자세를 측정해 `FOLLOWER_ZERO_REPORT`(기본 `follower-zero.json`)로 기록합니다. 기존 파일을 덮어쓰지 않습니다. 중립 자세만으로 관절의 전체 가동 범위를 알 수 없어 범위 보정값은 변경하지 않습니다.
- `contracts/source_checkpoint_manifest_v1.json`의 절대 경로는 당시 체크포인트와 심볼릭 링크의 해시 검증용 기록입니다. 실행 경로는 위 환경변수로 설정합니다. 비활성 계약에 표시된 `${FRAMEWORK_ROOT}/config/active_slam_interfaces_v2.yaml`은 외부 참조입니다.
