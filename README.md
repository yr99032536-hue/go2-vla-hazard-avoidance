# Go2 + SO-Arm VLA 능동 위험 회피 실험

몸체가 골목에 들어가기 전에 로봇팔 끝 카메라로 가려진 골목을 확인하고, 학습된 SmolVLA의 판단에 따라 안전한 길을 선택하는 연구다. Go2 사족보행 로봇 위에 SO-Arm 7자유도 로봇팔을 실고, 3단으로 이어진 T자 골목에서 빨간 위험 큐브를 피해 목적지까지 도달한다.

## 핵심 방법

### 1. SmolVLA 8차원 액션 공간

이 실험의 SmolVLA는 총 **8개의 액션 공간**을 가진다.

- `action[0:7]`: SO-Arm 7개 모터의 목표 각도 (단위: 도)
- `action[7]`: 골목 판정 신호 (연속 실수 → 위험/안전/확인 중)

```
[모터1, 모터2, 모터3, 모터4, 모터5, 모터6, 모터7, 판정]
 각도    각도    각도    각도    각도    각도    각도    값
```

### 2. 위험 신호 생성 과정

마지막 액션 `action[7]`은 실제 모터를 움직이지 않는다. 대신 **골목 판정값**으로 사용하도록 학습시켰다. 모델이 직접 정수를 출력하지는 않고, **연속 실수**를 출력하면 실행기가 임계값으로 분류해 정수 신호를 만든다.

| 모델 출력 (연속 실수) | 실행기 분류 | 주행기 신호 |
|---|---|---|
| 예: -0.98 (≤ -0.5) | 위험 | -1 |
| 예: +0.97 (≥ +0.5) | 안전 | +1 |
| 예: 0.10 (-0.5 < x < 0.5) | 확인 중 | 0 |

학습 데이터에는 손목 카메라 영상과 함께 정답 판정이 포함됐다. 비전 교사가 손목 RGB 영상에서 빨간색 큐브의 유무를 확인해 위험(-1) 또는 안전(+1) 라벨을 만들고, SmolVLA가 이를 `action[7]`로 예측하도록 파인튜닝했다. 실행 시에는 별도 색상 검출 코드가 개입하지 않고, 모델이 영상을 보고 직접 이 값을 출력한다.

실행기의 판정 게이트(`HazardDecisionGate`)는 이 연속값을 임계값 ±0.5 기준으로 분류하고, 같은 분류가 3번 연속 나와야 최종 신호로 주행기에 전달한다. 주행 제어에는 정수 신호(-1/+1)를 쓰고, 로그에는 원본 실수(`raw_decision`)를 함께 기록한다.

### 3. 폐루프 주행 구조

```
골목 앞 정지 → 팔 전개·좌우 관측 → 3연속 안정 판정
    → 안전 골목 선택 → Go2 보행 정책으로 이동 → 3단 반복
```

- **주행 감독기**: 골목 앞에서 정지시키고, 양쪽 관측이 끝나면 안전 후보를 선택한다.
- **판정 게이트**: 카메라가 골목을 실제로 보고 있는지 확인하고, 같은 판정이 3번 연속 나와야 최종 신호로 받아들인다.
- **Go2 보행 정책**: 12999 체크포인트가 속도 명령을 받아 다리를 움직인다. VLA는 다리를 직접 제어하지 않는다.

## 결과

무작위 큐브 배치 GUI 평가에서 3회 연속 완주 및 신호·경로 감사 통과했다.

| 회차 | 배치 (1~3단계 큐브 위치) | 결과 |
|---|---|---|
| 1 | RRL | 완주, 신호·경로 일치 |
| 2 | LLL | 완주, 신호·경로 일치 |
| 3 | RLR | 완주, 신호·경로 일치 |

각 회차마다 SmolVLA가 6개 판정(3골목 × 좌우)을 출력했고, 모두 실제 큐브 위치와 일치했다.

## 시뮬레이터 없이 확인하기

저장소 루트에서 Python 3.10 이상과 NumPy로 액션 형식과 판정 규칙을 테스트할 수 있다. 두 번째 명령은 세 갈림길의 큐브 위치를 오른쪽·왼쪽·오른쪽으로 지정해 USD 장면과 JSON 지도를 만든다.

```bash
PYTHONPATH=robot_models python3 -m unittest discover -s tests -v
python3 robot_models/src/sim/generate_binary_tree_hazard_map.py --hazard-pattern RLR
```

생성 위치는 `robot_models/assets/usd/binary_tree_hazard/`다. 이 검사는 모델 추론이나 보행 성공 여부를 평가하지 않는다.

## 주요 코드

- [갈림길 주행 감독기](framework/src/go2_active_slam/go2_active_slam/binary_tree_hazard_supervisor.py)
- [8차원 액션 정의](robot_models/soarm_nbv/hazard_vla_contract.py)와 [런타임 판정 게이트](robot_models/soarm_nbv/hazard_vla_runtime.py)
- [SmolVLA 추론 실행기](robot_models/soarm_nbv/smolvla_hazard_policy_runner.py)
- [Isaac Sim 로봇 실행 코드](robot_models/src/sim/go2_soarm.py)

## 내 PC에 맞게 경로 설정하기

저장소 내부 경로는 실행 스크립트의 위치에서 찾는다. 다른 폴더에 설치한 경우에만 환경변수를 지정한다. 경로에 공백이 있으면 `export GO2_DATA_ROOT="$HOME/Go2 실험"`처럼 따옴표로 묶는다.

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

저장소 루트에서 다음 명령을 실행하면 ROS, Isaac Sim, 모델을 시작하지 않고 필요한 파일과 디렉터리가 있는지 확인한다. 누락된 항목이 있으면 경로를 출력하고 종료 코드 2를 반환한다. 패키지 임포트나 모델 호환성은 실제 실행에서 확인한다.

```bash
BINARY_TREE_VLA_ARM_POLICY=1 ./framework/scripts/run_binary_tree_vision_demo.sh --check
```

반복해서 쓰는 환경변수는 저장소 루트의 `paths.local.sh`에 필요한 `export` 문만 작성한 후 직접 `source ./paths.local.sh`로 불러온다. 이 파일은 Git에서 제외된다.

## Isaac Sim에서 VLA 평가하기

원 실험의 환경은 Isaac Sim 5.1, Isaac Lab, ROS 2 Humble, LeRobot이다. 아래 항목은 별도로 준비해야 한다.

- 역방향 SO-101을 장착한 Go2의 URDF와 메시. 기본 URDF 경로는 `robot_models/assets/urdf/so101_7motor_reversed/go2_with_so101_7motor_reversed.urdf`다.
- Go2 보행 정책의 원본 체크포인트와 여기서 내보낸 TorchScript 모델, 7개 상태와 8개 액션을 사용하는 SmolVLA 체크포인트
- Isaac Sim의 Python 3.11에서 사용할 수 있게 별도로 빌드한 ROS 인터페이스. 아래의 일반 ROS 워크스페이스 빌드만으로는 이 인터페이스가 준비되지 않는다.

저장소 루트에서 시작해 `/path/to/` 부분을 실제 경로로 바꾼다. 외부 로봇 작업 폴더를 쓰는 경우 `ROBOT_MODELS_ROOT`에 `src/sim`, `soarm_nbv`, `assets`를 포함한 경로를 지정한다.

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

[실행 스크립트](framework/scripts/run_binary_tree_vision_demo.sh)는 모드를 지정하지 않으면 수동 조작으로 시작한다. VLA 평가에는 위와 같이 모델 사용을 켜고 수동 조작을 끈다. 시뮬레이션에는 Jetson 배포가 필요하지 않다.

## 별도 실험 도구

- 학습과 데이터 변환은 `LEROBOT_ENV` 또는 `LEROBOT_PYTHON`으로 실행 환경을 지정한다. LeRobot 소스 체크아웃을 쓴다면 `LEROBOT_SRC`에 `src` 폴더를 지정한다.
- 오프라인 재생 평가는 `eval_hazard_policy_offline.py`에 `--policy-path`와 `--source`를 전달한다.
- RTAB-Map 및 창고 NBV 실험에는 저장소에 포함되지 않은 `run_warehouse_rtabmap.sh`, `generate_cluttered_warehouse.py` 등의 별도 파일이 필요하다. 위의 영상 기반 VLA 실행기는 이 파일을 사용하지 않는다.
- 실제 Jetson에 파일을 전송할 때는 [별도 설정 안내](robot_models/soarm_nbv/jetson_tools/README.md)를 확인한다.

## 참고 자료

- [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844)
- 본 실험의 8번째 액션 설계(위험 판정 신호)는 위 논문의 기본 구조를 확장한 것이다.
