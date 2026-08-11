# DX-NEWTON-SenFus

DEEPX NPU가 장착된 ROS 2 시스템에서 IMU, wheel odometry, visual odometry(VO)를 시간·좌표계·공분산 기준으로 정규화하고 EKF 계열 필터로 융합하는 **Sensor Fusion 라이브러리 제안서**입니다.

> **현재 상태:** 아래 내용은 구현 대상 아키텍처와 ROS 인터페이스 정의입니다. 실제 노드와 실행 파일이 이미 구현되었다는 의미는 아닙니다.

## 1. 목표

- 고주기 IMU prediction과 비동기 Odometry/VO measurement update
- wheel odometry, Isaac ROS Visual SLAM VO/VIO 및 외부 pose 입력 지원
- 15-state error-state EKF(ES-EKF) 또는 표준 EKF 제공
- timestamp, frame, covariance, unit 정규화
- Mahalanobis distance 기반 outlier rejection
- sensor timeout, VO tracking loss, wheel slip에 대한 degraded mode
- `odom -> base_link` TF와 `nav_msgs/Odometry` 출력
- innovation, covariance, reject count, latency 진단
- 선택적 DEEPX NPU 기반 adaptive covariance/noise model 또는 learned residual correction

## 2. 중요한 설계 원칙: EKF는 CPU, 학습 모델은 NPU

EKF의 핵심은 수십 차원 이하의 작은 행렬 예측·갱신, Cholesky/LDLT 분해와 분기 제어입니다. 이는 일반적으로 DEEPX NPU에 배치할 CNN/Transformer 추론보다 CPU가 더 단순하고 지연도 안정적입니다.

| 연산 | 권장 장치 | 설명 |
|---|---|---|
| IMU preintegration/prediction | CPU | 높은 주기, 작은 행렬, 결정론적 실행 |
| EKF/ES-EKF update | CPU | 행렬 분해·gating·분기 중심 |
| TF lookup, timestamp queue | CPU | ROS middleware와 제어 중심 |
| wheel-slip/VO-quality 분류(선택) | DEEPX NPU | 시계열 또는 feature 기반 학습 모델 |
| (Q/R) adaptive covariance 예측(선택) | DEEPX NPU | learned uncertainty model |
| residual correction(선택) | DEEPX NPU | bounded neural correction |
| safety gate와 최종 state | CPU | NPU 출력의 범위 검사와 fail-safe |

따라서 NPU는 EKF를 대체하는 것이 아니라 **측정 품질과 noise covariance를 추정하는 보조 모델**로 사용하고, 최종 상태 추정과 안전 판단은 CPU의 검증 가능한 필터가 담당합니다.

## 3. 기반으로 삼을 Isaac ROS/ROS 2 라이브러리

| 기반 패키지 | 재사용/참조할 부분 | DX-NEWTON-SenFus에서의 역할 |
|---|---|---|
| [`isaac_ros_visual_slam`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_visual_slam/index.html) | stereo/IMU 기반 VO/VIO, `visual_slam/tracking/odometry`, pose covariance, status | VO 측정 공급자 |
| [`isaac_ros_visual_slam_interfaces`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_visual_slam/isaac_ros_visual_slam/index.html) | tracking status와 reset/pose 서비스 | VO health 판단 |
| [`robot_localization`](https://docs.nav2.org/setup_guides/odom/setup_robot_localization.html) | EKF/UKF 구성, 표준 입력 메시지, `odometry/filtered` 계약 | 알고리즘·인터페이스 기준선과 CPU baseline |
| [`isaac_ros_nitros`](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nitros/index.html) | type adaptation/negotiation와 accelerated graph 패턴 | Isaac ROS 그래프 연결; state message에는 표준 ROS 사용 |
| [DEEPX DX-AllSuite/DXNN](https://github.com/DEEPX-AI/dx-all-suite) | ONNX → INT8 `.dxnn`, DX-Runtime | 선택적 learned noise/quality model |
| ROS 2 `tf2_ros`, `message_filters`, lifecycle | frame 변환, queue, lifecycle | 동기화·좌표계·상태관리 |

### 왜 `robot_localization`을 먼저 baseline으로 두는가

`robot_localization`은 `nav_msgs/Odometry`, `sensor_msgs/Imu`, `PoseWithCovarianceStamped`, `TwistWithCovarianceStamped`를 받아 EKF/UKF로 융합하고 `odometry/filtered`와 TF를 발행하는 검증된 기준선입니다. 첫 구현에서는 동일 rosbag에 대해 결과를 비교하여 메시지·frame·covariance 구성이 맞는지 검증해야 합니다.

## 4. 상태 정의와 필터 모델

권장 nominal state:

$$
\mathbf{x}
=
[\mathbf{p},\mathbf{v},\mathbf{q},\mathbf{b}_a,\mathbf{b}_g]
$$

- \(\mathbf{p}\): position
- \(\mathbf{v}\): velocity
- \(\mathbf{q}\): orientation quaternion
- \(\mathbf{b}_a\): accelerometer bias
- \(\mathbf{b}_g\): gyroscope bias

15차 error state:

$$
\delta \mathbf{x}
=
[\delta\mathbf{p},\delta\mathbf{v},\delta\boldsymbol{\theta},
\delta\mathbf{b}_a,\delta\mathbf{b}_g]
$$

IMU마다 prediction:

$$
\hat{\mathbf{x}}_{k|k-1}
=
f(\hat{\mathbf{x}}_{k-1|k-1},\mathbf{u}_k,\Delta t)
$$

$$
\mathbf{P}_{k|k-1}
=
\mathbf{F}_k\mathbf{P}_{k-1|k-1}\mathbf{F}_k^\top+\mathbf{Q}_k
$$

Odometry/VO마다 measurement update:

$$
\mathbf{r}_k=\mathbf{z}_k-h(\hat{\mathbf{x}}_{k|k-1})
$$

$$
\mathbf{S}_k
=
\mathbf{H}_k\mathbf{P}_{k|k-1}\mathbf{H}_k^\top+\mathbf{R}_k
$$

$$
\mathbf{K}_k
=
\mathbf{P}_{k|k-1}\mathbf{H}_k^\top\mathbf{S}_k^{-1}
$$

Outlier gate:

$$
d_k^2=\mathbf{r}_k^\top\mathbf{S}_k^{-1}\mathbf{r}_k
$$

\(d_k^2\)가 센서별 chi-square 임계값을 넘으면 해당 update를 거부합니다.

## 5. 제안 패키지 구성

```text
dx_newton_senfus/
├── dx_newton_senfus_core/           # EKF/ES-EKF, models, gating
├── dx_newton_senfus_ros/            # ROS 2 components and launch
├── dx_newton_senfus_interfaces/     # status, residual, reset services
├── dx_newton_senfus_dxnn/           # optional learned quality/noise model
├── config/                           # sensor, frame, covariance YAML
├── launch/
└── test/
```

## 6. 제안 노드

| 노드 | 실행 장치 | 주요 기능 |
|---|---|---|
| `senfus_measurement_adapter_node` | CPU | timestamp, units, frame, covariance 정규화 |
| `senfus_imu_preprocessor_node` | CPU | bias 초기화, gravity, saturation, dt 검사 |
| `senfus_dxnn_quality_node` | DEEPX NPU(선택) | slip/VO reliability, adaptive (Q/R) 또는 residual 추론 |
| `senfus_ekf_node` | CPU | IMU prediction, odom/VO update, gating, reset |
| `senfus_health_monitor_node` | CPU | timeout, innovation, covariance, NIS/NEES, degraded mode |
| `senfus_tf_publisher_node` | CPU | `odom -> base_link` TF와 filtered odometry |
| `VisualSlamNode` | Isaac ROS | stereo/IMU로 VO/VIO 생성 |
| wheel odometry node | robot driver | encoder 기반 odometry 생성 |

초기 MVP에서는 `senfus_dxnn_quality_node` 없이 deterministic EKF를 완성한 다음 NPU 경로를 feature flag로 추가합니다.

## 7. ROS 메시지 계약

### 입력

| Topic | Message | 설명 |
|---|---|---|
| `/imu/data` | `sensor_msgs/Imu` | angular velocity, linear acceleration, covariance |
| `/wheel/odometry` | `nav_msgs/Odometry` | wheel pose/twist와 covariance |
| `/visual_slam/tracking/odometry` | `nav_msgs/Odometry` | Isaac ROS VO/VIO odometry |
| `/visual_slam/tracking/vo_pose_covariance` | `geometry_msgs/PoseWithCovarianceStamped` | VO pose와 covariance |
| `/visual_slam/status` | `isaac_ros_visual_slam_interfaces/VisualSlamStatus` | tracking 상태 |
| `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | sensor-to-base transform |
| `/senfus/initial_pose` | `geometry_msgs/PoseWithCovarianceStamped` | 선택적 초기 pose/reset |

### 출력

| Topic | Message | 설명 |
|---|---|---|
| `/odometry/filtered` | `nav_msgs/Odometry` | 융합 pose, twist, covariance |
| `/accel/filtered` | `geometry_msgs/AccelWithCovarianceStamped` | 선택적 융합 acceleration |
| `/tf` | `tf2_msgs/TFMessage` | `odom -> base_link` transform |
| `/senfus/status` | `diagnostic_msgs/DiagnosticArray` | active sensor, timeout, reject, latency |
| `/senfus/innovation` | custom `FusionInnovationArray` | sensor별 residual, NIS, gate 결과 |
| `/senfus/npu_quality` | custom `SensorQualityArray` | NPU score와 적용된 covariance scale |
| `/senfus/path` | `nav_msgs/Path` | 평가/시각화용 추정 궤적 |

### Service 제안

| 이름 | Type | 목적 |
|---|---|---|
| `/senfus/reset` | custom service | state, bias, covariance 초기화 |
| `/senfus/set_pose` | custom service | 외부 pose로 재초기화 |
| `/senfus/enable_sensor` | custom service | 센서별 update 활성/비활성 |
| `/senfus/set_mode` | custom service | nominal/degraded/recovery 설정 |

## 8. 메시지와 노드 흐름

```mermaid
flowchart TB
    A["IMU driver"] -->|"sensor_msgs/Imu"| D["measurement_adapter"]
    B["Wheel odometry"] -->|"nav_msgs/Odometry"| D
    C["Isaac ROS VisualSlamNode"] -->|"Odometry + VO covariance + status"| D
    D -->|"normalized measurements"| E["DXNN quality node (optional)"]
    D -->|"measurement queue"| F["senfus_ekf_node"]
    E -->|"quality score + Q/R scale"| F
    F -->|"innovation / covariance"| G["health_monitor"]
    F -->|"nav_msgs/Odometry"| H["/odometry/filtered"]
    F -->|"TFMessage"| I["odom → base_link"]
    G -->|"DiagnosticArray"| J["/senfus/status"]
```

### Sensor별 update 경로

```mermaid
flowchart LR
    A["IMU 100–400 Hz"] --> B["Predict"]
    C["Wheel odom 20–100 Hz"] --> D["Velocity update"]
    E["VO/VIO 30+ Hz"] --> F["Pose/velocity update"]
    B --> G["ES-EKF state"]
    D --> G
    F --> G
    G --> H["Filtered odometry + covariance"]
```

## 9. State diagram

```mermaid
stateDiagram-v2
    [*] --> Unconfigured
    Unconfigured --> WaitingForIMU: configure frames and noise
    WaitingForIMU --> Initializing: first valid IMU window
    Initializing --> Tracking: gravity and bias initialized
    Tracking --> Predicting: IMU received
    Predicting --> Updating: odom or VO received
    Predicting --> Publishing: no measurement update
    Updating --> Publishing: innovation accepted
    Updating --> Rejecting: Mahalanobis gate failed
    Rejecting --> Publishing: retain predicted state
    Publishing --> Tracking: next event
    Tracking --> Degraded: VO lost, sensor timeout, or slip
    Degraded --> Tracking: sensor recovered and consistency passed
    Degraded --> Lost: observability or covariance limit exceeded
    Lost --> Initializing: reset or external pose
    Tracking --> Inactive: deactivate
    Inactive --> [*]: shutdown
```

## 10. 좌표계와 TF 정책

권장 TF tree:

```text
map -> odom -> base_link -> imu_link
                         -> camera_link -> camera_optical_frame
```

- 로컬 연속 추정은 `odom` frame에서 수행합니다.
- `senfus_ekf_node`만 `odom -> base_link`를 발행하도록 하여 TF 중복을 피합니다.
- Isaac ROS Visual SLAM의 `publish_odom_to_base_tf`는 융합 graph에서 필요하면 비활성화합니다.
- 모든 입력 covariance와 twist는 메시지 frame 정의에 맞춰 변환합니다.
- IMU의 orientation/axis는 REP-103을 따르고 ENU/NED 혼용을 금지합니다.

## 11. DEEPX NPU 경로

학습 기반 보조 모델 후보 입력:

- 최근 (N)개의 IMU gyro/acceleration window
- wheel linear/angular velocity와 commanded velocity
- VO covariance, tracking status, feature count 등 가용 품질지표
- EKF innovation, normalized innovation squared
- timestamp jitter와 sensor dropout mask

출력:

- sensor health probability
- wheel-slip probability
- VO reliability
- (Q)와 (R)의 bounded scale factor
- 선택적 bounded residual correction

안전 규칙:

1. NPU timeout 시 즉시 고정 covariance baseline으로 fallback
2. scale factor에 min/max bound 적용
3. NaN/Inf, shape, timestamp 검사
4. NPU 출력만으로 pose를 직접 overwrite하지 않음
5. deterministic EKF와 A/B 비교 가능한 feature flag 제공

## 12. 성능평가

| 평가축 | 권장 지표 |
|---|---|
| 궤적 정확도 | ATE RMSE, RPE translation/rotation |
| 속도 정확도 | linear/angular velocity RMSE |
| 일관성 | NIS, NEES, covariance coverage |
| 강건성 | wheel slip, VO dropout, IMU bias 조건의 drift |
| 복구성 | tracking recovery time, reset 횟수 |
| 지연 | sensor timestamp부터 filtered odometry까지 median/P95/P99 |
| 실시간성 | IMU callback deadline miss, output rate, queue depth |
| NPU 효과 | quality-model latency, INT8 accuracy loss, CPU 사용률, power |
| 안정성 | NaN/Inf 0건, TF discontinuity, out-of-sequence reject rate |

### 필수 비교군

1. Wheel odometry only
2. Isaac ROS Visual SLAM VO/VIO only
3. `robot_localization` EKF baseline
4. DX-NEWTON deterministic ES-EKF
5. DX-NEWTON ES-EKF + DEEPX adaptive noise model

### 권장 시나리오

- 정상 주행
- 바닥 미끄러짐과 wheel spin
- 저조도/무특징 벽으로 VO tracking loss
- 급회전과 motion blur
- IMU bias/temperature drift
- timestamp offset와 packet drop
- sensor 재연결과 cold/warm restart

## 13. 구현 순서

1. 표준 메시지 adapter와 TF 검증
2. IMU 초기화 및 deterministic ES-EKF
3. wheel odometry update
4. Isaac ROS Visual SLAM odometry/status 연동
5. gating, timeout, degraded/lost state
6. diagnostics와 rosbag regression test
7. `robot_localization` baseline 비교
8. DEEPX model operator compatibility 확인
9. ONNX → INT8 `.dxnn` 변환 및 quality node 통합
10. KITTI/EuRoC 또는 자체 rosbag 기반 ATE/RPE/NIS 평가

## References

- [NVIDIA Isaac ROS Visual SLAM](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_visual_slam/index.html)
- [Isaac ROS VisualSlamNode API](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_visual_slam/isaac_ros_visual_slam/index.html)
- [Nav2: Smoothing Odometry using robot_localization](https://docs.nav2.org/setup_guides/odom/setup_robot_localization.html)
- [NVIDIA Isaac ROS NITROS](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nitros/index.html)
- [DEEPX DX-AllSuite/DXNN](https://github.com/DEEPX-AI/dx-all-suite)
